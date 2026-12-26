r"""V5.2a akış testi (A770): köprü AÇIK/KAPALI, L = 1.024 .. 65.536 gerçek Türkçe val token'ı, C=256, B=1.
LM + parser bf16 ağırlık (V5-F akış ölçümüyle aynı), çekirdek/okuma fp32. Ek (kapısız): len64 testinde akış modu doğruluğu.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [REPO_DIR, r"E:\code\turkce_llm\tok"]

from research.v5.v5g_bridge.bridge import DigitTokenizer  # noqa: E402
from research.v5_2 import v52_data as D  # noqa: E402
from research.v5_2.train_v52a import RES_DIR, answer_logits, answer_rows, gen_correct  # noqa: E402
from research.v5_2.v52_model import OUT_W, build_v52, lm_features  # noqa: E402


def to_stream_dtype(M):
    for mod in [m for n, m in M.named_children() if n != "backend"]:
        mod.to(torch.bfloat16)
    return M


@torch.no_grad()
def bench(M, val_arr, lengths, C=256, decode_steps=16) -> dict:
    dev = M.gom.weight.device
    out = {}
    for L in lengths:
        torch.xpu.empty_cache()
        torch.xpu.reset_peak_memory_stats()
        prof = M.memory_profile(L)
        cache = M.init_bridge_stream(1, dtype=torch.bfloat16)
        toks = torch.tensor(val_arr[:L].astype(np.int64)).view(1, L)   # CPU: VRAM'i L ile büyütmesin
        torch.xpu.synchronize()
        t0 = time.perf_counter()
        lg = None
        for s in range(0, L, C):
            with torch.amp.autocast("xpu", dtype=torch.bfloat16):
                lg, cache = M.bridge_stream_forward(toks[:, s:s + C].to(dev), cache)
        torch.xpu.synchronize()
        pre = time.perf_counter() - t0
        t1 = time.perf_counter()
        for _ in range(decode_steps):
            nxt = lg[:, -1].float().argmax(-1, keepdim=True)
            with torch.amp.autocast("xpu", dtype=torch.bfloat16):
                lg, cache = M.bridge_stream_forward(nxt, cache)
        torch.xpu.synchronize()
        dec = time.perf_counter() - t1
        peak = round(torch.xpu.max_memory_allocated() / 2 ** 20, 1)
        out[str(L)] = {"peak_vram_mb": peak, "prefill_tok_s": round(L / pre, 1), "decode_tok_s": round(decode_steps / dec, 2),
                       "fixed_core_bytes": int(prof["fixed_core_bytes"]), "total_state_bytes_at_L": int(prof["total_state_bytes_at_L"]),
                       "bridge_core_state_bytes": int(prof["bridge_core_state_bytes"]),
                       "bridge_adapter_kv_bytes": int(prof["bridge_adapter_kv_bytes"])}
        print(f"  bridge_on={M.bridge_on} L={L:6d} peak={peak:7.1f} MB prefill={out[str(L)]['prefill_tok_s']:7.1f} tok/s "
              f"decode={out[str(L)]['decode_tok_s']:5.2f} tok/s fixed_core={prof['fixed_core_bytes']} B", flush=True)
        del cache, lg
    return out


@torch.no_grad()
def stream_accuracy(M, tk, n: int = 64, C: int = 256) -> dict:
    """len64 test örnekleri (ilk n): akış modu (C'lik parçalar) vs tam ileri geçiş, aynı ağırlıklar."""
    dev = M.gom.weight.device
    res = {}
    for fmt in D.FMTS:
        ok_s = ok_f = 0
        for s in D.eval_set("test", "len64", fmt, n):
            bc = D.pack52([D.render52(s, fmt, tk)])
            rows = answer_rows(bc["y"])
            b = D.to_dev(bc, dev)
            rows_d = rows.to(dev)
            y_rows = b["y"].reshape(-1).index_select(0, rows_d)
            T = b["ids"].shape[1]
            cache = M.init_bridge_stream(1, dtype=torch.bfloat16)
            lgs = []
            for st in range(0, T, C):
                with torch.amp.autocast("xpu", dtype=torch.bfloat16):
                    lg, cache = M.bridge_stream_forward(b["ids"][:, st:st + C], cache, all_logits=True)
                lgs.append(lg.float())
            lg_all = torch.cat(lgs, 1).reshape(T, -1).index_select(0, rows_d)
            ok_s += int(gen_correct(lg_all, y_rows, rows_d // T, 1)[0])
            with torch.amp.autocast("xpu", dtype=torch.bfloat16):
                lg_f = M(b["ids"]).float().reshape(T, -1).index_select(0, rows_d)
            ok_f += int(gen_correct(lg_f, y_rows, rows_d // T, 1)[0])
        res[fmt] = {"n": n, "stream_acc": round(100.0 * ok_s / n, 2), "full_acc": round(100.0 * ok_f / n, 2), "T_chunk": C}
        print(f"  stream_acc len64 {fmt}: {res[fmt]}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lengths", default="1024,4096,16384,65536")
    ap.add_argument("--n_acc", type=int, default=64)
    args = ap.parse_args()
    from research.v5_2.gpu_turn import wait_turn
    wait_turn('stream')
    tk = DigitTokenizer()
    val_arr = np.memmap(r"E:\cinar_veri\temiz_tr_val.u16", dtype=np.uint16, mode="r")
    ck = torch.load(os.path.join(OUT_W, f"v52a_A_bridge_s{args.seed}.pt"), map_location="cpu", weights_only=False)
    M = build_v52("bridge", device="xpu", bridge_sd=ck["bridge"], d_a=ck["args"]["d_a"], n_a=ck["args"]["n_a"]).eval()
    M = to_stream_dtype(M)
    torch.xpu.synchronize()
    weights_mb = round(torch.xpu.memory_allocated() / 2 ** 20, 1)
    lengths = [int(x) for x in args.lengths.split(",")]
    rec = {"seed": args.seed, "weights_mb": weights_mb, "chunk": 256}
    M.bridge_on = False
    rec["bridge_off"] = bench(M, val_arr, lengths)
    M.bridge_on = True
    rec["bridge_on"] = bench(M, val_arr, lengths)
    rec["stream_accuracy_len64"] = stream_accuracy(M, tk, n=args.n_acc)
    os.makedirs(RES_DIR, exist_ok=True)
    with open(os.path.join(RES_DIR, f"v52a_stream_s{args.seed}.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2, ensure_ascii=False)
    print(">>> SAVED stream", flush=True)


if __name__ == "__main__":
    main()
