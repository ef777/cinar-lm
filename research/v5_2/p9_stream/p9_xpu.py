r"""P9-B/C/D (XPU, DESIGN_P9 §2): kesin vs eski akış motoru — tepe VRAM, durum baytı, önek/üretim tok/s (B=1), ve köprülü
V5.2a+ P modelinde (kanıt kapısı k=1) kesin akış == tam geçiş (program testi len64, n=64/biçim)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")), r"E:\code\turkce_llm\tok"]
from research.v5.v5g_bridge.bridge import DigitTokenizer  # noqa: E402
from research.v5_2 import v52_data as D  # noqa: E402
from research.v5_2.p8_integrated.diag_false_activation import load_model  # noqa: E402
from research.v5_2.p9_stream.exact_stream import (bridge_state_bytes, exact_bridge_stream_forward,  # noqa: E402
                                                  exact_stream_forward, init_exact_bridge_cache, init_exact_cache, state_bytes)
from research.v5_2.train_v52a import answer_rows, gen_correct  # noqa: E402

from research.v5_2.v52_model import RES_ROOT  # noqa: E402  (161M: results/v5_2; başka gövde: CINAR_RES_ROOT)
OD = os.path.join(RES_ROOT, "p9_stream")


def to_bf16_lm_only(M):
    for n, mod in M.named_children():
        if n not in ("backend", "parser"):
            mod.to(torch.bfloat16)
    return M


@torch.no_grad()
def bench(M, arr, L, engine, C=256, n_dec=32, warm=True):
    dev = M.gom.weight.device
    def fwd(xc, cache):
        with torch.autocast("xpu", dtype=torch.bfloat16):
            if engine == "exact":
                return exact_bridge_stream_forward(M, xc, cache) if engine_bridge else exact_stream_forward(M, xc, cache)
            return M.bridge_stream_forward(xc, cache) if engine_bridge else M.stream_forward(xc, cache)
    engine_bridge = hasattr(M, "parser") and M.bridge_on
    def new_cache():
        if engine == "exact":
            return init_exact_bridge_cache(M, 1, torch.bfloat16) if engine_bridge else init_exact_cache(M, 1, torch.bfloat16)
        return M.init_bridge_stream(1, dtype=torch.bfloat16) if engine_bridge else M.init_stream_cache(1, dtype=torch.bfloat16)
    toks = torch.tensor(arr[:L].astype(np.int64)).view(1, L)
    if warm:
        c = new_cache()
        lg, c = fwd(toks[:, :C].to(dev), c)
        for _ in range(4):
            lg, c = fwd(lg[:, -1].float().argmax(-1, keepdim=True), c)
        torch.xpu.synchronize()
        del c
    torch.xpu.empty_cache()
    torch.xpu.reset_peak_memory_stats()
    cache = new_cache()
    torch.xpu.synchronize()
    t0 = time.perf_counter()
    for s in range(0, L, C):
        lg, cache = fwd(toks[:, s:s + C].to(dev), cache)
    torch.xpu.synchronize()
    pre = time.perf_counter() - t0
    t1 = time.perf_counter()
    for _ in range(n_dec):
        lg, cache = fwd(lg[:, -1].float().argmax(-1, keepdim=True), cache)
    torch.xpu.synchronize()
    dec = time.perf_counter() - t1
    sb = (bridge_state_bytes(cache) if engine_bridge else state_bytes(cache["lm"] if "lm" in cache else cache)) \
        if engine == "exact" else None
    return {"peak_vram_mb": round(torch.xpu.max_memory_allocated() / 2 ** 20, 1), "prefill_tok_s": round(L / pre, 1),
            "decode_tok_s": round(n_dec / dec, 2), "state_bytes": sb}


@torch.no_grad()
def bridge_equiv(M, tk, n=64, C=256):
    dev = M.gom.weight.device
    out = {}
    for fmt in D.FMTS:
        ok_s = ok_f = 0
        md = 0.0
        for s in D.eval_set("test", "len64", fmt, n):
            bc = D.pack52([D.render52(s, fmt, tk)])
            rows = answer_rows(bc["y"])
            b = D.to_dev(bc, dev)
            rows_d = rows.to(dev)
            y_rows = b["y"].reshape(-1).index_select(0, rows_d)
            T = b["ids"].shape[1]
            cache = init_exact_bridge_cache(M, 1, torch.bfloat16)
            lgs = []
            for st in range(0, T, C):
                with torch.autocast("xpu", dtype=torch.bfloat16):
                    lg, cache = exact_bridge_stream_forward(M, b["ids"][:, st:st + C], cache, all_logits=True)
                lgs.append(lg.float())
            lg_s = torch.cat(lgs, 1).reshape(T, -1).index_select(0, rows_d)
            with torch.autocast("xpu", dtype=torch.bfloat16):
                lg_f = M(b["ids"]).float().reshape(T, -1).index_select(0, rows_d)
            md = max(md, float((lg_s - lg_f).abs().max()))
            ok_s += int(gen_correct(lg_s, y_rows, rows_d // T, 1)[0])
            ok_f += int(gen_correct(lg_f, y_rows, rows_d // T, 1)[0])
        out[fmt] = {"n": n, "stream_acc": round(100.0 * ok_s / n, 2), "full_acc": round(100.0 * ok_f / n, 2),
                    "max_abs_dlogit_answer_rows": round(md, 5)}
        print("  bridge_equiv", fmt, out[fmt], flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", default="1024,4096,16384,65536")
    ap.add_argument("--model", default="P:0")
    a = ap.parse_args()
    dev = torch.device("xpu")
    props = torch.xpu.get_device_properties(0)
    rec = {"torch": torch.__version__, "device": str(props.name), "driver": str(getattr(props, "driver_version", "?")),
           "dtype": "LM ağırlıkları bf16 + autocast; köprü (parser+backend) fp32", "chunk": 256, "model": a.model}
    arr = np.memmap(r"E:\cinar_veri\temiz_tr_val.u16", dtype=np.uint16, mode="r")
    M = load_model(a.model, dev)
    M.backend.min_events = 1
    M = to_bf16_lm_only(M).eval()
    torch.xpu.synchronize()
    rec["weights_mb"] = round(torch.xpu.memory_allocated() / 2 ** 20, 1)
    lengths = [int(x) for x in a.lengths.split(",")]
    for bridge_on in (False, True):
        M.bridge_on = bridge_on
        for eng in ("old", "exact"):
            key = f"{eng}_bridge_{'on' if bridge_on else 'off'}"
            rec[key] = {}
            for L in lengths:
                rec[key][str(L)] = bench(M, arr, L, eng)
                print(f"  {key} L={L}: {rec[key][str(L)]}", flush=True)
    M.bridge_on = True
    rec["bridge_equiv_len64"] = bridge_equiv(M, DigitTokenizer())
    os.makedirs(OD, exist_ok=True)
    json.dump(rec, open(os.path.join(OD, "p9_xpu.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(">>> saved p9_xpu.json", flush=True)


if __name__ == "__main__":
    main()
