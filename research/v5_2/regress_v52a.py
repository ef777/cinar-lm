r"""V5.2a LM gerileme paketi (eşleştirilmiş: taban ile aynı kod, aynı örnekler).

  --model base            : orijinal 161M (köprü KAPALI; birebir orijinal LM, test edildi)
  --model A:<seed>        : Faz A köprü varyantı (LM donmuş) — köprü AÇIK tam model
  --model B:<ckpt_adı>    : Faz B ortak eğitilmiş model — köprü AÇIK (ve --bridge_off ile KAPALI)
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

from ekintok import Tokenizer  # noqa: E402
from cinar_sohbet import val_bpb_olc  # noqa: E402
from research.v4.v4_lm.train_150m_v4 import run_v32_regression_check  # noqa: E402
from research.v4.v4_lm.train_150m_v4_code import CODE_DOMAINS, evaluate_code_suite  # noqa: E402
from research.v4.v4_lm.train_small_lm import evaluate_nl_suite  # noqa: E402
from research.v5.v5g_bridge.bridge import NOP, TOK_YOL  # noqa: E402
from research.v5_2.train_v52a import RES_DIR, bpb_slice  # noqa: E402
from research.v5_2.v52_model import OUT_W, build_v52, lm_features  # noqa: E402

VERI_DIR = r"E:\cinar_veri"


@torch.no_grad()
def gate_activity(M, arr, dev, n_batch: int = 8, B: int = 8, T: int = 256) -> dict:
    """Türkçe val düzyazısında köprü etkinliği: ortalama kapı, kapı>0,5 oranı, olay (p_NOP<0,5) oranı."""
    if not M.bridge_on:
        return {}
    M.eval()
    g_sum = g_hi = ev = n = 0.0
    for i in range(n_batch):
        s0 = 300_000 + i * B * T
        xb = torch.tensor(np.stack([arr[s0 + j * T:s0 + (j + 1) * T].astype(np.int64) for j in range(B)]), device=dev)
        with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "xpu")):
            _z, feats = lm_features(M, xb)
            a, lg = M.parser(feats, torch.ones(xb.shape, device=dev))
            g = torch.sigmoid(M.backend.gate(a.float()).squeeze(-1).float())
            p_nop = torch.softmax(lg["op"].float() * 6.0, dim=-1)[..., NOP]
        g_sum += float(g.sum())
        g_hi += float((g > 0.5).float().sum())
        ev += float((p_nop < 0.5).float().sum())
        n += xb.numel()
    return {"gate_mean": round(g_sum / n, 6), "gate_open_frac": round(g_hi / n, 6), "event_frac": round(ev / n, 6),
            "n_tokens": int(n)}


def suite(M, tok, dev, val_arr, pb, fast: bool = False) -> dict:
    out, tm = {}, {}
    t = time.time()
    out["bpb_canon"] = val_bpb_olc(M, val_arr, pb, dev, B=8, T=256, n_batch=24, bf16=(dev.type == "xpu"))
    out["bpb_ext"] = bpb_slice(M, val_arr, pb, dev, 0, 96)
    tm["bpb"] = time.time() - t
    out["gate_activity_tr"] = gate_activity(M, val_arr, dev)
    t = time.time()
    out["nl_ood"] = evaluate_nl_suite(M, tok, dev, n_per_dom=50, ood=True)
    tm["nl_ood"] = time.time() - t
    t = time.time()
    out["k_curve"] = {f"k{k}": evaluate_nl_suite(M, tok, dev, n_per_dom=25, ood=True, k_think=k) for k in (0, 1, 2, 4)}
    tm["k_curve"] = time.time() - t
    t = time.time()
    out["v32"] = run_v32_regression_check(M, tok, dev)
    tm["v32"] = time.time() - t
    if not fast:
        t = time.time()
        ci = evaluate_code_suite(M, tok, dev, n_per_dom=24, ood=False)
        co = evaluate_code_suite(M, tok, dev, n_per_dom=24, ood=True)
        out["code_iid"] = {k: ci[k] for k in CODE_DOMAINS + ["avg"]}
        out["code_ood"] = {k: co[k] for k in CODE_DOMAINS + ["avg"]}
        tm["code"] = time.time() - t
    out["memory_profile_256"] = {k: int(v) for k, v in M.memory_profile(256).items()}
    out["timing_s"] = {k: round(v, 1) for k, v in tm.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="base")
    ap.add_argument("--bridge_off", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--min_events", type=int, default=0, help="P8a kanıt kapısı (raporlanır)")
    ap.add_argument("--fast", type=int, default=0)
    ap.add_argument("--device", default="xpu")
    args = ap.parse_args()
    from research.v5_2.gpu_turn import wait_turn
    if not args.model.startswith("P:"):     # V5.2a+ kuyruğunun kendi adımı: PAUSE'u bu kuyruk tutuyor (kilitlenme düzeltmesi)
        wait_turn('regress')
    dev = torch.device(args.device)
    tok = Tokenizer(TOK_YOL)
    val_arr = np.memmap(os.path.join(VERI_DIR, "temiz_tr_val.u16"), dtype=np.uint16, mode="r")
    with np.load(r"E:\code\dusun\veri\dusun_veri.npz") as z:
        pb = z["bayt"].astype(np.int64)
    if args.model == "base":
        M = build_v52("bridge", device=dev)
        M.bridge_on = False
        name = "regress_base"
    elif args.model.startswith("P:"):
        # V5.2a+ (ön kayıt dışı geliştirme): ParserP (Horner) + BackEndP (çekirdek v2 + ondalık kodlayıcı)
        from research.v5_2.v52p_model import BackEndP, ParserP
        s = int(args.model[2:])
        ck = torch.load(os.path.join(OUT_W, f"v52p_A_bridge{args.tag}_s{s}.pt"), map_location="cpu", weights_only=False)
        ca = ck["args"]
        M = build_v52("bridge", device="cpu", d_a=ca["d_a"], n_a=ca["n_a"])
        M.parser = ParserP(d_lm=M.lm_cfg["d"], n_feats=M.lm_cfg["n"] + 2, d=ca["d_a"], n=ca["n_a"])
        M.backend = BackEndP("bridge", d=ca["d_a"], d_lm=M.lm_cfg["d"], codec=ca.get("codec", "decimal"))
        mi, un = M.load_state_dict(ck["bridge"], strict=False)
        assert not un and not any(k.startswith(("parser.", "backend.")) for k in mi), (un, mi[:5])
        M = M.to(dev)
        name = f"regress_P{args.tag}_s{s}"
    elif args.model.startswith("L:"):
        # P3b: ParserL (+döngü biti) + BackEndL (program belleği + PC)
        from research.v5_2.p3_program.p3b_model import BackEndL, ParserL
        s = int(args.model[2:])
        ck = torch.load(os.path.join(OUT_W, f"p3b_bridge{args.tag}_s{s}.pt"), map_location="cpu", weights_only=False)
        ia = torch.load(os.path.join(OUT_W, ck["init_from"] + ".pt"), map_location="cpu", weights_only=False)["args"]
        M = build_v52("bridge", device="cpu", d_a=ia["d_a"], n_a=ia["n_a"])
        M.parser = ParserL(d_lm=M.lm_cfg["d"], n_feats=M.lm_cfg["n"] + 2, d=ia["d_a"], n=ia["n_a"])
        M.backend = BackEndL("bridge", d=ia["d_a"], d_lm=M.lm_cfg["d"], core_flags={"product_exec": True, "local_frames": True})
        mi, un = M.load_state_dict(ck["bridge"], strict=False)
        assert not un and not any(k.startswith(("parser.", "backend.")) for k in mi), (un, mi[:5])
        M = M.to(dev)
        name = f"regress_L{args.tag}_s{s}"
    elif args.model.startswith("V:"):
        # V5.2b: ParserB (Horner + IndentScan) + BackEndB (VE-monoidi çekirdek, çoklu-ENDIF olay döngüsü)
        from research.v5_2.v52b.v52b_model import BackEndB, ParserB
        s = int(args.model[2:])
        ck = torch.load(os.path.join(OUT_W, f"v52b_bridge{args.tag}_s{s}.pt"), map_location="cpu", weights_only=False)
        ca = ck["args"]
        M = build_v52("bridge", device="cpu", d_a=ca["d_a"], n_a=ca["n_a"])
        M.parser = ParserB(d_lm=M.lm_cfg["d"], n_feats=M.lm_cfg["n"] + 2, d=ca["d_a"], n=ca["n_a"])
        M.backend = BackEndB("bridge", d=ca["d_a"], d_lm=M.lm_cfg["d"], core_flags=ck.get("core_flags"))
        mi, un = M.load_state_dict(ck["bridge"], strict=False)
        assert not un and not any(k.startswith(("parser.", "backend.")) for k in mi), (un, mi[:5])
        M = M.to(dev)
        name = f"regress_V{args.tag}_s{s}"
    elif args.model.startswith("A:"):
        s = int(args.model[2:])
        ck = torch.load(os.path.join(OUT_W, f"v52a_A_bridge{args.tag}_s{s}.pt"), map_location="cpu", weights_only=False)
        M = build_v52("bridge", device=dev, bridge_sd=ck["bridge"], d_a=ck["args"]["d_a"], n_a=ck["args"]["n_a"])
        name = f"regress_A{args.tag}_s{s}"
    else:
        nm = args.model[2:]
        ck = torch.load(os.path.join(OUT_W, nm + ".pt"), map_location="cpu", weights_only=False)
        M = build_v52("bridge", device="cpu", d_a=ck["args"]["d_a"], n_a=ck["args"]["n_a"])
        M.load_state_dict(ck["model"], strict=True)
        M = M.to(dev)
        name = f"regress_{nm}"
    if args.bridge_off:
        M.bridge_on = False
        name += "_bridgeoff"
    if args.min_events > 0:
        M.backend.min_events = args.min_events
        name += f"_ev{args.min_events}"
    M.eval()
    t0 = time.time()
    res = suite(M, tok, dev, val_arr, pb, fast=bool(args.fast))
    if args.model.startswith(("V:", "L:")):
        # akış durumu ekleri (sabit, T'den bağımsız): Horner (v, L) 2x64 fp32 + IndentScan (c, p) 2x16 fp32 + e_{t-1} izdüşümü
        extra = 2 * 64 * 4 + 2 * 16 * 4 + M.parser.e_proj.out_features * 4
        if args.model.startswith("L:"):
            from research.v5_2.v52_model import NUM_BITS, NUM_OPS, R_MAX
            pr = M.backend.prog
            pm = (pr.N + 1) * (NUM_OPS + 3 * R_MAX + NUM_BITS * 2 + 2) * 4          # program belleği (fp32 paketler)
            extra += sum(pr.state_bytes().values()) + pm
            res["memory_profile_256"]["p3b_program_memory_bytes"] = pm
            res["memory_profile_256"]["p3b_pc_frames_bytes"] = sum(pr.state_bytes().values())
        mp = res["memory_profile_256"]
        mp["v52b_extra_state_bytes"] = extra
        mp["fixed_core_bytes"] += extra
        mp["total_state_bytes_at_L"] += extra
    res.update({"name": name, "model": args.model, "bridge_on": M.bridge_on, "elapsed_s": round(time.time() - t0, 1)})
    os.makedirs(RES_DIR, exist_ok=True)
    with open(os.path.join(RES_DIR, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in res.items() if k not in ("memory_profile_256",)}, ensure_ascii=False)[:3000], flush=True)
    print(f">>> SAVED {name} ({res['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
