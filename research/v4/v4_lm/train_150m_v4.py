r"""Step 5: Surgical Scaling of Verified ÇINAR v4-LM to 150M Parameters (Zero V3.2 Overwriting!).

Protocol:
  1. Loads `E:\cinar_cikti\cinar_150m_akil_v32_sft.pt` (READ-ONLY — NEVER overwrites V3.2 checkpoints!)
     into `CinarV4LM(d=768, n=12, h=12, hg=13, hp_katmanlar=[2,4], hp_m=6, use_monoid=True,
     use_slot=True, use_stack=True, use_think=True, stack_cap=12, k_think=2, v4_gate_bias=-2.5)`.
  2. First evaluates the exact UNMODIFIED V3.2 150M baseline on:
       - Clean Turkish `val_BPB`
       - V3.2 Regression Suite (`test_3_nesne`, `test_5_nesne`, `test_yazmac_guncelleme`)
       - New 6-Domain Natural-Language Reasoning Suite (IID & OOD: perm, vars, arith, bool, geom, graph)
  3. Phase 1 (V4 Core Warmup — backbone frozen, 350 steps):
       Aligns the newly grafted `MonoidSlotCore`, `NeuralSoftStackLayer` (exact O(log2 T) parallel scan),
       and `LatentRecurrentRefiner` directly to V3.2's residual stream with ZERO shock to V3.2 weights!
  4. Phase 2 (Joint End-to-End Refinement — 850 steps, differential LR):
       Unfreezes full 150M `CinarV4LM` with balanced Turkish prose + V3.2 replay + 6-domain NL reasoning.
  5. Saves strictly to `E:\cinar_cikti\cinar_150m_v4_sft.pt` and produces a full apples-to-apples JSON
     report comparing V3.2-150M vs V4-150M across LM quality, V3.2 regression, 6-domain IID/OOD NL
     reasoning, test-time latent thinking (`k_think`), separate memory bytes, peak VRAM, and throughput!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
CIKTI_DIR = r"E:\cinar_cikti"
VERI_DIR = r"E:\cinar_veri"
TOK_YOL = r"E:\code\turkce_llm\tok\t4\a8b.ekt"
sys.path[:0] = [REPO_DIR, r"E:\code\turkce_llm\tok"]

from ekintok import Tokenizer  # noqa: E402
from cinar_sohbet import CinarSohbetModel, CEVAP_TOK, PAD_TOK, SON_TOK, SORU_TOK, sft_yukle, sft_duz_paket, val_bpb_olc  # noqa: E402
from cinar_150m_akil_v2 import v2_sft_yigini  # noqa: E402
from katmanlar import Muon  # noqa: E402
from muhakeme_150m_test import test_3_nesne, test_5_nesne, test_yazmac_guncelleme  # noqa: E402
from research.v4.v4_lm.modules import CinarV4LM  # noqa: E402
from research.v4.v4_lm.nl_tasks import sample_nl_example  # noqa: E402
from research.v4.v4_lm.train_small_lm import NL_DOMAINS, encode_qa_pair, evaluate_nl_suite  # noqa: E402


def sample_150m_v4_batch(
    tok: Tokenizer,
    tr_arr: np.memmap,
    sft_duz: np.ndarray,
    sft_of: np.ndarray,
    sft_cb: np.ndarray,
    B: int,
    T: int,
    rng: random.Random,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Balanced batch:
      - rows 0..n_tr-1        : Clean Turkish prose (`temiz_tr_egitim.u16`) -> full LM supervision
      - rows n_tr..n_tr+n_r-1 : V3.2 replay (Turkish Q&A + V3.2 3/5-cup/yazmaç SFT!) -> zero regression!
      - rows n_tr+n_r..B-1    : 6-Domain v4 NL reasoning (answer-focused loss!)
    """
    X = np.full((B, T), PAD_TOK, dtype=np.int64)
    Y = np.full((B, T), -100, dtype=np.int64)
    n_tr = max(1, B // 4)       # 2 of 8
    n_rep = max(1, B // 4)      # 2 of 8 (V3.2 reasoning SFT + Turkish Q&A)
    tr_hi = len(tr_arr) - T - 2

    # 1. Clean Turkish prose
    for b in range(n_tr):
        s = rng.randrange(0, tr_hi)
        seg = tr_arr[s:s + T + 1].astype(np.int64)
        X[b] = seg[:-1]
        Y[b] = seg[1:]

    # 2. V3.2 exact replay (80% V3.2 3/5-cup/yazmaç SFT + 20% Turkish Q&A SFT)
    vx, vy = v2_sft_yigini(tok, sft_duz, sft_of, sft_cb, n_rep, T, rng, muhakeme_oran=0.80)
    vx_n, vy_n = vx.numpy(), vy.numpy()
    for i in range(n_rep):
        X[n_tr + i] = vx_n[i]
        Y[n_tr + i] = vy_n[i]

    # 3. 6-Domain v4 NL reasoning
    start_nl = n_tr + n_rep
    for b in range(start_nl, B):
        dom = NL_DOMAINS[rng.randrange(len(NL_DOMAINS))]
        ex = sample_nl_example(rng, dom, ood=False)
        seq, cb = encode_qa_pair(tok, ex.prompt, ex.answer, max_len=T)
        L = len(seq) - 1
        if L <= 1:
            continue
        X[b, :L] = seq[:L]
        if cb < L:
            Y[b, cb:L] = seq[cb + 1:L + 1]

    return torch.from_numpy(X), torch.from_numpy(Y), n_tr


def run_v32_regression_check(M: nn.Module, tok: Tokenizer, dev: torch.device) -> Dict:
    """Runs V3.2's exact 3-cup, 5-cup, and yazmaç benchmarks to verify ZERO regression!"""
    M.eval()
    r3 = test_3_nesne(M, tok, dev)
    r5 = test_5_nesne(M, tok, dev)
    ry = test_yazmac_guncelleme(M, tok, dev)
    M.train()
    return {
        "3_nesne_k4_mc": round(100.0 * r3["uzunluklar"]["4"]["zorunlu_oran"], 2),
        "3_nesne_k8_mc": round(100.0 * r3["uzunluklar"]["8"]["zorunlu_oran"], 2),
        "3_nesne_k16_mc": round(100.0 * r3["uzunluklar"]["16"]["zorunlu_oran"], 2),
        "5_nesne_k4_mc": round(100.0 * r5["uzunluklar"]["4"]["zorunlu_oran"], 2),
        "5_nesne_k4_parite": round(100.0 * r5["uzunluklar"]["4"]["parite_oran"], 2),
        "5_nesne_k8_mc": round(100.0 * r5["uzunluklar"]["8"]["zorunlu_oran"], 2),
        "5_nesne_k8_parite": round(100.0 * r5["uzunluklar"]["8"]["parite_oran"], 2),
        "yazmac_mc": round(100.0 * ry["zorunlu_oran"], 2),
        "yazmac_serbest": round(100.0 * ry["serbest_oran"], 2),
    }


def is_v4_param(name: str) -> bool:
    return name.startswith("monoid_slot.") or name.startswith("soft_stack.") or name.startswith("latent_refiner.")


def run_150m_v4(args: argparse.Namespace) -> Dict:
    dev = torch.device("xpu" if args.device == "xpu" and torch.xpu.is_available() else "cpu")
    bf16 = (dev.type == "xpu")
    torch.manual_seed(args.seed)
    rng = random.Random(450_000 + args.seed * 1009)
    tok = Tokenizer(TOK_YOL)

    eg_arr = np.memmap(os.path.join(VERI_DIR, "temiz_tr_egitim.u16"), dtype=np.uint16, mode="r")
    val_arr = np.memmap(os.path.join(VERI_DIR, "temiz_tr_val.u16"), dtype=np.uint16, mode="r")
    sft_duz, sft_of, sft_cb = sft_yukle(os.path.join(VERI_DIR, "sohbet_sft_egitim.npz"))
    with np.load(r"E:\code\dusun\veri\dusun_veri.npz") as z:
        pb = z["bayt"].astype(np.int64)

    v32_path = os.path.join(CIKTI_DIR, "cinar_150m_akil_v32_sft.pt")
    assert os.path.exists(v32_path), f"Missing preserved V3.2 checkpoint: {v32_path}"
    ck_v32 = torch.load(v32_path, map_location="cpu", weights_only=False)
    cfg = dict(ck_v32["cfg"])

    # 1. Measure (or load cached) UNMODIFIED V3.2 150M baseline
    cache_p = os.path.join(args.out_dir, "v32_baseline_cache.json")
    if os.path.exists(cache_p):
        with open(cache_p, "r", encoding="utf-8") as f:
            v32_c = json.load(f)
        v32_bpb = v32_c["val_bpb"]
        v32_reg = v32_c["v32_regression"]
        v32_nl_iid = v32_c["nl_iid"]
        v32_nl_ood = v32_c["nl_ood"]
        print(f"\n=== STEP 5A: LOADED MEASURED V3.2-150M BASELINE FROM {cache_p} ===", flush=True)
        print(f"  V3.2-150M val_BPB={v32_bpb:.4f} | 5_nesne_k4={v32_reg['5_nesne_k4_mc']}% | NL_IID={v32_nl_iid['avg']}% | NL_OOD={v32_nl_ood['avg']}%", flush=True)
    else:
        print("\n=== STEP 5A: MEASURING PRESERVED V3.2-150M BASELINE (READ-ONLY) ===", flush=True)
        M_v32 = CinarSohbetModel(**cfg).to(dev)
        M_v32.load_state_dict(ck_v32["model"], strict=True)
        v32_bpb = val_bpb_olc(M_v32, val_arr, pb, dev, B=8, T=256, n_batch=24, bf16=bf16)
        v32_reg = run_v32_regression_check(M_v32, tok, dev)
        v32_nl_iid = evaluate_nl_suite(M_v32, tok, dev, n_per_dom=args.n_eval, ood=False)
        v32_nl_ood = evaluate_nl_suite(M_v32, tok, dev, n_per_dom=args.n_eval, ood=True)
        print(f"  V3.2-150M val_BPB={v32_bpb:.4f} | V3.2_reg={v32_reg}", flush=True)
        print(f"  V3.2-150M NL_IID={v32_nl_iid}", flush=True)
        print(f"  V3.2-150M NL_OOD={v32_nl_ood}", flush=True)
        os.makedirs(args.out_dir, exist_ok=True)
        with open(cache_p, "w", encoding="utf-8") as f:
            json.dump({"val_bpb": v32_bpb, "v32_regression": v32_reg, "nl_iid": v32_nl_iid, "nl_ood": v32_nl_ood}, f, indent=2)
        del M_v32
        if bf16:
            torch.xpu.empty_cache()

    # 2. Surgically graft V3.2 weights into 150M CinarV4LM
    print("\n=== STEP 5B: SURGICAL GRAFTING TO 150M ÇINAR v4-LM ===", flush=True)
    v4_cfg = dict(
        V=cfg["V"], d=cfg["d"], n=cfg["n"], h=cfg["h"], hg=cfg["hg"],
        T_max=max(512, cfg.get("T_max", 512)), w_pencere=cfg.get("w_pencere", 64),
        hp_katmanlar=cfg.get("hp_katmanlar", [2, 4]), hp_m=cfg.get("hp_m", 6),
        backbone="cinar_v4",
        use_monoid=args.use_monoid, use_slot=args.use_slot,
        use_stack=args.use_stack, use_think=args.use_think,
        stack_cap=12, k_think=2, v4_gate_bias=-2.5,
    )
    M = CinarV4LM(**v4_cfg).to(dev)
    missing, unexpected = M.load_state_dict(ck_v32["model"], strict=False)
    assert len(unexpected) == 0, f"Unexpected keys during V3.2->V4 graft: {unexpected}"
    assert all(is_v4_param(k) for k in missing), f"Non-v4 keys missing: {missing}"
    prof = M.memory_profile(256)
    v0_bpb = val_bpb_olc(M, val_arr, pb, dev, B=8, T=256, n_batch=24, bf16=bf16)
    print(
        f"  Grafted 100% V3.2 weights (missing={len(missing)} new v4 tensors, unexpected=0)\n"
        f"  params={prof['params_total']/1e6:.2f}M (+{prof['params_v4_added']/1e6:.2f}M v4) | "
        f"fixed={prof['fixed_core_bytes']:,}B | dyn_stack={prof['dynamic_stack_bytes']:,}B | "
        f"attn_kv={prof['attention_kv_bytes_at_L']:,}B | step0_val_BPB={v0_bpb:.4f}",
        flush=True,
    )

    if bf16:
        torch.xpu.reset_peak_memory_stats()
    t0 = time.time()
    tokens_seen = 0
    history = [{"phase": "init", "step": 0, "val_bpb": v0_bpb}]

    # 3. Phase 1: Warmup ONLY grafted v4 layers (backbone frozen -> ZERO shock to V3.2!)
    for nm, p in M.named_parameters():
        p.requires_grad_(is_v4_param(nm))
    v4_params = [p for p in M.parameters() if p.requires_grad]
    opt_p1 = torch.optim.AdamW(v4_params, lr=args.lr_v4_p1, betas=(0.9, 0.95), weight_decay=0.01)
    print(f"\n--- Phase 1: V4 Core Warmup (backbone frozen, {args.steps_p1} steps, {sum(p.numel() for p in v4_params):,} trainable params) ---", flush=True)

    for st in range(1, args.steps_p1 + 1):
        lr_s = min(1.0, st / 50.0) * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * st / max(1, args.steps_p1))))
        for g in opt_p1.param_groups:
            g["lr"] = args.lr_v4_p1 * lr_s
        opt_p1.zero_grad(set_to_none=True)

        ce_acc = 0.0
        for _ in range(args.grad_accum):
            X, Y, n_lm_rows = sample_150m_v4_batch(tok, eg_arr, sft_duz, sft_of, sft_cb, args.batch_size, args.T, rng)
            X, Y = X.to(dev), Y.to(dev)
            tokens_seen += int(X.numel())
            k_tr = rng.choice([1, 2, 3]) if M.use_think else 0
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
                lg = M(X, k_think=k_tr)
                ce_lm = F.cross_entropy(lg[:n_lm_rows].float().flatten(0, 1), Y[:n_lm_rows].flatten(), ignore_index=-100)
                ce_qa = F.cross_entropy(lg[n_lm_rows:].float().flatten(0, 1), Y[n_lm_rows:].flatten(), ignore_index=-100)
                ce = 0.30 * ce_lm + 0.70 * ce_qa
                loss = (ce + 0.005 * M.aux_entropy_loss()) / args.grad_accum
            if torch.isfinite(loss):
                loss.backward()
                ce_acc += float(ce.item()) / args.grad_accum

        gn = nn.utils.clip_grad_norm_(v4_params, 1.0)
        if torch.isfinite(gn):
            opt_p1.step()

        if st % args.log_every == 0 or st == args.steps_p1:
            vbpb = val_bpb_olc(M, val_arr, pb, dev, B=8, T=256, n_batch=16, bf16=bf16)
            ev = evaluate_nl_suite(M, tok, dev, n_per_dom=20, ood=False)
            sn = round(time.time() - t0, 1)
            print(f"  [P1] st={st:4d}/{args.steps_p1} ({sn:5.1f}s) ce={ce_acc:.3f} val_BPB={vbpb:.4f} IID_avg={ev['avg']:.1f}% ({ev})", flush=True)
            history.append({"phase": "p1", "step": st, "sn": sn, "val_bpb": vbpb, "iid": ev})

    # 4. Phase 2: Joint End-to-End Refinement (differential LR: gentle backbone + active v4 cores!)
    for p in M.parameters():
        p.requires_grad_(True)
    muon_bb = [
        p for nm, p in M.named_parameters()
        if not is_v4_param(nm) and p.ndim == 2 and "gom" not in nm and ".lie." not in nm and "durum_ek" not in nm
    ]
    muon_ids = {id(p) for p in muon_bb}
    adam_bb = [p for nm, p in M.named_parameters() if not is_v4_param(nm) and id(p) not in muon_ids]
    adam_v4 = [p for nm, p in M.named_parameters() if is_v4_param(nm)]

    o_muon = Muon(muon_bb, lr=args.lr_muon_p2)
    o_muon.param_groups[0]["lr0"] = args.lr_muon_p2
    o_adam = torch.optim.AdamW(
        [
            {"params": adam_bb, "lr": args.lr_bb_p2, "lr0": args.lr_bb_p2},
            {"params": adam_v4, "lr": args.lr_v4_p2, "lr0": args.lr_v4_p2},
        ],
        betas=(0.9, 0.95), weight_decay=0.01,
    )
    opts = [o_muon, o_adam]
    print(f"\n--- Phase 2: Joint End-to-End 150M Refinement ({args.steps_p2} steps, diff-LR bb={args.lr_bb_p2}, v4={args.lr_v4_p2}) ---", flush=True)

    for st in range(1, args.steps_p2 + 1):
        lr_s = min(1.0, st / 60.0) * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * st / max(1, args.steps_p2))))
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["lr0"] * lr_s
            o.zero_grad(set_to_none=True)

        ce_acc = 0.0
        for _ in range(args.grad_accum):
            X, Y, n_lm_rows = sample_150m_v4_batch(tok, eg_arr, sft_duz, sft_of, sft_cb, args.batch_size, args.T, rng)
            X, Y = X.to(dev), Y.to(dev)
            tokens_seen += int(X.numel())
            k_tr = rng.choice([1, 2, 3, 4]) if M.use_think else 0
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
                lg = M(X, k_think=k_tr)
                ce_lm = F.cross_entropy(lg[:n_lm_rows].float().flatten(0, 1), Y[:n_lm_rows].flatten(), ignore_index=-100)
                ce_qa = F.cross_entropy(lg[n_lm_rows:].float().flatten(0, 1), Y[n_lm_rows:].flatten(), ignore_index=-100)
                ce = 0.30 * ce_lm + 0.70 * ce_qa
                loss = (ce + 0.008 * M.aux_entropy_loss()) / args.grad_accum
            if torch.isfinite(loss):
                loss.backward()
                ce_acc += float(ce.item()) / args.grad_accum

        gn = nn.utils.clip_grad_norm_(M.parameters(), 0.8)
        if torch.isfinite(gn):
            for o in opts:
                o.step()

        if st % args.log_every == 0 or st == args.steps_p2:
            vbpb = val_bpb_olc(M, val_arr, pb, dev, B=8, T=256, n_batch=24, bf16=bf16)
            ev = evaluate_nl_suite(M, tok, dev, n_per_dom=20 if st < args.steps_p2 else args.n_eval, ood=False)
            sn = round(time.time() - t0, 1)
            tok_s = round(tokens_seen / max(1.0, sn), 0)
            print(f"  [P2] st={st:4d}/{args.steps_p2} ({sn:5.1f}s | {tok_s:5.0f} tok/s) ce={ce_acc:.3f} val_BPB={vbpb:.4f} IID_avg={ev['avg']:.1f}% ({ev})", flush=True)
            history.append({"phase": "p2", "step": st, "sn": sn, "val_bpb": vbpb, "iid": ev})

    # 5. Final Full Evaluation & Save strictly to NEW checkpoint path!
    print("\n=== STEP 5C: FINAL 150M ÇINAR v4-LM EVALUATION ===", flush=True)
    v4_bpb = val_bpb_olc(M, val_arr, pb, dev, B=8, T=256, n_batch=24, bf16=bf16)
    v4_reg = run_v32_regression_check(M, tok, dev)
    v4_nl_iid = evaluate_nl_suite(M, tok, dev, n_per_dom=args.n_eval, ood=False)
    v4_nl_ood = evaluate_nl_suite(M, tok, dev, n_per_dom=args.n_eval, ood=True)
    think_curve = {}
    if M.use_think:
        for kt in (0, 1, 2, 4):
            think_curve[str(kt)] = evaluate_nl_suite(M, tok, dev, n_per_dom=25, ood=True, k_think=kt)["avg"]

    peak_vram_mb = round(torch.xpu.max_memory_allocated() / (1024 ** 2), 1) if bf16 else 0.0
    elapsed = round(time.time() - t0, 1)

    save_ckpt = os.path.join(CIKTI_DIR, "cinar_150m_v4_sft.pt")
    torch.save({
        "ad": "cinar_150m_v4_sft",
        "v4_cfg": v4_cfg,
        "cfg": cfg,
        "memory_profile_256": prof,
        "model": {k: v.cpu() for k, v in M.state_dict().items()},
    }, save_ckpt)
    print(f"  Saved NEW 150M v4 checkpoint: {save_ckpt} (V3.2 checkpoint untouched!)", flush=True)

    out = {
        "checkpoint": save_ckpt,
        "v4_cfg": v4_cfg,
        "tokens_seen": tokens_seen,
        "elapsed_s": elapsed,
        "tok_per_s": round(tokens_seen / max(1.0, elapsed), 1),
        "peak_vram_mb": peak_vram_mb,
        "memory_profile_256": prof,
        "v32_baseline": {
            "val_bpb": v32_bpb,
            "v32_regression": v32_reg,
            "nl_iid": v32_nl_iid,
            "nl_ood": v32_nl_ood,
        },
        "v4_150m": {
            "val_bpb": v4_bpb,
            "v32_regression": v4_reg,
            "nl_iid": v4_nl_iid,
            "nl_ood": v4_nl_ood,
            "think_curve_ood": think_curve,
        },
        "history": history,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    out_p = os.path.join(args.out_dir, "cinar_150m_v4_eval.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"  V4-150M val_BPB={v4_bpb:.4f} (V3.2={v32_bpb:.4f}) | V3.2_reg={v4_reg}", flush=True)
    print(f"  V4-150M NL_IID={v4_nl_iid}", flush=True)
    print(f"  V4-150M NL_OOD={v4_nl_ood} | think_curve={think_curve}", flush=True)
    print(f">>> SAVED {out_p} (VRAM={peak_vram_mb} MB)", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps_p1", type=int, default=300)
    ap.add_argument("--steps_p2", type=int, default=700)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--T", type=int, default=256)
    ap.add_argument("--lr_v4_p1", type=float, default=2.0e-3)
    ap.add_argument("--lr_v4_p2", type=float, default=8.0e-4)
    ap.add_argument("--lr_bb_p2", type=float, default=1.5e-4)
    ap.add_argument("--lr_muon_p2", type=float, default=0.002)
    ap.add_argument("--log_every", type=int, default=150)
    ap.add_argument("--n_eval", type=int, default=35)
    ap.add_argument("--use_monoid", type=int, default=1)
    ap.add_argument("--use_slot", type=int, default=1)
    ap.add_argument("--use_stack", type=int, default=1)
    ap.add_argument("--use_think", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--out_dir", default="results/v4/v4_lm_150m")
    args = ap.parse_args()
    args.use_monoid = bool(args.use_monoid)
    args.use_slot = bool(args.use_slot)
    args.use_stack = bool(args.use_stack)
    args.use_think = bool(args.use_think)
    run_150m_v4(args)
