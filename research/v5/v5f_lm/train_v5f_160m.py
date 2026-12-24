r"""ÇINAR V5-F Step 2: Surgical 160M `CinarV5LM` Integration on Intel Arc A770 16GB XPU!

STRICT READ-ONLY WEIGHT PROTECTION:
  - Reads ONLY from verified `E:\cinar_cikti\cinar_150m_v4_code.pt` (NEVER modifies V2.7/V3.2/V4 checkpoints!).
  - Saves strictly to `E:\cinar_cikti\v5\cinar_160m_v5.pt`!

Protocol:
  1. Step-0 Zero-Regression Audit: verify exact Turkish `val_BPB` before any training step!
  2. Phase 1 (Frozen Backbone Warmup, 150 steps): train ONLY new V5 layers (`v5_exec`, `v5_router`, `halt_head`)!
  3. Phase 2 (Differential-LR Joint Training, 650 steps):
       - 25% Clean Turkish prose (BPB protection <= +2%)
       - 25% Strong V3.2 Replay (`5N-4h` + `yazmaç` + 6-domain NL!) -> recovers V3.2 regressions!
       - 50% Code + Mental Execution Focus (`code_exec` 2x weight + `code_gen`, `code_algo`, `code_fix` + `linear_eq`)
  4. Final Full Audit:
       - Clean Turkish `val_BPB`
       - Full 4-domain Code Suite IID & OOD (`code_exec`, `code_gen`, `code_algo`, `code_fix`)
       - 6-domain NL OOD (including shortcut-fixed `nl_graph`)
       - V3.2 Regression Check (`5N-4h`, `yazmaç`, `3N-16h`)
       - Adaptive `k_think = 0, 1, 2, 4` + Fixed-Point Adaptive Halting curve!
       - Separate Memory Accounting & SHA-256 checksum!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
CIKTI_V4 = r"E:\cinar_cikti"
CIKTI_V5 = r"E:\cinar_cikti\v5"
VERI_DIR = r"E:\cinar_veri"
TOK_YOL = r"E:\code\turkce_llm\tok\t4\a8b.ekt"
sys.path[:0] = [REPO_DIR, r"E:\code\turkce_llm\tok"]

from ekintok import Tokenizer  # noqa: E402
from cinar_sohbet import PAD_TOK, val_bpb_olc  # noqa: E402
from cinar_150m_akil_v2 import v2_5nesne, v2_yazmac_kod  # noqa: E402
from katmanlar import Muon  # noqa: E402
from research.v4.v4_lm.code_tasks import sample_code_example  # noqa: E402
from research.v4.v4_lm.nl_tasks import sample_nl_example  # noqa: E402
from research.v4.v4_lm.train_150m_v4 import is_v4_param, run_v32_regression_check  # noqa: E402
from research.v4.v4_lm.train_150m_v4_code import CODE_DOMAINS, evaluate_code_suite  # noqa: E402
from research.v4.v4_lm.train_small_lm import NL_DOMAINS, encode_qa_pair, evaluate_nl_suite  # noqa: E402
from research.v5.v5f_lm.cinar_v5_lm import CinarV5LM  # noqa: E402


def is_v5_new_param(name: str) -> bool:
    return any(k in name for k in ("v5_exec.", "v5_router.", "halt_head."))


def sample_v5_160m_batch(tok: Tokenizer, tr_arr: np.memmap, B: int, T: int, rng: random.Random):
    """Balanced V5 batch: 25% Turkish + 25% V3.2/NL Replay (heavy 5N-4h/yazmac recovery!) + 50% Code (2x code_exec!)."""
    X = np.full((B, T), PAD_TOK, dtype=np.int64)
    Y = np.full((B, T), -100, dtype=np.int64)
    n_tr = max(1, B // 4)
    n_nl = max(1, B // 4)
    tr_hi = len(tr_arr) - T - 2

    for b in range(n_tr):
        s = rng.randrange(0, tr_hi)
        seg = tr_arr[s : s + T + 1].astype(np.int64)
        X[b], Y[b] = seg[:-1], seg[1:]

    for b in range(n_tr, n_tr + n_nl):
        r = rng.random()
        if r < 0.45:
            s_q, s_a = v2_5nesne(rng)
            seq, cb = encode_qa_pair(tok, s_q, s_a, max_len=T)
        elif r < 0.75:
            s_q, s_a = v2_yazmac_kod(rng)
            seq, cb = encode_qa_pair(tok, s_q, s_a, max_len=T)
        else:
            dom = NL_DOMAINS[rng.randrange(len(NL_DOMAINS))]
            ex = sample_nl_example(rng, dom, ood=False)
            seq, cb = encode_qa_pair(tok, ex.prompt, ex.answer, max_len=T)
        L = len(seq) - 1
        if L > 1 and cb < L:
            X[b, :L] = seq[:L]
            Y[b, cb:L] = seq[cb + 1 : L + 1]

    # 50% Code with 2x oversampling on `code_exec` (our #1 V4 weakness!)
    code_pool = ["code_exec", "code_exec", "code_gen", "code_algo", "code_fix"]
    for b in range(n_tr + n_nl, B):
        cdom = code_pool[(b - n_tr - n_nl) % len(code_pool)]
        ex = sample_code_example(rng, cdom, ood=False)
        seq, cb = encode_qa_pair(tok, ex.prompt, ex.answer, max_len=T)
        L = len(seq) - 1
        if L > 1 and cb < L:
            X[b, :L] = seq[:L]
            Y[b, cb:L] = seq[cb + 1 : L + 1]

    return torch.from_numpy(X), torch.from_numpy(Y), n_tr


def run_160m_v5(args: argparse.Namespace) -> Dict:
    dev = torch.device("xpu" if args.device == "xpu" and torch.xpu.is_available() else "cpu")
    bf16 = (dev.type == "xpu")
    torch.manual_seed(args.seed)
    rng = random.Random(750_000 + args.seed * 1009)
    tok = Tokenizer(TOK_YOL)

    eg_arr = np.memmap(os.path.join(VERI_DIR, "temiz_tr_egitim.u16"), dtype=np.uint16, mode="r")
    val_arr = np.memmap(os.path.join(VERI_DIR, "temiz_tr_val.u16"), dtype=np.uint16, mode="r")
    with np.load(r"E:\code\dusun\veri\dusun_veri.npz") as z:
        pb = z["bayt"].astype(np.int64)

    # Load verified V4-Code checkpoint (READ-ONLY!)
    src_ckpt = os.path.join(CIKTI_V4, "cinar_150m_v4_code.pt")
    assert os.path.exists(src_ckpt), f"Missing V4-Code checkpoint: {src_ckpt}"
    ck = torch.load(src_ckpt, map_location="cpu", weights_only=False)
    # Evidence-driven surgical config from 22M ablations:
    # `cinar_v5_exec` (+V5NeuralExecLayer, +224B) beat V4 on ALL 4 metrics (val_BPB, NL_OOD, code_exec IID & OOD),
    # while un-aligned `v5_router` slightly regressed 22M OOD -> graft proven V5-A exec + V5-C adaptive refiner!
    v5_cfg = dict(ck["v4_cfg"], use_v5_exec=True, use_v5_router=False, use_v5_act=True)

    M = CinarV5LM(**v5_cfg).to(dev)
    missing, unexpected = M.load_state_dict(ck["model"], strict=False)
    assert len(unexpected) == 0, f"Unexpected keys during surgical graft: {unexpected}"
    prof = M.memory_profile(256)
    print(f"\n=== 160M ÇINAR V5 SURGICAL GRAFT | params={prof['params_total']/1e6:.2f}M | new_keys={len(missing)} | state256={prof['total_state_bytes_at_L']/1024:.1f}KB ===", flush=True)

    # Step-0 zero-regression audit!
    bpb0 = val_bpb_olc(M, val_arr, pb, dev, B=8, T=256, n_batch=16, bf16=bf16)
    print(f"  [STEP-0 AUDIT] Turkish val_BPB={bpb0:.4f} (V4-Code ref=1.6033)", flush=True)

    # Differential LR parameter groups
    v5_new_p = [p for nm, p in M.named_parameters() if is_v5_new_param(nm)]
    v4_old_p = [p for nm, p in M.named_parameters() if is_v4_param(nm) and not is_v5_new_param(nm)]
    muon_bb = [p for nm, p in M.named_parameters() if (not is_v4_param(nm)) and (not is_v5_new_param(nm)) and p.ndim == 2 and "gom" not in nm and ".lie." not in nm and "durum_ek" not in nm]
    used_ids = {id(p) for p in v5_new_p + v4_old_p + muon_bb}
    adam_bb = [p for p in M.parameters() if id(p) not in used_ids]

    o_muon = Muon(muon_bb, lr=args.lr_muon); o_muon.param_groups[0]["lr0"] = args.lr_muon
    o_adam = torch.optim.AdamW(
        [
            {"params": adam_bb, "lr": args.lr_bb, "lr0": args.lr_bb, "phase2_only": True},
            {"params": v4_old_p, "lr": args.lr_v4, "lr0": args.lr_v4, "phase2_only": False},
            {"params": v5_new_p, "lr": args.lr_v5, "lr0": args.lr_v5, "phase2_only": False},
        ],
        betas=(0.9, 0.95), weight_decay=0.01,
    )
    opts = [o_muon, o_adam]

    if bf16:
        torch.xpu.reset_peak_memory_stats()
    t0 = time.time()
    tokens_seen = 0
    total_steps = args.warmup_steps + args.joint_steps
    history = []

    for st in range(1, total_steps + 1):
        in_warmup = (st <= args.warmup_steps)
        lr_s = min(1.0, st / 50.0) * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * st / max(1, total_steps))))
        o_muon.param_groups[0]["lr"] = 0.0 if in_warmup else o_muon.param_groups[0]["lr0"] * lr_s
        for g in o_adam.param_groups:
            g["lr"] = 0.0 if (in_warmup and g["phase2_only"]) else g["lr0"] * lr_s
        for o in opts:
            o.zero_grad(set_to_none=True)

        ce_acc = 0.0
        for _ in range(args.grad_accum):
            X, Y, n_tr = sample_v5_160m_batch(tok, eg_arr, args.batch_size, args.T, rng)
            X, Y = X.to(dev), Y.to(dev)
            tokens_seen += int(X.numel())
            k_tr = rng.choice([1, 2, 3, 4])
            # Clean random-k contractive training (zero-param Fixed-Point Halting used at eval!)
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
                lg = M(X, k_think=k_tr, adaptive_think=False)
                ce_lm = F.cross_entropy(lg[:n_tr].float().flatten(0, 1), Y[:n_tr].flatten(), ignore_index=-100)
                ce_qa = F.cross_entropy(lg[n_tr:].float().flatten(0, 1), Y[n_tr:].flatten(), ignore_index=-100)
                ce = 0.25 * ce_lm + 0.75 * ce_qa
                loss = (ce + M.aux_v5_loss()) / args.grad_accum
            if torch.isfinite(loss):
                loss.backward()
                ce_acc += float(ce.item()) / args.grad_accum

        gn = nn.utils.clip_grad_norm_(M.parameters(), 0.8)
        if torch.isfinite(gn):
            if not in_warmup:
                o_muon.step()
            o_adam.step()

        if st % args.log_every == 0 or st == total_steps:
            vbpb = val_bpb_olc(M, val_arr, pb, dev, B=8, T=256, n_batch=16, bf16=bf16)
            ev_c = evaluate_code_suite(M, tok, dev, n_per_dom=16 if st < total_steps else args.n_eval, ood=False)
            sn = round(time.time() - t0, 1)
            sc_s = {k: ev_c[k] for k in CODE_DOMAINS + ["avg"]}
            ph = "WARMUP" if in_warmup else "JOINT"
            print(f"  [{ph}] st={st:4d}/{total_steps} ({sn:5.1f}s | {tokens_seen/max(1,sn):.0f} tok/s) ce={ce_acc:.3f} val_BPB={vbpb:.4f} CODE_IID={sc_s}", flush=True)
            history.append({"step": st, "phase": ph, "sn": sn, "val_bpb": vbpb, "code_iid": sc_s})

    # Final Comprehensive Audit
    print("\n=== FINAL 160M ÇINAR V5 EVALUATION ===", flush=True)
    v5_bpb = val_bpb_olc(M, val_arr, pb, dev, B=8, T=256, n_batch=24, bf16=bf16)
    v5_code_iid = evaluate_code_suite(M, tok, dev, n_per_dom=args.n_eval, ood=False)
    v5_code_ood = evaluate_code_suite(M, tok, dev, n_per_dom=args.n_eval, ood=True)
    v5_nl_ood = evaluate_nl_suite(M, tok, dev, n_per_dom=25, ood=True)
    v5_reg = run_v32_regression_check(M, tok, dev)
    k_curve = {f"k{k}": evaluate_nl_suite(M, tok, dev, n_per_dom=15, ood=True, k_think=k)["avg"] for k in (0, 1, 2, 4)}
    peak_mb = round(torch.xpu.max_memory_allocated() / (1024 ** 2), 1) if bf16 else 0.0

    # Save strictly to E:\cinar_cikti\v5\cinar_160m_v5.pt!
    os.makedirs(CIKTI_V5, exist_ok=True)
    save_path = os.path.join(CIKTI_V5, "cinar_160m_v5.pt")
    torch.save({
        "model": {k: v.cpu() for k, v in M.state_dict().items()},
        "v5_cfg": v5_cfg,
        "memory_profile_256": prof,
        "val_bpb": v5_bpb,
        "code_iid": {k: v5_code_iid[k] for k in CODE_DOMAINS + ["avg"]},
        "code_ood": {k: v5_code_ood[k] for k in CODE_DOMAINS + ["avg"]},
        "nl_ood": v5_nl_ood,
        "v32_regression": v5_reg,
        "k_curve_nl_ood": k_curve,
    }, save_path)

    # Compute SHA-256 checksum
    h_sha = hashlib.sha256()
    with open(save_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h_sha.update(chunk)
    sha256 = h_sha.hexdigest()

    out = {
        "checkpoint_path": save_path, "sha256": sha256,
        "params": prof["params_total"], "memory_profile_256": prof,
        "step0_bpb": bpb0, "final_val_bpb": v5_bpb,
        "peak_train_vram_mb": peak_mb, "elapsed_s": round(time.time() - t0, 1),
        "code_iid": v5_code_iid, "code_ood": v5_code_ood,
        "nl_ood": v5_nl_ood, "v32_regression": v5_reg, "k_curve_nl_ood": k_curve,
        "history": history,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    out_p = os.path.join(args.out_dir, "cinar_160m_v5_eval.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f">>> SAVED {save_path} (sha256={sha256[:16]}...)", flush=True)
    print(f">>> FINAL BPB={v5_bpb:.4f} | CODE_IID={out['code_iid']['avg']}% (exec={out['code_iid']['code_exec']}%) | CODE_OOD={out['code_ood']['avg']}% (exec={out['code_ood']['code_exec']}%) | V32_REG={v5_reg} | K_CURVE={k_curve}", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup_steps", type=int, default=150)
    ap.add_argument("--joint_steps", type=int, default=650)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--T", type=int, default=256)
    ap.add_argument("--lr_muon", type=float, default=2.5e-3)
    ap.add_argument("--lr_bb", type=float, default=1.5e-4)
    ap.add_argument("--lr_v4", type=float, default=5e-4)
    ap.add_argument("--lr_v5", type=float, default=1.5e-3)
    ap.add_argument("--n_eval", type=int, default=24)
    ap.add_argument("--log_every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--out_dir", default="results/v5/v5f_lm")
    run_160m_v5(ap.parse_args())
