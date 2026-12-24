"""ÇINAR V5-F Step 1: 22M Small-LM Controlled Ablation Suite on Intel Arc A770 XPU!

Compares equal-budget 22M Turkish Language Models (d=256, n=6, V=64,064, ekintok) on clean Turkish
val_BPB + shortcut-fixed 6-domain NL reasoning + Mental Python Code Execution (code_exec IID & OOD):
  1. `transformer`     : Equal-budget full-attention Transformer LM control
  2. `cinar_v4`        : V4 full baseline (HP-SO6 + MonoidSlot + SoftStack + Refiner)
  3. `cinar_v5_exec`   : V4 + V5-A NeuralExecLayer
  4. `cinar_v5_full`   : V4 + V5-A NeuralExecLayer + V5-B SparseOperatorRouter + V5-C AdaptiveLatentRefiner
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
VERI_DIR = r"E:\cinar_veri"
TOK_YOL = r"E:\code\turkce_llm\tok\t4\a8b.ekt"
sys.path[:0] = [REPO_DIR, r"E:\code\turkce_llm\tok"]

from ekintok import Tokenizer  # noqa: E402
from cinar_sohbet import PAD_TOK, V_SOHBET, val_bpb_olc  # noqa: E402
from katmanlar import Muon  # noqa: E402
from research.v4.v4_lm.code_tasks import sample_code_example  # noqa: E402
from research.v4.v4_lm.nl_tasks import sample_nl_example  # noqa: E402
from research.v4.v4_lm.train_small_lm import (  # noqa: E402
    NL_DOMAINS, encode_qa_pair, evaluate_nl_suite, greedy_answer,
)
from research.v5.v5f_lm.cinar_v5_lm import CinarV5LM  # noqa: E402


def sample_v5_small_batch(tok: Tokenizer, tr_arr: np.memmap, B: int, T: int, rng: random.Random):
    """25% Clean Turkish prose + 45% 6-Domain NL (with fixed graph!) + 30% Python code_exec."""
    X = np.full((B, T), PAD_TOK, dtype=np.int64)
    Y = np.full((B, T), -100, dtype=np.int64)
    n_tr = max(1, B // 4)
    n_code = max(1, int(round(B * 0.30)))
    tr_hi = len(tr_arr) - T - 2

    for b in range(n_tr):
        s = rng.randrange(0, tr_hi)
        seg = tr_arr[s : s + T + 1].astype(np.int64)
        X[b], Y[b] = seg[:-1], seg[1:]

    for b in range(n_tr, B - n_code):
        dom = NL_DOMAINS[(b - n_tr) % len(NL_DOMAINS)]
        ex = sample_nl_example(rng, dom, ood=False)
        seq, cb = encode_qa_pair(tok, ex.prompt, ex.answer, max_len=T)
        L = len(seq) - 1
        if L > 1 and cb < L:
            X[b, :L] = seq[:L]
            Y[b, cb:L] = seq[cb + 1 : L + 1]

    for b in range(B - n_code, B):
        ex = sample_code_example(rng, "code_exec", ood=False)
        seq, cb = encode_qa_pair(tok, ex.prompt, ex.answer, max_len=T)
        L = len(seq) - 1
        if L > 1 and cb < L:
            X[b, :L] = seq[:L]
            Y[b, cb:L] = seq[cb + 1 : L + 1]

    return torch.from_numpy(X), torch.from_numpy(Y), n_tr


@torch.no_grad()
def eval_code_exec_only(model: nn.Module, tok: Tokenizer, dev: torch.device, n_eval: int = 32, ood: bool = False) -> float:
    model.eval()
    rng = random.Random(880000 + (999 if ood else 0))
    ok = 0
    for _ in range(n_eval):
        ex = sample_code_example(rng, "code_exec", ood=ood)
        pred = greedy_answer(model, tok, ex.prompt, dev, max_new=8)
        tok0 = pred.split()[0].strip(".,;:") if pred.split() else ""
        if pred.strip() == ex.answer or tok0 == ex.answer:
            ok += 1
    model.train()
    return round(100.0 * ok / n_eval, 2)


def run_v5_small(args: argparse.Namespace) -> Dict:
    dev = torch.device("xpu" if args.device == "xpu" and torch.xpu.is_available() else "cpu")
    bf16 = (dev.type == "xpu")
    torch.manual_seed(args.seed)
    rng = random.Random(510_000 + args.seed * 1009)
    tok = Tokenizer(TOK_YOL)

    eg_arr = np.memmap(os.path.join(VERI_DIR, "temiz_tr_egitim.u16"), dtype=np.uint16, mode="r")
    val_arr = np.memmap(os.path.join(VERI_DIR, "temiz_tr_val.u16"), dtype=np.uint16, mode="r")
    with np.load(r"E:\code\dusun\veri\dusun_veri.npz") as z:
        pb = z["bayt"].astype(np.int64)

    v = args.variant
    base = dict(V=V_SOHBET, d=args.d, n=args.n, h=args.h, hg=8, T_max=256, w_pencere=64, hp_katmanlar=[2], hp_m=6)
    if v == "transformer":
        M = CinarV5LM(**base, backbone="transformer", use_monoid=False, use_slot=False, use_stack=False, use_think=False, use_v5_exec=False, use_v5_router=False, use_v5_act=False).to(dev)
    elif v == "cinar_v4":
        M = CinarV5LM(**base, backbone="cinar_v4", use_monoid=True, use_slot=True, use_stack=True, use_think=True, use_v5_exec=False, use_v5_router=False, use_v5_act=False, stack_cap=12, k_think=2, v4_gate_bias=-1.0).to(dev)
    elif v == "cinar_v5_exec":
        M = CinarV5LM(**base, backbone="cinar_v4", use_monoid=True, use_slot=True, use_stack=True, use_think=True, use_v5_exec=True, use_v5_router=False, use_v5_act=False, stack_cap=12, k_think=2, v4_gate_bias=-1.0).to(dev)
    elif v == "cinar_v5_full":
        M = CinarV5LM(**base, backbone="cinar_v4", use_monoid=True, use_slot=True, use_stack=True, use_think=True, use_v5_exec=True, use_v5_router=True, use_v5_act=True, stack_cap=12, k_think=2, v4_gate_bias=-1.0).to(dev)
    else:
        raise ValueError(v)

    prof = M.memory_profile(256)
    print(f"\n=== V5-F SMALL LM (22M) | variant={v} seed={args.seed} dev={dev} params={prof['params_total']/1e6:.2f}M state256={prof['total_state_bytes_at_L']/1024:.1f}KB ===", flush=True)

    muon_p = [p for nm, p in M.named_parameters() if p.ndim == 2 and "gom" not in nm and not any(k in nm for k in (".lie.", "durum_ek", "monoid_slot", "soft_stack", "v5_exec", "v5_router"))]
    muon_ids = {id(p) for p in muon_p}
    adam_p = [p for p in M.parameters() if id(p) not in muon_ids]
    o1 = Muon(muon_p, lr=args.lr_muon); o1.param_groups[0]["lr0"] = args.lr_muon
    o2 = torch.optim.AdamW(adam_p, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01); o2.param_groups[0]["lr0"] = args.lr
    opts = [o1, o2]

    if bf16:
        torch.xpu.reset_peak_memory_stats()
    t0 = time.time()
    tokens_seen = 0

    for st in range(1, args.steps + 1):
        lr_s = min(1.0, st / 100.0) * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * st / args.steps)))
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["lr0"] * lr_s
            o.zero_grad(set_to_none=True)

        X, Y, n_tr = sample_v5_small_batch(tok, eg_arr, args.batch_size, 256, rng)
        X, Y = X.to(dev), Y.to(dev)
        tokens_seen += int(X.numel())
        with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
            use_act = (v == "cinar_v5_full") and (st > args.steps // 3)
            k_tr = rng.choice([1, 2, 3]) if M.use_think else 0
            lg = M(X, k_think=k_tr, adaptive_think=use_act)
            ce_lm = F.cross_entropy(lg[:n_tr].float().flatten(0, 1), Y[:n_tr].flatten(), ignore_index=-100)
            ce_qa = F.cross_entropy(lg[n_tr:].float().flatten(0, 1), Y[n_tr:].flatten(), ignore_index=-100)
            loss = 0.25 * ce_lm + 0.75 * ce_qa + M.aux_v5_loss()
        if torch.isfinite(loss):
            loss.backward()
            gn = nn.utils.clip_grad_norm_(M.parameters(), 1.0)
            if torch.isfinite(gn):
                for o in opts:
                    o.step()

        if st % args.log_every == 0 or st == args.steps:
            vbpb = val_bpb_olc(M, val_arr, pb, dev, B=8, T=256, n_batch=12, bf16=bf16)
            ce_iid = eval_code_exec_only(M, tok, dev, n_eval=32, ood=False)
            ce_ood = eval_code_exec_only(M, tok, dev, n_eval=32, ood=True)
            sn = round(time.time() - t0, 1)
            print(f"  st={st:4d}/{args.steps} ({sn:5.1f}s | {tokens_seen/max(1,sn):.0f} tok/s) val_BPB={vbpb:.4f} | code_exec IID={ce_iid:5.1f}% OOD={ce_ood:5.1f}%", flush=True)

    # Full final eval
    final_bpb = val_bpb_olc(M, val_arr, pb, dev, B=8, T=256, n_batch=20, bf16=bf16)
    nl_iid = evaluate_nl_suite(M, tok, dev, n_per_dom=25, ood=False)
    nl_ood = evaluate_nl_suite(M, tok, dev, n_per_dom=25, ood=True)
    exec_iid = eval_code_exec_only(M, tok, dev, n_eval=40, ood=False)
    exec_ood = eval_code_exec_only(M, tok, dev, n_eval=40, ood=True)
    peak_mb = round(torch.xpu.max_memory_allocated() / (1024 ** 2), 1) if bf16 else 0.0

    res = {
        "variant": v, "seed": args.seed, "device": str(dev), "steps": args.steps,
        "memory_profile_256": prof, "peak_train_vram_mb": peak_mb,
        "elapsed_s": round(time.time() - t0, 1), "tok_per_s": round(tokens_seen / max(1.0, time.time() - t0), 1),
        "val_bpb": final_bpb, "nl_iid": nl_iid, "nl_ood": nl_ood,
        "code_exec_iid": exec_iid, "code_exec_ood": exec_ood,
    }
    print(f">>> FINAL {v}: BPB={final_bpb:.4f} | NL_IID={nl_iid['avg']}% NL_OOD={nl_ood['avg']}% | EXEC_IID={exec_iid}% EXEC_OOD={exec_ood}%", flush=True)
    os.makedirs(args.out_dir, exist_ok=True)
    out_p = os.path.join(args.out_dir, f"v5f_small_{v}_s{args.seed}.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f">>> SAVED {out_p}", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["transformer", "cinar_v4", "cinar_v5_exec", "cinar_v5_full"])
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--h", type=int, default=4)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--lr_muon", type=float, default=0.012)
    ap.add_argument("--log_every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--out_dir", default="results/v5/v5f_lm")
    run_v5_small(ap.parse_args())
