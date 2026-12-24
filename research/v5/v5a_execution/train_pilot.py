"""ÇINAR V5-A Controlled Neural Execution Pilot Trainer & 9-Regime Diagnostic Evaluator.

Trains any of the 6 V5-A architectures under identical data & optimizer budgets, evaluates on
9 split-isolated regimes (IID + 5 OOD axes: length, registers, number range, held-out structures,
combined, n=512 each!), and performs eval-only oracle per-opcode & first-error diagnostics!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from research.v5.v5a_execution.models import build_v5a_model  # noqa: E402
from research.v5.v5a_execution.oracle import MODULUS, OP2ID, OP_NAMES, sample_regime_batch  # noqa: E402

EVAL_REGIMES = [
    ("iid", 512, 910_000),
    ("ood_len32", 512, 920_000),
    ("ood_len64", 512, 930_000),
    ("ood_len256", 256, 940_000),
    ("ood_regs8", 512, 950_000),
    ("ood_regs16", 512, 960_000),
    ("ood_num", 512, 970_000),
    ("ood_struct", 512, 980_000),
    ("ood_combined", 256, 990_000),
]


def move_batch(batch: Dict, dev: torch.device) -> Dict:
    return {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


@torch.no_grad()
def evaluate_all_regimes(
    model: nn.Module,
    dev: torch.device,
    include_mul_mod: bool = True,
    n_scale: float = 1.0,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    model.eval()
    scores: Dict[str, float] = {}
    op_diag: Dict[str, float] = {}

    for reg_name, n_base, seed0 in EVAL_REGIMES:
        n_tot = max(64, int(round(n_base * n_scale)))
        bs = 64
        ok = 0
        done = 0
        while done < n_tot:
            cur_b = min(bs, n_tot - done)
            batch, _ = sample_regime_batch(reg_name, cur_b, seed=seed0 + done, include_mul_mod=include_mul_mod)
            batch = move_batch(batch, dev)
            out = model(batch, return_trace=(reg_name == "iid" and done == 0 and hasattr(model, "cf_stack")))
            pred = out["logits"].argmax(dim=-1)
            ok += int((pred == batch["targets"]).sum().item())
            # Per-opcode diagnostic on first IID chunk (eval-only!)
            if "trace_logits" in out and reg_name == "iid" and done == 0:
                t_pred = out["trace_logits"].argmax(dim=-1)  # (B, T, R)
                t_true = batch["traces"]                     # (B, T, R)
                step_ok = (t_pred == t_true).all(dim=-1)     # (B, T)
                # Compute per-op transition accuracy GIVEN previous step was correct!
                prev_ok = torch.cat([torch.ones(cur_b, 1, dtype=torch.bool, device=dev), step_ok[:, :-1]], dim=1)
                ops = batch["ops"]
                for op_i, op_nm in enumerate(OP_NAMES):
                    m_op = (ops == op_i) & prev_ok
                    cnt = int(m_op.sum().item())
                    if cnt > 0:
                        op_diag[op_nm] = round(100.0 * float((step_ok & m_op).sum().item()) / cnt, 1)
            done += cur_b
        scores[reg_name] = round(100.0 * ok / n_tot, 2)

    model.train()
    return scores, op_diag


def train_v5a(args: argparse.Namespace) -> Dict:
    dev = torch.device("xpu" if args.device == "xpu" and torch.xpu.is_available() else "cpu")
    torch.manual_seed(args.seed)
    model = build_v5a_model(args.model).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    has_trace = hasattr(model, "cf_stack")
    use_trace_sup = (args.sup_mode == "trace") and has_trace
    inc_mm = bool(args.include_mul_mod)

    print(
        f"\n=== V5-A PILOT | model={args.model} sup={args.sup_mode} (trace_active={use_trace_sup}) "
        f"mul_mod={inc_mm} seed={args.seed} dev={dev} | params={n_params:,} state(R4)={model.state_bytes(4)}B ===",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)
    t0 = time.time()
    history = []

    for st in range(1, args.steps + 1):
        if hasattr(model, "set_inv_temp"):
            frac = min(1.0, st / max(1.0, args.steps * 0.75))
            model.set_inv_temp(1.5 + 10.5 * frac)
        opt.zero_grad(set_to_none=True)
        batch, _ = sample_regime_batch("train", args.batch_size, seed=10_000_000 + args.seed * 100_000 + st, include_mul_mod=inc_mm)
        batch = move_batch(batch, dev)

        out = model(batch, return_trace=use_trace_sup)
        ce_final = F.cross_entropy(out["logits"], batch["targets"])
        loss = ce_final
        if use_trace_sup and "trace_logits" in out:
            ce_tr = F.cross_entropy(out["trace_logits"].reshape(-1, MODULUS), batch["traces"].reshape(-1))
            loss = ce_final + args.trace_w * ce_tr
            if "exec_logits" in out and args.exec_w > 0:
                # Only supervise exec_gate on register-writing instructions (1..IF_GT-1),
                # NEVER on ELSE/ENDIF control tokens whose pre-update stack top is the exiting branch!
                op_mask = (batch["ops"] >= 1) & (batch["ops"] < OP2ID["IF_GT"])
                if op_mask.any():
                    bce_ex = F.binary_cross_entropy_with_logits(
                        out["exec_logits"][op_mask], batch["exec_mask"][op_mask].float()
                    )
                    loss = loss + args.exec_w * bce_ex

        ent_w = args.ent_w * min(1.0, max(0.0, (st - int(args.steps * 0.25)) / int(args.steps * 0.35)))
        loss = loss + ent_w * out["aux_ent"]

        if torch.isfinite(loss):
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        if st % args.log_every == 0 or st == args.steps:
            sc, op_d = evaluate_all_regimes(model, dev, include_mul_mod=inc_mm, n_scale=(0.25 if st < args.steps else 1.0))
            sn = round(time.time() - t0, 1)
            print(
                f"  st={st:4d}/{args.steps} ({sn:5.1f}s) ce={ce_final.item():.3f} | "
                f"IID={sc['iid']:5.1f} L32={sc['ood_len32']:5.1f} L64={sc['ood_len64']:5.1f} L256={sc['ood_len256']:5.1f} | "
                f"R8={sc['ood_regs8']:5.1f} R16={sc['ood_regs16']:5.1f} NUM={sc['ood_num']:5.1f} "
                f"STR={sc['ood_struct']:5.1f} CMB={sc['ood_combined']:5.1f}",
                flush=True,
            )
            if op_d and st == args.steps:
                print(f"  OP_DIAG (step-acc | prev_ok): {op_d}", flush=True)
            history.append({"step": st, "sn": sn, "ce": round(float(ce_final.item()), 4), "scores": sc})

    final_scores, final_op_diag = history[-1]["scores"], op_d
    elapsed = round(time.time() - t0, 1)
    res = {
        "model": args.model,
        "sup_mode": args.sup_mode,
        "trace_active": use_trace_sup,
        "include_mul_mod": inc_mm,
        "seed": args.seed,
        "device": str(dev),
        "params": n_params,
        "state_bytes_R4": model.state_bytes(4),
        "state_bytes_R16": model.state_bytes(16),
        "steps": args.steps,
        "elapsed_s": elapsed,
        "final_scores": final_scores,
        "op_diagnostics_iid": final_op_diag,
        "history": history,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"v5a_{args.model}_{args.sup_mode}_mm{int(inc_mm)}{args.tag}_s{args.seed}"
    out_p = os.path.join(args.out_dir, f"{tag}.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    if args.ckpt_dir:
        os.makedirs(args.ckpt_dir, exist_ok=True)
        torch.save({"args": vars(args), "model": {k: v.cpu() for k, v in model.state_dict().items()}},
                   os.path.join(args.ckpt_dir, f"{tag}.pt"))
    print(f">>> SAVED {out_p}", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["cinar_bit_alu", "cinar_simplex_cpu", "cinar_simplex_cpu_noshift", "cinar_tensor_cpu_core", "cinar_tensor_cpu", "cinar_torus_alu", "learned_soft_alu", "v4_monoid_slot", "gru", "transformer"])
    ap.add_argument("--sup_mode", default="trace", choices=["trace", "final"])
    ap.add_argument("--include_mul_mod", type=int, default=1)
    ap.add_argument("--steps", type=int, default=1800)
    ap.add_argument("--batch_size", type=int, default=96)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--trace_w", type=float, default=0.8)
    ap.add_argument("--exec_w", type=float, default=0.5)
    ap.add_argument("--ent_w", type=float, default=0.03)
    ap.add_argument("--log_every", type=int, default=450)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out_dir", default="results/v5/v5a_execution")
    ap.add_argument("--ckpt_dir", default=r"E:\cinar_cikti\v5\v5a_execution")
    train_v5a(ap.parse_args())
