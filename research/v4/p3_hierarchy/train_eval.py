"""Train & Eval CLI for P3: Hierarchical Reasoning & Dynamic Memory (Dyck-2 & Mod-M Arithmetic Trees).

Mandatory Scientific Controls (Section 5 of CINAR_V4_RESEARCH_AGENT.md):
  - Train depths 1..4 ONLY; evaluate OOD depths 4 (IID), 8, 16, 32, 64!
  - Fixed-token-length variable-depth control (`n_ops=15` -> EXACT 61 tokens at depth=4 vs depth=15!)
  - Balanced vs left-skewed vs right-skewed vs mixed-spine tree shapes!
  - Action-entropy sharpness regularization (`--ent_w`) ablation for CinarSoftStack!
  - Explicitly logs dynamic stack byte cost `(d + stack_cap * d_s) * 4` bytes!
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from research.v4.p3_hierarchy.models import build_p3_model  # noqa: E402
from research.v4.p3_hierarchy.tasks import (  # noqa: E402
    DYCK2_VOCAB,
    P3_SPLIT_SEEDS,
    build_arith_vocab,
    sample_dyck2_batch,
    sample_mod_arith_batch,
)


@torch.no_grad()
def evaluate_p3(
    model: nn.Module,
    task: str,
    device: torch.device,
    depths: List[int],
    n_eval: int = 512,
    mod: int = 7,
) -> Dict[str, Dict[str, float]]:
    model.eval()
    results: Dict[str, Dict[str, float]] = {}

    # 1. Depth sweep (IID depth=4 -> OOD depths 8, 16, 32, 64)
    for d_val in depths:
        correct = 0
        total = 0
        chunk = 128 if d_val <= 16 else 64
        ci = 0
        while total < n_eval:
            bs = min(chunk, n_eval - total)
            seed = P3_SPLIT_SEEDS["ood"] + d_val * 10_000 + ci
            if task == "dyck2":
                b = sample_dyck2_batch(bs, (d_val, d_val), seed=seed, shape="random")
            elif task == "bool_tree":
                b = sample_mod_arith_batch(bs, (d_val, d_val), seed=seed, mod=2, shape="spine_mixed", ops_allowed=("&", "|"))
            else:
                b = sample_mod_arith_batch(bs, (d_val, d_val), seed=seed, mod=mod, shape="spine_mixed")
            logits, aux = model(b.tokens.to(device))
            pred = logits.argmax(dim=-1).cpu()
            correct += int((pred == b.targets).sum().item())
            total += bs
            ci += 1
        acc = 100.0 * correct / max(1, total)
        results[f"depth_{d_val}"] = {"exact": round(acc, 2), "n": total}

    # 2. Independent Fixed-Length Variable-Depth Control (for mod_arith)
    if task == "mod_arith":
        for tag, n_ops, d_val in [
            ("fixed61_depth4", 15, 4),
            ("fixed61_depth8", 15, 8),
            ("fixed61_depth15", 15, 15),
        ]:
            correct = 0
            total = 0
            ci = 0
            while total < min(n_eval, 256):
                bs = min(128, min(n_eval, 256) - total)
                seed = P3_SPLIT_SEEDS["ood"] + 7_000_000 + d_val * 1000 + ci
                b = sample_mod_arith_batch(bs, (d_val, d_val), seed=seed, mod=mod, fixed_n_ops=n_ops)
                logits, _ = model(b.tokens.to(device))
                pred = logits.argmax(dim=-1).cpu()
                correct += int((pred == b.targets).sum().item())
                total += bs
                ci += 1
            results[tag] = {"exact": round(100.0 * correct / max(1, total), 2), "n": total}

        # Left-skewed vs Right-skewed depth=16 OOD test
        for sh in ["spine_left", "spine_right"]:
            b = sample_mod_arith_batch(min(n_eval, 256), (16, 16), seed=P3_SPLIT_SEEDS["ood"] + 8_000_000 + len(sh), mod=mod, shape=sh)
            logits, _ = model(b.tokens.to(device))
            acc = 100.0 * float((logits.argmax(dim=-1).cpu() == b.targets).float().mean().item())
            results[f"d16_{sh}"] = {"exact": round(acc, 2), "n": len(b.targets)}

    return results


def train_and_eval_p3(args: argparse.Namespace) -> Dict:
    device = torch.device("xpu" if args.device == "xpu" and torch.xpu.is_available() else "cpu")
    torch.manual_seed(args.seed)

    if args.task == "dyck2":
        vocab_size = len(DYCK2_VOCAB)
        n_classes = 2
    elif args.task == "bool_tree":
        vocab_size = len(build_arith_vocab(2))
        n_classes = 2
    else:
        vocab_size = len(build_arith_vocab(args.mod))
        n_classes = args.mod

    model = build_p3_model(args.arch, vocab_size=vocab_size, n_classes=n_classes, d=args.d, stack_cap=args.stack_cap).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    state_b = model.state_bytes(256)
    print(
        f"\n=== P3 {args.task} (mod={args.mod}) | arch={args.arch} ent_w={args.ent_w} seed={args.seed} "
        f"| params={n_params:,} state_bytes={state_b}B (cap={args.stack_cap}) ===",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-4)
    t0 = time.time()
    history = []

    for st in range(1, args.steps + 1):
        model.train()
        seed = P3_SPLIT_SEEDS["train"] + args.seed * 1_000_000 + st
        # Train ONLY on depths 1..max_train_depth (default 1..4)!
        # For arithmetic trees, warm up on depths 1..2 for first 30% so atomic (a op b) mod M table is learned first!
        if args.task == "dyck2":
            b = sample_dyck2_batch(args.batch_size, (1, args.max_train_depth), seed=seed, shape="random")
        elif args.task == "bool_tree":
            sh = "balanced" if (st % 4 == 0) else "spine_mixed"
            d_hi = min(3, args.max_train_depth) if sh == "balanced" else args.max_train_depth
            b = sample_mod_arith_batch(args.batch_size, (1, d_hi), seed=seed, mod=2, shape=sh, ops_allowed=("&", "|"))
        else:
            if st <= int(args.steps * 0.30):
                d_lo, d_hi = 1, min(2, args.max_train_depth)
                sh = "spine_mixed"
            else:
                sh = "balanced" if (st % 4 == 0) else "spine_mixed"
                d_lo, d_hi = 1, (min(3, args.max_train_depth) if sh == "balanced" else args.max_train_depth)
            b = sample_mod_arith_batch(args.batch_size, (d_lo, d_hi), seed=seed, mod=args.mod, shape=sh)

        if args.arch in ("cinar_soft_stack", "cinar_cf_stack", "hard_stack_prior"):
            logits, aux = model(b.tokens.to(device), stack_cap_override=min(args.stack_cap, 16))
        else:
            logits, aux = model(b.tokens.to(device))
        ce = F.cross_entropy(logits, b.targets.to(device))
        loss = ce
        sharp = 0.0
        if args.ent_w > 0.0 and "act_entropy" in aux:
            # CE-self-gated entropy sharpness: ZERO sharpening while CE >= 0.25 so actions never freeze prematurely!
            ce_val = float(ce.detach().item())
            gate = max(0.0, min(1.0, (0.25 - ce_val) / 0.20))
            loss = loss + (args.ent_w * gate) * aux["act_entropy"]
            sharp = float(aux["act_sharp"].detach().item())
        elif "act_sharp" in aux:
            sharp = float(aux["act_sharp"].detach().item())

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if st % args.log_every == 0 or st == args.steps:
            val_ev = evaluate_p3(model, args.task, device, depths=[args.max_train_depth, 8, 16], n_eval=128, mod=args.mod)
            el = time.time() - t0
            print(
                f"  st={st:4d} ce={ce.item():.4f} sharp={sharp:.4f} | "
                f"d{args.max_train_depth}={val_ev[f'depth_{args.max_train_depth}']['exact']:.1f}% "
                f"d8={val_ev['depth_8']['exact']:.1f}% d16={val_ev['depth_16']['exact']:.1f}% ({el:.1f}s)",
                flush=True,
            )
            history.append({"step": st, "ce": round(float(ce.item()), 5), "sharp": round(sharp, 4), "val": val_ev})

    eval_depths = [int(x) for x in args.eval_depths.split(",") if x.strip()]
    final_ev = evaluate_p3(model, args.task, device, depths=eval_depths, n_eval=args.n_eval, mod=args.mod)
    out = {
        "task": args.task,
        "mod": args.mod,
        "arch": args.arch,
        "ent_w": args.ent_w,
        "seed": args.seed,
        "params": n_params,
        "state_bytes": state_b,
        "stack_cap": args.stack_cap,
        "elapsed_s": round(time.time() - t0, 1),
        "history": history,
        "final_eval": final_ev,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"p3_{args.task}_{args.arch}_ent{str(args.ent_w).replace('.','')}_s{args.seed}"
    if args.tag_suffix:
        tag += f"_{args.tag_suffix}"
    out_p = os.path.join(args.out_dir, f"{tag}.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f">>> SAVED {out_p}", flush=True)
    print("  FINAL:", {k: v["exact"] for k, v in final_ev.items()}, flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="mod_arith", choices=["dyck2", "bool_tree", "mod_arith"])
    ap.add_argument("--mod", type=int, default=7)
    ap.add_argument("--arch", default="cinar_soft_stack", choices=["cinar_soft_stack", "cinar_cf_stack", "hard_stack_prior", "gru", "transformer"])
    ap.add_argument("--d", type=int, default=96)
    ap.add_argument("--stack_cap", type=int, default=72)
    ap.add_argument("--max_train_depth", type=int, default=4)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--ent_w", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--log_every", type=int, default=500)
    ap.add_argument("--n_eval", type=int, default=512)
    ap.add_argument("--eval_depths", default="4,8,16,32,64")
    ap.add_argument("--tag_suffix", default="")
    ap.add_argument("--out_dir", default="results/v4/p3_hierarchy")
    train_and_eval_p3(ap.parse_args())
