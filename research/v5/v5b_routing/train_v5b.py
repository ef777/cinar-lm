"""ÇINAR V5-B Compositional Routing Trainer, Router-Trace Analyzer & Causal Intervention Suite."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from research.v5.v5b_routing.compositional_tasks import sample_v5b_batch  # noqa: E402
from research.v5.v5b_routing.models import (  # noqa: E402
    CinarRoutedAlgebraicModel, FFNMoEControl, V5BTransformerControl,
)
from research.v5.v5b_routing.models_v2 import CinarAlgebraicRouterV2  # noqa: E402

V5B_REGIMES = [
    ("iid", 512, 810_000),
    ("ood_single_long", 512, 820_000),
    ("ood_comp3", 512, 830_000),
    ("ood_comp4", 512, 840_000),
    ("ood_comp8", 512, 850_000),
    ("ood_comp16", 512, 860_000),
]


def build_v5b(name: str) -> nn.Module:
    if name == "cinar_sparse_topk":
        return CinarRoutedAlgebraicModel(d=64, mode="sparse_topk")
    elif name == "cinar_dense_soft":
        return CinarRoutedAlgebraicModel(d=64, mode="dense_soft")
    elif name == "ffn_moe":
        return FFNMoEControl(d=64, d_state=48)
    elif name == "transformer":
        return V5BTransformerControl(d=64, layers=3)
    elif name == "cinar_v2_sparse":
        return CinarAlgebraicRouterV2(d=64, mode="sparse_topk")
    elif name == "cinar_v2_dense":
        return CinarAlgebraicRouterV2(d=64, mode="dense_soft")
    raise ValueError(name)


def run_v5b(args: argparse.Namespace) -> Dict:
    dev = torch.device("xpu" if args.device == "xpu" and torch.xpu.is_available() else "cpu")
    torch.manual_seed(args.seed)
    model = build_v5b(args.model).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== V5-B COMPOSITIONAL ROUTING | model={args.model} seed={args.seed} dev={dev} params={n_params:,} state={model.state_bytes()}B ===", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)
    t0 = time.time()

    @torch.no_grad()
    def eval_all(n_scale: float = 1.0, ablate_e=None):
        model.eval()
        scores = {}
        wall_ms = {}
        expert_calls = {}
        router_conf = [[0] * 4 for _ in range(4)]  # true_fam (0..3) x routed_expert (0..3)

        for reg, n_base, s0 in V5B_REGIMES:
            n_tot = max(64, int(round(n_base * n_scale)))
            ok = 0
            done = 0
            t_r = time.perf_counter()
            calls_sum, n_c = 0.0, 0
            while done < n_tot:
                cur = min(128, n_tot - done)
                b = {k: v.to(dev) for k, v in sample_v5b_batch(reg, cur, s0 + done).items()}
                out = model(b, ablate_expert=ablate_e, return_routes=(reg == "ood_comp4" and ablate_e is None))
                ok += int((out["logits"].argmax(-1) == b["targets"]).sum().item())
                calls_sum += float(out.get("expert_calls_per_tok", 1.0))
                n_c += 1
                if "route_ids" in out:
                    tf = b["true_tok_fam"].cpu()
                    ri = out["route_ids"].cpu()
                    for f in range(4):
                        m_f = (tf == f)
                        if m_f.any():
                            for e in range(4):
                                router_conf[f][e] += int((ri[m_f] == e).sum().item())
                done += cur
            scores[reg] = round(100.0 * ok / n_tot, 2)
            wall_ms[reg] = round(1000.0 * (time.perf_counter() - t_r), 2)
            expert_calls[reg] = round(calls_sum / max(1, n_c), 3)
        model.train()
        return scores, wall_ms, expert_calls, router_conf

    for st in range(1, args.steps + 1):
        if hasattr(model, "inv_t"):
            model.inv_t = 1.0 + 7.0 * (st / max(1, args.steps))
        opt.zero_grad(set_to_none=True)
        b = {k: v.to(dev) for k, v in sample_v5b_batch("train", args.batch_size, 60_000_000 + args.seed * 100_000 + st).items()}
        out = model(b)
        ce = F.cross_entropy(out["logits"], b["targets"])
        loss = ce + out["aux_loss"]
        if torch.isfinite(loss):
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if st % args.log_every == 0 or st == args.steps:
            sc, wms, ec, rconf = eval_all(n_scale=(0.25 if st < args.steps else 1.0))
            sn = round(time.time() - t0, 1)
            print(
                f"  st={st:4d}/{args.steps} ({sn:5.1f}s) ce={ce.item():.3f} | "
                f"IID={sc['iid']:5.1f} Sing32={sc['ood_single_long']:5.1f} | "
                f"C3={sc['ood_comp3']:5.1f} C4={sc['ood_comp4']:5.1f} C8={sc['ood_comp8']:5.1f} C16={sc['ood_comp16']:5.1f} "
                f"| calls/tok={ec['ood_comp4']:.2f} ms(C4)={wms['ood_comp4']:.1f}",
                flush=True,
            )

    # Causal intervention: bypass each expert 0..3 at inference on ood_comp4!
    causal_ablation = {}
    if args.model in ("cinar_sparse_topk", "cinar_dense_soft", "ffn_moe", "cinar_v2_sparse", "cinar_v2_dense"):
        for e in range(4):
            sc_e, _, _, _ = eval_all(n_scale=0.5, ablate_e=e)
            causal_ablation[f"ablate_expert_{e}"] = {
                "ood_comp4": sc_e["ood_comp4"],
                "drop_comp4": round(sc["ood_comp4"] - sc_e["ood_comp4"], 2),
                "ood_single_long": sc_e["ood_single_long"],
            }
        print(f"  ROUTER_CONFUSION (true_fam [PERM,GEOM,ARITH,XFLOW] x expert 0..3): {rconf}", flush=True)
        print(f"  CAUSAL_ABLATION: {causal_ablation}", flush=True)

    res = {
        "model": args.model, "seed": args.seed, "device": str(dev), "params": n_params,
        "state_bytes": model.state_bytes(), "steps": args.steps, "elapsed_s": round(time.time() - t0, 1),
        "final_scores": sc, "eval_wall_ms": wms, "expert_calls_per_tok": ec,
        "router_confusion_comp4": rconf, "causal_ablation": causal_ablation,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    out_p = os.path.join(args.out_dir, f"v5b_{args.model}_s{args.seed}.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f">>> SAVED {out_p}", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["cinar_sparse_topk", "cinar_dense_soft", "ffn_moe", "transformer", "cinar_v2_sparse", "cinar_v2_dense"])
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--log_every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--out_dir", default="results/v5/v5b_routing")
    run_v5b(ap.parse_args())
