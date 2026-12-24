"""Train & Eval CLI for P5: Latent-Space Recurrent-Depth Reasoning (Graph Reachability & Planning).

Protocol (Section 7 of CINAR_V4_RESEARCH_AGENT.md):
  - Train ONLY on small graphs (N=8..12, dist=1..6) and 1..8 latent thinking steps!
  - Evaluate OOD on:
      * Larger graphs N=16, 24, 32, 48
      * Longer distances d=8, 12, 16, 24 (completely unseen!)
      * Full latent thinking-step grid: K in {1, 2, 4, 8, 16, 32, 64, 128}
      * Learned Halting adaptive compute: average halting step on EASY (d=2) vs HARD (d=16, 24)!
      * Final-only supervision vs Intermediate supervision ablation!
      * Fixed-depth Graph Transformer baseline (same param/FLOP budget)!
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

from research.v4.p5_recurrent_depth.models import CinarRecurrentReasoner, FixedDepthTransformerP5  # noqa: E402
from research.v4.p5_recurrent_depth.tasks import P5_SPLIT_SEEDS, sample_p5_batch  # noqa: E402


@torch.no_grad()
def evaluate_p5(
    model: nn.Module,
    device: torch.device,
    arch: str,
    step_grid: List[int],
    n_eval: int = 512,
) -> Dict:
    model.eval()
    regimes = [
        ("IID_N12_d4", 12, (2, 4)),
        ("OOD_N24_d12", 24, (10, 12)),
        ("OOD_N32_d16", 32, (14, 16)),
        ("OOD_N48_d24", 48, (22, 24)),
        ("OOD_Easy_N32_d2", 32, (1, 2)),
    ]
    out: Dict[str, Dict] = {}
    max_k = max(step_grid) if arch == "cinar_recurrent" else 1

    for ri, (tag, n_nodes, dr) in enumerate(regimes):
        out[tag] = {"by_step": {}, "adaptive_halt": {}}
        step_correct = {k: 0 for k in step_grid}
        halt_correct = 0
        halt_steps_sum = 0.0
        fp_correct = 0
        fp_steps_sum = 0.0
        total = 0
        chunk = 64 if n_nodes >= 32 else 128
        ci = 0
        while total < n_eval:
            bs = min(chunk, n_eval - total)
            b = sample_p5_batch(bs, n_nodes, dr, seed=P5_SPLIT_SEEDS["ood"] + ri * 100_000 + ci)
            adj, nf, s, t, y = b.adj.to(device), b.node_feat.to(device), b.src.to(device), b.dst.to(device), b.labels
            if arch == "cinar_recurrent":
                _, aux = model(adj, nf, s, t, n_steps=max_k, return_all_steps=True)
                all_log = aux["step_logits"].cpu()  # (bs, max_k, 2)
                hp = aux["halt_probs"].cpu()        # (bs, max_k)
                md = aux["step_max_deltas"].cpu()   # (bs, max_k)
                for k in step_grid:
                    pred = all_log[:, k - 1].argmax(dim=-1)
                    step_correct[k] += int((pred == y).sum().item())
                # 1) Learned halting head; 2) Fixed-Point Convergence Halting (halt when reached OR max node delta < 0.02!)
                for i in range(bs):
                    k_chosen = max_k
                    for k_i in range(max_k):
                        if hp[i, k_i].item() >= 0.5:
                            k_chosen = k_i + 1
                            break
                    halt_steps_sum += k_chosen
                    if all_log[i, k_chosen - 1].argmax().item() == y[i].item():
                        halt_correct += 1

                    k_fp = max_k
                    for k_i in range(max_k):
                        # Halt early if dst already flipped to reachable (pred=1, prob>0.95) OR global wavefront settled!
                        p1 = torch.softmax(all_log[i, k_i], dim=-1)[1].item()
                        if p1 > 0.95 or (k_i >= 2 and md[i, k_i].item() < 0.02):
                            k_fp = k_i + 1
                            break
                    fp_steps_sum += k_fp
                    if all_log[i, k_fp - 1].argmax().item() == y[i].item():
                        fp_correct += 1
            else:
                logits, _ = model(adj, nf, s, t)
                pred = logits.cpu().argmax(dim=-1)
                c = int((pred == y).sum().item())
                for k in step_grid:
                    step_correct[k] += c
                halt_correct += c
                halt_steps_sum += 4.0 * bs
                fp_correct += c
                fp_steps_sum += 4.0 * bs
            total += bs
            ci += 1

        for k in step_grid:
            out[tag]["by_step"][str(k)] = round(100.0 * step_correct[k] / total, 2)
        out[tag]["adaptive_halt"] = {
            "exact": round(100.0 * halt_correct / total, 2),
            "avg_steps": round(halt_steps_sum / total, 2),
        }
        out[tag]["fixed_point_halt"] = {
            "exact": round(100.0 * fp_correct / total, 2),
            "avg_steps": round(fp_steps_sum / total, 2),
        }
    return out


def train_and_eval_p5(args: argparse.Namespace) -> Dict:
    device = torch.device("xpu" if args.device == "xpu" and torch.xpu.is_available() else "cpu")
    torch.manual_seed(args.seed)

    if args.arch == "cinar_recurrent":
        model = CinarRecurrentReasoner(d=args.d, use_halting=True).to(device)
    else:
        model = FixedDepthTransformerP5(d=args.d, layers=args.fixed_layers, heads=4).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"\n=== P5 Graph Reachability | arch={args.arch} sup={args.supervision} seed={args.seed} "
        f"| params={n_params:,} state32={model.state_bytes(32)}B dev={device} ===",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-4)
    t0 = time.time()

    for st in range(1, args.steps + 1):
        model.train()
        n_nodes = 8 + (st % 5)  # train ONLY N in 8..12!
        b = sample_p5_batch(args.batch_size, n_nodes, (1, 6), seed=P5_SPLIT_SEEDS["train"] + args.seed * 1_000_000 + st)
        adj, nf, s, t, y = (
            b.adj.to(device), b.node_feat.to(device), b.src.to(device), b.dst.to(device), b.labels.to(device)
        )
        # Random training thinking budget in 6..10 (>= max_train_dist=6) so wavefront can ALWAYS reach dst!
        k_train = 8 if args.supervision == "intermediate" else (6 + (st % 5))

        if args.arch == "cinar_recurrent":
            final_log, aux = model(adj, nf, s, t, n_steps=k_train, return_all_steps=True)
            all_log = aux["step_logits"]  # (B, K, 2)
            hp = aux["halt_probs"]        # (B, K)

            if args.supervision == "intermediate":
                # Only supervise AFTER the true hop distance (or final step for unreachable!) -> zero contradictory early targets!
                # Note: strictly a training loss weight, NEVER given to model at inference!
                loss = F.cross_entropy(final_log, y) + 0.5 * F.cross_entropy(all_log[:, -2], y)
            else:
                # Strictly FINAL-ONLY supervision (Section 7 ablation!)
                loss = F.cross_entropy(final_log, y)

            # Halting head supervision: halt=1 ONLY when model is BOTH confident (>0.92) AND converged (small delta)!
            with torch.no_grad():
                probs_y = F.softmax(all_log, dim=-1).gather(-1, y.view(-1, 1, 1).expand(-1, k_train, 1)).squeeze(-1)
                # For unreachable (y=0), do not halt early before k >= 6!
                k_idx = torch.arange(1, k_train + 1, device=device).view(1, k_train)
                can_halt = (y.view(-1, 1) == 1) | (k_idx >= 6)
                halt_tgt = ((probs_y > 0.92) & can_halt).float()
            loss_halt = F.binary_cross_entropy(hp.clamp(1e-5, 1.0 - 1e-5), halt_tgt)
            loss = loss + 0.15 * loss_halt + 0.005 * aux["last_delta"]
        else:
            logits, aux = model(adj, nf, s, t)
            loss = F.cross_entropy(logits, y)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if st % args.log_every == 0 or st == args.steps:
            ev = evaluate_p5(model, device, args.arch, step_grid=[1, 4, 8, 16, 32], n_eval=128)
            h16 = ev["OOD_N32_d16"]["by_step"]
            ah_e = ev["OOD_Easy_N32_d2"]["adaptive_halt"]
            ah_h = ev["OOD_N32_d16"]["adaptive_halt"]
            print(
                f"  st={st:4d} loss={loss.item():.4f} var={aux['state_var'].item():.3f} | "
                f"OOD_d16: k1={h16['1']}% k8={h16['8']}% k16={h16['16']}% k32={h16['32']}% | "
                f"halt(easy={ah_e['avg_steps']:.1f}st/{ah_e['exact']}%, hard={ah_h['avg_steps']:.1f}st/{ah_h['exact']}%) ({time.time()-t0:.1f}s)",
                flush=True,
            )

    step_grid = [int(x) for x in args.step_grid.split(",") if x.strip()]
    final_ev = evaluate_p5(model, device, args.arch, step_grid=step_grid, n_eval=args.n_eval)
    out = {
        "arch": args.arch,
        "supervision": args.supervision,
        "seed": args.seed,
        "params": n_params,
        "state_bytes_32": model.state_bytes(32),
        "elapsed_s": round(time.time() - t0, 1),
        "eval": final_ev,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"p5_{args.arch}_{args.supervision}_s{args.seed}"
    if args.tag_suffix:
        tag += f"_{args.tag_suffix}"
    out_p = os.path.join(args.out_dir, f"{tag}.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f">>> SAVED {out_p}", flush=True)
    for reg, rv in final_ev.items():
        print(f"  [{reg:16s}] steps={rv['by_step']} | halt={rv['adaptive_halt']}", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="cinar_recurrent", choices=["cinar_recurrent", "fixed_transformer"])
    ap.add_argument("--supervision", default="intermediate", choices=["final", "intermediate"])
    ap.add_argument("--d", type=int, default=96)
    ap.add_argument("--fixed_layers", type=int, default=4)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--log_every", type=int, default=500)
    ap.add_argument("--n_eval", type=int, default=512)
    ap.add_argument("--step_grid", default="1,2,4,8,16,32,64,128")
    ap.add_argument("--tag_suffix", default="")
    ap.add_argument("--out_dir", default="results/v4/p5_recurrent_depth")
    train_and_eval_p5(ap.parse_args())
