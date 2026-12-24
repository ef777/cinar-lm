"""ÇINAR V5-C Adaptive Latent Thinking Trainer & k-Curve / Halting Evaluator (XPU-Native!)."""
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

from research.v5.v5c_adaptive.models import CinarAdaptiveGraphReasoner, FixedDepthGraphControl  # noqa: E402
from research.v5.v5c_adaptive.tasks import CP_NUM_CLASSES, SP_NUM_CLASSES, sample_v5c_batch  # noqa: E402

V5C_REGIMES = [
    ("iid_easy", 512, 910_000),
    ("ood_d6_10", 512, 920_000),
    ("ood_d12_16", 512, 930_000),
]
K_CURVE = [0, 1, 2, 4, 8, 16, 32, 64]


def run_v5c(args: argparse.Namespace) -> Dict:
    dev = torch.device("xpu" if args.device == "xpu" and torch.xpu.is_available() else "cpu")
    torch.manual_seed(args.seed)
    n_cls = SP_NUM_CLASSES if args.task == "shortest_path" else CP_NUM_CLASSES

    if args.model == "cinar_adaptive":
        model: nn.Module = CinarAdaptiveGraphReasoner(num_classes=n_cls, d=args.d, use_act=True).to(dev)
    elif args.model == "fixed_depth_ctrl":
        model = FixedDepthGraphControl(num_classes=n_cls, d=args.d, depth=args.ctrl_depth).to(dev)
    else:
        raise ValueError(args.model)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== V5-C ADAPTIVE THINKING | task={args.task} model={args.model} seed={args.seed} dev={dev} params={n_params:,} state(N24)={model.state_bytes(24)}B ===", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)
    t0 = time.time()

    @torch.no_grad()
    def eval_quick(n_eval: int = 128) -> Dict[str, float]:
        model.eval()
        out_s = {}
        for reg, _, s0 in V5C_REGIMES:
            b = {k: v.to(dev) for k, v in sample_v5c_batch(args.task, reg, n_eval, s0).items()}
            if args.model == "cinar_adaptive":
                o1 = model.forward_fixed_k(b, k=1)
                o16 = model.forward_fixed_k(b, k=16)
                oact = model.forward_act(b, k_max=32)
                out_s[f"{reg}_k1"] = round(100.0 * (o1["logits"].argmax(-1) == b["targets"]).float().mean().item(), 1)
                out_s[f"{reg}_k16"] = round(100.0 * (o16["logits"].argmax(-1) == b["targets"]).float().mean().item(), 1)
                out_s[f"{reg}_act"] = round(100.0 * (oact["logits"].argmax(-1) == b["targets"]).float().mean().item(), 1)
                out_s[f"{reg}_kavg"] = round(oact["avg_steps"], 2)
            else:
                oc = model(b)
                out_s[reg] = round(100.0 * (oc["logits"].argmax(-1) == b["targets"]).float().mean().item(), 1)
        model.train()
        return out_s

    for st in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        b = {k: v.to(dev) for k, v in sample_v5c_batch(args.task, "train", args.batch_size, 70_000_000 + args.seed * 100_000 + st).items()}
        tgt = b["targets"]

        if args.model == "cinar_adaptive":
            # Pure Contractive Fixed-Point Training + Decoupled Learned Convergence Verifier!
            # Train depth k_tr ∈ [8..14] (> train diameter 4) supervising ALL steps t >= max(depth, 5)
            # + explicit fixed-point idempotence penalty ||ΔH_t|| at late steps (prevents overthinking at k=64!).
            k_tr = 8 + (st % 7)
            out_act = model.forward_act(b, k_max=k_tr, ponder_tau=0.0)
            step_lgs = out_act["all_logits"]
            halt_lgs = out_act["halt_logits"]
            rel_ds = out_act["rel_deltas"]

            # Supervise steps t = 5..k_tr so refiner learns an exact idempotent Bellman-Ford / CSP fixed point!
            late_ce = sum(F.cross_entropy(lg, tgt) for lg in step_lgs[4:]) / max(1, len(step_lgs[4:]))
            # Explicit contraction penalty on steps t >= 7 (drives ΔH -> 0 once converged -> ZERO overthinking at k=64!)
            idem_loss = sum(rd.mean() for rd in rel_ds[6:]) / max(1, len(rel_ds[6:]))

            # Train decoupled learned verifier/halting head (NEVER touches refiner grads!):
            # Target = 1 iff at step t the wave has arrived (t >= depth) AND prediction is correct!
            # At inference, NO depth/label exists — halt_head uses ONLY learned (feat_t, rel_delta, entropy)!
            d_req = b["depths"].clamp_max(6)  # unreachable/long graphs require full convergence
            halt_loss = torch.zeros((), device=dev)
            for t_idx, (lg_t, h_lg) in enumerate(zip(step_lgs, halt_lgs)):
                t_step = t_idx + 1
                is_ok = (lg_t.detach().argmax(-1) == tgt) & (t_step >= d_req)
                halt_loss = halt_loss + F.binary_cross_entropy_with_logits(h_lg.squeeze(-1), is_ok.float())
            halt_loss = halt_loss / len(step_lgs)
            loss = late_ce + 0.15 * idem_loss + 0.5 * halt_loss
        else:
            out_c = model(b)
            loss = F.cross_entropy(out_c["logits"], tgt)

        if torch.isfinite(loss):
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        if st % args.log_every == 0 or st == args.steps:
            qs = eval_quick(128)
            sn = round(time.time() - t0, 1)
            if args.model == "cinar_adaptive":
                print(
                    f"  st={st:4d}/{args.steps} ({sn:5.1f}s) loss={loss.item():.3f} | "
                    f"EASY(k1={qs['iid_easy_k1']:4.1f},k16={qs['iid_easy_k16']:4.1f},ACT={qs['iid_easy_act']:4.1f}@{qs['iid_easy_kavg']:.1f}) | "
                    f"D6-10(k1={qs['ood_d6_10_k1']:4.1f},k16={qs['ood_d6_10_k16']:4.1f},ACT={qs['ood_d6_10_act']:4.1f}@{qs['ood_d6_10_kavg']:.1f}) | "
                    f"D12-16(k1={qs['ood_d12_16_k1']:4.1f},k16={qs['ood_d12_16_k16']:4.1f},ACT={qs['ood_d12_16_act']:4.1f}@{qs['ood_d12_16_kavg']:.1f})",
                    flush=True,
                )
            else:
                print(
                    f"  st={st:4d}/{args.steps} ({sn:5.1f}s) loss={loss.item():.3f} | "
                    f"EASY={qs['iid_easy']:5.1f} D6-10={qs['ood_d6_10']:5.1f} D12-16={qs['ood_d12_16']:5.1f}",
                    flush=True,
                )

    # Full n=512 evaluation across k=0,1,2,4,8,16,32,64 + ACT + Fixed-Point Halting!
    model.eval()
    final_eval: Dict = {}
    with torch.no_grad():
        for reg, n_tot, s0 in V5C_REGIMES:
            batches = [
                {k: v.to(dev) for k, v in sample_v5c_batch(args.task, reg, min(128, n_tot - i), s0 + i).items()}
                for i in range(0, n_tot, 128)
            ]
            if args.model == "cinar_adaptive":
                k_res = {}
                for kv in K_CURVE:
                    ok = 0
                    t_k = time.perf_counter()
                    for b in batches:
                        o = model.forward_fixed_k(b, k=kv)
                        ok += int((o["logits"].argmax(-1) == b["targets"]).sum().item())
                    k_res[f"k{kv}"] = {"acc": round(100.0 * ok / n_tot, 2), "ms": round(1000.0 * (time.perf_counter() - t_k), 2)}

                # ACT evaluation (batch_size=16 slices so real early-stopping wall-clock shows!)
                ok_act, st_act = 0, 0.0
                t_a = time.perf_counter()
                for b in batches:
                    o = model.forward_act(b, k_max=32)
                    ok_act += int((o["logits"].argmax(-1) == b["targets"]).sum().item())
                    st_act += o["avg_steps"] * b["targets"].shape[0]
                ms_act = round(1000.0 * (time.perf_counter() - t_a), 2)

                # Zero-param Fixed-Point + Entropy Halting evaluation!
                ok_fp, st_fp = 0, 0.0
                t_f = time.perf_counter()
                for b in batches:
                    o = model.forward_fp_halt(b, k_max=32, eps_delta=0.03, eps_ent=0.15)
                    ok_fp += int((o["logits"].argmax(-1) == b["targets"]).sum().item())
                    st_fp += o["avg_steps"] * b["targets"].shape[0]
                ms_fp = round(1000.0 * (time.perf_counter() - t_f), 2)

                final_eval[reg] = {
                    "k_curve": k_res,
                    "act": {"acc": round(100.0 * ok_act / n_tot, 2), "avg_k": round(st_act / n_tot, 2), "ms": ms_act},
                    "fp_halt": {"acc": round(100.0 * ok_fp / n_tot, 2), "avg_k": round(st_fp / n_tot, 2), "ms": ms_fp},
                    "gain_k16_vs_k1": round(k_res["k16"]["acc"] - k_res["k1"]["acc"], 2),
                    "overthink_k64_vs_k16": round(k_res["k64"]["acc"] - k_res["k16"]["acc"], 2),
                }
            else:
                ok = 0
                t_c = time.perf_counter()
                for b in batches:
                    o = model(b)
                    ok += int((o["logits"].argmax(-1) == b["targets"]).sum().item())
                final_eval[reg] = {
                    "acc": round(100.0 * ok / n_tot, 2),
                    "avg_k": float(args.ctrl_depth),
                    "ms": round(1000.0 * (time.perf_counter() - t_c), 2),
                }

    res = {
        "task": args.task, "model": args.model, "seed": args.seed, "device": str(dev),
        "params": n_params, "state_bytes_n24": model.state_bytes(24),
        "steps": args.steps, "elapsed_s": round(time.time() - t0, 1),
        "final_eval": final_eval,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    out_p = os.path.join(args.out_dir, f"v5c_{args.task}_{args.model}_s{args.seed}.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f">>> SAVED {out_p}", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["shortest_path", "constraint_prop"])
    ap.add_argument("--model", required=True, choices=["cinar_adaptive", "fixed_depth_ctrl"])
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--ctrl_depth", type=int, default=4)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch_size", type=int, default=96)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--ponder_tau", type=float, default=0.015)
    ap.add_argument("--log_every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--out_dir", default="results/v5/v5c_adaptive")
    run_v5c(ap.parse_args())
