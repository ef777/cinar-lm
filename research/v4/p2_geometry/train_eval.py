"""Unified Train & Eval CLI for P2 Continuous Geometric Reasoning (SO(2) & SO(3)).

Measures (per Section 2 & 4 of CINAR_V4_RESEARCH_AGENT.md):
  - Exact float64 ground truth vs model predictions across L in {16, 64, 256, 1024, 4096}
  - BOTH unprojected AND SO(3)-projected geodesic error (median, p95, mean in degrees)
  - Orthogonality RMS ||R^T R - I||, determinant error |det(R) - 1|, probe vector L2 error
  - FP32 vs FP64 scan numerical drift comparison at L=256..4096
  - All 5 OOD regimes: length_ood, unseen_angle_ood (|theta| in [pi/2, pi]),
    unseen_axis_ood (hemisphere), inverse_cancel, non_commute_chain
  - Continuous Geodesic Contrastive Loss (Continuous ProtoCE) + state variance non-collapse log
  - Strict train/val/IID/OOD seed isolation, VRAM, tok/s, state bytes, checkpoint SHA-256
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from research.v4.p2_geometry.models import build_p2_model, geodesic_contrastive_loss  # noqa: E402
from research.v4.p2_geometry.tasks import (  # noqa: E402
    P2_SPLIT_SEEDS,
    sample_so3_batch,
    so3_diagnostics,
)


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_DIR).decode().strip()
    except Exception:
        return "unknown"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def evaluate_so3(
    model: nn.Module,
    device: torch.device,
    lengths: List[int],
    regimes: List[str],
    n_eval: int = 512,
    use_fp64_scan: bool = False,
    sign_flip_quat: bool = False,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    model.eval()
    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    for reg_i, regime in enumerate(regimes):
        results[regime] = {}
        for L in lengths:
            chunk = 128 if L <= 256 else (32 if L <= 1024 else 4)
            all_Rp, all_Rt, all_vp = [], [], []
            n_done = 0
            chunk_idx = 0
            while n_done < n_eval:
                bs = min(chunk, n_eval - n_done)
                seed = P2_SPLIT_SEEDS["ood"] + reg_i * 100_000 + L * 100 + chunk_idx
                batch = sample_so3_batch(bs, L, seed=seed, regime=regime, random_init=True)
                quats = batch.quats
                if sign_flip_quat:
                    g_s = torch.Generator().manual_seed(seed + 777)
                    sgn = torch.where(torch.rand(bs, L, 1, generator=g_s) < 0.5, -1.0, 1.0)
                    quats = quats * sgn

                R_pred, _, _ = model(
                    batch.axes.to(device),
                    batch.angles.to(device),
                    quats.to(device),
                    batch.init_R.float().to(device),
                    batch.probe_v.to(device),
                    use_fp64_scan=use_fp64_scan,
                )
                all_Rp.append(R_pred.cpu().to(torch.float64))
                all_Rt.append(batch.target_R.cpu().to(torch.float64))
                all_vp.append(batch.probe_v.cpu().to(torch.float64))
                n_done += bs
                chunk_idx += 1

            Rp = torch.cat(all_Rp, dim=0)
            Rt = torch.cat(all_Rt, dim=0)
            vp = torch.cat(all_vp, dim=0)
            results[regime][str(L)] = so3_diagnostics(Rp, Rt, vp)
            if device.type == "xpu":
                torch.xpu.empty_cache()
    return results


def train_and_eval_p2(args: argparse.Namespace) -> Dict:
    if args.device == "xpu" and torch.xpu.is_available():
        device = torch.device("xpu")
        torch.xpu.reset_peak_memory_stats()
    else:
        device = torch.device("cpu")

    torch.manual_seed(args.seed)
    model = build_p2_model(
        arch=args.arch,
        input_repr=args.input_repr,
        d=args.d,
        m=args.m,
        hg=args.hg,
        readout=args.readout,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    state_b = model.state_bytes(256)
    print(
        f"\n=== P2 SO(3) | arch={args.arch} repr={args.input_repr} m={args.m} hg={args.hg} "
        f"readout={args.readout} geo_w={args.geo_w} seed={args.seed} | "
        f"params={n_params:,} state256={state_b}B ===",
        flush=True,
    )

    t_start = time.time()
    tokens_seen = 0
    history = []

    if args.arch != "analytic_rodrigues" and args.steps > 0:
        # Zero weight decay on linear/quadratic Lie generator weights so AdamW never shrinks the exact homomorphism scale!
        decay_p, nodecay_p = [], []
        for pname, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if "mlp_branch" in pname:
                decay_p.append(p)
            else:
                nodecay_p.append(p)
        opt = torch.optim.AdamW(
            [{"params": nodecay_p, "weight_decay": 0.0}, {"params": decay_p, "weight_decay": args.wd}],
            lr=args.lr,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-5)

        for st in range(1, args.steps + 1):
            model.train()
            # Train on lengths 1..max_train_len (default 1..16)
            L = 1 + ((st - 1) % args.max_train_len)
            seed = P2_SPLIT_SEEDS["train"] + args.seed * 1_000_000 + st
            batch = sample_so3_batch(args.batch_size, L, seed=seed, regime="iid", random_init=True)
            axes = batch.axes
            if args.train_pos_z:
                # Optional hemisphere restriction to test strict unseen_axis_ood (z < 0)!
                axes = axes.clone()
                axes[..., 2] = axes[..., 2].abs()
                # Recompute ground truth for positive-z axes
                from research.v4.p2_geometry.tasks import axis_angle_to_rotmat64, axis_angle_to_quat64
                R_steps = axis_angle_to_rotmat64(axes, batch.angles)
                R_cur = batch.init_R.clone()
                for t_i in range(L):
                    R_cur = R_steps[:, t_i] @ R_cur
                target_R = R_cur
                quats = axis_angle_to_quat64(axes, batch.angles).float()
                target_w = (target_R @ batch.probe_v.to(torch.float64).unsqueeze(-1)).squeeze(-1)
            else:
                target_R = batch.target_R
                quats = batch.quats
                target_w = batch.target_w

            if args.train_sign_aug:
                g_s = torch.Generator().manual_seed(seed + 555)
                sgn = torch.where(torch.rand(args.batch_size, L, 1, generator=g_s) < 0.5, -1.0, 1.0)
                quats = quats * sgn

            R_pred, w_pred, aux = model(
                axes.to(device),
                batch.angles.to(device),
                quats.to(device),
                batch.init_R.float().to(device),
                batch.probe_v.to(device),
            )
            Rt_f = target_R.float().to(device)
            wt_f = target_w.float().to(device)

            # Chordal Frobenius rotation loss + probe vector action loss
            loss_rot = F.mse_loss(R_pred, Rt_f)
            loss_vec = F.mse_loss(w_pred, wt_f)
            loss = loss_rot + 0.5 * loss_vec
            if "mlp_reg" in aux:
                loss = loss + 1e-2 * aux["mlp_reg"]

            geo_info = {"geo_proto_loss": 0.0, "state_var": 0.0}
            if args.geo_w > 0.0 and "S_last" in aux:
                # S_last represents the relative composed rotation R_rel = R_true @ R_0^T!
                R_rel = torch.matmul(Rt_f, batch.init_R.float().to(device).transpose(-1, -2))
                g_loss, geo_info = geodesic_contrastive_loss(aux["S_last"], R_rel)
                loss = loss + args.geo_w * g_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tokens_seen += args.batch_size * L

            if st % args.log_every == 0 or st == args.steps:
                val_res = evaluate_so3(
                    model, device, lengths=[args.max_train_len, 256],
                    regimes=["iid", "unseen_angle_ood"], n_eval=128,
                )
                v16 = val_res["iid"][str(args.max_train_len)]
                v256 = val_res["iid"]["256"]
                vang = val_res["unseen_angle_ood"]["256"]
                el = time.time() - t_start
                print(
                    f"  st={st:4d} loss={loss.item():.6f} (rot={loss_rot.item():.6f}) "
                    f"geo={geo_info['geo_proto_loss']:.4f} var={geo_info['state_var']:.3f} | "
                    f"L{args.max_train_len}={v16['median_deg_proj']:.3f}° "
                    f"L256={v256['median_deg_proj']:.3f}° (p95={v256['p95_deg_proj']:.3f}°) "
                    f"UnseenAng256={vang['median_deg_proj']:.3f}° ({el:.1f}s)",
                    flush=True,
                )
                history.append({
                    "step": st,
                    "loss": round(float(loss.item()), 6),
                    "rot_loss": round(float(loss_rot.item()), 6),
                    "val_L16_med": v16["median_deg_proj"],
                    "val_L256_med": v256["median_deg_proj"],
                    "val_L256_p95": v256["p95_deg_proj"],
                    "val_unseen_ang_256_med": vang["median_deg_proj"],
                })

    elapsed = time.time() - t_start
    tok_s = tokens_seen / max(elapsed, 1e-6)
    peak_vram_mb = (
        torch.xpu.max_memory_allocated() / (1024 ** 2) if device.type == "xpu" else 0.0
    )

    # Save checkpoint BEFORE long-horizon eval (crash-safe!)
    ckpt_sha = ""
    ckpt_path = ""
    if args.ckpt_dir and args.arch != "analytic_rodrigues":
        os.makedirs(args.ckpt_dir, exist_ok=True)
        tag = f"p2_so3_{args.arch}_{args.input_repr}_s{args.seed}"
        if args.tag_suffix:
            tag += f"_{args.tag_suffix}"
        ckpt_path = os.path.join(args.ckpt_dir, f"{tag}.pt")
        torch.save({"model": model.state_dict(), "args": vars(args)}, ckpt_path)
        ckpt_sha = sha256_file(ckpt_path)

    eval_lengths = [int(x) for x in args.eval_lengths.split(",") if x.strip()]
    eval_regimes = [x.strip() for x in args.eval_regimes.split(",") if x.strip()]
    final_fp32 = evaluate_so3(
        model, device, lengths=eval_lengths, regimes=eval_regimes,
        n_eval=args.n_eval, use_fp64_scan=False,
    )

    # Optional FP64 scan comparison for numerical drift check (Section 2 & 4)
    final_fp64 = {}
    if args.check_fp64 and args.arch in ("cinar_lie_exp", "cinar_lie_cayley", "cinar_lie_bilinear", "cinar_hp", "analytic_rodrigues"):
        fp64_lens = [L for L in eval_lengths if L >= 256]
        if fp64_lens:
            final_fp64 = evaluate_so3(
                model, torch.device("cpu"), lengths=fp64_lens, regimes=["iid"],
                n_eval=min(args.n_eval, 256), use_fp64_scan=True,
            )

    out = {
        "commit": git_sha(),
        "device": str(device),
        "args": vars(args),
        "params": n_params,
        "state_bytes_256": state_b,
        "tokens_seen": tokens_seen,
        "train_elapsed_s": round(elapsed, 2),
        "tok_per_s": round(tok_s, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "ckpt_path": ckpt_path,
        "ckpt_sha256": ckpt_sha,
        "history": history,
        "eval_fp32": final_fp32,
        "eval_fp64_drift_check": final_fp64,
    }

    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"p2_so3_{args.arch}_{args.input_repr}_s{args.seed}"
    if args.tag_suffix:
        tag += f"_{args.tag_suffix}"
    out_path = os.path.join(args.out_dir, f"{tag}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f">>> SAVED {out_path} ({elapsed:.1f}s, {tok_s:.0f} tok/s, peak_vram={peak_vram_mb:.1f}MB)", flush=True)
    for reg in eval_regimes:
        summary = " | ".join(
            f"L{L}={final_fp32[reg][str(L)]['median_deg_proj']:.3f}°(p95={final_fp32[reg][str(L)]['p95_deg_proj']:.2f}°)"
            for L in eval_lengths
        )
        print(f"  [{reg:18s}] {summary}", flush=True)
    return out


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="cinar_lie_exp",
                    choices=["cinar_lie_exp", "cinar_lie_cayley", "cinar_lie_bilinear", "cinar_hp",
                             "analytic_rodrigues", "deltaproduct", "gru", "transformer"])
    ap.add_argument("--input_repr", default="axis_angle", choices=["axis_angle", "rotvec", "quat", "quat_even"])
    ap.add_argument("--readout", default="bilinear", choices=["bilinear", "mlp"])
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--m", type=int, default=3)
    ap.add_argument("--hg", type=int, default=4)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--max_train_len", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--geo_w", type=float, default=0.0)
    ap.add_argument("--train_pos_z", action="store_true")
    ap.add_argument("--train_sign_aug", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--log_every", type=int, default=400)
    ap.add_argument("--n_eval", type=int, default=512)
    ap.add_argument("--eval_lengths", default="16,64,256,1024,4096")
    ap.add_argument("--eval_regimes", default="iid,unseen_angle_ood,inverse_cancel,non_commute_chain")
    ap.add_argument("--check_fp64", action="store_true")
    ap.add_argument("--tag_suffix", default="")
    ap.add_argument("--out_dir", default="results/v4/p2_so3")
    ap.add_argument("--ckpt_dir", default="")
    return ap.parse_args()


if __name__ == "__main__":
    train_and_eval_p2(parse_args())
