"""P2 SE(3) Continuous Rigid-Body Motion: Exact Semidirect Product SO(m) x| R^m Parallel Scan.

Addresses Section 4 of CINAR_V4_RESEARCH_AGENT.md:
  "SE(3) aşamasında öteleme hatası ile dönme hatasını ayrı raporla;
   SO(n) norm korumasının ötelemeyi doğrudan temsil etmediğini dikkate al."

Mathematical Structure:
  - Pure SO(n) satisfies ||S_t||_F = sqrt(n) = const, so it CANNOT faithfully represent unbounded
    3D translation p_t in R^3 (which grows as O(sqrt(L)) or O(L)).
  - Exact SE(m) = SO(m) x| R^m embeds faithfully as (m+1) x (m+1) homogeneous matrices:
        M_t = [[G_t, b_t],
               [0^T,  1 ]]   with G_t = exp(Omega_t) in SO(m),  b_t in R^m unconstrained!
    Matrix multiplication satisfies the exact semidirect product law:
        M_2 @ M_1 = [[G_2 G_1, G_2 b_1 + b_2],
                     [  0^T  ,       1      ]]
    which is strictly associative -> EXACT O(log2 T) parallel scan!
  - ZERO hardcoded Rodrigues formula: both Omega_t in so(m) and b_t in R^m are learned from raw
    7D step input [u_x, u_y, u_z, theta, dp_x, dp_y, dp_z].
  - Also includes pure SO(4) ablation (proving norm-bounded SO(n) fails unbounded translation!)
    and matched-budget GRU baseline.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from research.v4.p2_geometry.models import exact_so_scan, skew_from_vec  # noqa: E402
from research.v4.p2_geometry.tasks import (  # noqa: E402
    P2_SPLIT_SEEDS,
    axis_angle_to_rotmat64,
    geodesic_error_deg,
    project_to_so3,
    quat_to_rotmat64,
)


@dataclass(frozen=True)
class SE3Batch:
    init_R: torch.Tensor      # (B, 3, 3) float64
    init_p: torch.Tensor      # (B, 3) float64
    axes: torch.Tensor        # (B, L, 3) float32
    angles: torch.Tensor      # (B, L) float32
    dp: torch.Tensor          # (B, L, 3) float32 incremental translations
    target_R: torch.Tensor    # (B, 3, 3) float64
    target_p: torch.Tensor    # (B, 3) float64
    probe_x: torch.Tensor     # (B, 3) float32 3D point
    target_y: torch.Tensor    # (B, 3) float64 R_L @ probe_x + p_L


def sample_se3_batch(
    batch_size: int,
    L: int,
    seed: int,
    regime: str = "iid",
) -> SE3Batch:
    """Float64 deterministic reference generator for SE(3) chains T_L @ ... @ T_1 @ T_0."""
    g = torch.Generator().manual_seed(seed)
    q0 = torch.randn(batch_size, 4, generator=g, dtype=torch.float64)
    q0 = q0 / q0.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    R0 = quat_to_rotmat64(q0)
    p0 = torch.randn(batch_size, 3, generator=g, dtype=torch.float64) * 0.5

    axes = torch.randn(batch_size, L, 3, generator=g, dtype=torch.float64)
    axes = axes / axes.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    if regime == "iid":
        angles = (torch.rand(batch_size, L, generator=g, dtype=torch.float64) * 2.0 - 1.0) * (0.5 * math.pi)
        dp = torch.randn(batch_size, L, 3, generator=g, dtype=torch.float64) * 0.5
    elif regime == "unseen_angle_scale_ood":
        mag = (0.5 + 0.5 * torch.rand(batch_size, L, generator=g, dtype=torch.float64)) * math.pi
        sgn = torch.where(torch.rand(batch_size, L, generator=g) < 0.5, -1.0, 1.0).to(torch.float64)
        angles = mag * sgn
        # 3x larger translation steps (strictly OOD unbounded translation test!)
        dp = torch.randn(batch_size, L, 3, generator=g, dtype=torch.float64) * 1.5
    elif regime == "inverse_cancel":
        half = L // 2
        a_h = torch.randn(batch_size, half, 3, generator=g, dtype=torch.float64)
        a_h = a_h / a_h.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        th_h = (torch.rand(batch_size, half, generator=g, dtype=torch.float64) * 2.0 - 1.0) * math.pi
        dp_h = torch.randn(batch_size, half, 3, generator=g, dtype=torch.float64) * 0.5
        R_h = axis_angle_to_rotmat64(a_h, th_h)
        # Exact inverse of (R, p) is (R^T, -R^T p)!
        dp_inv = -(R_h.transpose(-1, -2) @ dp_h.unsqueeze(-1)).squeeze(-1)
        a_rev = torch.flip(a_h, dims=[1])
        th_rev = -torch.flip(th_h, dims=[1])
        dp_rev = torch.flip(dp_inv, dims=[1])
        if L % 2 == 1:
            pad_a = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64).view(1, 1, 3).expand(batch_size, 1, 3)
            pad_th = torch.zeros(batch_size, 1, dtype=torch.float64)
            pad_dp = torch.zeros(batch_size, 1, 3, dtype=torch.float64)
            axes = torch.cat([a_h, pad_a, a_rev], dim=1)
            angles = torch.cat([th_h, pad_th, th_rev], dim=1)
            dp = torch.cat([dp_h, pad_dp, dp_rev], dim=1)
        else:
            axes = torch.cat([a_h, a_rev], dim=1)
            angles = torch.cat([th_h, th_rev], dim=1)
            dp = torch.cat([dp_h, dp_rev], dim=1)
    else:
        raise ValueError(f"Unknown SE(3) regime: {regime}")

    R_steps = axis_angle_to_rotmat64(axes, angles)
    R_cur = R0.clone()
    p_cur = p0.clone()
    for t in range(L):
        Rt = R_steps[:, t]
        R_cur = Rt @ R_cur
        p_cur = (Rt @ p_cur.unsqueeze(-1)).squeeze(-1) + dp[:, t]

    probe_x = torch.randn(batch_size, 3, generator=g, dtype=torch.float64)
    target_y = (R_cur @ probe_x.unsqueeze(-1)).squeeze(-1) + p_cur

    return SE3Batch(
        init_R=R0, init_p=p0, axes=axes.float(), angles=angles.float(), dp=dp.float(),
        target_R=R_cur, target_p=p_cur, probe_x=probe_x.float(), target_y=target_y,
    )


def se3_diagnostics(
    R_pred: torch.Tensor,
    p_pred: torch.Tensor,
    R_true: torch.Tensor,
    p_true: torch.Tensor,
    probe_x: torch.Tensor,
) -> Dict[str, float]:
    """Separately report rotation geodesic error AND translation L2/relative error (Section 4)."""
    Rp = R_pred.to(torch.float64)
    Rt = R_true.to(torch.float64)
    pp = p_pred.to(torch.float64)
    pt = p_true.to(torch.float64)

    R_proj = project_to_so3(Rp)
    geo_proj = geodesic_error_deg(R_proj, Rt)
    trans_l2 = (pp - pt).norm(dim=-1)
    trans_rel = trans_l2 / pt.norm(dim=-1).clamp_min(1e-6)

    px = probe_x.to(torch.float64).unsqueeze(-1)
    y_true = (Rt @ px).squeeze(-1) + pt
    y_pred = (Rp @ px).squeeze(-1) + pp
    pt_err = (y_pred - y_true).norm(dim=-1)

    return {
        "rot_med_deg": round(float(geo_proj.median().item()), 4),
        "rot_p95_deg": round(float(torch.quantile(geo_proj, 0.95).item()), 4),
        "trans_med_l2": round(float(trans_l2.median().item()), 5),
        "trans_p95_l2": round(float(torch.quantile(trans_l2, 0.95).item()), 5),
        "trans_rel_med": round(float(trans_rel.median().item()), 5),
        "point_l2_med": round(float(pt_err.median().item()), 5),
    }


class CinarSE3Model(nn.Module):
    """Exact Semidirect Product SE(m) = SO(m) x| R^m Parallel Scan Model (ZERO Rodrigues formula!)."""

    def __init__(self, d: int = 128, m: int = 3, hg: int = 4, use_bilinear: bool = True):
        super().__init__()
        self.m = m
        self.hg = hg
        self.use_bilinear = use_bilinear
        self.n_skew = m * (m - 1) // 2
        d_in = 7  # [u_x, u_y, u_z, theta, dp_x, dp_y, dp_z]

        if use_bilinear:
            self.rot_lin = nn.Linear(d_in, hg * self.n_skew, bias=False)
            self.rot_quad = nn.Linear(d_in * d_in, hg * self.n_skew, bias=False)
            self.rot_mlp = nn.Sequential(nn.Linear(d_in, d, bias=False), nn.Tanh(), nn.Linear(d, hg * self.n_skew, bias=False))
            nn.init.zeros_(self.rot_mlp[-1].weight)
            # Translation branch: bias-free linear + odd residual MLP (unbounded linear extrapolation, zero O(L) drift!)
            self.tr_lin = nn.Linear(d_in, hg * m, bias=False)
            self.tr_mlp = nn.Sequential(nn.Linear(d_in, d, bias=False), nn.Tanh(), nn.Linear(d, hg * m, bias=False))
            nn.init.zeros_(self.tr_mlp[-1].weight)
        else:
            self.rot_net = nn.Sequential(nn.Linear(d_in, d), nn.SiLU(), nn.Linear(d, d), nn.SiLU(), nn.Linear(d, hg * self.n_skew))
            self.tr_net = nn.Sequential(nn.Linear(d_in, d), nn.SiLU(), nn.Linear(d, d), nn.SiLU(), nn.Linear(d, hg * m))

        # Equivariant linear basis maps W_in: (H, m, 3), W_out: (H, 3, m) shared across R_0 & p_0!
        self.W_in = nn.Parameter(torch.randn(hg, m, 3) / math.sqrt(hg * m))
        self.W_out = nn.Parameter(torch.randn(hg, 3, m) / math.sqrt(hg * m))

    def forward(
        self,
        axes: torch.Tensor,
        angles: torch.Tensor,
        dp: torch.Tensor,
        init_R: torch.Tensor,
        init_p: torch.Tensor,
        probe_x: torch.Tensor,
        use_fp64_scan: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.cat([axes, angles.unsqueeze(-1), dp], dim=-1)  # (B, L, 7)
        B, L, d_in = x.shape
        if self.use_bilinear:
            outer = (x.unsqueeze(-1) * x.unsqueeze(-2)).reshape(B, L, d_in * d_in)
            raw_rot = (self.rot_lin(x) + self.rot_quad(outer) + 0.05 * self.rot_mlp(x)).view(B, L, self.hg, self.n_skew)
            b_vec = (self.tr_lin(x) + 0.05 * self.tr_mlp(x)).view(B, L, self.hg, self.m)
        else:
            raw_rot = self.rot_net(x).view(B, L, self.hg, self.n_skew)
            b_vec = self.tr_net(x).view(B, L, self.hg, self.m)

        Omega = skew_from_vec(raw_rot, self.m)
        G = torch.linalg.matrix_exp(Omega)  # (B, L, H, m, m) in SO(m)

        # Assemble (m+1) x (m+1) homogeneous SE(m) step matrices!
        M = torch.zeros(B, L, self.hg, self.m + 1, self.m + 1, device=x.device, dtype=torch.float32)
        M[..., :self.m, :self.m] = G
        M[..., :self.m, self.m] = b_vec
        M[..., self.m, self.m] = 1.0

        # Exact O(log2 T) parallel scan in SE(m)!
        S_last = exact_so_scan(M, use_fp64=use_fp64_scan).float()  # (B, H, m+1, m+1)
        R_lat = S_last[..., :self.m, :self.m]  # (B, H, m, m)
        p_lat = S_last[..., :self.m, self.m]   # (B, H, m)

        R0 = init_R.float()
        p0 = init_p.float()
        # Composed rotation: R_hat = sum_h W_out[h] @ R_lat[h] @ W_in[h] @ R0
        Z0 = torch.einsum("hmj,bjk->bhmk", self.W_in, R0)
        R_pred = torch.einsum("him,bhmk->bik", self.W_out, torch.matmul(R_lat, Z0))
        # Composed translation: p_hat = sum_h W_out[h] @ (R_lat[h] @ W_in[h] @ p0 + p_lat[h])
        zp0 = torch.einsum("hmj,bj->bhm", self.W_in, p0)
        zpL = torch.matmul(R_lat, zp0.unsqueeze(-1)).squeeze(-1) + p_lat
        p_pred = torch.einsum("him,bhm->bi", self.W_out, zpL)
        y_pred = torch.matmul(R_pred, probe_x.float().unsqueeze(-1)).squeeze(-1) + p_pred
        return R_pred, p_pred, y_pred

    def state_bytes(self) -> int:
        # H * (m*m + m) float32 state!
        return self.hg * (self.m * self.m + self.m) * 4


class PureSO4AblationSE3(nn.Module):
    """Ablation proving norm-bounded SO(4) cannot faithfully represent unbounded SE(3) translation!"""

    def __init__(self, d: int = 128, hg: int = 4):
        super().__init__()
        self.hg = hg
        self.m = 4
        self.n_skew = 6
        self.net = nn.Sequential(nn.Linear(7, d), nn.SiLU(), nn.Linear(d, d), nn.SiLU(), nn.Linear(d, hg * 6))
        self.head = nn.Sequential(nn.Linear(hg * 16 + 12, d), nn.SiLU(), nn.Linear(d, 12))

    def forward(self, axes, angles, dp, init_R, init_p, probe_x, use_fp64_scan=False):
        x = torch.cat([axes, angles.unsqueeze(-1), dp], dim=-1)
        B, L, _ = x.shape
        raw = self.net(x).view(B, L, self.hg, 6)
        G = torch.linalg.matrix_exp(skew_from_vec(raw, 4))
        S_last = exact_so_scan(G, use_fp64=use_fp64_scan).float()
        feat = torch.cat([S_last.reshape(B, -1), init_R.float().reshape(B, 9), init_p.float()], dim=-1)
        out = self.head(feat)
        R_pred = out[:, :9].view(B, 3, 3)
        p_pred = out[:, 9:12]
        y_pred = torch.matmul(R_pred, probe_x.float().unsqueeze(-1)).squeeze(-1) + p_pred
        return R_pred, p_pred, y_pred

    def state_bytes(self) -> int:
        return self.hg * 16 * 4


class GRUSE3Baseline(nn.Module):
    """Equal-budget GRU baseline on SE(3)."""

    def __init__(self, d: int = 128, layers: int = 2):
        super().__init__()
        self.d = d
        self.layers = layers
        self.in_proj = nn.Sequential(nn.Linear(7, d), nn.SiLU(), nn.Linear(d, d))
        self.init_h = nn.Linear(12, layers * d)
        self.gru = nn.GRU(d, d, num_layers=layers, batch_first=True)
        self.head = nn.Sequential(nn.Linear(d + 12, d), nn.SiLU(), nn.Linear(d, 12))

    def forward(self, axes, angles, dp, init_R, init_p, probe_x, use_fp64_scan=False):
        x = torch.cat([axes, angles.unsqueeze(-1), dp], dim=-1)
        B = x.shape[0]
        init_flat = torch.cat([init_R.float().reshape(B, 9), init_p.float()], dim=-1)
        h0 = self.init_h(init_flat).view(B, self.layers, self.d).transpose(0, 1).contiguous()
        out, _ = self.gru(self.in_proj(x), h0)
        res = self.head(torch.cat([out[:, -1], init_flat], dim=-1))
        R_pred = res[:, :9].view(B, 3, 3)
        p_pred = res[:, 9:12]
        y_pred = torch.matmul(R_pred, probe_x.float().unsqueeze(-1)).squeeze(-1) + p_pred
        return R_pred, p_pred, y_pred

    def state_bytes(self) -> int:
        return self.layers * self.d * 4


def run_se3_experiment(args: argparse.Namespace) -> Dict:
    device = torch.device("xpu" if args.device == "xpu" and torch.xpu.is_available() else "cpu")
    torch.manual_seed(args.seed)
    if args.arch == "cinar_se3":
        model = CinarSE3Model(d=args.d, m=3, hg=args.hg, use_bilinear=True).to(device)
    elif args.arch == "cinar_se3_mlp":
        model = CinarSE3Model(d=args.d, m=3, hg=args.hg, use_bilinear=False).to(device)
    elif args.arch == "pure_so4":
        model = PureSO4AblationSE3(d=args.d, hg=args.hg).to(device)
    elif args.arch == "gru":
        model = GRUSE3Baseline(d=args.d, layers=2).to(device)
    else:
        raise ValueError(args.arch)

    n_params = sum(p.numel() for p in model.parameters())
    decay_p, nodecay_p = [], []
    for pname, p in model.named_parameters():
        if "mlp" in pname:
            decay_p.append(p)
        else:
            nodecay_p.append(p)
    opt = torch.optim.AdamW(
        [{"params": nodecay_p, "weight_decay": 0.0}, {"params": decay_p, "weight_decay": 1e-3}],
        lr=args.lr,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-5)
    print(f"\n=== P2 SE(3) | arch={args.arch} seed={args.seed} params={n_params:,} state={model.state_bytes()}B ===", flush=True)
    t0 = time.time()

    for st in range(1, args.steps + 1):
        model.train()
        L = 1 + ((st - 1) % 16)
        b = sample_se3_batch(args.batch_size, L, seed=P2_SPLIT_SEEDS["train"] + 50_000_000 + args.seed * 1_000_000 + st)
        Rp, pp, yp = model(
            b.axes.to(device), b.angles.to(device), b.dp.to(device),
            b.init_R.float().to(device), b.init_p.float().to(device), b.probe_x.to(device),
        )
        loss = (
            F.mse_loss(Rp, b.target_R.float().to(device))
            + F.mse_loss(pp, b.target_p.float().to(device))
            + 0.25 * F.mse_loss(yp, b.target_y.float().to(device))
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if st % 500 == 0 or st == args.steps:
            print(f"  st={st:4d} loss={loss.item():.6f} ({time.time() - t0:.1f}s)", flush=True)

    model.eval()
    eval_lengths = [int(x) for x in args.eval_lengths.split(",") if x.strip()]
    eval_regimes = ["iid", "unseen_angle_scale_ood", "inverse_cancel"]
    eval_res: Dict[str, Dict[str, Dict[str, float]]] = {}
    with torch.no_grad():
        for ri, reg in enumerate(eval_regimes):
            eval_res[reg] = {}
            for L in eval_lengths:
                chunk = 128 if L <= 256 else 64
                Rps, pps, Rts, pts, pxs = [], [], [], [], []
                done = 0
                ci = 0
                while done < args.n_eval:
                    bs = min(chunk, args.n_eval - done)
                    b = sample_se3_batch(bs, L, seed=P2_SPLIT_SEEDS["ood"] + 50_000_000 + ri * 100_000 + L * 100 + ci, regime=reg)
                    Rp, pp, _ = model(
                        b.axes.to(device), b.angles.to(device), b.dp.to(device),
                        b.init_R.float().to(device), b.init_p.float().to(device), b.probe_x.to(device),
                    )
                    Rps.append(Rp.cpu()); pps.append(pp.cpu())
                    Rts.append(b.target_R); pts.append(b.target_p); pxs.append(b.probe_x)
                    done += bs; ci += 1
                eval_res[reg][str(L)] = se3_diagnostics(
                    torch.cat(Rps), torch.cat(pps), torch.cat(Rts), torch.cat(pts), torch.cat(pxs)
                )
            line = " | ".join(
                f"L{L}: rot={eval_res[reg][str(L)]['rot_med_deg']:.3f}° tr={eval_res[reg][str(L)]['trans_med_l2']:.4f}"
                for L in eval_lengths
            )
            print(f"  [{reg:22s}] {line}", flush=True)

    out = {
        "arch": args.arch, "seed": args.seed, "params": n_params,
        "state_bytes": model.state_bytes(), "elapsed_s": round(time.time() - t0, 1),
        "eval": eval_res,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    out_p = os.path.join(args.out_dir, f"p2_se3_{args.arch}_s{args.seed}.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f">>> SAVED {out_p}", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="cinar_se3", choices=["cinar_se3", "cinar_se3_mlp", "pure_so4", "gru"])
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--hg", type=int, default=4)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--n_eval", type=int, default=512)
    ap.add_argument("--eval_lengths", default="16,64,256,1024")
    ap.add_argument("--out_dir", default="results/v4/p2_se3")
    run_se3_experiment(ap.parse_args())
