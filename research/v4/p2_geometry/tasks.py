"""Deterministic Float64 Reference Solvers & Dataset Generators for P2: SO(2) & SO(3).

Protocol (Section 4 of CINAR_V4_RESEARCH_AGENT.md):
  - Reference ground truth computed strictly in float64 (double precision) matrix/quaternion composition.
  - Supports both:
      * SO(2): planar rotation angles theta_t -> R(sum theta_t) in SO(2)
      * SO(3): axis-angle (u_t, theta_t) or unit quaternion q_t (handling q ~ -q double cover!)
  - Composes a random initial orientation R_0 with L rotations:
      R_L = R(g_L) @ ... @ R(g_1) @ R_0
    and ALSO evaluates action on fresh unseen probe vectors v_probe: w_true = R_L @ v_probe.
  - Strict OOD test regimes:
      * length_ood        : L in {16, 64, 256, 1024, 4096} (trained on L in 1..16)
      * unseen_angle_ood  : train angles |theta| in [0.1, pi/2], OOD test |theta| in [pi/2, pi]
      * unseen_axis_ood   : train axes in positive octant / hemisphere, OOD test opposite hemisphere
      * inverse_cancel    : random prefix followed by exact inverse suffix (must return to R_0!)
      * non_commute_chain : high-non-commutativity alternating orthogonal-axis rotations
  - Exact geodesic rotation error in degrees:
      err_deg = rad2deg(arccos(clamp((tr(R_pred^T R_true) - 1) / 2, -1, 1)))
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import torch

P2_SPLIT_SEEDS = {
    "train": 10_000_000,
    "val": 20_000_000,
    "iid": 30_000_000,
    "ood": 40_000_000,
}


# ---------------------------------------------------------------------------
# 1. Independent Float64 Reference Geometry (Rodrigues, Quaternions, Geodesic)
# ---------------------------------------------------------------------------

def axis_angle_to_rotmat64(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Exact float64 Rodrigues formula: axis (..., 3) unit, angle (...,) rad -> R (..., 3, 3)."""
    u = axis.to(torch.float64)
    u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    th = angle.to(torch.float64)
    c = torch.cos(th)[..., None, None]
    s = torch.sin(th)[..., None, None]
    ux, uy, uz = u[..., 0], u[..., 1], u[..., 2]
    z = torch.zeros_like(ux)
    K = torch.stack([
        torch.stack([z, -uz, uy], dim=-1),
        torch.stack([uz, z, -ux], dim=-1),
        torch.stack([-uy, ux, z], dim=-1),
    ], dim=-2)
    I = torch.eye(3, dtype=torch.float64, device=u.device).expand_as(K)
    return I + s * K + (1.0 - c) * (K @ K)


def axis_angle_to_quat64(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Exact float64 unit quaternion (w, x, y, z) with canonical sign w >= 0."""
    u = axis.to(torch.float64)
    u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    half = 0.5 * angle.to(torch.float64)
    w = torch.cos(half).unsqueeze(-1)
    xyz = u * torch.sin(half).unsqueeze(-1)
    q = torch.cat([w, xyz], dim=-1)
    # Canonicalize double cover (q ~ -q) so w >= 0
    sign = torch.where(q[..., :1] < 0, -1.0, 1.0)
    return q * sign


def quat_mul64(q2: torch.Tensor, q1: torch.Tensor) -> torch.Tensor:
    """Hamilton product q2 * q1 in float64 corresponding to R(q2) @ R(q1)."""
    w2, x2, y2, z2 = q2.unbind(-1)
    w1, x1, y1, z1 = q1.unbind(-1)
    return torch.stack([
        w2 * w1 - x2 * x1 - y2 * y1 - z2 * z1,
        w2 * x1 + x2 * w1 + y2 * z1 - z2 * y1,
        w2 * y1 - x2 * z1 + y2 * w1 + z2 * x1,
        w2 * z1 + x2 * y1 - y2 * x1 + z2 * w1,
    ], dim=-1)


def quat_to_rotmat64(q: torch.Tensor) -> torch.Tensor:
    """Exact float64 unit quaternion (w, x, y, z) -> R (..., 3, 3) in SO(3)."""
    q = q.to(torch.float64)
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], dim=-1),
        torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], dim=-1),
        torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], dim=-1),
    ], dim=-2)


def project_to_so3(M: torch.Tensor) -> torch.Tensor:
    """Nearest SO(3) projection via SVD (Procrustes) for fair projected vs unprojected reporting."""
    U, _, Vh = torch.linalg.svd(M.to(torch.float64))
    R = U @ Vh
    det = torch.linalg.det(R)
    fix = torch.ones((*R.shape[:-2], 3), dtype=torch.float64, device=M.device)
    fix[..., -1] = torch.where(det < 0, -1.0, 1.0)
    return (U * fix.unsqueeze(-2)) @ Vh


def geodesic_error_deg(R_pred: torch.Tensor, R_true: torch.Tensor) -> torch.Tensor:
    """Exact geodesic angle error on SO(3) in degrees."""
    rel = R_pred.to(torch.float64).transpose(-1, -2) @ R_true.to(torch.float64)
    tr = rel.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    cos_th = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.acos(cos_th))


def so3_diagnostics(R_pred: torch.Tensor, R_true: torch.Tensor, v_probe: torch.Tensor | None = None) -> Dict[str, float]:
    """Report BOTH unprojected & SO(3)-projected errors, orthogonality, det, and probe vector error."""
    Rp = R_pred.to(torch.float64)
    Rt = R_true.to(torch.float64)
    I3 = torch.eye(3, dtype=torch.float64, device=Rp.device)
    ortho_err = float((Rp.transpose(-1, -2) @ Rp - I3).pow(2).mean(dim=(-1, -2)).sqrt().mean().item())
    det_err = float((torch.linalg.det(Rp) - 1.0).abs().mean().item())

    R_proj = project_to_so3(Rp)
    geo_proj = geodesic_error_deg(R_proj, Rt)
    geo_raw = geodesic_error_deg(Rp, Rt)

    out = {
        "median_deg_proj": round(float(geo_proj.median().item()), 4),
        "p95_deg_proj": round(float(torch.quantile(geo_proj, 0.95).item()), 4),
        "mean_deg_proj": round(float(geo_proj.mean().item()), 4),
        "median_deg_raw": round(float(geo_raw.median().item()), 4),
        "ortho_rms": round(ortho_err, 6),
        "det_err": round(det_err, 6),
    }
    if v_probe is not None:
        vp = v_probe.to(torch.float64).unsqueeze(-1)
        w_true = (Rt @ vp).squeeze(-1)
        w_pred = (Rp @ vp).squeeze(-1)
        out["vec_l2_raw"] = round(float((w_pred - w_true).norm(dim=-1).mean().item()), 6)
        w_proj = (R_proj @ vp).squeeze(-1)
        out["vec_l2_proj"] = round(float((w_proj - w_true).norm(dim=-1).mean().item()), 6)
    return out


# ---------------------------------------------------------------------------
# 2. Seed-Isolated SO(2) & SO(3) Dataset Generators
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SO3Batch:
    init_R: torch.Tensor        # (B, 3, 3) float32
    axes: torch.Tensor          # (B, L, 3) float32 unit axes
    angles: torch.Tensor        # (B, L) float32 radians
    quats: torch.Tensor         # (B, L, 4) float32 canonical unit quaternions
    target_R: torch.Tensor      # (B, 3, 3) float64 exact ground truth
    probe_v: torch.Tensor       # (B, 3) float32 unit test vector
    target_w: torch.Tensor      # (B, 3) float64 exact R_L @ probe_v


def sample_so3_batch(
    batch_size: int,
    L: int,
    seed: int,
    regime: str = "iid",
    random_init: bool = True,
) -> SO3Batch:
    """Generate seed-isolated SO(3) rotation composition chains with float64 ground truth."""
    g = torch.Generator().manual_seed(seed)

    # Initial orientation R_0
    if random_init:
        q0 = torch.randn(batch_size, 4, generator=g, dtype=torch.float64)
        q0 = q0 / q0.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        R0 = quat_to_rotmat64(q0)
    else:
        R0 = torch.eye(3, dtype=torch.float64).unsqueeze(0).expand(batch_size, 3, 3).clone()

    # Sample axes & angles per regime
    axes = torch.randn(batch_size, L, 3, generator=g, dtype=torch.float64)
    axes = axes / axes.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    if regime == "iid":
        angles = (torch.rand(batch_size, L, generator=g, dtype=torch.float64) * 2.0 - 1.0) * (0.5 * math.pi)
    elif regime == "unseen_angle_ood":
        # Angles strictly in [pi/2, pi] with random sign (completely disjoint from |theta| <= pi/2!)
        mag = (0.5 + 0.5 * torch.rand(batch_size, L, generator=g, dtype=torch.float64)) * math.pi
        sgn = torch.where(torch.rand(batch_size, L, generator=g) < 0.5, -1.0, 1.0).to(torch.float64)
        angles = mag * sgn
    elif regime == "unseen_axis_ood":
        # Force z < 0 hemisphere (train on z >= 0 if evaluating hemisphere transfer)
        axes[..., 2] = -axes[..., 2].abs()
        angles = (torch.rand(batch_size, L, generator=g, dtype=torch.float64) * 2.0 - 1.0) * math.pi
    elif regime == "inverse_cancel":
        half = L // 2
        a_h = torch.randn(batch_size, half, 3, generator=g, dtype=torch.float64)
        a_h = a_h / a_h.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        th_h = (torch.rand(batch_size, half, generator=g, dtype=torch.float64) * 2.0 - 1.0) * math.pi
        a_rev = torch.flip(a_h, dims=[1])
        th_rev = -torch.flip(th_h, dims=[1])
        if L % 2 == 1:
            pad_a = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64).view(1, 1, 3).expand(batch_size, 1, 3)
            pad_th = torch.zeros(batch_size, 1, dtype=torch.float64)
            axes = torch.cat([a_h, pad_a, a_rev], dim=1)
            angles = torch.cat([th_h, pad_th, th_rev], dim=1)
        else:
            axes = torch.cat([a_h, a_rev], dim=1)
            angles = torch.cat([th_h, th_rev], dim=1)
    elif regime == "non_commute_chain":
        # Alternating near-orthogonal X/Y/Z axes with large angles (~90 deg)
        base_axes = torch.eye(3, dtype=torch.float64)
        idx = torch.arange(L) % 3
        axes = base_axes[idx].unsqueeze(0).expand(batch_size, L, 3) + 0.1 * torch.randn(batch_size, L, 3, generator=g, dtype=torch.float64)
        axes = axes / axes.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        angles = (torch.rand(batch_size, L, generator=g, dtype=torch.float64) * 0.6 + 0.4) * (0.5 * math.pi)
    else:
        raise ValueError(f"Unknown SO(3) regime: {regime}")

    # Exact float64 composition R_L = R(g_L) @ ... @ R(g_1) @ R_0
    R_steps = axis_angle_to_rotmat64(axes, angles)
    R_cur = R0.clone()
    for t in range(L):
        R_cur = R_steps[:, t] @ R_cur

    quats = axis_angle_to_quat64(axes, angles)
    probe_v = torch.randn(batch_size, 3, generator=g, dtype=torch.float64)
    probe_v = probe_v / probe_v.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    target_w = (R_cur @ probe_v.unsqueeze(-1)).squeeze(-1)

    return SO3Batch(
        init_R=R0,
        axes=axes.float(),
        angles=angles.float(),
        quats=quats.float(),
        target_R=R_cur,
        probe_v=probe_v.float(),
        target_w=target_w,
    )


def sample_so2_batch(batch_size: int, L: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Float64 SO(2) pilot: returns (angles: (B, L) float32, target_sincos: (B, 2) float64)."""
    g = torch.Generator().manual_seed(seed)
    angles = (torch.rand(batch_size, L, generator=g, dtype=torch.float64) * 2.0 - 1.0) * math.pi
    total = angles.sum(dim=-1)
    tgt = torch.stack([torch.cos(total), torch.sin(total)], dim=-1)
    return angles.float(), tgt
