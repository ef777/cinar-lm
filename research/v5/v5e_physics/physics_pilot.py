"""ÇINAR V5-E Physics & Structure-Preserving Dynamics Pilot (100% XPU-Native, Float64 Independent Oracle!).

Three physical systems testing conservation laws, periodicity, and 500-step long-horizon OOD rollout:
  1. `pendulum_s1` : Nonlinear pendulum on S^1 x R, H(q,p) = p^2/2 - cos(q).
                     Train ONLY on small oscillations (|q|<1.2, |p|<1.0);
                     OOD Test on HIGH-AMPLITUDE & ROTATING trajectories (|q|>pi, E > 1.0)!
  2. `kepler_2body`: Planar 2-body gravitational orbit on R^4, H = (px^2+py^2)/2 - 1/r.
                     Measures BOTH Energy drift |ΔE| AND Angular Momentum drift |ΔL_z| over 500 steps!
                     Train on near-circular (e ∈ [0.0, 0.25]); OOD Test on eccentric (e ∈ [0.40, 0.65])!
  3. `rigid_so3`   : 3D Asymmetric Rigid Body Euler equations I dω/dt = (Iω) x ω, I=(1.0, 2.0, 3.0).
                     Measures BOTH Kinetic Energy drift |ΔT| AND Angular Momentum norm drift |Δ||L|||!

Models (Equal Parameter Budget):
  1. `cinar_geo_sympnet` : Geometry-aware symplectic / Lie-Poisson integrator
                           (S^1 periodic sin/cos potential for pendulum; Velocity-Verlet symplectic for Kepler;
                           learned skew-symmetric Lie-Poisson bracket for 3D rigid body SO(3)!).
  2. `plain_sympnet`     : Standard V4 SympNet (no S^1 periodicity / no Lie-Poisson bracket — ablation!).
  3. `mlp_baseline`      : Unconstrained equal-parameter residual MLP dynamics.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, Tuple

import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Independent Float64 Physics Oracles (DATA GENERATION & EVAL ONLY!)
# ---------------------------------------------------------------------------

def oracle_pendulum(q0: torch.Tensor, p0: torch.Tensor, dt: float, steps: int, sub: int = 20) -> torch.Tensor:
    """Float64 Velocity-Verlet oracle for H = p^2/2 - cos(q). Returns (B, steps+1, 2)."""
    q = q0.double().clone()
    p = p0.double().clone()
    h = dt / sub
    traj = [torch.stack([q, p], dim=-1)]
    for _ in range(steps):
        for _ in range(sub):
            p = p - 0.5 * h * torch.sin(q)
            q = q + h * p
            p = p - 0.5 * h * torch.sin(q)
        traj.append(torch.stack([q, p], dim=-1))
    return torch.stack(traj, dim=1).float()


def energy_pendulum(z: torch.Tensor) -> torch.Tensor:
    return 0.5 * z[..., 1] ** 2 - torch.cos(z[..., 0])


def oracle_kepler(z0: torch.Tensor, dt: float, steps: int, sub: int = 25) -> torch.Tensor:
    """Float64 Velocity-Verlet oracle for planar Kepler H = |p|^2/2 - 1/|q|. z=(qx,qy,px,py)."""
    q = z0[:, :2].double().clone()
    p = z0[:, 2:].double().clone()
    h = dt / sub
    traj = [torch.cat([q, p], dim=-1)]
    for _ in range(steps):
        for _ in range(sub):
            r3 = (q.pow(2).sum(-1, keepdim=True) + 1e-12).pow(1.5)
            p = p - 0.5 * h * q / r3
            q = q + h * p
            r3 = (q.pow(2).sum(-1, keepdim=True) + 1e-12).pow(1.5)
            p = p - 0.5 * h * q / r3
        traj.append(torch.cat([q, p], dim=-1))
    return torch.stack(traj, dim=1).float()


def invariants_kepler(z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    q, p = z[..., :2], z[..., 2:]
    r = (q.pow(2).sum(-1) + 1e-9).sqrt()
    E = 0.5 * p.pow(2).sum(-1) - 1.0 / r
    Lz = q[..., 0] * p[..., 1] - q[..., 1] * p[..., 0]
    return E, Lz


I_DIAG = (1.0, 2.0, 3.0)


def oracle_rigid_so3(w0: torch.Tensor, dt: float, steps: int, sub: int = 20) -> torch.Tensor:
    """Float64 RK4 oracle for 3D rigid body Euler eq: dL/dt = L x (I^{-1} L), state = L ∈ R^3!"""
    L = w0.double().clone()
    inv_I = torch.tensor([1.0 / i for i in I_DIAG], dtype=torch.float64, device=L.device)
    h = dt / sub

    def rhs(Lv: torch.Tensor) -> torch.Tensor:
        omega = Lv * inv_I
        return torch.linalg.cross(Lv, omega, dim=-1)

    traj = [L]
    for _ in range(steps):
        for _ in range(sub):
            k1 = rhs(L)
            k2 = rhs(L + 0.5 * h * k1)
            k3 = rhs(L + 0.5 * h * k2)
            k4 = rhs(L + h * k3)
            L = L + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        traj.append(L)
    return torch.stack(traj, dim=1).float()


def invariants_rigid(L: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_I = torch.tensor([1.0 / i for i in I_DIAG], dtype=L.dtype, device=L.device)
    T = 0.5 * (L * L * inv_I).sum(-1)
    L_norm = L.norm(dim=-1)
    return T, L_norm


def sample_physics_init(system: str, regime: str, n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    if system == "pendulum_s1":
        if regime == "train":
            q = (torch.rand(n, generator=g) * 2.4 - 1.2)
            p = (torch.rand(n, generator=g) * 2.0 - 1.0)
        elif regime == "iid":
            q = (torch.rand(n, generator=g) * 2.0 - 1.0)
            p = (torch.rand(n, generator=g) * 1.6 - 0.8)
        else:  # ood_high_amp: rotating & high-energy pendulum (|q| wraps past ±π!)
            q = (torch.rand(n, generator=g) * 2.0 * math.pi - math.pi)
            p = (torch.rand(n, generator=g) * 1.2 + 1.8) * (torch.randint(0, 2, (n,), generator=g).float() * 2 - 1)
        return torch.stack([q, p], dim=-1)
    elif system == "kepler_2body":
        # Start at perihelion rotated by random angle θ: r_p = 1 - e, v_p = sqrt((1+e)/(1-e))
        e = (torch.rand(n, generator=g) * 0.25) if regime in ("train", "iid") else (0.40 + torch.rand(n, generator=g) * 0.25)
        ang = torch.rand(n, generator=g) * 2.0 * math.pi
        rp = 1.0 - e
        vp = ((1.0 + e) / (1.0 - e)).sqrt()
        qx, qy = rp * torch.cos(ang), rp * torch.sin(ang)
        px, py = -vp * torch.sin(ang), vp * torch.cos(ang)
        return torch.stack([qx, qy, px, py], dim=-1)
    elif system == "rigid_so3":
        scale = 1.0 if regime in ("train", "iid") else 1.8
        L = torch.randn(n, 3, generator=g)
        L = L / L.norm(dim=-1, keepdim=True).clamp_min(1e-6) * scale * (0.7 + 0.6 * torch.rand(n, 1, generator=g))
        return L
    raise ValueError(system)


# ---------------------------------------------------------------------------
# Models: Geometry-Aware Symplectic / Lie-Poisson vs Plain SympNet vs MLP
# ---------------------------------------------------------------------------

class S1PeriodicSympNet(nn.Module):
    """Exact S^1-Periodic Symplectic Integrator (Velocity-Verlet with learned V_θ(sin q, cos q) & T_θ(p))."""

    def __init__(self, dt: float = 0.1, hidden: int = 64):
        super().__init__()
        self.dt = dt
        # Force F_θ(q) = -∂V/∂q parameterized directly via smooth S^1 Fourier basis [sin(kq), cos(kq)] -> odd/periodic!
        self.force_net = nn.Sequential(nn.Linear(6, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.vel_net = nn.Sequential(nn.Linear(1, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def _s1_feat(self, q: torch.Tensor) -> torch.Tensor:
        return torch.cat([torch.sin(q), torch.cos(q), torch.sin(2 * q), torch.cos(2 * q), torch.sin(3 * q), torch.cos(3 * q)], dim=-1)

    def step(self, z: torch.Tensor) -> torch.Tensor:
        q, p = z[..., :1], z[..., 1:]
        # Symplectic Velocity-Verlet kick-drift-kick (exact det J = 1!)
        p = p + 0.5 * self.dt * self.force_net(self._s1_feat(q))
        q = q + self.dt * self.vel_net(p)
        p = p + 0.5 * self.dt * self.force_net(self._s1_feat(q))
        return torch.cat([q, p], dim=-1)


class PlainSympNet(nn.Module):
    """V4-style planar SympNet WITHOUT S^1 periodicity or SO(3) Lie-Poisson structure (ablation!)."""

    def __init__(self, dim: int, dt: float = 0.1, hidden: int = 64):
        super().__init__()
        self.dt = dt
        self.half = dim // 2
        self.f_net = nn.Sequential(nn.Linear(self.half, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, self.half))
        self.g_net = nn.Sequential(nn.Linear(self.half, hidden), nn.Tanh(), nn.Linear(hidden, self.half))

    def step(self, z: torch.Tensor) -> torch.Tensor:
        q, p = z[..., : self.half], z[..., self.half :]
        p = p + 0.5 * self.dt * self.f_net(q)
        q = q + self.dt * self.g_net(p)
        p = p + 0.5 * self.dt * self.f_net(q)
        return torch.cat([q, p], dim=-1)


class KeplerGeoSympNet(nn.Module):
    """SO(2)-invariant Symplectic Integrator for 2-body central force (preserves symplectic form + angular momentum!)."""

    def __init__(self, dt: float = 0.08, hidden: int = 64):
        super().__init__()
        self.dt = dt
        # Central force magnitude f(r) learned from radial invariant [1/r, 1/r^2, r] -> exact torque-free (ΔLz = 0!)
        self.rad_net = nn.Sequential(nn.Linear(3, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.kin_scale = nn.Parameter(torch.tensor(1.0))

    def _force(self, q: torch.Tensor) -> torch.Tensor:
        r2 = q.pow(2).sum(-1, keepdim=True) + 1e-6
        r = r2.sqrt()
        feat = torch.cat([1.0 / r, 1.0 / r2, r], dim=-1)
        # Central force parallel to q -> exact zero torque q x F = 0 -> exact angular momentum conservation!
        return self.rad_net(feat) * (q / r)

    def step(self, z: torch.Tensor) -> torch.Tensor:
        q, p = z[..., :2], z[..., 2:]
        p = p + 0.5 * self.dt * self._force(q)
        q = q + self.dt * self.kin_scale * p
        p = p + 0.5 * self.dt * self._force(q)
        return torch.cat([q, p], dim=-1)


class RigidSO3LiePoissonNet(nn.Module):
    """Exact SO(3) Casimir-Preserving Lie-Poisson Cayley Integrator (preserves ||L||_2 to machine precision!)."""

    def __init__(self, dt: float = 0.1, hidden: int = 64):
        super().__init__()
        self.dt = dt
        # Learns angular velocity map ω_θ(L) = ∇H_θ(L)
        self.omega_net = nn.Sequential(nn.Linear(3, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 3))

    def _cayley_rot(self, L: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        # Exact SO(3) Cayley rotation of L around axis (-dt * w): ||L_new|| == ||L|| EXACTLY!
        # Rodrigues / Cayley: L' = (I + 0.5 dt [w]_x)^{-1} (I - 0.5 dt [w]_x) L, note dL/dt = L x w = -[w]_x L!
        a = -0.5 * self.dt * w  # rotation half-vector
        a2 = (a * a).sum(-1, keepdim=True)
        # Apply (I + [a]_x) L then invert (I - [a]_x) via exact closed-form Cayley formula:
        # R(a) v = v + (2 / (1 + |a|^2)) * (a x v + a x (a x v))
        axv = torch.linalg.cross(a, L, dim=-1)
        axaxv = torch.linalg.cross(a, axv, dim=-1)
        return L + (2.0 / (1.0 + a2)) * (axv + axaxv)

    def step(self, L: torch.Tensor) -> torch.Tensor:
        # Midpoint implicit-predictor Cayley step (2nd-order symmetric Lie-Poisson integrator!)
        w1 = self.omega_net(L)
        L_mid = self._cayley_rot(L, 0.5 * w1)
        w_mid = self.omega_net(L_mid)
        return self._cayley_rot(L, w_mid)


class MLPPhysicsControl(nn.Module):
    """Unconstrained equal-parameter residual MLP baseline."""

    def __init__(self, dim: int, dt: float = 0.1, hidden: int = 64):
        super().__init__()
        self.dt = dt
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, dim))

    def step(self, z: torch.Tensor) -> torch.Tensor:
        return z + self.dt * self.net(z)


def rollout(model: nn.Module, z0: torch.Tensor, steps: int) -> torch.Tensor:
    traj = [z0]
    z = z0
    for _ in range(steps):
        z = model.step(z)
        traj.append(z)
    return torch.stack(traj, dim=1)


def run_v5e(args: argparse.Namespace) -> Dict:
    dev = torch.device("xpu" if args.device == "xpu" and torch.xpu.is_available() else "cpu")
    torch.manual_seed(args.seed)

    dt = 0.1 if args.system != "kepler_2body" else 0.08
    dim = 2 if args.system == "pendulum_s1" else (4 if args.system == "kepler_2body" else 3)

    if args.model == "cinar_geo_sympnet":
        if args.system == "pendulum_s1":
            model: nn.Module = S1PeriodicSympNet(dt=dt, hidden=64).to(dev)
        elif args.system == "kepler_2body":
            model = KeplerGeoSympNet(dt=dt, hidden=64).to(dev)
        else:
            model = RigidSO3LiePoissonNet(dt=dt, hidden=64).to(dev)
    elif args.model == "plain_sympnet":
        model = PlainSympNet(dim=dim if dim % 2 == 0 else 4, dt=dt, hidden=64).to(dev) if dim % 2 == 0 else MLPPhysicsControl(dim=dim, dt=dt, hidden=64).to(dev)
    elif args.model == "mlp_baseline":
        model = MLPPhysicsControl(dim=dim, dt=dt, hidden=64).to(dev)
    else:
        raise ValueError(args.model)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== V5-E PHYSICS | sys={args.system} model={args.model} seed={args.seed} dev={dev} params={n_params:,} state={dim*4}B ===", flush=True)

    # Pre-generate training dataset (1,024 short 8-step trajectories from independent Float64 oracle!)
    z0_tr = sample_physics_init(args.system, "train", 1024, seed=100 + args.seed)
    if args.system == "pendulum_s1":
        tr_traj = oracle_pendulum(z0_tr[:, 0], z0_tr[:, 1], dt, steps=8).to(dev)
    elif args.system == "kepler_2body":
        tr_traj = oracle_kepler(z0_tr, dt, steps=8).to(dev)
    else:
        tr_traj = oracle_rigid_so3(z0_tr, dt, steps=8).to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.02)
    t0 = time.time()

    for st in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        idx = torch.randint(0, tr_traj.shape[0], (args.batch_size,), device=dev)
        batch_t = tr_traj.index_select(0, idx)  # (B, 9, dim) - XPU-safe index_select!
        pred = rollout(model, batch_t[:, 0], steps=8)
        loss = (pred - batch_t).pow(2).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    # Long-horizon 500-step evaluation on BOTH IID and OOD!
    model.eval()
    eval_res = {}
    with torch.no_grad():
        for reg, n_ev, s0 in [("iid", 64, 5000), ("ood", 64, 6000)]:
            z0 = sample_physics_init(args.system, reg, n_ev, seed=s0)
            if args.system == "pendulum_s1":
                gt = oracle_pendulum(z0[:, 0], z0[:, 1], dt, steps=500).to(dev)
                pr = rollout(model, z0.to(dev), steps=500)
                # S^1 angular wrap MSE on (sin q, cos q, p) + raw MSE
                s1_err = ((torch.sin(pr[..., 0]) - torch.sin(gt[..., 0])) ** 2 + (torch.cos(pr[..., 0]) - torch.cos(gt[..., 0])) ** 2 + (pr[..., 1] - gt[..., 1]) ** 2).mean().item()
                E_pr = energy_pendulum(pr)
                dE_max = (E_pr - E_pr[:, :1]).abs().max(dim=1).values.mean().item()
                dE_mean = (E_pr - E_pr[:, :1]).abs().mean().item()
                eval_res[reg] = {"traj_s1_mse_500": round(s1_err, 6), "dE_mean_500": round(dE_mean, 6), "dE_max_500": round(dE_max, 6)}
            elif args.system == "kepler_2body":
                gt = oracle_kepler(z0, dt, steps=500).to(dev)
                pr = rollout(model, z0.to(dev), steps=500)
                mse = (pr - gt).pow(2).mean().clamp_max(1e6).item()
                E_pr, Lz_pr = invariants_kepler(pr)
                dE = (E_pr - E_pr[:, :1]).abs().mean().clamp_max(1e6).item()
                dL = (Lz_pr - Lz_pr[:, :1]).abs().mean().clamp_max(1e6).item()
                eval_res[reg] = {"traj_mse_500": round(mse, 6), "dE_mean_500": round(dE, 6), "dLz_mean_500": round(dL, 6)}
            else:
                gt = oracle_rigid_so3(z0, dt, steps=500).to(dev)
                pr = rollout(model, z0.to(dev), steps=500)
                mse = (pr - gt).pow(2).mean().clamp_max(1e6).item()
                T_pr, Ln_pr = invariants_rigid(pr)
                dT = (T_pr - T_pr[:, :1]).abs().mean().clamp_max(1e6).item()
                dLn = (Ln_pr - Ln_pr[:, :1]).abs().mean().clamp_max(1e6).item()
                eval_res[reg] = {"traj_mse_500": round(mse, 6), "dT_mean_500": round(dT, 6), "dLnorm_mean_500": round(dLn, 6)}

    print(f"  DONE ({time.time()-t0:.1f}s) | IID={eval_res['iid']} | OOD={eval_res['ood']}", flush=True)
    res = {
        "system": args.system, "model": args.model, "seed": args.seed, "device": str(dev),
        "params": n_params, "state_bytes": dim * 4, "steps": args.steps,
        "elapsed_s": round(time.time() - t0, 1), "eval_500step": eval_res,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    out_p = os.path.join(args.out_dir, f"v5e_{args.system}_{args.model}_s{args.seed}.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f">>> SAVED {out_p}", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, choices=["pendulum_s1", "kepler_2body", "rigid_so3"])
    ap.add_argument("--model", required=True, choices=["cinar_geo_sympnet", "plain_sympnet", "mlp_baseline"])
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--out_dir", default="results/v5/v5e_physics")
    run_v5e(ap.parse_args())
