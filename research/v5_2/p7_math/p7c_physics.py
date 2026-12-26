r"""P7c — Fizik: parametreli sarkaç / Kepler / katı cisim; yeni başlangıç koşulları VE yeni fizik parametreleri; eşit bütçeli
geo (V5-E yapısal önselleri) / geo_dim (+ birim-analizi önseli) / plain (simplektik, geometrisiz; katı cisimde Cayley'siz Lie-Poisson) /
hnn (Hamiltonian NN, RK4) / mlp (artık). Float64 oracle YALNIZ veri üretimi ve değerlendirme içindir; modeller çıkarımda oracle kullanmaz.

Parametreler (modellere girdi olarak verilir):
  sarkaç  H = p²/2 − κ cos q          κ (birim T⁻²)       eğitim [0.5, 1.5]   ood_par [2.0, 3.0]
  Kepler  H = |p|²/2 − μ/|q|          μ (birim L³T⁻²)     eğitim [0.8, 1.2]   ood_par [1.6, 2.0]
  katı    dL/dt = L × I⁻¹L, I=(1,a,3)  a (BOYUTSUZ oran)   eğitim [1.5, 2.5]   ood_par [1.1, 1.4] ∪ [2.6, 2.9]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Dict

import torch
import torch.nn as nn

SYSTEMS = ("pendulum", "kepler", "rigid")
REGIMES = ("iid", "ood_ic", "ood_par")
DT = {"pendulum": 0.1, "kepler": 0.08, "rigid": 0.1}
DIM = {"pendulum": 2, "kepler": 4, "rigid": 3}
SUB = {"pendulum": 20, "kepler": 25, "rigid": 20}
TRAIN_SEED, VAL_SEED, TEST_SEED = 7_900_000, 7_910_000, 7_920_000
HORIZONS = (100, 500, 2000)
FLOOR = 1e-6
TARGET_PARAMS = 4800


# ----------------------------------------------------------------------------- oracles (float64)
def oracle(system: str, z0: torch.Tensor, lam: torch.Tensor, steps: int) -> torch.Tensor:
    z = z0.double().clone()
    lm = lam.double().view(-1, 1)
    dt = DT[system]
    h = dt / SUB[system]
    out = [z.clone()]
    if system == "pendulum":
        q, p = z[:, :1], z[:, 1:]
        for _ in range(steps):
            for _ in range(SUB[system]):
                p = p - 0.5 * h * lm * torch.sin(q)
                q = q + h * p
                p = p - 0.5 * h * lm * torch.sin(q)
            out.append(torch.cat([q, p], -1))
    elif system == "kepler":
        q, p = z[:, :2], z[:, 2:]
        for _ in range(steps):
            for _ in range(SUB[system]):
                r3 = (q.pow(2).sum(-1, keepdim=True) + 1e-12).pow(1.5)
                p = p - 0.5 * h * lm * q / r3
                q = q + h * p
                r3 = (q.pow(2).sum(-1, keepdim=True) + 1e-12).pow(1.5)
                p = p - 0.5 * h * lm * q / r3
            out.append(torch.cat([q, p], -1))
    else:
        inv_i = torch.cat([torch.ones_like(lm), 1.0 / lm, torch.full_like(lm, 1.0 / 3.0)], -1)
        L = z

        def rhs(v):
            return torch.linalg.cross(v, v * inv_i, dim=-1)
        for _ in range(steps):
            for _ in range(SUB[system]):
                k1 = rhs(L)
                k2 = rhs(L + 0.5 * h * k1)
                k3 = rhs(L + 0.5 * h * k2)
                k4 = rhs(L + h * k3)
                L = L + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            out.append(L)
    return torch.stack(out, 1)


def invariants(system: str, z: torch.Tensor, lam: torch.Tensor):
    """(enerji, momentum-benzeri değişmez). z (B, T, d) float64 önerilir; lam (B,)."""
    lm = lam.view(-1, *([1] * (z.dim() - 1))).to(z.dtype)[..., 0]
    if system == "pendulum":
        return 0.5 * z[..., 1] ** 2 - lm * torch.cos(z[..., 0]), None
    if system == "kepler":
        q, p = z[..., :2], z[..., 2:]
        r = (q.pow(2).sum(-1) + 1e-12).sqrt()
        return 0.5 * p.pow(2).sum(-1) - lm / r, q[..., 0] * p[..., 1] - q[..., 1] * p[..., 0]
    inv_i = torch.stack([torch.ones_like(lm), 1.0 / lm, torch.full_like(lm, 1.0 / 3.0)], -1)
    return 0.5 * (z * z * inv_i).sum(-1), z.norm(dim=-1)


def sample(system: str, regime: str, n: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    u = lambda *s: torch.rand(*s, generator=g)  # noqa: E731
    if system == "pendulum":
        lo, hi = (2.0, 3.0) if regime == "ood_par" else (0.5, 1.5)
        lam = lo + (hi - lo) * u(n)
        if regime == "train":
            q, p = u(n) * 2.4 - 1.2, u(n) * 2.0 - 1.0
        elif regime == "ood_ic":
            q = u(n) * 2 * math.pi - math.pi
            p = (u(n) * 1.2 + 1.8) * (torch.randint(0, 2, (n,), generator=g).float() * 2 - 1)
        else:
            q, p = u(n) * 2.0 - 1.0, u(n) * 1.6 - 0.8
        return torch.stack([q, p], -1), lam
    if system == "kepler":
        lo, hi = (1.6, 2.0) if regime == "ood_par" else (0.8, 1.2)
        lam = lo + (hi - lo) * u(n)
        e = 0.40 + 0.25 * u(n) if regime == "ood_ic" else 0.25 * u(n)
        ang = u(n) * 2 * math.pi
        rp = 1.0 - e
        vp = (lam * (1.0 + e) / (1.0 - e)).sqrt()
        return torch.stack([rp * torch.cos(ang), rp * torch.sin(ang), -vp * torch.sin(ang), vp * torch.cos(ang)], -1), lam
    if regime == "ood_par":
        side = torch.randint(0, 2, (n,), generator=g).float()
        lam = side * (1.1 + 0.3 * u(n)) + (1 - side) * (2.6 + 0.3 * u(n))
    else:
        lam = 1.5 + u(n)
    scale = 1.8 if regime == "ood_ic" else 1.0
    L = torch.randn(n, 3, generator=g)
    L = L / L.norm(dim=-1, keepdim=True).clamp_min(1e-6) * scale * (0.7 + 0.6 * u(n, 1))
    return L, lam


# ----------------------------------------------------------------------------- models
def mlp(i, h, o, depth=2):
    layers, d = [], i
    for _ in range(depth):
        layers += [nn.Linear(d, h), nn.Tanh()]
        d = h
    return nn.Sequential(*layers, nn.Linear(d, o))


def s1feat(q):
    return torch.cat([torch.sin(q), torch.cos(q), torch.sin(2 * q), torch.cos(2 * q), torch.sin(3 * q), torch.cos(3 * q)], -1)


class GeoPendulum(nn.Module):
    """V5-E S¹-SympNet; dim=True: birim analizi (κ ~ T⁻²): p̃ = p/√κ, dt̃ = dt·√κ, ağlar κ görmez."""

    def __init__(self, h, dim_prior=False):
        super().__init__()
        self.dim_prior = dim_prior
        self.force = mlp(6 + (0 if dim_prior else 1), h, 1)
        self.vel = mlp(1, h, 1, depth=1)

    def step(self, z, lam):
        q, p = z[:, :1], z[:, 1:]
        lm = lam.view(-1, 1)
        if self.dim_prior:
            s = lm.sqrt()
            dt, p = DT["pendulum"] * s, p / s
            F = lambda qq: self.force(s1feat(qq))  # noqa: E731
        else:
            dt = DT["pendulum"]
            F = lambda qq: self.force(torch.cat([s1feat(qq), lm], -1))  # noqa: E731
        p = p + 0.5 * dt * F(q)
        q = q + dt * self.vel(p)
        p = p + 0.5 * dt * F(q)
        if self.dim_prior:
            p = p * s
        return torch.cat([q, p], -1)


class GeoKepler(nn.Module):
    """V5-E merkezi kuvvetli simplektik adım (ΔLz = 0 yapısal); dim=True: s = μ^(1/3) ile q̃ = q/s, p̃ = p/s."""

    def __init__(self, h, dim_prior=False):
        super().__init__()
        self.dim_prior = dim_prior
        self.rad = mlp(3 + (0 if dim_prior else 1), h, 1)
        self.kin = nn.Parameter(torch.tensor(1.0))

    def _force(self, q, lm):
        r2 = q.pow(2).sum(-1, keepdim=True) + 1e-6
        r = r2.sqrt()
        f = [1.0 / r, 1.0 / r2, r] + ([] if self.dim_prior else [lm])
        return self.rad(torch.cat(f, -1)) * (q / r)

    def step(self, z, lam):
        lm = lam.view(-1, 1)
        q, p = z[:, :2], z[:, 2:]
        if self.dim_prior:
            s = lm.pow(1.0 / 3.0)
            q, p = q / s, p / s
        dt = DT["kepler"]
        p = p + 0.5 * dt * self._force(q, lm)
        q = q + dt * self.kin * p
        p = p + 0.5 * dt * self._force(q, lm)
        if self.dim_prior:
            q, p = q * s, p * s
        return torch.cat([q, p], -1)


class GeoRigid(nn.Module):
    """V5-E SO(3) Lie-Poisson Cayley (|L| tam korunur); cayley=False → aynı orta-nokta, açık Euler (ablasyon)."""

    def __init__(self, h, cayley=True):
        super().__init__()
        self.cayley = cayley
        self.omega = mlp(4, h, 3)

    def _rot(self, L, w):
        a = -0.5 * DT["rigid"] * w
        a2 = (a * a).sum(-1, keepdim=True)
        axv = torch.linalg.cross(a, L, dim=-1)
        return L + (2.0 / (1.0 + a2)) * (axv + torch.linalg.cross(a, axv, dim=-1))

    def step(self, L, lam):
        lm = lam.view(-1, 1)
        w = lambda v: self.omega(torch.cat([v, lm], -1))  # noqa: E731
        if self.cayley:
            return self._rot(L, w(self._rot(L, 0.5 * w(L))))
        dt = DT["rigid"]
        Lm = L + 0.5 * dt * torch.linalg.cross(L, w(L), dim=-1)
        return L + dt * torch.linalg.cross(Lm, w(Lm), dim=-1)


class PlainSymp(nn.Module):
    """Geometrisiz ayrılabilir simplektik adım (V5-E PlainSympNet + λ)."""

    def __init__(self, d, h):
        super().__init__()
        self.half = d // 2
        self.f = mlp(self.half + 1, h, self.half)
        self.g = mlp(self.half + 1, h, self.half, depth=1)
        self.dt = None

    def step(self, z, lam):
        lm = lam.view(-1, 1)
        q, p = z[:, :self.half], z[:, self.half:]
        p = p + 0.5 * self.dt * self.f(torch.cat([q, lm], -1))
        q = q + self.dt * self.g(torch.cat([p, lm], -1))
        p = p + 0.5 * self.dt * self.f(torch.cat([q, lm], -1))
        return torch.cat([q, p], -1)


class HNN(nn.Module):
    """Hamiltonian NN: H_θ(z, λ); kanonik J∇H (sarkaç/Kepler) veya Lie-Poisson L × ∇H (katı cisim); tek RK4 adımı."""

    def __init__(self, d, h, lie_poisson=False):
        super().__init__()
        self.H = mlp(d + 1, h, 1)
        self.lp = lie_poisson
        self.d = d
        self.dt = None

    def field(self, z, lm):
        with torch.enable_grad():
            zz = z if z.requires_grad else z.detach().requires_grad_(True)
            H = self.H(torch.cat([zz, lm], -1)).sum()
            g = torch.autograd.grad(H, zz, create_graph=self.training)[0]
        if self.lp:
            return torch.linalg.cross(z, g, dim=-1)
        k = self.d // 2
        return torch.cat([g[:, k:], -g[:, :k]], -1)

    def step(self, z, lam):
        lm = lam.view(-1, 1)
        dt = self.dt
        k1 = self.field(z, lm)
        k2 = self.field(z + 0.5 * dt * k1, lm)
        k3 = self.field(z + 0.5 * dt * k2, lm)
        k4 = self.field(z + dt * k3, lm)
        out = z + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        return out if self.training else out.detach()


class HNNDim(nn.Module):
    """Ek 1: HNN + birim analizi önseli (geo_dim ile aynı boyutsuzlaştırma); H_θ λ'yı GÖRMEZ."""

    def __init__(self, system, h):
        super().__init__()
        self.system = system
        self.H = mlp(DIM[system], h, 1)
        self.dt = DT[system]

    def field(self, z):
        with torch.enable_grad():
            zz = z if z.requires_grad else z.detach().requires_grad_(True)
            g = torch.autograd.grad(self.H(zz).sum(), zz, create_graph=self.training)[0]
        k = z.shape[-1] // 2
        return torch.cat([g[:, k:], -g[:, :k]], -1)

    def step(self, z, lam):
        lm = lam.view(-1, 1)
        if self.system == "pendulum":
            s = lm.sqrt()
            zt, dt = torch.cat([z[:, :1], z[:, 1:] / s], -1), self.dt * s
        else:
            s = lm.pow(1.0 / 3.0)
            zt, dt = z / s, self.dt
        k1 = self.field(zt)
        k2 = self.field(zt + 0.5 * dt * k1)
        k3 = self.field(zt + 0.5 * dt * k2)
        k4 = self.field(zt + dt * k3)
        zt = zt + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        out = torch.cat([zt[:, :1], zt[:, 1:] * s], -1) if self.system == "pendulum" else zt * s
        return out if self.training else out.detach()


class ResMLP(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.net = mlp(d + 1, h, d)
        self.dt = None

    def step(self, z, lam):
        return z + self.dt * self.net(torch.cat([z, lam.view(-1, 1)], -1))


ARMS = ("geo", "geo_dim", "plain", "hnn", "mlp", "hnn_dim")


def build(system: str, arm: str, h: int) -> nn.Module:
    d = DIM[system]
    if arm in ("geo", "geo_dim"):
        if system == "pendulum":
            m = GeoPendulum(h, dim_prior=arm == "geo_dim")
        elif system == "kepler":
            m = GeoKepler(h, dim_prior=arm == "geo_dim")
        else:
            assert arm == "geo", "katı cisimde a boyutsuz: birim önseli tanımsız"
            m = GeoRigid(h, cayley=True)
    elif arm == "plain":
        m = GeoRigid(h, cayley=False) if system == "rigid" else PlainSymp(d, h)
    elif arm == "hnn":
        m = HNN(d, h, lie_poisson=system == "rigid")
    elif arm == "hnn_dim":
        assert system != "rigid", "katı cisimde a boyutsuz: birim önseli tanımsız"
        m = HNNDim(system, h)
    else:
        m = ResMLP(d, h)
    if hasattr(m, "dt"):
        m.dt = DT[system]
    return m


def nparams(m):
    return sum(p.numel() for p in m.parameters())


def pick_hidden(system: str, arm: str) -> int:
    return min(range(8, 200), key=lambda h: abs(nparams(build(system, arm, h)) - TARGET_PARAMS))


def rollout(m, z0, lam, steps):
    zs, z = [z0], z0
    for _ in range(steps):
        z = m.step(z, lam)
        zs.append(z)
    return torch.stack(zs, 1)


# ----------------------------------------------------------------------------- eval
def err_series(system, pr, gt):
    if system == "pendulum":
        e = (torch.sin(pr[..., 0]) - torch.sin(gt[..., 0])) ** 2 + (torch.cos(pr[..., 0]) - torch.cos(gt[..., 0])) ** 2 \
            + (pr[..., 1] - gt[..., 1]) ** 2
    else:
        e = (pr - gt).pow(2).sum(-1)
    return e


def evaluate(system, m, z0, lam, gt):
    T = gt.shape[1] - 1
    m.eval()
    t0 = time.time()
    with torch.no_grad():
        pr = rollout(m, z0, lam, T).double()
    wall = time.time() - t0
    bad = ~torch.isfinite(pr).all(-1) | (pr.abs().amax(-1) > 1e3)  # (B, T+1)
    pr = torch.nan_to_num(pr, nan=1e3, posinf=1e3, neginf=-1e3).clamp(-1e3, 1e3)
    e = err_series(system, pr, gt).clamp_max(1e6)
    E_p, M_p = invariants(system, pr, lam.double())
    E_g, M_g = invariants(system, gt, lam.double())
    out = {"wall_s_rollout": round(wall, 3), "us_per_step_per_traj": round(1e6 * wall / (T * z0.shape[0]), 3)}
    for H in HORIZONS:
        if H > T:
            continue
        per = e[:, 1:H + 1].mean(1)
        dE = (E_p[:, :H + 1] - E_p[:, :1]).abs().mean(1).clamp_max(1e6)
        dEg = (E_g[:, :H + 1] - E_g[:, :1]).abs().mean(1)
        r = {"err": float(per.mean()), "err_med": float(per.median()), "err_final": float(e[:, H].mean()),
             "dE": float(dE.mean()), "dE_med": float(dE.median()), "dE_oracle": float(dEg.mean()),
             "blow": float(bad[:, :H + 1].any(1).float().mean() * 100)}
        if M_p is not None:
            dM = (M_p[:, :H + 1] - M_p[:, :1]).abs().mean(1).clamp_max(1e6)
            r["dM"] = float(dM.mean())
            r["dM_oracle"] = float((M_g[:, :H + 1] - M_g[:, :1]).abs().mean(1).mean())
        out[f"h{H}"] = r
    return out


def cache_path(cache_dir, system, split, regime, n, T):
    return os.path.join(cache_dir, f"p7c_gt_{system}_{split}_{regime}_n{n}_T{T}.pt")


def get_gt(cache_dir, system, split, regime, n, T):
    p = cache_path(cache_dir, system, split, regime, n, T)
    if os.path.exists(p):
        return torch.load(p)
    base = TEST_SEED if split == "test" else VAL_SEED
    z0, lam = sample(system, regime, n, base + REGIMES.index(regime))
    gt = oracle(system, z0, lam, T)
    tmp = p + f".tmp{os.getpid()}"
    torch.save({"z0": z0, "lam": lam, "gt": gt}, tmp)
    os.replace(tmp, p)
    return {"z0": z0, "lam": lam, "gt": gt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, choices=SYSTEMS)
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--B", type=int, default=128)
    ap.add_argument("--n_train", type=int, default=2048)
    ap.add_argument("--roll", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--n_eval", type=int, default=128)
    ap.add_argument("--T_eval", type=int, default=2000)
    ap.add_argument("--n_val", type=int, default=64)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out_dir", default="results/v5_2/p7_math")
    ap.add_argument("--cache_dir", default=r"E:\cinar_cikti\v5_2\p7")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    os.makedirs(a.cache_dir, exist_ok=True)
    h = pick_hidden(a.system, a.arm)
    m = build(a.system, a.arm, h)
    name = f"p7c_{a.system}_{a.arm}{a.tag}_s{a.seed}"
    print(f"=== {name} hidden={h} params={nparams(m)}", flush=True)
    z0, lam = sample(a.system, "train", a.n_train, TRAIN_SEED + a.seed)
    tr = oracle(a.system, z0, lam, a.roll).float()
    lam = lam.float()
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps, eta_min=a.lr * 0.02)
    gen = torch.Generator().manual_seed(a.seed)
    t0 = time.time()
    val = get_gt(a.cache_dir, a.system, "val", "iid", a.n_val, 100)
    for st in range(1, a.steps + 1):
        m.train()
        idx = torch.randint(0, a.n_train, (a.B,), generator=gen)
        b, bl = tr[idx], lam[idx]
        pr = rollout(m, b[:, 0], bl, a.roll)
        loss = (pr - b).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sch.step()
        if st % 300 == 0 or st == a.steps:
            ev = evaluate(a.system, m, val["z0"].float(), val["lam"].float(), val["gt"])
            print(f"  st={st:5d} ({time.time() - t0:6.1f}s) loss={loss.item():.3e} VAL iid h100 err={ev['h100']['err']:.4e} "
                  f"dE={ev['h100']['dE']:.3e}", flush=True)
    train_s = time.time() - t0
    res = {}
    for reg in REGIMES:
        g = get_gt(a.cache_dir, a.system, "test", reg, a.n_eval, a.T_eval)
        res[reg] = evaluate(a.system, m, g["z0"].float(), g["lam"].float(), g["gt"])
        print(f"  TEST {reg}: " + " ".join(f"h{H} err={res[reg][f'h{H}']['err']:.3e} dE={res[reg][f'h{H}']['dE']:.3e} "
                                          f"blow={res[reg][f'h{H}']['blow']:.1f}" for H in HORIZONS if f'h{H}' in res[reg]), flush=True)
    out = {"name": name, "system": a.system, "arm": a.arm, "seed": a.seed, "hidden": h, "params": nparams(m),
           "state_bytes": DIM[a.system] * 4, "steps": a.steps, "B": a.B, "n_train": a.n_train, "roll": a.roll,
           "train_s": round(train_s, 1), "test": res, "floor": FLOOR, "args": vars(a)}
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    os.makedirs(r"E:\cinar_cikti\v5_2\p7", exist_ok=True)
    torch.save(m.state_dict(), os.path.join(r"E:\cinar_cikti\v5_2\p7", name + ".pt"))
    print("SAVED", name, flush=True)


if __name__ == "__main__":
    main()
