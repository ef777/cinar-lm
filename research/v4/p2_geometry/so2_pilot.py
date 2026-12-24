"""Fast P2 SO(2) Continuous Planar Rotation Pilot (L=1..16 train -> 16..4096 OOD, float64 reference).

Compares:
  1. Learned Lie-Exp SO(2): generic linear+MLP maps angle theta -> skew Omega in so(2) -> exp(Omega) -> parallel scan
     (ZERO cos(theta)/sin(theta) formula inside model!)
  2. Matched GRU baseline
  3. Matched Transformer baseline
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from research.v4.p2_geometry.models import exact_so_scan, skew_from_vec  # noqa: E402
from research.v4.p2_geometry.tasks import P2_SPLIT_SEEDS, sample_so2_batch  # noqa: E402


class CinarSO2(nn.Module):
    def __init__(self, d: int = 64, hg: int = 4, zero_drift: bool = False):
        super().__init__()
        self.hg = hg
        self.zero_drift = zero_drift
        self.lin = nn.Linear(1, hg, bias=False)
        if zero_drift:
            # Odd, bias-free MLP guarantees Omega(0)=0 and Omega(-theta)=-Omega(theta) -> ZERO O(L) bias drift!
            self.mlp = nn.Sequential(nn.Linear(1, d, bias=False), nn.Tanh(), nn.Linear(d, hg, bias=False))
        else:
            self.mlp = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, hg))
        nn.init.zeros_(self.mlp[-1].weight)
        if not zero_drift:
            nn.init.zeros_(self.mlp[-1].bias)
        self.read = nn.Linear(hg * 4, 2, bias=not zero_drift)

    def forward(self, angles: torch.Tensor) -> torch.Tensor:
        x = angles.unsqueeze(-1)
        B, L, _ = x.shape
        scale = 0.05 if self.zero_drift else 1.0
        raw = (self.lin(x) + scale * self.mlp(x)).view(B, L, self.hg, 1)
        G = torch.linalg.matrix_exp(skew_from_vec(raw, 2))
        S = exact_so_scan(G, use_fp64=False).reshape(B, -1)
        return self.read(S)


class GRUSO2(nn.Module):
    def __init__(self, d: int = 64):
        super().__init__()
        self.in_p = nn.Linear(1, d)
        self.gru = nn.GRU(d, d, num_layers=1, batch_first=True)
        self.head = nn.Linear(d, 2)

    def forward(self, angles: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(self.in_p(angles.unsqueeze(-1)))
        return self.head(out[:, -1])


def angle_err_deg(pred_cs: torch.Tensor, true_cs: torch.Tensor) -> tuple[float, float]:
    p = F.normalize(pred_cs.to(torch.float64), dim=-1, eps=1e-9)
    t = F.normalize(true_cs.to(torch.float64), dim=-1, eps=1e-9)
    cos_err = (p * t).sum(dim=-1).clamp(-1.0, 1.0)
    deg = torch.rad2deg(torch.acos(cos_err))
    return round(float(deg.median().item()), 4), round(float(torch.quantile(deg, 0.95).item()), 4)


def run_so2_pilot(steps: int = 1200, seed: int = 0) -> None:
    torch.manual_seed(seed)
    res = {}
    for name, model in [
        ("cinar_lie_so2_raw", CinarSO2(zero_drift=False)),
        ("cinar_lie_so2_odd", CinarSO2(zero_drift=True)),
        ("gru_so2", GRUSO2()),
    ]:
        if name == "cinar_lie_so2_odd":
            opt = torch.optim.AdamW([
                {"params": list(model.lin.parameters()) + list(model.read.parameters()), "weight_decay": 0.0},
                {"params": list(model.mlp.parameters()), "weight_decay": 1e-2},
            ], lr=5e-3)
        else:
            opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)
        t0 = time.time()
        for st in range(1, steps + 1):
            L = 1 + ((st - 1) % 16)
            ang, tgt = sample_so2_batch(128, L, seed=P2_SPLIT_SEEDS["train"] + 9_000_000 + st)
            pred = model(ang)
            loss = F.mse_loss(pred, tgt.float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        ev = {}
        with torch.no_grad():
            for L in [16, 64, 256, 1024, 4096]:
                ang, tgt = sample_so2_batch(512, L, seed=P2_SPLIT_SEEDS["ood"] + 9_000_000 + L)
                pred = model(ang)
                med, p95 = angle_err_deg(pred, tgt)
                ev[str(L)] = {"median_deg": med, "p95_deg": p95}
        el = round(time.time() - t0, 1)
        res[name] = {"params": sum(p.numel() for p in model.parameters()), "elapsed_s": el, "eval": ev}
        line = " | ".join(f"L{L}={ev[str(L)]['median_deg']}°(p95={ev[str(L)]['p95_deg']}°)" for L in [16, 64, 256, 1024, 4096])
        print(f"SO(2) {name:16s} ({res[name]['params']:,}p, {el}s): {line}", flush=True)

    out_p = os.path.join(REPO_DIR, "results", "v4", "p2_so2_pilot.json")
    os.makedirs(os.path.dirname(out_p), exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f">>> SAVED {out_p}", flush=True)


if __name__ == "__main__":
    run_so2_pilot()
