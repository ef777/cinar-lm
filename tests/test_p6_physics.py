"""Unit tests for P6 Physics Nonlinear Pendulum Reference & Symplectic Models."""
import os
import sys
import unittest

import torch

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from research.v4.p6_physics.pendulum_symplectic import (  # noqa: E402
    CinarSympNet,
    DirectMLPRollout,
    HNN_RK4,
    PureSO2OrthoRollout,
    pendulum_energy64,
    rollout_pendulum_reference64,
)


class TestP6Physics(unittest.TestCase):
    def test_reference_energy_conservation_float64(self):
        q0 = torch.tensor([1.5, 2.5, -2.1], dtype=torch.float64)
        p0 = torch.tensor([0.5, -0.3, 1.2], dtype=torch.float64)
        E0 = pendulum_energy64(q0, p0)
        qs, ps = rollout_pendulum_reference64(q0, p0, dt=0.05, n_steps=200)
        E_all = pendulum_energy64(qs, ps)
        max_drift = (E_all - E0.unsqueeze(1)).abs().max().item()
        self.assertLess(max_drift, 1e-5)

    def test_all_physics_models_step_and_backward(self):
        q = torch.tensor([0.5, -1.0], dtype=torch.float32)
        p = torch.tensor([0.2, 0.8], dtype=torch.float32)
        for m in [CinarSympNet(d=16), HNN_RK4(d=16), PureSO2OrthoRollout(d=16), DirectMLPRollout(d=16)]:
            qn, pn = m.step(q, p, dt=0.05)
            (qn.pow(2).sum() + pn.pow(2).sum()).backward()


if __name__ == "__main__":
    unittest.main()
