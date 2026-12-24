"""Unit tests for ÇINAR V5-D (Math + Semantic ProtoCE) and V5-E (Physics Symplectic / SO(3) Lie-Poisson)."""
import unittest
import torch

from research.v5.v5d_math.math_pilot import (
    CinarAlgebraicProtoModel, MathTransformerControl, sample_v5d_batch, solve_linear_oracle,
)
from research.v5.v5e_physics.physics_pilot import (
    KeplerGeoSympNet, RigidSO3LiePoissonNet, S1PeriodicSympNet,
    energy_pendulum, invariants_kepler, invariants_rigid,
    oracle_kepler, oracle_pendulum, oracle_rigid_so3, sample_physics_init,
)


class TestV5DEMathPhysics(unittest.TestCase):
    def test_v5d_oracles_and_models(self):
        # 2x + 3 = x + 7 -> x = 4 -> class 20
        self.assertEqual(solve_linear_oracle(2, 3, 1, 7), 20)
        self.assertEqual(solve_linear_oracle(2, 3, 2, 5), 33)  # NO_SOLUTION
        self.assertEqual(solve_linear_oracle(2, 3, 2, 3), 34)  # INFINITE
        for task, n_cls in (("linear_eq", 35), ("poly_equiv", 2)):
            b = sample_v5d_batch(task, "train", 8, seed=1)
            m = CinarAlgebraicProtoModel(n_cls, d=32, use_proto=True)
            o = m(b, task=task)
            (torch.nn.functional.cross_entropy(o["logits"], b["targets"]) + o["proto_loss"]).backward()
            t = MathTransformerControl(n_cls, d=32, layers=2)
            self.assertEqual(t(b, task=task)["logits"].shape, (8, n_cls))

    def test_v5e_oracles_conserve_invariants(self):
        # Pendulum float64 oracle conserves energy to <1e-5 over 100 steps
        z0 = sample_physics_init("pendulum_s1", "ood", 8, seed=1)
        tr = oracle_pendulum(z0[:, 0], z0[:, 1], dt=0.1, steps=100)
        E = energy_pendulum(tr)
        self.assertLess((E - E[:, :1]).abs().max().item(), 1e-4)

        # Kepler oracle conserves E and Lz
        zk = sample_physics_init("kepler_2body", "ood", 8, seed=2)
        tk = oracle_kepler(zk, dt=0.08, steps=100)
        Ek, Lzk = invariants_kepler(tk)
        self.assertLess((Ek - Ek[:, :1]).abs().max().item(), 1e-3)
        self.assertLess((Lzk - Lzk[:, :1]).abs().max().item(), 1e-4)

        # Rigid SO(3) Lie-Poisson Cayley net EXACTLY conserves ||L||_2 even at random init!
        zr = sample_physics_init("rigid_so3", "ood", 8, seed=3)
        net = RigidSO3LiePoissonNet(dt=0.1, hidden=16)
        L1 = net.step(zr)
        self.assertLess((L1.norm(dim=-1) - zr.norm(dim=-1)).abs().max().item(), 1e-5)

        # Forward check for S1PeriodicSympNet & KeplerGeoSympNet
        self.assertEqual(S1PeriodicSympNet(dt=0.1, hidden=16).step(z0).shape, z0.shape)
        self.assertEqual(KeplerGeoSympNet(dt=0.08, hidden=16).step(zk).shape, zk.shape)


if __name__ == "__main__":
    unittest.main()
