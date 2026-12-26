import sys
import unittest

import torch

sys.path.insert(0, ".")
from research.v5_2.p7_math import p7c_physics as P  # noqa: E402
from research.v5.v5e_physics import physics_pilot as V  # noqa: E402


class TestP7c(unittest.TestCase):
    def test_oracles_match_v5e_at_unit_params(self):
        z, _ = P.sample("pendulum", "iid", 4, 1)
        self.assertEqual((P.oracle("pendulum", z, torch.ones(4), 10).float() - V.oracle_pendulum(z[:, 0], z[:, 1], 0.1, 10)).abs().max().item(), 0.0)
        z, _ = P.sample("kepler", "iid", 4, 1)
        self.assertEqual((P.oracle("kepler", z, torch.ones(4), 10).float() - V.oracle_kepler(z, 0.08, 10)).abs().max().item(), 0.0)
        z, _ = P.sample("rigid", "iid", 4, 1)
        self.assertEqual((P.oracle("rigid", z, torch.full((4,), 2.0), 10).float() - V.oracle_rigid_so3(z, 0.1, 10)).abs().max().item(), 0.0)

    def test_structural_invariants(self):
        torch.manual_seed(0)
        m = P.build("kepler", "geo", 16)
        z0, lam = P.sample("kepler", "iid", 8, 2)
        with torch.no_grad():
            z = P.rollout(m.double(), z0.double(), lam.double(), 50)
        _, Lz = P.invariants("kepler", z, lam.double())
        self.assertLess((Lz - Lz[:, :1]).abs().max().item(), 1e-9)
        r = P.build("rigid", "geo", 16).double()
        L0, a = P.sample("rigid", "iid", 8, 3)
        with torch.no_grad():
            Ls = P.rollout(r, L0.double(), a.double(), 50)
        self.assertLess((Ls.norm(dim=-1) - Ls[:, :1].norm(dim=-1)).abs().max().item(), 1e-9)

    def test_dim_prior_is_parameter_free(self):
        # geo_dim (sarkaç): ağ κ görmez; κ ölçeklemesi = zaman ölçeklemesi → aynı ağ, iki κ için tutarlı
        m = P.build("pendulum", "geo_dim", 16).double()
        self.assertEqual(m.force[0].in_features, 6)
        k = P.build("kepler", "geo_dim", 16)
        self.assertEqual(k.rad[0].in_features, 3)

    def test_equal_budget(self):
        ps = [P.nparams(P.build(s, a, P.pick_hidden(s, a))) for s in P.SYSTEMS for a in P.ARMS if not (s == "rigid" and a in ("geo_dim", "hnn_dim"))]
        self.assertLess(max(ps) / min(ps), 1.05)


if __name__ == "__main__":
    unittest.main()
