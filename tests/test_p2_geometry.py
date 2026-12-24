"""Unit tests for P2 SO(2)/SO(3) float64 reference solvers, quaternion equivalence, and inverse cancellation."""
import math
import unittest

import torch

from research.v4.p2_geometry.tasks import (
    axis_angle_to_quat64,
    axis_angle_to_rotmat64,
    geodesic_error_deg,
    quat_mul64,
    quat_to_rotmat64,
    sample_so2_batch,
    sample_so3_batch,
    so3_diagnostics,
)


class P2GeometryTests(unittest.TestCase):
    def test_rodrigues_matches_quaternion_composition_float64(self):
        b = sample_so3_batch(batch_size=16, L=32, seed=42, regime="iid", random_init=False)
        q_cur = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64).expand(16, 4).clone()
        for t in range(32):
            qt = axis_angle_to_quat64(b.axes[:, t], b.angles[:, t])
            q_cur = quat_mul64(qt, q_cur)
        R_q = quat_to_rotmat64(q_cur)
        err = geodesic_error_deg(R_q, b.target_R)
        self.assertLess(err.max().item(), 1e-4)

    def test_inverse_cancel_returns_exact_init_orientation(self):
        b = sample_so3_batch(batch_size=32, L=64, seed=77, regime="inverse_cancel", random_init=True)
        err = geodesic_error_deg(b.target_R, b.init_R.double())
        self.assertLess(err.max().item(), 1e-4)

    def test_so3_diagnostics_and_so2_pilot(self):
        b = sample_so3_batch(batch_size=16, L=16, seed=99, regime="non_commute_chain")
        diag = so3_diagnostics(b.target_R, b.target_R, b.probe_v)
        self.assertLess(diag["median_deg_proj"], 1e-4)
        self.assertLess(diag["ortho_rms"], 1e-6)
        self.assertLess(diag["vec_l2_proj"], 1e-6)
        ang, sc = sample_so2_batch(16, 64, seed=5)
        self.assertEqual(ang.shape, (16, 64))
        self.assertLess((sc.norm(dim=-1) - 1.0).abs().max().item(), 1e-12)


if __name__ == "__main__":
    unittest.main()
