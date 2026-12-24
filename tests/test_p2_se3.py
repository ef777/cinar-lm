"""Unit tests for P2 SE(3) generator, inverse cancellation, and homogeneous parallel scan models."""
import os
import sys
import unittest

import torch

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from research.v4.p2_geometry.se3 import (  # noqa: E402
    CinarSE3Model,
    GRUSE3Baseline,
    PureSO4AblationSE3,
    sample_se3_batch,
    se3_diagnostics,
)


class TestP2SE3(unittest.TestCase):
    def test_se3_inverse_cancel_exact(self):
        b = sample_se3_batch(batch_size=16, L=20, seed=42, regime="inverse_cancel")
        diag = se3_diagnostics(b.target_R, b.target_p, b.init_R, b.init_p, b.probe_x)
        self.assertLess(diag["rot_p95_deg"], 1e-6)
        self.assertLess(diag["trans_p95_l2"], 1e-9)

    def test_se3_models_forward_backward(self):
        b = sample_se3_batch(batch_size=8, L=6, seed=77, regime="iid")
        for m in [CinarSE3Model(d=32, m=3, hg=2), PureSO4AblationSE3(d=32, hg=2), GRUSE3Baseline(d=32, layers=2)]:
            Rp, pp, yp = m(b.axes, b.angles, b.dp, b.init_R.float(), b.init_p.float(), b.probe_x)
            self.assertEqual(Rp.shape, (8, 3, 3))
            self.assertEqual(pp.shape, (8, 3))
            self.assertEqual(yp.shape, (8, 3))
            (Rp.pow(2).mean() + pp.pow(2).mean() + yp.pow(2).mean()).backward()


if __name__ == "__main__":
    unittest.main()
