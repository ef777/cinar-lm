"""Unit tests for P2 SO(3) models, parallel scan, orthogonality, and geodesic contrastive loss."""
import os
import sys
import unittest

import torch

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from research.v4.p2_geometry.models import (  # noqa: E402
    build_p2_model,
    exact_so_scan,
    geodesic_contrastive_loss,
)
from research.v4.p2_geometry.tasks import sample_so3_batch, so3_diagnostics  # noqa: E402


class TestP2Models(unittest.TestCase):
    def test_parallel_scan_matches_sequential(self):
        torch.manual_seed(0)
        # Random orthogonal matrices via matrix_exp of skew-symmetric
        A = torch.randn(4, 17, 2, 3, 3)
        Omega = A - A.transpose(-1, -2)
        G = torch.linalg.matrix_exp(Omega)
        S_par = exact_so_scan(G, use_fp64=False)
        S_seq = torch.eye(3).view(1, 1, 3, 3).expand(4, 2, 3, 3).clone()
        for t in range(17):
            S_seq = G[:, t] @ S_seq
        self.assertLess((S_par - S_seq).abs().max().item(), 1e-5)

    def test_all_architectures_forward_and_backward(self):
        batch = sample_so3_batch(batch_size=8, L=6, seed=12345, regime="iid")
        for arch in [
            "cinar_lie_exp",
            "cinar_lie_cayley",
            "cinar_lie_bilinear",
            "cinar_hp",
            "analytic_rodrigues",
            "deltaproduct",
            "gru",
            "transformer",
        ]:
            m = build_p2_model(arch=arch, input_repr="axis_angle", d=32, m=3, hg=2)
            Rp, wp, aux = m(batch.axes, batch.angles, batch.quats, batch.init_R.float(), batch.probe_v)
            self.assertEqual(Rp.shape, (8, 3, 3), msg=arch)
            self.assertEqual(wp.shape, (8, 3), msg=arch)
            if arch != "analytic_rodrigues":
                loss = Rp.pow(2).mean() + wp.pow(2).mean()
                g_loss, info = geodesic_contrastive_loss(aux["S_last"], batch.target_R.float())
                (loss + 0.1 * g_loss).backward()
                self.assertGreaterEqual(info["state_var"], 0.0)
            else:
                diag = so3_diagnostics(Rp, batch.target_R, batch.probe_v)
                self.assertLess(diag["median_deg_proj"], 1e-3)
                self.assertLess(diag["ortho_rms"], 1e-5)

    def test_cinar_step_matrices_exact_so3(self):
        batch = sample_so3_batch(batch_size=4, L=5, seed=99, regime="iid")
        I3 = torch.eye(3)
        for arch in ["cinar_lie_exp", "cinar_lie_cayley", "cinar_lie_bilinear", "cinar_hp"]:
            m = build_p2_model(arch=arch, input_repr="axis_angle", d=32, m=3, hg=2)
            _, _, aux = m(batch.axes, batch.angles, batch.quats, batch.init_R.float(), batch.probe_v)
            G = aux["G"]
            err = (G.transpose(-1, -2) @ G - I3).abs().max().item()
            det_err = (torch.linalg.det(G) - 1.0).abs().max().item()
            self.assertLess(err, 1e-4, msg=f"{arch} ortho err={err}")
            self.assertLess(det_err, 1e-4, msg=f"{arch} det err={det_err}")


if __name__ == "__main__":
    unittest.main()
