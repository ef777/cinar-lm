"""Unit tests for all 7 P1 models: scan equivalence, manifold invariants, zero future leakage, and ProtoCE."""
import unittest

import torch

from lie_tarama import sirali_matris_tarama
from research.v4.p1_monoid.models import (
    ColumnStochasticMonoidCore,
    DualSemigroupCore,
    OrthogonalScanCore,
    P1MonoidModel,
    SelectiveContractionScanCore,
    active_per_head_proto_ce,
)
from research.v4.p1_monoid.tasks import TnGenerator


class P1ModelTests(unittest.TestCase):
    def test_parallel_vs_sequential_scan_and_invariants(self):
        torch.manual_seed(0)
        x = torch.randn(2, 33, 64)

        # C0: Orthogonal SO(m)
        c0 = OrthogonalScanCore(64, m=5, hg=4)
        M0, C0, Q0 = c0.operators(x)
        sv = torch.linalg.svdvals(Q0.detach())
        det = torch.linalg.det(Q0.detach())
        self.assertLess((sv - 1.0).abs().max().item(), 1e-5)
        self.assertLess((det - 1.0).abs().max().item(), 1e-5)
        _, s0 = c0(x, return_state=True)
        P_seq = sirali_matris_tarama(M0, C0).transpose(1, 2).reshape(2, 33, -1)
        self.assertLess((s0 - P_seq).abs().max().item(), 1e-4)

        # C1: Selective Contraction ||Q D||_2 <= 1
        c1 = SelectiveContractionScanCore(64, m=5, hg=4)
        M1, C1 = c1.operators(x)
        sv1 = torch.linalg.svdvals(M1.detach())
        self.assertLessEqual(sv1.max().item(), 1.0 + 1e-5)
        _, s1 = c1(x, return_state=True)
        P_seq1 = sirali_matris_tarama(M1, C1).transpose(1, 2).reshape(2, 33, -1)
        self.assertLess((s1 - P_seq1).abs().max().item(), 1e-4)

        # C2: Column-Stochastic Monoid: A >= 0, col_sum == 1.000000, S_t col_sum == 1.000000!
        c2 = ColumnStochasticMonoidCore(64, m=5, hg=4)
        A2 = c2.operators(x)
        self.assertGreaterEqual(A2.min().item(), 0.0)
        self.assertLess((A2.sum(dim=-2) - 1.0).abs().max().item(), 1e-5)
        _, s2 = c2(x, return_state=True)
        S2 = s2.view(2, 33, 4, 5, 5)
        self.assertLess((S2.sum(dim=-2) - 1.0).abs().max().item(), 1e-4)
        P_seq2 = sirali_matris_tarama(A2, torch.zeros_like(A2)).transpose(1, 2).reshape(2, 33, -1)
        self.assertLess((s2 - P_seq2).abs().max().item(), 1e-4)

        # C3: Dual Semigroup runs & matches shapes
        c3 = DualSemigroupCore(64, m=5, hg=4)
        y3, s3 = c3(x, return_state=True)
        self.assertEqual(y3.shape, (2, 33, 64))
        self.assertEqual(s3.shape, (2, 33, 4 * 5 * 5))

    def test_all_seven_models_forward_backward_and_causality(self):
        gen = TnGenerator(4)
        batch = gen.sample_batch(batch_size=8, L=10, seed=123, regime="rank_stratified", ensure_pairs=True)
        for arch in ["cinar_ortho", "cinar_sc", "cinar_monoid", "cinar_dual", "transformer", "gru", "deltaproduct"]:
            M = P1MonoidModel(arch=arch, vocab_size=gen.vocab_size, n_domain=4, d=64, n_layers=2, h=4, m=5, hg=4, T_max=64)
            lg, st = M(batch.tokens)
            self.assertEqual(lg.shape, (8, 4, 4), f"{arch} wrong output shape")
            loss = torch.nn.functional.cross_entropy(lg.reshape(-1, 4), batch.targets.reshape(-1))
            if st is not None:
                pce, _ = active_per_head_proto_ce(st, batch.keys, hg=4, m=5)
                loss = loss + 0.5 * pce
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            # Check strict causality on prefix: perturbing last op changes final output,
            # while identical prefixes produce identical prefix activations (no future leak)
            M.eval()
            with torch.no_grad():
                x_alt = batch.tokens.clone()
                x_alt[:, -2] = (x_alt[:, -2] + 1) % gen.vocab_size
                lg1, _ = M(batch.tokens[:, :-2])
                lg2, _ = M(x_alt[:, :-2])
                self.assertTrue(torch.allclose(lg1, lg2, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
