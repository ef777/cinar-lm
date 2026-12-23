"""Fast numerical and protocol checks with no external data."""
import itertools
import random
import unittest

import torch
from lie_tarama import LieTarama, paralel_matris_tarama, sirali_matris_tarama
from s3_model import (CinarS3Model, ESIT, S3_CARP, s3_dizi,
                             test_esit_baslatma_ve_sifir_sizinti as check_gates)


class CoreTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(123)

    def test_permutations(self):
        group = list(itertools.permutations("ABC"))
        for i, row in enumerate(S3_CARP):
            self.assertEqual(sorted(row), list(range(6)))
            for j, k in enumerate(row):
                self.assertEqual(group[k], tuple(group[i][ord(c)-65] for c in group[j]))
        for length in (8, 256):
            seq, (pos, label) = s3_dizi(length, random.Random(123))
            self.assertEqual(seq[pos], ESIT)
            self.assertEqual(seq[pos+1], label)
            self.assertTrue(all(64000 <= v < 64064 for v in seq))

    def test_gate_initialization_and_isolation(self):
        check_gates()

    def test_scan_values_and_gradients(self):
        layer = LieTarama(64, hg=2)
        x = torch.randn(2, 17, 64, requires_grad=True)
        m, c = layer.operator_kur(x)
        a = paralel_matris_tarama(m, c)
        b = sirali_matris_tarama(m, c)
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
        ga, gb = [torch.autograd.grad(t[:, :, -1].sum(), x, retain_graph=True)[0] for t in (a,b)]
        torch.testing.assert_close(ga, gb, atol=1e-5, rtol=1e-4)

    def test_rotations(self):
        q, _ = LieTarama(64, hg=2, reset_kapisi=False).operator_kur(torch.randn(1, 9, 64))
        torch.testing.assert_close(q.mT @ q, torch.eye(5).expand_as(q), atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(q.det(), torch.ones_like(q.det()), atol=2e-6, rtol=1e-5)

    @torch.no_grad()
    def test_no_future_answer(self):
        for backbone in ("duz", "melez_dp", "cinar"):
            model = CinarS3Model(V=16, d=64, n=4, hg=4, omurga=backbone).eval()
            for p in model.parameters():
                if p.ndim == 2 and not torch.count_nonzero(p):
                    p.normal_(0, 0.02)
            seq, (pos, _) = s3_dizi(64, random.Random(12))
            x = torch.tensor([seq[:-1]]) - 64000
            before = model(x)[0, pos]
            x[0, -1] = (x[0, -1] + 1) % 16
            torch.testing.assert_close(model(x)[0, pos], before)
            torch.testing.assert_close(model(x[:, :pos+1])[0, -1], before, atol=1e-5, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
