"""Numerical checks for the training-only objective."""
import math
import unittest

import torch
from torch.nn.functional import cross_entropy
from sinav_v27_proto import proto_ce_hesapla, smoke_test
from s3_model import ESIT, S3_CIK_OFSET


class ProtoTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_leave_one_out(self):
        y = torch.tensor([0, 0, 1, 1, 1, 2])
        tokens = torch.stack([torch.full_like(y, ESIT), y + S3_CIK_OFSET], 1)
        h = torch.arange(18).float().view(6, 1, 3).div(24).requires_grad_()
        loss = proto_ce_hesapla(h, tokens)[0]
        # Explicitly remove the query. Class 2 is a singleton, so skip it.
        scores = []
        for i in range(5):
            keep = torch.arange(len(y)) != i
            centers = torch.stack([h[keep & (y == c), 0].mean(0) for c in (0, 1)])
            scores.append(-(centers - h[i, 0]).square().mean(-1) / 0.04)
        ref = cross_entropy(torch.stack(scores), y[:5])
        torch.testing.assert_close(loss, ref)
        grad, direct = [torch.autograd.grad(x, h)[0] for x in (loss, ref)]
        torch.testing.assert_close(grad, direct, atol=1e-5, rtol=1e-5)

    def test_collapsed_states(self):
        y = torch.arange(6).repeat(3)
        x = torch.stack([torch.full_like(y, ESIT), y + S3_CIK_OFSET], 1)
        h = torch.ones(len(y), 1, 8, requires_grad=True)
        loss = proto_ce_hesapla(h, x)[0]
        self.assertAlmostEqual(loss.item(), math.log(6), places=5)
        self.assertLess(torch.autograd.grad(loss, h)[0].abs().max().item(), 1e-5)

    def test_mixed_batch(self):
        smoke_test("cpu")
