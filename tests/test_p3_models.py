"""Unit tests for P3 models (CinarSoftStack, FixedGRU, Transformer)."""
import os
import sys
import unittest

import torch

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from research.v4.p3_hierarchy.models import build_p3_model  # noqa: E402
from research.v4.p3_hierarchy.tasks import build_arith_vocab, sample_mod_arith_batch  # noqa: E402


class TestP3Models(unittest.TestCase):
    def test_all_p3_models_forward_backward(self):
        b = sample_mod_arith_batch(8, (2, 4), seed=55, mod=7)
        vs = len(build_arith_vocab(7))
        for arch in ["cinar_soft_stack", "cinar_cf_stack", "hard_stack_prior", "gru", "transformer"]:
            m = build_p3_model(arch, vocab_size=vs, n_classes=7, d=32, stack_cap=20)
            logits, aux = m(b.tokens)
            self.assertEqual(logits.shape, (8, 7), msg=arch)
            loss = torch.nn.functional.cross_entropy(logits, b.targets)
            if "act_entropy" in aux:
                loss = loss + 0.05 * aux["act_entropy"]
            loss.backward()
            self.assertGreater(m.state_bytes(256), 0)


if __name__ == "__main__":
    unittest.main()
