"""P9 kesin akış motoru: parçalı (C=1/7/64) akış == tam ileri geçiş (küçük rastgele LM ve köprülü P modeli)."""
import os
import sys
import unittest

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [ROOT, r"E:\code\turkce_llm\tok"]

from research.v5.v5f_lm.cinar_v5_lm import CinarV5LM  # noqa: E402
from research.v5_2.p9_stream.exact_stream import (exact_bridge_stream_forward, exact_stream_forward,  # noqa: E402
                                                  init_exact_bridge_cache, init_exact_cache)
from research.v5_2.v52p_model import BackEndP, ParserP  # noqa: E402
from tests.test_v52a import TINY, tiny_v52  # noqa: E402


class TestExactStream(unittest.TestCase):
    def test_lm_exact_stream_equals_full(self):
        torch.manual_seed(0)
        M = CinarV5LM(**TINY).eval()
        x = torch.randint(0, 64000, (2, 90), generator=torch.Generator().manual_seed(1))
        with torch.no_grad():
            full = M(x)
            for C in (1, 7, 64):
                cache = init_exact_cache(M, 2)
                outs = []
                for s0 in range(0, 90, C):
                    lg, cache = exact_stream_forward(M, x[:, s0:s0 + C], cache, all_logits=True)
                    outs.append(lg)
                self.assertLess((torch.cat(outs, 1) - full).abs().max().item(), 1e-4, f"C={C}")

    def test_bridge_exact_stream_equals_full(self):
        M = tiny_v52()
        torch.manual_seed(7)
        M.parser = ParserP(d_lm=64, n_feats=6, d=32, n=2, W=16).eval()
        M.backend = BackEndP("bridge", d=32, d_lm=64).eval()
        M.backend.min_events = 1
        with torch.no_grad():
            M.parser.heads.op.bias.fill_(0.0)
            M.parser.heads.op.bias[0] = 1.5
            M.backend.gate.bias.fill_(6.0)
            torch.nn.init.normal_(M.backend.r_out.weight, std=0.5)
        x = torch.randint(0, 64000, (1, 90), generator=torch.Generator().manual_seed(2))
        with torch.no_grad():
            full = M(x)
            for C in (1, 23):
                cache = init_exact_bridge_cache(M, 1)
                outs = []
                for s0 in range(0, 90, C):
                    lg, cache = exact_bridge_stream_forward(M, x[:, s0:s0 + C], cache, all_logits=True)
                    outs.append(lg)
                self.assertLess((torch.cat(outs, 1) - full).abs().max().item(), 1e-4, f"C={C}")


if __name__ == "__main__":
    unittest.main()
