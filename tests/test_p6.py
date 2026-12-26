import os
import random
import sys
import unittest

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from research.v5_2.p6_adaptive import tasks6 as T6  # noqa: E402
from research.v5_2.p6_adaptive.model6 import ReachReasoner, swap_inject  # noqa: E402
from research.v5_2.p6_adaptive.train_p6 import rollout  # noqa: E402


class TestP6(unittest.TestCase):
    def test_generator_distances(self):
        for reg, (n_lo, n_hi, ds, p_un) in T6.REGIMES.items():
            rng = random.Random(3)
            for _ in range(200):
                n, edges, src, dst, dist = T6.gen_one(reg, rng)
                self.assertTrue(n_lo <= n <= n_hi)
                self.assertEqual(dist, T6.bfs_all(n, edges, src))
                d = dist[dst]
                self.assertTrue(d >= T6.UNREACH or d in ds or d == n - 1)
                if p_un == 0:
                    self.assertLess(d, T6.UNREACH)

    def test_swap_inject_permutes_valid_only(self):
        b = T6.eval_batch("val", "ood_d6_10", 4)
        h = torch.randn(4, b["node_mask"].shape[1], 8) * b["node_mask"].unsqueeze(-1).float()
        h2 = swap_inject(h, b["node_mask"], 0.3, torch.Generator().manual_seed(0))
        for i in range(4):
            m = b["node_mask"][i]
            a = sorted(map(tuple, h[i, m].tolist()))
            c = sorted(map(tuple, h2[i, m].tolist()))
            self.assertEqual(a, c)                               # aynı çoklu küme
            self.assertTrue(torch.equal(h[i, ~m], h2[i, ~m]))    # dolgu dokunulmaz

    def test_rollout_bounds(self):
        torch.manual_seed(0)
        m = ReachReasoner(d=16).eval()
        b = T6.eval_batch("val", "iid", 8)
        with torch.no_grad():
            a, s, *_ = rollout(m, b, 64, mode="adaptive")
            a8, s8, *_ = rollout(m, b, 8, mode="fixed")
        self.assertTrue(bool(((a >= 0) & ((a <= 64) | (a == T6.UNREACH))).all()))
        self.assertTrue(bool((s <= 64).all()) and bool((s8 == 8).all()))


if __name__ == "__main__":
    unittest.main()
