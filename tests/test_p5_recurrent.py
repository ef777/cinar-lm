"""Unit tests for P5 Latent Recurrent-Depth Reasoning (BFS reference solver + models)."""
import os
import sys
import unittest

import torch

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from research.v4.p5_recurrent_depth.models import CinarRecurrentReasoner, FixedDepthTransformerP5  # noqa: E402
from research.v4.p5_recurrent_depth.tasks import bfs_shortest_paths, sample_p5_batch  # noqa: E402


class TestP5RecurrentDepth(unittest.TestCase):
    def test_bfs_and_batch_balance(self):
        b = sample_p5_batch(32, n_nodes=24, dist_range=(12, 16), seed=42)
        self.assertEqual(b.labels.sum().item(), 16)
        # Verify every reachable sample genuinely has dist >= 12 and every unreachable has dist == -1
        for i in range(32):
            if b.labels[i].item() == 1:
                self.assertGreaterEqual(b.dists[i].item(), 12)
            else:
                self.assertEqual(b.dists[i].item(), -1)

    def test_models_forward_backward_arbitrary_steps(self):
        b = sample_p5_batch(8, n_nodes=12, dist_range=(2, 6), seed=7)
        m1 = CinarRecurrentReasoner(d=32)
        log1, aux1 = m1(b.adj, b.node_feat, b.src, b.dst, n_steps=16, return_all_steps=True)
        self.assertEqual(log1.shape, (8, 2))
        self.assertEqual(aux1["step_logits"].shape, (8, 16, 2))
        torch.nn.functional.cross_entropy(log1, b.labels).backward()

        m2 = FixedDepthTransformerP5(d=32, layers=4, heads=4)
        log2, _ = m2(b.adj, b.node_feat, b.src, b.dst)
        self.assertEqual(log2.shape, (8, 2))
        torch.nn.functional.cross_entropy(log2, b.labels).backward()


if __name__ == "__main__":
    unittest.main()
