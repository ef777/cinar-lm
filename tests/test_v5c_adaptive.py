"""Unit tests for ÇINAR V5-C Adaptive Latent Thinking & Halting (Oracle + Models + Real Early Exit)."""
import unittest
import torch

from research.v5.v5c_adaptive.models import CinarAdaptiveGraphReasoner, FixedDepthGraphControl
from research.v5.v5c_adaptive.tasks import (
    CP_NUM_CLASSES, SP_NUM_CLASSES, bfs_shortest_path, sample_v5c_batch, solve_constraint_prop,
)


class TestV5CAdaptive(unittest.TestCase):
    def test_oracles_exact(self):
        # Shortest path chain 0-1-2-3-4 -> dist 4
        edges = [(0, 1), (1, 2), (2, 3), (3, 4)]
        self.assertEqual(bfs_shortest_path(5, edges, 0, 4), 4)
        self.assertEqual(bfs_shortest_path(6, edges, 0, 5), 16)  # unreachable
        # Constraint prop: 0 != 1 == 2 != 3 -> val(0)=0 => val(3)=0
        ce = [(0, 1, 1), (1, 2, 0), (2, 3, 1)]
        self.assertEqual(solve_constraint_prop(4, ce, 0, 0, 3), 0)
        # Add conflicting edge 0 != 3 (0!=0 false) -> conflict=2
        self.assertEqual(solve_constraint_prop(4, ce + [(0, 3, 1)], 0, 0, 3), 2)

    def test_ood_depth_separation(self):
        for task in ("shortest_path", "constraint_prop"):
            b_easy = sample_v5c_batch(task, "iid_easy", 32, seed=1)
            b_hard = sample_v5c_batch(task, "ood_d12_16", 32, seed=2)
            self.assertLessEqual(int(b_easy["depths"].max().item()), 2)
            self.assertGreaterEqual(int(b_hard["depths"].min().item()), 12)

    def test_adaptive_and_control_forward_backward(self):
        for task, n_cls in (("shortest_path", SP_NUM_CLASSES), ("constraint_prop", CP_NUM_CLASSES)):
            b = sample_v5c_batch(task, "train", 8, seed=10)
            m = CinarAdaptiveGraphReasoner(num_classes=n_cls, d=32)
            o_act = m.forward_act(b, k_max=6)
            loss = torch.nn.functional.cross_entropy(o_act["logits"], b["targets"]) + o_act["ponder_loss"]
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            m.eval()
            o_fp = m.forward_fp_halt(b, k_max=8)
            self.assertEqual(o_fp["logits"].shape, (8, n_cls))
            ctrl = FixedDepthGraphControl(num_classes=n_cls, d=32, depth=4)
            oc = ctrl(b)
            self.assertEqual(oc["logits"].shape, (8, n_cls))


if __name__ == "__main__":
    unittest.main()
