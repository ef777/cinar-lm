"""Unit tests for P4 Unified Multi-Domain Model & Unseen Cross-Domain Composition."""
import os
import sys
import unittest

import torch

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from research.v4.p1_monoid.tasks import TnGenerator  # noqa: E402
from research.v4.p2_geometry.tasks import sample_so3_batch  # noqa: E402
from research.v4.p3_hierarchy.tasks import sample_dyck2_batch  # noqa: E402
from research.v4.p4_unified.unified_benchmark import (  # noqa: E402
    CinarUnifiedCore,
    S5_OFFSET,
    T4_OFFSET,
    UnifiedGRUBaseline,
    eval_all_domains_and_compositions,
)


class TestP4Unified(unittest.TestCase):
    def test_unified_models_all_4_domains_and_compositions(self):
        g5, g4 = TnGenerator(5), TnGenerator(4)
        for m in [CinarUnifiedCore(d=48, use_task_id=False), CinarUnifiedCore(d=48, use_task_id=True), UnifiedGRUBaseline(d=48)]:
            pb = m.param_breakdown()
            self.assertGreater(pb["shared_core"], pb["adapters"])
            b5 = g5.sample_batch(4, 4, seed=1, regime="pure_perm")
            l5, _ = m.forward_discrete_semigroup(b5.tokens + S5_OFFSET, "s5")
            self.assertEqual(l5.shape, (4, 5, 5))
            b4 = g4.sample_batch(4, 4, seed=2, regime="rank_stratified")
            l4, _ = m.forward_discrete_semigroup(b4.tokens + T4_OFFSET, "t4")
            self.assertEqual(l4.shape, (4, 4, 4))
            bs = sample_so3_batch(4, 4, seed=3)
            Rp, _, _ = m.forward_so3(bs.axes, bs.angles, bs.init_R.float())
            self.assertEqual(Rp.shape, (4, 3, 3))
            bd = sample_dyck2_batch(4, (2, 2), seed=4)
            ld, _ = m.forward_dyck2(bd.tokens, cap_override=8)
            self.assertEqual(ld.shape, (4, 2))
            ev = eval_all_domains_and_compositions(m, g5, g4, torch.device("cpu"), n_eval=8)
            self.assertIn("UNSEEN_Comp1_Dyck16_Gates_SO3_64", ev)
            self.assertIn("UNSEEN_Comp2_T4_64_Dispatches_S5_64", ev)


if __name__ == "__main__":
    unittest.main()
