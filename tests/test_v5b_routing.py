"""Unit tests for ÇINAR V5-B Compositional Multi-Operator Routing oracle & all 4 architectures."""
import os
import sys
import unittest

import torch

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from research.v5.v5b_routing.compositional_tasks import TOK2ID, execute_v5b_oracle, sample_v5b_batch  # noqa: E402
from research.v5.v5b_routing.train_v5b import build_v5b  # noqa: E402


class TestV5BRouting(unittest.TestCase):
    def test_oracle_cross_domain_determinism(self):
        # SWAP_01 -> perm=[1,0,2,3], pos(0)=1 -> X_PERM_TO_ARITH -> val=1 -> ADD_5 -> val=6 -> X_ARITH_TO_GEOM (even -> ROT_X+: (0,0,1)->(0,-1,0))
        seq = [
            TOK2ID["SWAP_01"], TOK2ID["X_PERM_TO_ARITH"], TOK2ID["ADD_5"],
            TOK2ID["X_ARITH_TO_GEOM"], TOK2ID["Q_GEOM_FACE"],
        ]
        tgt, p0, gface, val = execute_v5b_oracle(seq)
        self.assertEqual(p0, 1)
        self.assertEqual(val, 6)
        self.assertEqual(gface, 3)  # (0, -1, 0) is index 3 in FACES
        self.assertEqual(tgt, 3)

    def test_train_strictly_at_most_2_families_and_ood_has_all_4(self):
        b_tr = sample_v5b_batch("train", 64, seed=101)
        for i in range(64):
            fams = {int(f.item()) for f in b_tr["true_tok_fam"][i] if int(f.item()) >= 0}
            self.assertLessEqual(len(fams), 2, msg=f"Train sequence had >2 families: {fams}")
        b_c4 = sample_v5b_batch("ood_comp4", 16, seed=202)
        for i in range(16):
            fams = {int(f.item()) for f in b_c4["true_tok_fam"][i] if int(f.item()) >= 0}
            self.assertEqual(fams, {0, 1, 2, 3}, msg=f"OOD comp4 missing family: {fams}")

    def test_all_four_v5b_models_train_eval_and_causal_ablation(self):
        b = sample_v5b_batch("ood_comp4", 8, seed=303)
        for name in ("cinar_sparse_topk", "cinar_dense_soft", "ffn_moe", "transformer"):
            m = build_v5b(name)
            m.train()
            out = m(b)
            self.assertEqual(out["logits"].shape, (8, 16))
            (torch.nn.functional.cross_entropy(out["logits"], b["targets"]) + out["aux_loss"]).backward()
            m.eval()
            with torch.no_grad():
                out_ev = m(b, ablate_expert=0, return_routes=True)
            self.assertEqual(out_ev["logits"].shape, (8, 16))
            if name == "cinar_sparse_topk":
                # True conditional sparse dispatch must execute <= 1.0 expert/token!
                self.assertLessEqual(out_ev["expert_calls_per_tok"], 1.0)


if __name__ == "__main__":
    unittest.main()
