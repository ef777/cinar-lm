"""Unit tests for P3 hierarchical reasoning reference solvers (Dyck-2 & Mod-M Arithmetic Trees)."""
import os
import random
import sys
import unittest

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from research.v4.p3_hierarchy.tasks import (  # noqa: E402
    generate_fixed_len_tree,
    sample_dyck2_batch,
    sample_mod_arith_batch,
    solve_dyck2_reference,
    solve_mod_arith_reference,
)


class TestP3Hierarchy(unittest.TestCase):
    def test_dyck2_reference_and_batch(self):
        self.assertEqual(solve_dyck2_reference(list("([()])")), (1, 3))
        self.assertEqual(solve_dyck2_reference(list("([)]")), (0, 2))
        self.assertEqual(solve_dyck2_reference(list("(()")), (0, 2))
        b = sample_dyck2_batch(32, (8, 16), seed=123)
        self.assertEqual(b.targets.sum().item(), 16)  # exact 50/50 valid/invalid balance!
        self.assertGreaterEqual(b.depths.min().item(), 8)

    def test_mod_arith_matches_python_eval_to_depth_64(self):
        rng = random.Random(42)
        b = sample_mod_arith_batch(16, (64, 64), seed=999, mod=7, shape="spine_mixed")
        self.assertTrue((b.depths == 64).all())
        # Verify exact agreement with Python eval() on random depth-16 trees
        from research.v4.p3_hierarchy.tasks import generate_mod_arith_tree
        for _ in range(30):
            toks, val, d = generate_mod_arith_tree(rng, depth=16, mod=7, shape="spine_mixed")
            self.assertEqual(d, 16)
            py_val = eval("".join(toks)) % 7
            self.assertEqual(val, py_val)
            self.assertEqual(solve_mod_arith_reference(toks, mod=7), (py_val, 16))

    def test_fixed_length_variable_depth_control(self):
        rng = random.Random(7)
        # Same exact token length (n_ops=15 -> 61 tokens!) at depth=4 (balanced) vs depth=15 (spine)
        t_shallow, v1, d1 = generate_fixed_len_tree(rng, n_ops=15, target_depth=4, mod=7)
        t_deep, v2, d2 = generate_fixed_len_tree(rng, n_ops=15, target_depth=15, mod=7)
        self.assertEqual(len(t_shallow), 61)
        self.assertEqual(len(t_deep), 61)
        self.assertEqual(d1, 4)
        self.assertEqual(d2, 15)
        self.assertEqual(v1, eval("".join(t_shallow)) % 7)
        self.assertEqual(v2, eval("".join(t_deep)) % 7)


if __name__ == "__main__":
    unittest.main()
