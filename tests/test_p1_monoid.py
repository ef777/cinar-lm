"""Unit tests for P1 Transformation Monoid T_n & Variable Assignment generators + solvers."""
import itertools
import unittest
from collections import deque

import torch

from research.v4.p1_monoid.tasks import (
    TnGenerator,
    build_tn_generators,
    check_split_leakage,
    compose_tn,
    fn_rank,
    fn_to_key,
    key_to_fn,
    solve_tn_reference,
    solve_var_assign_reference,
)


class P1MonoidTests(unittest.TestCase):
    def test_composition_direction_and_axioms(self):
        # Explicit hand-verified example on T_3:
        # f0 = (0, 1, 2)
        # g1 = swap(0,1) -> f1 = (1, 0, 2)
        # g2 = merge(0->1) (maps value 0 -> 1, fixes 1,2) -> f2 = (g2(1), g2(0), g2(2)) = (1, 1, 2)
        gens, names = build_tn_generators(3)
        idx_swap01 = names.index("swap(0,1)")
        idx_merge01 = names.index("merge(0->1)")
        idx_reset2 = names.index("reset(2)")

        res = solve_tn_reference(3, [idx_swap01, idx_merge01])
        self.assertEqual(res, (1, 1, 2))
        self.assertEqual(fn_rank(res), 2)

        # Associativity: (h o g) o f == h o (g o f)
        f, g, h = gens[idx_swap01], gens[idx_merge01], gens[names.index("swap(1,2)")]
        self.assertEqual(compose_tn(compose_tn(f, g), h), compose_tn(f, compose_tn(g, h)))

        # Idempotence of merges and resets: g o g == g
        for op_i, nm in enumerate(names):
            if nm.startswith("merge(") or nm.startswith("reset("):
                gm = gens[op_i]
                self.assertEqual(compose_tn(gm, gm), gm, f"{nm} must be idempotent")
            elif nm.startswith("swap("):
                gs = gens[op_i]
                self.assertEqual(compose_tn(gs, gs), (0, 1, 2), f"{nm} must be involution")

        # Reset annihilates prior state
        self.assertEqual(solve_tn_reference(3, [idx_swap01, idx_merge01, idx_reset2]), (2, 2, 2))

    def test_row_stochastic_matrix_isomorphism(self):
        # Verify P(g o f) == P(f) @ P(g) identically for all generator pairs in T_4!
        n = 4
        gens, _ = build_tn_generators(n)
        def to_mat(f):
            P = torch.zeros(n, n)
            for i, j in enumerate(f):
                P[i, j] = 1.0
            return P

        for g1 in gens:
            P1 = to_mat(g1)
            self.assertTrue(torch.allclose(P1.sum(-1), torch.ones(n)))
            for g2 in gens:
                comp = compose_tn(g1, g2)
                self.assertTrue(torch.equal(to_mat(comp), P1 @ to_mat(g2)))

    def test_generator_completeness_t3_and_t4(self):
        # BFS from identity must reach ALL n^n elements of T_3 (27) and T_4 (256)!
        for n, expected in [(3, 27), (4, 256)]:
            gens, _ = build_tn_generators(n)
            id_fn = tuple(range(n))
            seen = {id_fn}
            q = deque([id_fn])
            while q:
                u = q.popleft()
                for g in gens:
                    v = compose_tn(u, g)
                    if v not in seen:
                        seen.add(v)
                        q.append(v)
            self.assertEqual(len(seen), expected, f"Generators must generate all {expected} elements of T_{n}")

    def test_rank_stratification_no_collapse_at_L256(self):
        # Crucial Section 3 check: at L=256 on T_4, rank_stratified MUST retain all ranks 1..4!
        gen = TnGenerator(4)
        b = gen.sample_batch(batch_size=128, L=256, seed=7_000_256, regime="rank_stratified")
        counts = {r: int((b.ranks == r).sum()) for r in range(1, 5)}
        for r in range(1, 5):
            self.assertGreaterEqual(counts[r], 20, f"Rank {r} collapsed at L=256: {counts}")
        # Verify key bijectivity on every sample
        for i in range(len(b.keys)):
            self.assertEqual(key_to_fn(int(b.keys[i]), 4), tuple(b.targets[i].tolist()))

    def test_random_init_and_multi_path_equiv(self):
        gen = TnGenerator(4)
        b_ri = gen.sample_batch(batch_size=64, L=32, seed=42, regime="random_init", include_init=True)
        # Re-verify every single sequence with independent solver!
        for i in range(64):
            row = b_ri.tokens[i].tolist()
            f0 = [v - 4 for v in row[1:5]]
            ops = [o - 16 for o in row[6:-1]]
            self.assertEqual(solve_tn_reference(4, ops, f0), tuple(b_ri.targets[i].tolist()))

        b_eq = gen.sample_batch(batch_size=64, L=16, seed=99, regime="multi_path_equiv")
        self.assertGreaterEqual(len(b_eq.keys), 32)
        # Every consecutive pair (2k, 2k+1) must share key but have DISTINCT token sequences!
        for i in range(0, len(b_eq.keys) - 1, 2):
            self.assertEqual(int(b_eq.keys[i]), int(b_eq.keys[i + 1]))
            self.assertFalse(torch.equal(b_eq.tokens[i], b_eq.tokens[i + 1]))

    def test_split_leakage_zero_at_long_L(self):
        gen = TnGenerator(4)
        tr = gen.sample_batch(batch_size=256, L=16, seed=100_016, regime="rank_stratified")
        te = gen.sample_batch(batch_size=256, L=16, seed=7_000_016, regime="rank_stratified")
        self.assertEqual(check_split_leakage(tr, te), 0)

    def test_var_assign_reference_solver(self):
        ops = [("SET", 0, 5), ("SET", 1, 9), ("COPY", 2, 0), ("SWAP", 1, 2), ("SET", 0, 3)]
        self.assertEqual(solve_var_assign_reference(3, ops), (3, 5, 9))
        self.assertEqual(solve_var_assign_reference(3, ops + [("RESET_ALL", 7, 0)]), (7, 7, 7))


if __name__ == "__main__":
    unittest.main()
