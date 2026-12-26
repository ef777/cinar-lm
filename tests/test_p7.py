import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from research.v5_2.p3c import isa8 as I  # noqa: E402
from research.v5_2.p7_math import p7_eq as Q  # noqa: E402


def norm(prog):
    return [(x.op, x.dst if x.op in I.USES_DST else 0, x.src1 if x.op in I.USES_S1 else 0, x.src2 if x.op in I.USES_S2 else 0,
             x.imm % I.MOD if x.op in I.USES_IMM else 0, x.loop) for x in prog]


class TestP7(unittest.TestCase):
    def test_compiler_matches_v5d_oracle(self):
        for reg in Q.REGIMES:
            for s, lb in Q.eval_set("val", reg, 128):
                _t, _b, prog = Q.compile_eq(s)
                regs, _st, done = I.execute(prog)
                self.assertTrue(done)
                if not Q.overflow(s):
                    self.assertEqual(I.s8(regs[Q.ROUT]), lb, s)

    def test_labels_roundtrip(self):
        for s, _ in Q.train_batch(0, 1, 64, "cov"):
            text, body, prog = Q.compile_eq(s)
            lab = Q.slot_labels(text, body)
            _a, _d, val = Q.reader_labels(text)
            self.assertEqual(norm(Q.decode_program(text, lab, val)), norm(prog))

    def test_signed_iteration2(self):
        import random
        for reg in Q.REGIMES:
            for s, lb in Q.eval_set("val", reg, 128):
                text, body, prog = Q.compile_eq(s, signed=True)
                regs, _st, done = I.execute(prog)
                self.assertTrue(done)
                if not Q.overflow(s):
                    self.assertEqual(I.s8(regs[Q.ROUT]), lb, s)
                lab = Q.slot_labels(text, body, E=8)
                a, d, val = Q.reader_labels_signed(text)
                self.assertEqual(Q.horner_signed(a, d), val)
                self.assertEqual(norm(Q.decode_program(text, lab, Q.shift_prev(val))), norm(prog))
        rng = random.Random(0)
        for _ in range(200):
            t = Q.gen_literacy(rng)
            a, d, val = Q.reader_labels_signed(t)
            nums = [int(x) for x in t[:-1].replace("+", " +").replace("-", " -").split()]
            self.assertEqual(val[-1], nums[-1])

    def test_parser_shapes_and_causality(self):
        from research.v5_2.p7_math.train_p7 import CharParser, encode
        torch.manual_seed(0)
        m = CharParser(d=32).eval()
        b = encode(Q.eval_set("val", "iid", 4))
        o1 = m(b["x"])
        x2 = b["x"].clone()
        x2[:, -1] = 3
        o2 = m(x2)
        self.assertTrue(torch.allclose(o1["op"][:, :-1], o2["op"][:, :-1], atol=1e-6))
        self.assertEqual(tuple(o1["iconst"].shape[-2:]), (Q.E_SLOTS, I.MOD))


if __name__ == "__main__":
    unittest.main()
