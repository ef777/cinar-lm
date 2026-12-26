import os
import random
import sys
import unittest

import torch

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), r"E:\code\turkce_llm\tok"]
from research.v5.v5a_execution.oracle import OP2ID  # noqa: E402
from research.v5.v5g_bridge.bridge import DigitTokenizer  # noqa: E402
from research.v5_2.p1_syntax import p1_data as PD  # noqa: E402
from research.v5_2.p1_syntax.p1_models import IndentScan, P1Model, RulePrior  # noqa: E402

TK = DigitTokenizer()


def _python_exec(text, q):
    """Bağımsız doğrulama: render edilen metni gerçek Python'da çalıştır (yalnız test)."""
    code = text.split("\n", 1)[1].rsplit("\n", 1)[0]
    env = {f"r{i}": 0 for i in range(4)}
    exec(code, {}, env)
    return env[f"r{q}"]


class TestP1Syntax(unittest.TestCase):
    def test_render_roundtrip_and_python_semantics(self):
        for reg in PD.REGIMES:
            rng = random.Random(11 + len(reg))
            for _ in range(20):
                s = PD.sample_program(rng, reg)
                r = PD.render(s, TK)
                self.assertEqual(TK.decode(r["ids"]), r["text"])
                self.assertEqual(_python_exec(r["text"], s.query_reg), s.target)

    def test_labels_reconstruct_program(self):
        for reg in PD.REGIMES:
            rng = random.Random(5 + len(reg))
            for _ in range(20):
                s = PD.sample_program(rng, reg)
                r = PD.render(s, TK)
                self.assertEqual(PD.labels_to_ops(r["op"], r["cnt"]), [i.op for i in s.instrs])

    def test_rule_prior_is_exact(self):
        rule = RulePrior(TK)
        for reg in PD.EVAL_REGIMES:
            for s in PD.eval_set("val", reg, 24):
                r = PD.render(s, TK)
                self.assertEqual(rule.counts(r["ids"]), r["cnt"])

    def test_depths_and_splits(self):
        for reg in PD.EVAL_REGIMES:
            (lo, hi), _, _ = PD.REGIMES[reg]
            ds = [s.depth for s in PD.eval_set("val", reg, 64)]
            self.assertTrue(lo <= min(ds) and max(ds) <= hi)
        a = {s.hash for s in PD.eval_set("val", "iid", 64)}
        b = {s.hash for s in PD.eval_set("test", "iid", 64)}
        self.assertLess(len(a & b), 4)

    def test_indentscan_causal_and_normalized(self):
        torch.manual_seed(0)
        sc = IndentScan(8)
        f = torch.randn(2, 30, 8)
        f2 = f.clone()
        f2[:, 20:] = torch.randn(2, 10, 8)
        with torch.no_grad():
            a, b = sc(f), sc(f2)
        self.assertLess((a[:, :20] - b[:, :20]).abs().max().item(), 1e-6)
        self.assertLess((a.exp().sum(-1) - 1).abs().max().item(), 1e-4)

    def test_models_causal(self):
        for v in ("flat", "softstack", "counter", "counter_ctx"):
            torch.manual_seed(1)
            m = P1Model(v, list(range(0, 64064, 7)), d=32, n=1).eval()
            x = torch.randint(0, 64000, (1, 40))
            x2 = x.clone()
            x2[0, 25:] = torch.randint(0, 64000, (15,))
            v1 = torch.ones(1, 40)
            with torch.no_grad():
                (o1, c1), (o2, c2) = m(x, v1), m(x2, v1)
            self.assertLess((o1[0, :25] - o2[0, :25]).abs().max().item(), 1e-4, v)
            self.assertLess((c1[0, :25] - c2[0, :25]).abs().max().item(), 1e-4, v)


if __name__ == "__main__":
    unittest.main()
