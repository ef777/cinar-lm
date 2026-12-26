import os
import random
import sys
import unittest

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from research.v5.v5g_bridge.bridge import (  # noqa: E402
    CPU_CORE, NOP, TOK_YOL, BridgeModel, DigitTokenizer, make_samples, oracle_packets, pack, render_sample,
)
from research.v5_2.p4_supervision.train_p4 import chain_exact, labels_from_choice, run_choice  # noqa: E402

HAS = os.path.exists(TOK_YOL) and os.path.exists(CPU_CORE)


def true_choice(b):
    return {"op": b["op"].clamp_min(0), "dst": b["dst"].clamp_min(0), "src1": b["src1"].clamp_min(0),
            "src2": b["src2"].clamp_min(0), "imm": b["imm_bits"].clamp_min(0), "q": b["query"]}


@unittest.skipUnless(HAS, "tokenizer/core yok")
class TestP4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tk = DigitTokenizer()
        rng = random.Random(1)
        ss = make_samples(rng, 12, 8, 4, 0, 15, False)
        cls.b = pack([render_sample(s, "python", cls.tk) for s in ss], conv=True)
        cls.m = BridgeModel(d=32, n=1).eval()
        cls.m.proc.load_core(CPU_CORE)

    def test_true_choice_is_exact_chain(self):
        self.assertTrue(bool(chain_exact(true_choice(self.b), self.b).all()))

    def test_relabel_roundtrip(self):
        lab = labels_from_choice(true_choice(self.b), self.b["valid"])
        for k in ("op", "dst", "src1", "src2", "imm_bits"):
            self.assertTrue(torch.equal(lab[k], self.b[k]), k)

    def test_run_choice_matches_oracle_packets(self):
        a = run_choice(self.m, true_choice(self.b), self.b["valid"])
        with torch.no_grad():
            o = self.m.proc(oracle_packets(self.b), self.b["valid"])["logits"].argmax(-1)
        self.assertTrue(torch.equal(a, o))

    def test_all_nop_chain_false(self):
        ch = true_choice(self.b)
        ch["op"] = torch.full_like(ch["op"], NOP)
        self.assertFalse(bool(chain_exact(ch, self.b).any()))


if __name__ == "__main__":
    unittest.main()
