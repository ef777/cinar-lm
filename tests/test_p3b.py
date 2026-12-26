import os
import sys
import unittest

import torch
import torch.nn.functional as F

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), r"E:\code\turkce_llm\tok"]
from research.v5.v5g_bridge.bridge import DigitTokenizer  # noqa: E402
from research.v5_2.p3_program import p3b_data as PB  # noqa: E402
from research.v5_2.p3_program.p3b_model import BackEndL, ParserL  # noqa: E402
from research.v5_2.v52_model import MODULUS, oracle_packets52  # noqa: E402
from tests.test_p3_program import CORE, hand_walsh  # noqa: E402

TK = DigitTokenizer()


def oracle_P(b):
    P = oracle_packets52(b)
    P["loop"] = F.one_hot(b["loop"].clamp_min(0), 2).float()
    return P


class TestP3b(unittest.TestCase):
    @unittest.skipUnless(os.path.exists(CORE), "çekirdek yok")
    def test_oracle_packets_execute_loops_from_text(self):
        ck = torch.load(CORE, map_location="cpu", weights_only=False)
        be = BackEndL("bridge", d=32, d_lm=64, core_sd=ck["state_dict"], core_flags={"product_exec": True, "local_frames": True},
                      w_pc=hand_walsh()).eval()
        for reg in ("iid", "it32", "nested", "loop_in_if", "noloop"):
            for fmt in ("python", "turkish"):
                items = PB.eval_items("val", reg, fmt, 12, TK)
                b = PB.pack_p3b(items)
                pv, rows, aux = be.core_values(oracle_P(b), b["valid"], cnt=b["cnt"])
                B = len(items)
                got = pv.gather(1, b["cevap"].view(B, 1, 1).expand(B, 1, MODULUS)).squeeze(1).argmax(-1)
                self.assertTrue(bool((got == b["target"]).all()), (reg, fmt, got.tolist(), b["target"].tolist()))
                self.assertTrue(bool((aux["halted"] > 0.99).all()), (reg, fmt))

    def test_parser_l_causal(self):
        torch.manual_seed(0)
        p = ParserL(d_lm=64, n_feats=6, d=32, n=2).eval()
        feats = [torch.randn(1, 40, 64) for _ in range(6)]
        feats2 = [f.clone() for f in feats]
        for f in feats2:
            f[:, 25:] = torch.randn(1, 15, 64)
        v = torch.ones(1, 40)
        with torch.no_grad():
            _, l1 = p(feats, v)
            _, l2 = p(feats2, v)
        for k in ("op", "cnt", "loop"):
            self.assertLess((l1[k][:, :25] - l2[k][:, :25]).abs().max().item(), 1e-4, k)


if __name__ == "__main__":
    unittest.main()
