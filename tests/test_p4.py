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


@unittest.skipUnless(HAS, "tokenizer/core yok")
class TestP4BatchedEvst(unittest.TestCase):
    """Ek 3: toplu doğrulama, sıralı (ön kayıtlı) döngüyle aynı örnekler verildiğinde birebir aynı."""

    @classmethod
    def setUpClass(cls):
        cls.tk = DigitTokenizer()
        rng = random.Random(3)
        ss = make_samples(rng, 10, 8, 4, 0, 15, False)
        cls.b = pack([render_sample(s, "python", cls.tk) for s in ss], conv=True)
        cls.m = BridgeModel(d=32, n=1).eval()

    def _noisy_logits(self, seed):
        import torch.nn.functional as F
        g = torch.Generator().manual_seed(seed)
        tc = true_choice(self.b)
        sizes = {"op": None, "dst": None, "src1": None, "src2": None, "imm": 2, "q": None}
        with torch.no_grad():
            ref = self.m.heads(self.m.body(self.b["ids"], self.b["valid"]))
        lg = {}
        for k, v in ref.items():
            oh = F.one_hot(tc[k], v.shape[-1]).float()
            lg[k] = 3.8 * oh + torch.randn(v.shape, generator=g)
        return lg

    def test_batched_equals_individual(self):
        from research.v5_2.p4_supervision.train_p4 import choice_sample, run_choices_batched
        lg = self._noisy_logits(0)
        g = torch.Generator().manual_seed(5)
        chs = [choice_sample(lg, g) for _ in range(4)]
        got = run_choices_batched(self.m, chs, self.b["valid"])
        for j, c in enumerate(chs):
            self.assertTrue(torch.equal(got[j], run_choice(self.m, c, self.b["valid"])), j)

    def test_evst_verify_equals_sequential(self):
        from research.v5_2.p4_supervision import train_p4 as T
        for seed in range(4):
            lg = self._noisy_logits(10 + seed)
            ch0 = T.choice_argmax(lg)
            unl = torch.tensor([i % 3 != 0 for i in range(self.b["ids"].shape[0])])
            g1 = torch.Generator().manual_seed(100 + seed)
            got_ch, got_ver, got_n = T.evst_verify(self.m, dict(ch0), lg, self.b, unl, g1, 4)
            # ön kayıtlı sıralı döngü, aynı örnek akışıyla (kırılma sonucu değiştirmez; örnekler önceden çekilir)
            g2 = torch.Generator().manual_seed(100 + seed)
            samples = [T.choice_sample(lg, g2) for _ in range(3)]
            ch = dict(ch0)
            ok = (run_choice(self.m, ch, self.b["valid"]) == self.b["target"]) & unl
            verified = ok.clone()
            n_bs = 0
            for chs in samples:
                if not bool((unl & ~verified).any()):
                    break
                oks = (run_choice(self.m, chs, self.b["valid"]) == self.b["target"]) & unl & ~verified
                for k in ch:
                    mm = oks.view(-1, *([1] * (ch[k].dim() - 1)))
                    ch[k] = torch.where(mm, chs[k], ch[k])
                n_bs += int(oks.sum())
                verified |= oks
            self.assertTrue(torch.equal(got_ver, verified), seed)
            self.assertEqual(got_n, n_bs)
            for k in ch:
                self.assertTrue(torch.equal(got_ch[k], ch[k]), (seed, k))


class TestP4XpuSafeLoss(unittest.TestCase):
    """XPU duzeltmesi (2026-12-28): float-maske safe_ce / parse_loss_rows, eski boolean-indeksleme surumuyle esdeger."""

    @staticmethod
    def _ref_ce(logits, target, weight=None):
        m = target != -100
        if not bool(m.any()):
            return logits.sum() * 0.0
        return torch.nn.functional.cross_entropy(logits[m], target[m], weight=weight)

    def test_safe_ce_equivalent(self):
        from research.v5_2.p4_supervision.train_p4 import safe_ce
        g = torch.Generator().manual_seed(0)
        for trial in range(20):
            n, c = 37, 9
            lg = torch.randn(n, c, generator=g, dtype=torch.float64)
            t = torch.randint(0, c, (n,), generator=g)
            t[torch.rand(n, generator=g) < (0.0 if trial == 0 else 0.4)] = -100
            if trial == 1:
                t[:] = -100
            w = (torch.rand(c, generator=g, dtype=torch.float64) * 9 + 1) if trial % 2 else None
            a, r = safe_ce(lg, t, w), self._ref_ce(lg, t, w)
            self.assertAlmostEqual(float(a), float(r), places=10)

    def test_parse_loss_rows_equivalent(self):
        from research.v5_2.p4_supervision import train_p4 as T
        g = torch.Generator().manual_seed(1)
        B, L = 6, 11
        lg = {"op": torch.randn(B, L, T.NUM_OPS, generator=g, dtype=torch.float64),
              "dst": torch.randn(B, L, T.R_MAX, generator=g, dtype=torch.float64),
              "src1": torch.randn(B, L, T.R_MAX, generator=g, dtype=torch.float64),
              "src2": torch.randn(B, L, T.R_MAX, generator=g, dtype=torch.float64),
              "imm": torch.randn(B, L, 6, 2, generator=g, dtype=torch.float64),
              "q": torch.randn(B, T.R_MAX, generator=g, dtype=torch.float64)}

        def lab_like(shape, c):
            x = torch.randint(0, c, shape, generator=g)
            x[torch.rand(shape, generator=g) < 0.3] = -100
            return x
        lab = {"op": lab_like((B, L), T.NUM_OPS), "dst": lab_like((B, L), T.R_MAX), "src1": lab_like((B, L), T.R_MAX),
               "src2": lab_like((B, L), T.R_MAX), "imm_bits": lab_like((B, L, 6), 2),
               "query": torch.randint(0, T.R_MAX, (B,), generator=g)}
        rows = torch.tensor([True, False, True, True, False, False])
        w_op = torch.full((T.NUM_OPS,), 10.0, dtype=torch.float64)
        w_op[T.NOP] = 1.0
        r = rows
        ref = self._ref_ce(lg["op"][r].reshape(-1, T.NUM_OPS), lab["op"][r].reshape(-1), w_op)
        for k in ("dst", "src1", "src2"):
            ref = ref + self._ref_ce(lg[k][r].reshape(-1, T.R_MAX), lab[k][r].reshape(-1))
        ref = ref + self._ref_ce(lg["imm"][r].reshape(-1, 2), lab["imm_bits"][r].reshape(-1))
        ref = ref + self._ref_ce(lg["q"][r], lab["query"][r])
        got = T.parse_loss_rows(lg, lab, rows, 10.0)
        self.assertAlmostEqual(float(got), float(ref), places=10)
        self.assertEqual(float(T.parse_loss_rows(lg, lab, torch.zeros(B, dtype=torch.bool), 10.0)), 0.0)


if __name__ == "__main__":
    unittest.main()
