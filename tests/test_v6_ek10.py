"""V6-0 Ek 10 verisi (nlvars_frames): tutulan sözcükler eğitimde yok, yeni aileler eğitimden ve eski testten ayrı, derleme kesin,
değişken sayısı 2–6 (eğitim) / 2–4 (değerlendirme)."""
import collections
import os
import sys
import unittest

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), r"E:\code\turkce_llm\tok"]
from research.v5.v5g_bridge.bridge import DigitTokenizer  # noqa: E402
from research.v5_2.p8_integrated import nlvars_data as N  # noqa: E402
from research.v6 import nlvars_free as FR  # noqa: E402
from research.v6 import nlvars_frames as FM  # noqa: E402

KEYS = ("decl", "set", "copy", "swap", "add", "sub", "q")


class TestEk10Frames(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tk = DigitTokenizer()
        cls.train_pats = {p for v in FM.POOL.values() for p in v} | {d for d, _ in FM.DECL}

    def test_heldout_not_in_training(self):
        for p in self.train_pats | set(FM.OP_SEP) | set(FM.OP_PRE):
            for root in FM.HELD_EK10:
                self.assertNotIn(root, p, p)
        for p in self.train_pats:
            for root in FM.HELD_ALL:
                self.assertNotIn(root, p, p)

    def test_families_disjoint(self):
        for f in ("V1", "T1", "T2"):
            for k in KEYS:
                self.assertNotIn(FR.FAMILIES[f][k], self.train_pats, (f, k))
        for f, F in FM.FAM10.items():
            for k in KEYS:
                self.assertNotIn(F[k], self.train_pats, (f, k))
                for g in ("F1", "F2", "F3", "F4", "F5", "V1", "T1", "T2"):
                    self.assertNotEqual(F[k], FR.FAMILIES[g][k], (f, g, k))
            for k in ("decl_pre", "op_sep"):
                self.assertNotIn(F[k], FM.DECL_PRE + FM.OP_SEP + FM.OP_PRE, (f, k))
        v2, t3, t4 = (FM.FAM10[f] for f in ("V2", "T3", "T4"))
        for k in KEYS + ("decl_pre", "op_sep"):
            self.assertTrue(v2[k] != t3[k] and v2[k] != t4[k] and t3[k] != t4[k], k)

    def test_train_exact_and_nvars(self):
        nv, texts = collections.Counter(), set()
        for st in range(20):
            for r, _a in FM.train_items(self.tk.tok, 6, st, 16, name_rule=1):
                R = N.execute_events(r.events)
                self.assertEqual(N.signed6(R[r.query_reg]), r.target, r.text)
                self.assertTrue(FR.names_ok(r, 1))
                self.assertEqual(r.ev_pos, sorted(set(r.ev_pos)))
                nv[len(r.decl_pos)] += 1
                texts.add(r.text)
        self.assertEqual(set(nv), set(FM.TRAIN_NVARS))
        self.assertEqual(len(texts), 320)

    def test_eval_exact_and_seeds(self):
        tr = {r.text for st in range(10) for r, _ in FM.train_items(self.tk.tok, 6, st, 16, name_rule=1)}
        for split in ("val", "test"):
            for reg in FM.REGIMES10:
                items, skipped = FM.eval_items(self.tk.tok, split, reg, 64)
                self.assertEqual(len(items), 64)
                for r, _a in items:
                    R = N.execute_events(r.events)
                    self.assertEqual(N.signed6(R[r.query_reg]), r.target, r.text)
                    self.assertIn(len(r.decl_pos), FM.EVAL_NVARS)
                    self.assertTrue(FR.names_ok(r, 1))
                self.assertFalse(any(r.text in tr for r, _ in items))
        a = [r.text for r, _ in FM.eval_items(self.tk.tok, "val", "fr_new_ood", 16)[0]]
        b = [r.text for r, _ in FM.eval_items(self.tk.tok, "test", "fr_new_ood", 16)[0]]
        self.assertFalse(set(a) & set(b))

    def test_delegates_old_regimes(self):
        a = [r.text for r, _ in FM.eval_items(self.tk.tok, "test", "free_new_ood", 8)[0]]
        b = [r.text for r, _ in FR.eval_items(self.tk.tok, "test", "free_new_ood", 8)[0]]
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
