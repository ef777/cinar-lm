"""V6-0 Ek 12 verisi (nlvars_lex) ve el yazısı kümesi H12: tutulan kökler ve yeni bağlaçlar eğitimde yok, derleme kesin, ulaçlar
cümle sonunda durmuyor, H12 cevapları bağımsız işlem dizisiyle tutarlı."""
import os
import re
import sys
import unittest

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), r"E:\code\turkce_llm\tok"]
from research.v5.v5g_bridge.bridge import DigitTokenizer  # noqa: E402
from research.v5_2.p8_integrated import nlvars_data as N  # noqa: E402
from research.v6 import nlvars_free as FR  # noqa: E402
from research.v6 import nlvars_lex as LX  # noqa: E402
from research.v6.hand12 import H12, simulate  # noqa: E402

WORD = r"(?<![a-zçğıöşü])"


class TestEk12Lex(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tk = DigitTokenizer()
        cls.train_texts = [r.text for st in range(0, 3000, 6) for r, _ in LX.train_items(cls.tk.tok, 6, st, 6, name_rule=1)]

    def test_hand_answers(self):
        self.assertEqual(len(H12), 40)
        for t, d, a in H12:
            self.assertEqual(simulate(d), a, t)

    def test_held_roots_and_new_strings_not_in_training(self):
        blob = "\n".join(self.train_texts)
        pool = "\n".join(sum(LX.POOL12.values(), []) + LX.Q12 + [d for d, _ in LX.DECL12] + LX.DECL_PRE12 + LX.OP_SEP12)
        for h in LX.HELD12:
            self.assertIsNone(re.search(WORD + re.escape(h), blob), h)
            self.assertNotIn(h, pool)
        for s in LX.NEW_STRINGS:
            self.assertNotIn(s, pool)
            for nm, gen in (("a", "a'nın"), ("c", "c'nin")):   # soru biçimleri eğitim metinlerinde de yok
                self.assertNotIn(s.replace("{q.gen}", gen).replace("{q}", nm), blob, s)

    def test_train_exact_no_dangling_converb(self):
        conv_words = {p.split("^", 1)[1] for p in LX.CONV12}
        for st in range(20):
            for r, _a in LX.train_items(self.tk.tok, 7, st, 16, name_rule=1):
                R = N.execute_events(r.events)
                self.assertEqual(N.signed6(R[r.query_reg]), r.target, r.text)
                self.assertTrue(FR.names_ok(r, 1))
                self.assertEqual(r.ev_pos, sorted(set(r.ev_pos)))
                for w in conv_words:       # ulaç hemen ardından nokta / noktalı virgül ile bitmez
                    self.assertNotIn(w + ".", r.text, r.text)
                    self.assertNotIn(w + ";", r.text, r.text)

    def test_eval_exact_and_splits(self):
        tr = set(self.train_texts)
        for split in ("val", "test"):
            for reg in LX.REGIMES12:
                items, _ = LX.eval_items(self.tk.tok, split, reg, 48)
                self.assertEqual(len(items), 48)
                for r, _a in items:
                    R = N.execute_events(r.events)
                    self.assertEqual(N.signed6(R[r.query_reg]), r.target, r.text)
                    self.assertTrue(FR.names_ok(r, 1))
                self.assertFalse(any(r.text in tr for r, _ in items))
        from research.v6 import nlvars_infl as NI
        a = [r.text for r, _ in LX.eval_items(self.tk.tok, "test", "ci_new_ood", 8)[0]]
        b = [r.text for r, _ in NI.eval_items(self.tk.tok, "test", "ci_new_ood", 8)[0]]
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
