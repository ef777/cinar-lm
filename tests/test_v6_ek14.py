"""V6-0 Ek 14: uyarlanır çapa. Ek 12 ile aynı metinler; sözcük sonu tokenı belirsizse (ambig_tokens.json) olay bir token sağda,
değilse Ek 12'deki yerinde; çıkarmanın ikinci olayı ilkinden bir token sonra."""
import os
import sys
import unittest

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
                os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "research", "v6"))]


class TestEk14(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import diag_ek7 as G
        cls.tok = G.DigitTokenizer().tok

    def test_same_texts_shift_only_ambiguous(self):
        from research.v6 import nlvars_adapt as AD, nlvars_lex as LX
        n_shift = n_ev = 0
        for st in (1, 2, 3, 57):
            a = LX.train_items(self.tok, 7, st, 12, name_rule=1, wordend=True)
            b = AD.train_items(self.tok, 7, st, 12, name_rule=1)
            self.assertEqual([x[0].text for x in a], [x[0].text for x in b])
            for (ra, ta), (rb, tb) in zip(a, b):
                self.assertEqual(ta, tb)
                self.assertEqual(ra.decl_pos, rb.decl_pos)
                self.assertEqual(ra.name_pos, rb.name_pos)
                self.assertEqual(len(ra.ev_pos), len(rb.ev_pos))
                for i, (pa, pb) in enumerate(zip(ra.ev_pos, rb.ev_pos)):
                    self.assertIn(pb - pa, (0, 1))
                    if pb != pa:                       # kayan olay: ya belirsiz sözcük sonu ya da kaymış bir olayın ardılı
                        prev_tok = int(rb.ids[pb - 1])
                        self.assertTrue(prev_tok in AD.AMBIG or (i > 0 and rb.ev_pos[i - 1] == pb - 1), (rb.text, i))
                        n_shift += 1
                    else:
                        self.assertNotIn(int(rb.ids[pa]), AD.AMBIG)
                    n_ev += 1
                self.assertLessEqual(max(rb.ev_pos), len(rb.ids) - 2)
        self.assertGreater(n_shift, 0)
        self.assertLess(n_shift, n_ev * 0.25)

    def test_ambig_list(self):
        from research.v6 import nlvars_adapt as AD
        ids = [int(i) for i in self.tok.kodla(" artır")]
        self.assertEqual(len(ids), 1)
        self.assertIn(ids[0], AD.AMBIG)
        for d in "0123456789":
            self.assertNotIn(int(self.tok.kodla(d)[0]), AD.AMBIG)

    def test_eval_sets_unchanged(self):
        from research.v6 import nlvars_adapt as AD, nlvars_lex as LX
        self.assertIs(AD.eval_items, LX.eval_items)


if __name__ == "__main__":
    unittest.main()
