"""V6-0 Ek 13: sözcük sonrası çapası. Ek 12 ile aynı metinler; her olay tam bir token sağda; olay tokenından önceki token
çapa sözcüğünün son tokenı (nedensel ayrıştırıcı sözcüğün bittiğini görür)."""
import os
import sys
import unittest

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
                os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "research", "v6"))]


class TestEk13(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import diag_ek7 as G
        cls.tok = G.DigitTokenizer().tok

    def test_same_texts_shifted_by_one(self):
        from research.v6 import nlvars_lex as LX, nlvars_post as PO
        for st in (1, 2, 3, 57):
            a = LX.train_items(self.tok, 7, st, 12, name_rule=1, wordend=True)
            b = PO.train_items(self.tok, 7, st, 12, name_rule=1)
            self.assertEqual([x[0].text for x in a], [x[0].text for x in b])
            for (ra, ta), (rb, tb) in zip(a, b):
                self.assertEqual([p + 1 for p in ra.ev_pos], list(rb.ev_pos))
                self.assertEqual(ta, tb)
                self.assertEqual(ra.decl_pos, rb.decl_pos)
                self.assertEqual(ra.name_pos, rb.name_pos)
                self.assertLessEqual(max(rb.ev_pos), len(rb.ids) - 2)   # CEVAP tokenından önce

    def test_eval_sets_unchanged(self):
        from research.v6 import nlvars_lex as LX, nlvars_post as PO
        self.assertIs(PO.eval_items, LX.eval_items)


if __name__ == "__main__":
    unittest.main()
