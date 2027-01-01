"""V6-0 Ek 7 serbest Türkçe veri üreteci: derleme kesinliği, aile ayrımı, taşmasızlık, tohum ayrımı."""
import os
import random
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [ROOT, r"E:\code\turkce_llm\tok"]

from research.v5.v5g_bridge.bridge import DigitTokenizer  # noqa: E402
from research.v5_2.p8_integrated import nlvars_data as N  # noqa: E402
from research.v6 import nlvars_free as FR  # noqa: E402


class TestFree(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = DigitTokenizer().tok

    def test_compile_exact_all_regimes(self):
        """Olay programı (Z_64) her rejimde cevabı verir; değerler 0..9'dan taşmaz; tanım 4 ad."""
        for reg in ("train",) + FR.REGIMES:
            rng = random.Random(len(reg))
            for _ in range(150):
                fname, vnames, init, ops, q, ans = FR.sample_free(rng, reg)
                r, a = FR.render_free(self.tok, FR.FAMILIES[fname], vnames, init, ops, q, ans)
                R = N.execute_events(r.events)
                self.assertEqual(N.signed6(R[r.query_reg]), ans, (reg, r.text))
                self.assertTrue(all(0 <= v <= 9 for v in R[:4]), (reg, r.text))
                self.assertEqual(len(r.decl_pos), 4)
                self.assertEqual(r.ids[0], N.SORU_TOK)
                self.assertEqual(r.ids[-1], N.CEVAP_TOK)
                self.assertEqual(r.ev_pos, sorted(set(r.ev_pos)))

    def test_family_split(self):
        """Eğitim / doğrulama / test aileleri ayrık; rejimler doğru ailelerden örnekler; metinler aynı tam kalıbı paylaşmaz."""
        self.assertFalse(set(FR.TRAIN_FAM) & set(FR.VAL_FAM) or set(FR.TRAIN_FAM) & set(FR.TEST_FAM)
                         or set(FR.VAL_FAM) & set(FR.TEST_FAM))
        want = {"seen": FR.TRAIN_FAM, "val": FR.VAL_FAM, "new": FR.TEST_FAM}
        for reg in FR.REGIMES:
            rng = random.Random(1)
            fams = {FR.sample_free(rng, reg)[0] for _ in range(200)}
            self.assertEqual(fams, set(want[reg.split("_")[1]]), reg)
        rng = random.Random(2)
        self.assertEqual({FR.sample_free(rng, "train")[0] for _ in range(300)}, set(FR.TRAIN_FAM))
        keys = ("decl", "set", "copy", "swap", "add", "sub", "q")
        held = [FR.FAMILIES[f] for f in FR.VAL_FAM + FR.TEST_FAM]
        for f in FR.TRAIN_FAM:
            for k in keys:
                for h in held:
                    self.assertNotEqual(FR.FAMILIES[f][k], h[k], (f, k))

    def test_eval_seeds_differ_from_train(self):
        """Test/doğrulama soruları eğitim tohumundan gelen sorularla çakışmaz (ilk 2000 eğitim sorusu)."""
        tr = {r.text for st in range(1, 126) for r, _ in FR.train_items(self.tok, 0, st, 16)}
        for split in ("val", "test"):
            ev, _ = FR.eval_items(self.tok, split, "free_seen_iid", 256)
            self.assertLess(sum(r.text in tr for r, _ in ev), 3, split)

    def test_suffix(self):
        self.assertEqual([FR.suf(n, "acc") for n in "abkoxq"], ["a'yı", "b'yi", "k'yı", "o'yu", "x'i", "q'yü"])
        self.assertEqual([FR.suf(n, "dat") for n in "abkx"], ["a'ya", "b'ye", "k'ya", "x'e"])
        self.assertEqual([FR.suf(n, "gen") for n in "abou"], ["a'nın", "b'nin", "o'nun", "u'nun"])
        self.assertEqual([FR.suf(n, "abl") for n in "apx"], ["a'dan", "p'den", "x'ten"])

    def test_pool_excludes_heldout_and_is_exact(self):
        """Ek 8 havuzu: V1/T1/T2 kalıpları ve tutulan kökler yok; F1–F5 dahil; derleme kesin; metinler çeşitli."""
        from research.v6 import nlvars_pool as PL
        pats = [d for d, _ in PL.DECL] + [p for v in PL.POOL.values() for p in v]
        for f in FR.VAL_FAM + FR.TEST_FAM:
            for k in ("decl", "set", "copy", "swap", "add", "sub", "q"):
                self.assertNotIn(FR.FAMILIES[f][k], pats, (f, k))
        for p in pats:
            for root in PL.HELD_ROOTS:
                self.assertNotIn(root, p, p)
        for f in FR.TRAIN_FAM:
            for k in ("set", "copy", "swap", "add", "sub", "q"):
                self.assertIn(FR.FAMILIES[f][k], PL.POOL[k], (f, k))
        for sep in PL.OP_SEP + PL.DECL_PRE:
            for f in FR.VAL_FAM + FR.TEST_FAM:
                self.assertNotEqual(sep, FR.FAMILIES[f]["op_sep"])
                self.assertNotEqual(sep, FR.FAMILIES[f]["decl_pre"])
        texts = set()
        for st in range(1, 41):
            for r, _a in PL.train_items(self.tok, 0, st, 16, name_rule=1):
                R = N.execute_events(r.events)
                self.assertEqual(N.signed6(R[r.query_reg]), r.target, r.text)
                self.assertTrue(FR.names_ok(r, 1))
                texts.add(r.text)
        self.assertEqual(len(texts), 640)


if __name__ == "__main__":
    unittest.main()
