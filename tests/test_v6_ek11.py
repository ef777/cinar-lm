"""V6-0 Ek 11 verisi (nlvars_infl): doğrulama / test çekim türleri eğitimde yok, derleme kesin, bölmeler ayrık, çekim yardımcısı
elle denetlenmiş örneklerle tutarlı."""
import os
import re
import sys
import unittest

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), r"E:\code\turkce_llm\tok"]
from research.v5.v5g_bridge.bridge import DigitTokenizer  # noqa: E402
from research.v5_2.p8_integrated import nlvars_data as N  # noqa: E402
from research.v6 import nlvars_free as FR  # noqa: E402
from research.v6 import nlvars_infl as NI  # noqa: E402
from research.v6 import tr_inflect as I  # noqa: E402

KEYS = ("set", "copy", "swap", "add", "sub")


def verb_forms(F):
    """Ailedeki çekimli fiil (^ sonrası, yer tutucusuz kısım)."""
    return [F[k].split("^", 1)[1] for k in KEYS]


class TestEk11Infl(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tk = DigitTokenizer()
        cls.train_texts = [r.text for st in range(0, 3000, 6) for r, _ in NI.train_items(cls.tk.tok, 6, st, 6, name_rule=1)]

    def test_inflector_samples(self):
        exp = {("artır", "prog1pl"): "artırıyoruz", ("ekle", "prog1pl"): "ekliyoruz", ("ilave et", "fut1pl"): "ilave edeceğiz",
               ("yap", "aor1pl"): "yaparız", ("ver", "aor1pl"): "veririz", ("ekle", "aor1pl"): "ekleriz",
               ("yükselt", "past1pl"): "yükselttik", ("ata", "pass_prog3sg"): "atanıyor", ("takas et", "cv_dikten"): "takas ettikten sonra",
               ("düşür", "cv_inca"): "düşürünce", ("kopyala", "cv_ip"): "kopyalayıp", ("değiştir", "cv_arak"): "değiştirerek",
               ("çoğalt", "past3sg"): "çoğalttı", ("güncelle", "nec1pl"): "güncellemeliyiz"}
        for (r, k), v in exp.items():
            self.assertEqual(I.inflect(r, k), v)

    def test_val_test_forms_not_in_training(self):
        forms = [v for f in NI.VAL11 + NI.TEST11 for v in verb_forms(NI.FAM11[f])]
        blob = "\n".join(self.train_texts)
        for v in forms:
            self.assertIsNone(re.search(r"(?<![a-zçğıöşü])" + re.escape(v) + r"(?![a-zçğıöşü])", blob), v)
        pool = {p for v in NI.POOL11.values() for p in v}
        for v in forms:
            self.assertFalse(any(re.search(r"(?<![a-zçğıöşü])" + re.escape(v) + r"(?![a-zçğıöşü])", p) for p in pool), v)

    def test_kinds_disjoint(self):
        a, b, c = set(NI.TRAIN_KINDS), set(NI.VAL_KINDS), set(NI.TEST_KINDS)
        self.assertFalse(a & b or a & c or b & c)
        val_forms = {v for f in NI.VAL11 for v in verb_forms(NI.FAM11[f])}
        test_forms = {v for f in NI.TEST11 for v in verb_forms(NI.FAM11[f])}
        self.assertFalse(val_forms & test_forms)

    def test_train_exact_and_infl_share(self):
        n_infl = 0
        pool = [p.split("^", 1)[1].split(" ")[0] for v in NI.POOL11.values() for p in v]
        for st in range(20):
            for r, _a in NI.train_items(self.tk.tok, 7, st, 16, name_rule=1):
                R = N.execute_events(r.events)
                self.assertEqual(N.signed6(R[r.query_reg]), r.target, r.text)
                self.assertTrue(FR.names_ok(r, 1))
                self.assertEqual(r.ev_pos, sorted(set(r.ev_pos)))
                n_infl += any(w in r.text for w in pool if len(w) > 6)
        self.assertGreater(n_infl, 200)      # 320 örneğin çoğunda en az bir çekimli işlem

    def test_eval_exact_and_splits(self):
        tr = set(self.train_texts)
        for split in ("val", "test"):
            for reg in NI.REGIMES11:
                items, _ = NI.eval_items(self.tk.tok, split, reg, 48)
                self.assertEqual(len(items), 48)
                for r, _a in items:
                    R = N.execute_events(r.events)
                    self.assertEqual(N.signed6(R[r.query_reg]), r.target, r.text)
                    self.assertTrue(FR.names_ok(r, 1))
                self.assertFalse(any(r.text in tr for r, _ in items))
        a = [r.text for r, _ in NI.eval_items(self.tk.tok, "test", "fr_new_ood", 8)[0]]
        from research.v6 import nlvars_frames as FM
        b = [r.text for r, _ in FM.eval_items(self.tk.tok, "test", "fr_new_ood", 8)[0]]
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
