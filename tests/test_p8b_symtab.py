"""P8b Ek 1 sembol tablosu: (i) parçalı akış == tam geçiş, (ii) el ile kurulmuş ağırlıklarla bağlama doğru, (iii) ad tablosu."""
import os
import sys
import unittest

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [ROOT, r"E:\code\turkce_llm\tok"]

from research.v5_2.p8_integrated.symtab import NAME_DIM, PointerSymbolTable  # noqa: E402


def toy_table(V=50, n=10):
    name_id = torch.zeros(V, dtype=torch.long)
    for t in range(1, n + 1):
        name_id[t] = t
        name_id[20 + t] = t          # aynı adın ikinci token biçimi (ör. '(s' / ' s')
    g = torch.Generator().manual_seed(0)
    vec = torch.randn(n + 1, NAME_DIM, generator=g)
    vec = vec / vec.norm(dim=-1, keepdim=True)
    vec[0] = 0
    return name_id, vec


class TestSymtab(unittest.TestCase):
    def test_stream_equals_full(self):
        torch.manual_seed(0)
        nid, vec = toy_table()
        m = PointerSymbolTable(16, nid, vec, K=4, W_ptr=5).eval()
        with torch.no_grad():
            m.decl.bias.fill_(0.0)
        a = torch.randn(2, 37, 16)
        ids = torch.randint(0, 50, (2, 37))
        valid = torch.ones(2, 37)
        with torch.no_grad():
            pf, gf, df, _ = m(a, ids, valid)
            for C in (1, 6, 37):
                st = None
                outs = []
                for s in range(0, 37, C):
                    p, g, d, st = m(a[:, s:s + C], ids[:, s:s + C], valid[:, s:s + C], st)
                    outs.append(p["dst"])
                self.assertLess((torch.cat(outs, 1) - pf["dst"]).abs().max().item(), 1e-5, f"C={C}")

    def test_handset_binding(self):
        """Tanımlar 1,2,3 (yuva 0,1,2); sonra ad 22 (= ad 2'nin başka token biçimi) sorgulanınca yuva 1 seçilmeli."""
        nid, vec = toy_table()
        d = 8
        m = PointerSymbolTable(d, nid, vec, K=4, W_ptr=3).eval()
        with torch.no_grad():
            m.decl.weight.zero_(); m.decl.weight[0, 0] = 20.0; m.decl.bias.fill_(-10.0)   # a[...,0]=1 -> tanım
            m.pq.weight.zero_(); m.pq.bias.zero_(); m.pk.weight.zero_(); m.pk.bias.zero_()
            m.rel.zero_(); m.rel[:, 0] = 10.0                                               # işaretçi: kendi token'ı
            m.log_tau.fill_(3.0)
        ids = torch.tensor([[1, 2, 3, 0, 22]])
        a = torch.zeros(1, 5, d)
        a[0, :3, 0] = 1.0
        with torch.no_grad():
            p, g, dl, st = m(a, ids, torch.ones(1, 5))
        self.assertEqual(int(p["dst"][0, 4].argmax()), 1)
        self.assertGreater(float(p["dst"][0, 4, 1]), 0.95)
        self.assertAlmostEqual(float(st["w"][0, :3].sum()), 3.0, places=3)

    def test_stream_equals_full_mode2(self):
        torch.manual_seed(1)
        nid, vec = toy_table()
        m = PointerSymbolTable(16, nid, vec, K=4, W_ptr=5, mode=2).eval()
        with torch.no_grad():
            m.decl.bias.fill_(0.0)
            m.krank.normal_()
        a = torch.randn(2, 37, 16)
        ids = torch.randint(0, 50, (2, 37))
        valid = torch.ones(2, 37)
        with torch.no_grad():
            pf, gf, df, _ = m(a, ids, valid)
            for C in (1, 6, 37):
                st = None
                outs = []
                for s in range(0, 37, C):
                    p, g, d, st = m(a[:, s:s + C], ids[:, s:s + C], valid[:, s:s + C], st)
                    outs.append(p["src1"])
                self.assertLess((torch.cat(outs, 1) - pf["src1"]).abs().max().item(), 1e-5, f"C={C}")

    def test_mode2_rank_pointer_ignores_token_form(self):
        """Ek 2: 'takas(x, y' kalıbı iki farklı token bölünmesiyle ('(x' tek token / '(' + 'x'); dst işaretçisi 'ikinci en yakın ad'
        (rank 1) olarak kurulunca, iki bölünmede de ve görülmemiş ad biçimiyle aynı yuva seçilmeli."""
        nid, vec = toy_table()
        d = 8
        m = PointerSymbolTable(d, nid, vec, K=4, W_ptr=6, mode=2).eval()
        with torch.no_grad():
            m.decl.weight.zero_(); m.decl.weight[0, 0] = 20.0; m.decl.bias.fill_(-10.0)
            m.pq.weight.zero_(); m.pq.bias.zero_(); m.pq.bias[0] = 1.0                    # dst sorgusu sabit
            m.krank.zero_(); m.krank[1, 0] = 60.0                                           # rank 1 = ikinci en yakın ad
            m.log_tau.fill_(3.0)
        for seq in ([1, 2, 3, 0, 22, 0, 3], [1, 2, 3, 0, 0, 2, 0, 23]):                  # tanım 1,2,3; sonra (x, y)
            ids = torch.tensor([seq])
            a = torch.zeros(1, len(seq), d)
            a[0, :3, 0] = 1.0
            with torch.no_grad():
                p, g, dl, st = m(a, ids, torch.ones(1, len(seq)))
            self.assertEqual(int(p["dst"][0, -1].argmax()), 1, seq)
            self.assertGreater(float(p["dst"][0, -1, 1]), 0.95, seq)

    def test_mode1_unchanged_params(self):
        nid, vec = toy_table()
        torch.manual_seed(3)
        m1 = PointerSymbolTable(16, nid, vec, K=4, W_ptr=5)
        names = [n for n, _ in m1.named_parameters()]
        self.assertEqual(names, ["rel", "log_tau", "decl.weight", "decl.bias", "pq.weight", "pq.bias", "pk.weight", "pk.bias",
                                 "gate.weight", "gate.bias"])
        torch.manual_seed(3)
        m1b = PointerSymbolTable(16, nid, vec, K=4, W_ptr=5, mode=1)
        for (n, x), (_, y) in zip(m1.state_dict().items(), m1b.state_dict().items()):
            self.assertTrue(torch.equal(x, y), n)
        self.assertIsNone(m1.name_input(torch.tensor([[1, 2]])))

    def test_rule1_ctx_stream_equals_full(self):
        """V6-0 Ek 7: bağlama bağlı sözcük başı koşuluyla (önceki token) parçalı akış == tam geçiş."""
        torch.manual_seed(2)
        nid, vec = toy_table()
        g = torch.Generator().manual_seed(5)
        starts = torch.rand(50, generator=g) < 0.5
        ends = torch.rand(50, generator=g) < 0.5
        m = PointerSymbolTable(16, nid, vec, K=4, W_ptr=5, mode=2, word_flags=(starts, ends)).eval()
        with torch.no_grad():
            m.decl.bias.fill_(0.0)
            m.krank.normal_()
            m.name_in.normal_()
        a = torch.randn(2, 37, 16)
        ids = torch.randint(0, 50, (2, 37))
        valid = torch.ones(2, 37)
        with torch.no_grad():
            pf, gf, df, _ = m(a, ids, valid)
            xf = m.name_input(ids)
            for C in (1, 6, 37):
                st = m.init_state(2, a.device)
                outs, xs = [], []
                for s in range(0, 37, C):
                    xs.append(m.name_input(ids[:, s:s + C], st["last_end"]))
                    p, g_, d, st = m(a[:, s:s + C], ids[:, s:s + C], valid[:, s:s + C], st)
                    outs.append(p["src1"])
                self.assertLess((torch.cat(outs, 1) - pf["src1"]).abs().max().item(), 1e-5, f"C={C}")
                self.assertTrue(torch.equal(torch.cat(xs, 1), xf), f"C={C}")

    def test_rule1_real_tokenizer(self):
        """Gerçek ekintok: (i) orijinal nl_vars biçiminde rule 1 = rule 0 ad kümesi, (ii) serbest biçimde hâl ekleri ('yı, 'e),
        've', sözcük içi tek harf ad DEĞİL; ad yuvaları ad, (iii) tensör name_index == name_index_list."""
        import random
        from research.v5.v5g_bridge.bridge import DigitTokenizer
        from research.v5_2.p8_integrated import nlvars_data as N
        from research.v5_2.p8_integrated.symtab import get_name_table, get_word_flags, name_index_list
        from research.v6 import nlvars_free as FR
        tok = DigitTokenizer().tok
        nid1, vec1, _ = get_name_table(1)
        m = PointerSymbolTable(8, nid1, vec1, K=4, mode=2, word_flags=get_word_flags())
        items, _ = N.eval_items(tok, "test", "ood", 64)
        for r, _a in items:
            i0, i1 = name_index_list(r.ids, 0), name_index_list(r.ids, 1)
            self.assertEqual(i0, i1, r.text)
            self.assertEqual(m.name_index(torch.tensor([r.ids]))[0].tolist(), i1)
        rng = random.Random(0)
        n_ok = 0
        for fam in FR.FAMILIES:
            for _ in range(20):
                init, ops, q, ans = FR.gen_vars_nowrap(rng, 6, ["p", "q", "r", "s"])
                r, _a = FR.render_free(tok, FR.FAMILIES[fam], ["p", "q", "r", "s"], init, ops, q, ans)
                ni = name_index_list(r.ids, 1)
                self.assertEqual(m.name_index(torch.tensor([r.ids]))[0].tolist(), ni)
                for t, v in zip(r.ids, ni):
                    if v:
                        s = tok.coz([t])
                        self.assertEqual(len([c for c in s if c.isalpha()]), 1, (fam, s))
                        self.assertNotIn(s.lstrip()[:1], ("'", "\u2019"), (fam, s))
                n_ok += int(FR.names_ok(r, 1))
        self.assertEqual(n_ok, 20 * len(FR.FAMILIES))


if __name__ == "__main__":
    unittest.main()
