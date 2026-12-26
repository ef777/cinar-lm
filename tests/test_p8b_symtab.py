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


if __name__ == "__main__":
    unittest.main()
