"""V5.2a+ birim testleri: Horner afin-monoid sayı okuyucu, ondalık kodlayıcı, BackEndP paketleri, nedensellik."""
import os
import sys
import unittest

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [ROOT, r"E:\code\turkce_llm\tok"]

from research.v5_2.v52p_model import (BackEndP, HornerReader, _bit_matrix, _dec_matrix)  # noqa: E402

# token türleri: 0 = diğer (tut), 1..10 = rakam 0..9 başlat, 11..20 = rakam 0..9 devam, 21 = mandal-tut
D_FEAT = 22


def handcrafted_reader() -> HornerReader:
    r = HornerReader(D_FEAT)
    with torch.no_grad():
        for lin in (r.act, r.dig, r.latch):
            lin.weight.zero_()
            lin.bias.zero_()
        big = 40.0
        r.act.weight[2, 0] = big           # diğer -> tut
        r.act.weight[2, 21] = big          # mandal token'ı -> tut
        for dgt in range(10):
            r.act.weight[0, 1 + dgt] = big          # başlat
            r.act.weight[1, 11 + dgt] = big         # devam
            r.dig.weight[dgt, 1 + dgt] = big
            r.dig.weight[dgt, 11 + dgt] = big
        r.latch.bias.fill_(-big)
        r.latch.weight[0, 21] = 2 * big    # yalnız mandal token'ında yakala
    return r


def feats(types):
    return torch.nn.functional.one_hot(torch.tensor(types), D_FEAT).float().unsqueeze(0)


def number_types(n: int):
    s = str(n)
    return [1 + int(s[0])] + [11 + int(c) for c in s[1:]]


class TestHorner(unittest.TestCase):
    def test_reads_numbers_mod64(self):
        r = handcrafted_reader()
        for n in (0, 7, 15, 16, 47, 63, 99, 123, 512):
            types = [0, 0] + number_types(n) + [0, 21, 0]
            L, _, _ = r(feats(types))
            self.assertEqual(int(L[0, -1].argmax()), n % 64, n)
            self.assertGreater(float(L[0, -1].max()), 0.99)

    def test_latch_keeps_first_number(self):
        # "r1 = (r1 + 47) % 64" kalıbı: 47'den sonra mandal, ardından 64 gelir; mandal 47'yi korumalı
        r = handcrafted_reader()
        types = number_types(47) + [21, 0] + number_types(64) + [0]
        L, _, _ = r(feats(types))
        self.assertEqual(int(L[0, -1].argmax()), 47)

    def test_causal_and_stream_equal(self):
        torch.manual_seed(0)
        r = HornerReader(16)
        a = torch.randn(2, 30, 16)
        L, _, _ = r(a)
        a2 = a.clone()
        a2[:, 20:] = torch.randn(2, 10, 16)
        L2, _, _ = r(a2)
        self.assertLess(float((L[:, :20] - L2[:, :20]).abs().max()), 1e-6)
        L_a, _, st = r(a[:, :13])
        L_b, _, _ = r(a[:, 13:], st)
        self.assertLess(float((torch.cat([L_a, L_b], 1) - L).abs().max()), 1e-5)
        self.assertLess(float((L.sum(-1) - 1).abs().max()), 1e-4)

    def test_decimal_and_bits(self):
        dm, bm = _dec_matrix(), _bit_matrix()
        for x in (0, 9, 10, 47, 63):
            self.assertEqual(int(dm[x, :7].argmax()), x // 10)
            self.assertEqual(int(dm[x, 7:].argmax()), x % 10)
            self.assertEqual(sum(int(bm[x, k]) << k for k in range(6)), x)
        be = BackEndP("noproc", d=16, d_lm=32)
        L = torch.nn.functional.one_hot(torch.tensor([[5, 47]]), 64).float()
        bits = be.imm_from_L(L)
        self.assertEqual(tuple(bits.shape), (1, 2, 6, 2))
        self.assertEqual([int(bits[0, 1, k].argmax()) for k in range(6)], [(47 >> k) & 1 for k in range(6)])


class TestV52pIntegration(unittest.TestCase):
    def test_full_model_causal_with_horner(self):
        """CinarV52LM + ParserP (Horner) + BackEndP (ondalık): gelecek token'lar geçmiş logitleri değiştirmez; köprü etkili."""
        from tests.test_v52a import tiny_v52
        from research.v5_2.v52p_model import ParserP
        M = tiny_v52()
        torch.manual_seed(5)
        M.parser = ParserP(d_lm=64, n_feats=6, d=32, n=2).eval()
        M.backend = BackEndP("bridge", d=32, d_lm=64).eval()
        with torch.no_grad():
            M.parser.heads.op.bias.fill_(0.0)
            M.parser.heads.op.bias[0] = -8.0
            M.backend.gate.bias.fill_(6.0)
            torch.nn.init.normal_(M.backend.r_out.weight, std=0.5)
        x = torch.randint(0, 64000, (1, 40))
        x2 = x.clone()
        x2[0, 25:] = torch.randint(0, 64000, (15,))
        with torch.no_grad():
            a, b = M(x), M(x2)
            M.bridge_on = False
            c = M(x)
        self.assertLess((a[0, :25] - b[0, :25]).abs().max().item(), 1e-4)
        self.assertGreater((a - c).abs().max().item(), 1e-3)

    # Köprülü akış == tam geçiş testi tests/test_p9_stream.py'de (KESİN motor); eski V5-F motoru LM hafıza durumlarını
    # parçalar arasında taşımadığı için tam geçişe eşit değildir (P9 bulgusu, research/v5_2/p9_stream/DESIGN_P9.md §1).


if __name__ == "__main__":
    unittest.main()
