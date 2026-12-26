"""V5.2a birim testleri (CPU, küçük rastgele LM): özellik kopyası, köprü-kapalı kimliği, nedensellik,
akış == tam, durumlu çekirdek == V5-G çekirdeği, veri ayrımı."""
import os
import random
import sys
import unittest

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [REPO, r"E:\code\turkce_llm\tok"]

from research.v5.v5f_lm.cinar_v5_lm import CinarV5LM  # noqa: E402
from research.v5.v5g_bridge.bridge import NOP, OP2ID, R_MAX, TokenSyncCPU, DigitTokenizer  # noqa: E402
from research.v5_2 import v52_data as D  # noqa: E402
from research.v5_2.v52_model import (  # noqa: E402
    BackEnd, CinarV52LM, Parser, StatefulCore, lm_features, oracle_packets52, packets_from_logits,
)

TINY = dict(V=64064, d=64, n=4, h=4, hg=8, T_max=256, w_pencere=16, hp_katmanlar=[1], hp_m=6, backbone="cinar_v4",
            use_monoid=True, use_slot=True, use_stack=True, use_think=True, stack_cap=12, k_think=2, v4_gate_bias=-2.5,
            use_v5_exec=True, use_v5_router=False, use_v5_act=True)


def tiny_v52(kind="bridge", open_bridge=True):
    torch.manual_seed(0)
    M = CinarV52LM(TINY, kind=kind, d_a=32, n_a=2, T_max=512).eval()
    if open_bridge:
        with torch.no_grad():
            M.parser.heads.op.bias.fill_(0.0)
            M.parser.heads.op.bias[NOP] = -8.0          # her token bir olay
            M.parser.heads.op.bias[OP2ID["ADDI"]] = 4.0
            M.backend.gate.bias.fill_(6.0)              # kapı açık
            torch.nn.init.normal_(M.backend.r_out.weight, std=0.5)
    return M


class TestV52a(unittest.TestCase):
    def test_lm_features_exact_copy(self):
        torch.manual_seed(1)
        M = CinarV5LM(**TINY).eval()
        x = torch.randint(0, 64000, (2, 40))
        with torch.no_grad():
            z, feats = lm_features(M, x)
            self.assertEqual(len(feats), TINY["n"] + 2)
            self.assertTrue(torch.equal(M.cik(M.s(z)), M(x)))

    def test_bridge_off_is_original_lm(self):
        M = tiny_v52()
        base = CinarV5LM(**TINY).eval()
        base.load_state_dict(M.lm_only_state_dict(), strict=True)
        x = torch.randint(0, 64000, (2, 30))
        M.bridge_on = False
        with torch.no_grad():
            self.assertTrue(torch.equal(M(x), base(x)))
            M.bridge_on = True
            self.assertGreater((M(x) - base(x)).abs().max().item(), 1e-3)   # açıkken gerçekten etkili

    def test_bridge_is_causal(self):
        M = tiny_v52()
        x = torch.randint(0, 64000, (1, 48))
        x2 = x.clone()
        x2[0, 30:] = torch.randint(0, 64000, (18,))
        with torch.no_grad():
            a, b = M(x), M(x2)
        self.assertLess((a[0, :30] - b[0, :30]).abs().max().item(), 1e-4)
        self.assertGreater((a[0, 30:] - b[0, 30:]).abs().max().item(), 1e-3)

    def test_right_padding_invariance(self):
        """Sağdan dolgu ve toplu işleme, içerik konumlarının logitlerini değiştirmez (dolgu sızıntısı yok)."""
        M = tiny_v52()
        torch.manual_seed(3)
        x1 = torch.randint(0, 64000, (1, 30))
        x2 = torch.randint(0, 64000, (1, 48))
        xb = torch.full((2, 48), 64022, dtype=torch.long)
        xb[0, :30], xb[1] = x1[0], x2[0]
        vb = torch.zeros(2, 48)
        vb[0, :30], vb[1] = 1.0, 1.0
        with torch.no_grad():
            solo = M(x1, valid=torch.ones(1, 30))
            batch = M(xb, valid=vb)
        self.assertLess((solo[0] - batch[0, :30]).abs().max().item(), 1e-4)

    def test_parser_and_core_streaming_equal_full(self):
        torch.manual_seed(2)
        p = Parser(d_lm=64, n_feats=6, d=32, n=2, W=16).eval()
        be = BackEnd("bridge", d=32, d_lm=64).eval()
        with torch.no_grad():
            p.heads.op.bias.fill_(0.0)
            p.heads.op.bias[NOP] = -8.0
        T = 100
        feats = [torch.randn(1, T, 64) for _ in range(6)]
        valid = torch.ones(1, T)
        with torch.no_grad():
            a_full, lg_full = p(feats, valid)
            pv_full = be.core_values(packets_from_logits(lg_full), valid)[0]
            cache = p.init_stream(1, "cpu")
            st = be.core.init_state(1, "cpu")
            outs, pvs = [], []
            for s in range(0, T, 37):
                a_c, lg_c = p.stream([f[:, s:s + 37] for f in feats], cache)
                pv, _, st = be.core_values(packets_from_logits(lg_c), torch.ones(1, a_c.shape[1]), state=st)
                outs.append(a_c)
                pvs.append(pv)
        self.assertLess((torch.cat(outs, 1) - a_full).abs().max().item(), 1e-4)
        self.assertLess((torch.cat(pvs, 1) - pv_full).abs().max().item(), 1e-4)

    def test_stateful_core_matches_v5g_core(self):
        torch.manual_seed(3)
        tk = DigitTokenizer()
        s = D.sample_regime(random.Random(5), "iid")
        b = D.pack52([D.render52(s, "python", tk)])
        P = oracle_packets52(b)
        sc = StatefulCore()
        n = sc.load_core()
        self.assertEqual(n, 9)
        sc.st_gate = False
        ref = TokenSyncCPU()
        ref.load_core()
        ref.st_gate = False
        Pref = {k: v for k, v in P.items() if k != "q"}
        Pref["q"] = P["q"][:, -1]
        with torch.no_grad():
            lg_ref = ref(Pref, b["valid"])["logits"]
            be = BackEnd("bridge", d=8, d_lm=8)
            pv, _, _ = be.core_values(P, b["valid"])
        c = int(b["cevap"][0])
        self.assertLess((pv[0, c] - lg_ref[0].softmax(-1)).abs().max().item(), 1e-4)
        self.assertEqual(int(pv[0, c].argmax()), s.target)
        self.assertEqual(sc.state_bytes(), 512)

    def test_data_separation(self):
        rng = random.Random(0)
        for _ in range(200):
            s = D.sample_lit_program(rng)
            self.assertTrue(all(i.op == OP2ID["SET"] for i in s.instrs))
            self.assertTrue(all(16 <= v <= 63 and v not in D.HELD_VALUES for v in D.literal_values(s)))
        for _ in range(100):
            sa = D.sample_regime(rng, "num_arith")
            sh = D.sample_regime(rng, "num_held")
            self.assertTrue(set(D.literal_values(sa)) <= set(D.ARITH_OOD_VALUES))
            self.assertTrue(set(D.literal_values(sh)) <= set(D.HELD_VALUES))
        _fmt, samps, lit = D.train_programs(0, 1, 32)
        for s, l in zip(samps, lit):
            if l == 0.0:
                self.assertTrue(all(v <= 15 for v in D.literal_values(s)))
            self.assertFalse(set(D.literal_values(s)) & set(D.HELD_VALUES))
        rep = D.overlap_report(n_train_steps=20, B=48, seed=0, n_eval=32, n_val=32)
        self.assertEqual(rep["test_in_val"], 0)
        self.assertLessEqual(rep["test_in_train"], 2)

    def test_pack_answer_alignment(self):
        tk = DigitTokenizer()
        s = D.sample_regime(random.Random(9), "iid")
        r, ans = D.render52(s, "turkish", tk)
        b = D.pack52([(r, ans)])
        c = int(b["cevap"][0])
        self.assertEqual(int(b["ids"][0, c]), D.CEVAP_TOK)
        ys = [int(v) for v in b["y"][0] if v != -100]
        self.assertEqual(ys, ans)
        self.assertEqual(tk.decode(ans[:-1]), str(s.target))
        self.assertEqual(int(b["gate_t"][0].clamp_min(0).sum()), len(ans))
        nxt = b["ids"][0, c + 1:c + len(ans)].tolist()
        self.assertEqual(nxt, ans[:-1])


if __name__ == "__main__":
    unittest.main()
