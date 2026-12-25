"""V5-G köprü birim testleri: rakam bölme, hizalama, gerçek Python eşleşmesi, NOP kimliği, parçalı SWA."""
import os
import random
import sys
import unittest

import torch

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from research.v5.v5g_bridge.bridge import (  # noqa: E402
    CPU_CORE, ENDIF, NOP, PROMPT, REGIMES, TOK_YOL, BridgeBody, DigitTokenizer, SwaBlock, TokenSyncCPU,
    make_samples, oracle_packets, pack, render_sample,
)

HAS_TOK = os.path.exists(TOK_YOL)


@unittest.skipUnless(HAS_TOK, "ekintok tokenizer yok")
class TestV5GBridge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tk = DigitTokenizer()

    def test_digit_tokenizer_roundtrip_and_split(self):
        txt = "r12 = (r3 + 47) % 64\nprint(r0)"
        ids, st, en = self.tk.encode(txt)
        self.assertEqual(self.tk.decode(ids), txt)
        pieces = [txt[a:b] for a, b in zip(st, en)]
        self.assertEqual("".join(pieces), txt)
        for p in pieces:  # hiçbir token birden fazla rakam taşımaz
            self.assertLessEqual(sum(c.isdigit() for c in p), 1)

    def test_python_render_matches_real_python_and_oracle(self):
        for reg in ("iid", "struct", "num", "len32"):
            L, R, lo, hi, stc = REGIMES[reg]
            for s in make_samples(random.Random(11), 15, L, R, lo, hi, stc):
                r = render_sample(s, "python", self.tk)
                code = r.text[len(PROMPT["python"]):]
                ns = {f"r{i}": 0 for i in range(R)}
                printed = []
                exec(code, {"__builtins__": {"print": lambda v: printed.append(v)}}, ns)
                self.assertEqual(printed[-1], s.target, msg=code)

    def test_event_alignment(self):
        for fmt in ("python", "turkish"):
            for s in make_samples(random.Random(3), 40, 24, 4, 0, 15, True):
                r = render_sample(s, fmt, self.tk)
                real = [i for i in s.instrs if i.op != NOP]
                n_endif_real = sum(1 for i in real if i.op == ENDIF)
                n_endif_ev = sum(1 for e in r.events if e.op == ENDIF)
                if fmt == "turkish":
                    self.assertEqual(len(r.events), len(real))
                else:  # python: kapanmamış bloklar için örtük ENDIF eklenebilir
                    self.assertGreaterEqual(n_endif_ev, n_endif_real)
                    self.assertEqual(len(r.events) - n_endif_ev, len(real) - n_endif_real)
                # olay sırası = komut sırası (ENDIF hariç op dizisi)
                self.assertEqual([e.op for e in r.events if e.op != ENDIF], [i.op for i in real if i.op != ENDIF])
                self.assertEqual(sorted(r.ev_pos), r.ev_pos)
                self.assertEqual(len(set(r.ev_pos)), len(r.ev_pos))
                for p, e in zip(r.ev_pos, r.events):
                    tok = self.tk.decode([r.ids[p]])
                    if fmt == "python" and e.op != ENDIF:
                        self.assertIn("\n", tok)

    @unittest.skipUnless(os.path.exists(CPU_CORE), "V5-A çekirdeği yok")
    def test_nop_is_exact_identity_full_vs_compacted(self):
        """Etiket paketleriyle: tüm token'larda adım == yalnız olay token'larında adım (NOP tam kimlik)."""
        cpu = TokenSyncCPU()
        cpu.load_core()
        samps = make_samples(random.Random(5), 6, 12, 4, 0, 15, False)
        b = pack([render_sample(s, "python", self.tk) for s in samps])
        P = oracle_packets(b)
        full = cpu(P, b["valid"])["logits"]
        lab = (b["op"] >= 0) & (b["op"] != NOP)
        rows = [torch.nonzero(r).flatten() for r in lab]
        K = max(len(r) for r in rows)
        B = len(rows)
        idx = torch.zeros(B, K, dtype=torch.long)
        vc = torch.zeros(B, K)
        for i, r in enumerate(rows):
            idx[i, : len(r)] = r
            vc[i, : len(r)] = 1
        Pc = {k: (v if k == "q" else v.gather(1, idx.view(B, K, *([1] * (v.dim() - 2))).expand(B, K, *v.shape[2:])))
              for k, v in P.items()}
        comp = cpu(Pc, vc)["logits"]
        self.assertTrue(torch.allclose(full, comp, atol=1e-4))

    def test_chunked_swa_equals_dense(self):
        torch.manual_seed(0)
        body = BridgeBody(d=64, n=1, h=4, W=16, T_max=512)
        blk = body.blocks[0]
        torch.nn.init.normal_(blk.o.weight, std=0.1)
        x = torch.randn(2, 300, 64)
        kb = torch.zeros(2, 300)
        kb[0, :20] = -1e4
        a = blk(x, body.co, body.si, kb, W=16, C=1000)
        c = blk(x, body.co, body.si, kb, W=16, C=64)
        # Geçerli satırlar birebir aynı; dolgu satırları (tüm anahtarları maskeli) tanımsızdır ve hiç okunmaz.
        self.assertTrue(torch.allclose(a[0, 20:], c[0, 20:], atol=1e-5))
        self.assertTrue(torch.allclose(a[1], c[1], atol=1e-5))


if __name__ == "__main__":
    unittest.main()
