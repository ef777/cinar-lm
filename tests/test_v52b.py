import os
import random
import sys
import unittest

import torch

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), r"E:\code\turkce_llm\tok"]
from research.v5.v5a_execution.oracle import OP2ID  # noqa: E402
from research.v5.v5g_bridge.bridge import DigitTokenizer  # noqa: E402
from research.v5_2 import v52_data as D  # noqa: E402
from research.v5_2.v52_model import MODULUS, oracle_packets52  # noqa: E402
from research.v5_2.v52b import v52b_data as BD  # noqa: E402
from research.v5_2.v52b.v52b_model import BackEndB, ParserB  # noqa: E402

TK = DigitTokenizer()
CORE = r"E:\cinar_cikti\v5_2\core_v2_p2h4_s0.pt"


def _py_exec(text, q):
    code = text.split("\n", 1)[1]
    code = code[: code.rfind("print(")]
    env = {f"r{i}": 0 for i in range(4)}
    exec(code, {}, env)
    return env[f"r{q}"]


class TestV52b(unittest.TestCase):
    def test_render_python_semantics_and_roundtrip(self):
        for reg in ("iid", "struct", "deep", "cascade", "ladder", "deep_held"):
            for s in BD.eval_set52b("val", reg, "python", 12, TK):
                r, ans, cnt, cl, pl = BD.render52b(s, "python", TK)
                self.assertEqual(TK.decode(r.ids[1:-1]), r.text)
                self.assertEqual(_py_exec(r.text, s.query_reg), s.target)
                self.assertEqual(len(cnt), len(r.ids))

    def test_labels_reconstruct_ops(self):
        for reg in ("iid", "struct", "deep", "cascade", "ladder"):
            for s in BD.eval_set52b("val", reg, "python", 12, TK):
                r, ans, cnt, cl, pl = BD.render52b(s, "python", TK)
                evop = {p: e.op for p, e in zip(r.ev_pos, r.events)}
                ops = []
                for t in range(len(r.ids)):
                    ops += [OP2ID["ENDIF"]] * cnt[t]
                    if t in evop:
                        ops.append(evop[t])
                want = [i.op for i in s.instrs if i.op != 0]
                n_open = sum(1 for o in want if o in (OP2ID["IF_GT"], OP2ID["IF_EQ"])) - want.count(OP2ID["ENDIF"])
                self.assertEqual(ops, want + [OP2ID["ENDIF"]] * n_open)

    @unittest.skipUnless(os.path.exists(CORE), "çekirdek ağırlığı yok")
    def test_oracle_execution_through_multi_endif_loop(self):
        ck = torch.load(CORE, map_location="cpu", weights_only=False)
        be = BackEndB("bridge", d=32, d_lm=64, core_sd=ck["state_dict"],
                      core_flags={"product_exec": True, "local_frames": True}).eval()
        for reg, fmt in (("deep", "python"), ("cascade", "python"), ("ladder", "python"), ("deep", "turkish"), ("iid", "python")):
            ss = BD.eval_set52b("val", reg, fmt, 16, TK)
            b = BD.pack52b([BD.render52b(s, fmt, TK) for s in ss])
            P = oracle_packets52(b)
            pv, rows, _ = be.core_values(P, b["valid"], cnt=b["cnt"])
            B = len(ss)
            got = pv.gather(1, b["cevap"].view(B, 1, 1).expand(B, 1, MODULUS)).squeeze(1).argmax(-1)
            acc = float((got == b["target"]).float().mean())
            self.assertGreaterEqual(acc, 0.99, (reg, fmt, acc))

    def test_parser_b_causal(self):
        torch.manual_seed(0)
        p = ParserB(d_lm=64, n_feats=6, d=32, n=2).eval()
        feats = [torch.randn(1, 40, 64) for _ in range(6)]
        feats2 = [f.clone() for f in feats]
        for f in feats2:
            f[:, 25:] = torch.randn(1, 15, 64)
        v = torch.ones(1, 40)
        with torch.no_grad():
            _, l1 = p(feats, v)
            _, l2 = p(feats2, v)
        for k in ("op", "cnt", "imm_L"):
            self.assertLess((l1[k][:, :25] - l2[k][:, :25]).abs().max().item(), 1e-4, k)

    def test_seed_spaces_disjoint(self):
        tr = set()
        for st in range(30):
            fmt, ss = BD.train_programs52b(0, st, 16, TK)
            tr.update(s.prog_hash for s in ss)
        for reg in ("deep", "cascade", "iid"):
            te = {s.prog_hash for s in BD.eval_set52b("test", reg, "python", 32, TK)}
            self.assertEqual(len(te & tr), 0, reg)

    def test_test2_split_is_new(self):
        # İterasyon 2: test2 eski test ve doğrulamadan farklı programlar üretmeli.
        for reg in ("deep", "cascade", "num_held"):
            t2 = {s.prog_hash for s in BD.eval_set52b("test2", reg, "python", 32, TK)}
            t1 = {s.prog_hash for s in BD.eval_set52b("test", reg, "python", 32, TK)}
            va = {s.prog_hash for s in BD.eval_set52b("val", reg, "python", 32, TK)}
            self.assertEqual(len(t2 & t1), 0, reg)
            self.assertEqual(len(t2 & va), 0, reg)

    def test_cnt_gate_loss_off_by_default_and_trains_gate(self):
        from research.v5_2.v52b.v52b_model import parse_loss52b
        torch.manual_seed(0)
        p = ParserB(d_lm=64, n_feats=6, d=32, n=2)
        ss = BD.eval_set52b("val", "deep", "python", 4, TK)
        b = BD.pack52b([BD.render52b(s, "python", TK) for s in ss])
        T = b["ids"].shape[1]
        feats = [torch.randn(len(ss), T, 64) for _ in range(6)]
        _, lg = p(feats, b["valid"])
        self.assertIn("_g", lg)
        l0 = parse_loss52b(lg, b)
        l0b = parse_loss52b(lg, b, cnt_gate_w=0.0)
        self.assertEqual(float(l0), float(l0b))
        l1 = parse_loss52b(lg, b, cnt_gate_w=1.0)
        self.assertGreater(float(l1), float(l0))
        p.zero_grad()
        (l1 - l0).backward()
        self.assertGreater(float(p.scan.gate.weight.grad.abs().sum()), 0.0)

    @unittest.skipUnless(os.path.exists(CORE), "çekirdek ağırlığı yok")
    def test_evidence_gate_backendb(self):
        # P8a kanıt kapısı V5.2b arka ucunda: min_events=0 eski çıktı; min_events=1 ilk komuttan önce enjeksiyon sıfır.
        ck = torch.load(CORE, map_location="cpu", weights_only=False)
        torch.manual_seed(0)
        be = BackEndB("bridge", d=32, d_lm=64, core_sd=ck["state_dict"],
                      core_flags={"product_exec": True, "local_frames": True}).eval()
        ss = BD.eval_set52b("val", "iid", "python", 4, TK)
        b = BD.pack52b([BD.render52b(s, "python", TK) for s in ss])
        B, T = b["ids"].shape
        a = torch.randn(B, T, 32)
        lg = {"cnt": torch.zeros(B, T, 16)}
        P = oracle_packets52(b)
        with torch.no_grad():
            inj0, _ = be(a, lg, b["valid"], oracle_P=P, cnt=b["cnt"])
            be.min_events = 1
            inj1, aux = be(a, lg, b["valid"], oracle_P=P, cnt=b["cnt"])
        n_t = aux["n_events"]
        self.assertTrue(bool((inj1[n_t < 1].abs().max() == 0) if (n_t < 1).any() else True))
        self.assertLess(float((inj1 - inj0)[n_t >= 1].abs().max()), 1e-6)



if __name__ == "__main__":
    unittest.main()
