import os
import random
import sys
import unittest

import torch
import torch.nn.functional as F

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), r"E:\code\turkce_llm\tok"]
from research.v5.v5g_bridge.bridge import DigitTokenizer  # noqa: E402
from research.v5_2.p3c import isa8 as I  # noqa: E402
from research.v5_2.p3c import p3c_data as C  # noqa: E402

CORE = r"E:\cinar_cikti\v5_2\core_v2_p2h4_s0.pt"
REM = r"E:\cinar_cikti\v5_2\p3c\rem_v3_s0.pt"
TK = DigitTokenizer()


def hand_w_pc():
    W = torch.zeros(I.N_OPS, 2, 4)
    W[:, 0, 0] = 3.0
    W[I.OP["ENDIF"], 0, 3] = -6.0
    W[I.OP["ENDIF"], 1, 3] = 6.0
    return W


def oracle_P(b):
    from research.v5_2.p3c.core8 import bits_table
    op = b["op"].clamp_min(0)
    P = {"op": F.one_hot(op, I.N_OPS).float()}
    for k in ("dst", "src1", "src2"):
        P[k] = F.one_hot(b[k].clamp_min(0), I.R).float()
    P["loop"] = F.one_hot(b["loop"].clamp_min(0), 2).float()
    P["imm"] = bits_table(I.MOD, I.BITS)[b["imm"].clamp_min(0)]
    return P


class TestP3c(unittest.TestCase):
    def test_compiler_matches_python_v4(self):
        from research.v4.v4_lm.code_tasks import gen_code_exec
        rng = random.Random(123)
        for ood in (False, True):
            for _ in range(300):
                ex = gen_code_exec(rng, ood=ood)
                code = ex.prompt.split("\n", 1)[1]
                c = I.compile_code(code)
                self.assertEqual(c.answer, I.python_answer(code))
                self.assertEqual(c.answer, int(ex.answer))

    def test_train_names_exclude_ood_and_compile(self):
        rng = random.Random(5)
        for _ in range(300):
            code = C.gen_train_code(rng)
            c = I.compile_code(code)
            self.assertEqual(c.answer, I.python_answer(code))
            import re
            names = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", code))
            self.assertFalse(names & C.OOD_NAMES, code)

    def test_tokenization_roundtrip_and_slots(self):
        for f in I.FAMS:
            for it in C.eval_items_c("val", True, f, 8, TK):
                n = sum(len(s) for s in it.slots)
                self.assertEqual(n, len(it.prog))
                flat = [ins for s in it.slots for ins in s]
                self.assertEqual([x.op for x in flat], [x.op for x in it.prog])     # token-sonra-yuva sırası = program sırası

    @unittest.skipUnless(os.path.exists(CORE) and os.path.exists(REM), "çekirdek/REM yok")
    def test_oracle_slots_execute_v4_ood(self):
        from research.v5_2.p3_program.p3_core import load_core
        from research.v5_2.p3c.core8 import ProgramCore8, RemAutomaton, values8
        from research.v5_2.p3c.p3c_model import BackEndC
        core = load_core(CORE, {"product_exec": True, "local_frames": True})
        rem = RemAutomaton(0)
        rem.load_state_dict(torch.load(REM, map_location="cpu", weights_only=False)["state_dict"])
        pc = ProgramCore8(core, N=64, w_pc_init=hand_w_pc(), rem=rem).eval()
        be = BackEndC("bridge", d=32, d_lm=64, prog=pc).eval()
        for f in I.FAMS:
            items = C.eval_items_c("val", True, f, 16, TK)
            b = C.pack_c(items)
            o, n_ev, ovf = be.run_core(oracle_P(b), b["valid"])
            got = values8(o["M"]).gather(1, b["query"].view(-1, 1)).squeeze(1)
            self.assertTrue(bool((got == b["target"]).all()), (f, got.tolist(), b["target"].tolist()))
            self.assertTrue(bool((o["halted"] > 0.99).all()))
            q = F.one_hot(b["query"], I.R).float().unsqueeze(1)
            pv = be.value_dist(o["M"], q).squeeze(1)
            self.assertTrue(bool(((pv.argmax(-1) - b["target"]) % 256 == 0).all()))


if __name__ == "__main__":
    unittest.main()
