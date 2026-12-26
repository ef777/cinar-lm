import os
import sys
import unittest

import torch

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), r"E:\code\turkce_llm\tok"]
from research.v5.v5a_execution.oracle import OP2ID  # noqa: E402
from research.v5_2.p3_program import p3_isa as I  # noqa: E402
from research.v5_2.p3_program.p3_core import ProgramCore, load_core, program_memory, values  # noqa: E402
from research.v5_2.v52_model import NUM_OPS  # noqa: E402

CORE = r"E:\cinar_cikti\v5_2\core_v2_p2h4_s0.pt"


def hand_walsh():
    """Elle: varsayılan ilerle; ENDIF yalnız e·l bağlamında atla (Walsh: [1, e, l, e·l])."""
    W = torch.zeros(NUM_OPS, 2, 4)
    W[:, 0, 0] = 3.0
    W[OP2ID["ENDIF"], 0, 3] = -6.0
    W[OP2ID["ENDIF"], 1, 3] = 6.0
    return W


class TestP3(unittest.TestCase):
    def test_oracle_matches_python(self):
        for reg in I.REGIMES:
            if reg == "noloop":
                continue
            for s in I.eval_set("val", reg, 24):
                self.assertTrue(s.halted)
                self.assertEqual(I.run_python(s.instrs), s.final, reg)

    def test_splits_disjoint(self):
        tr = set()
        for st in range(1, 200, 3):
            tr.update(s.prog_hash for s in I.train_batch(0, st, 32))
        for reg in ("iid", "it16", "nested"):
            te = {s.prog_hash for s in I.eval_set("test", reg, 64)}
            va = {s.prog_hash for s in I.eval_set("val", reg, 64)}
            self.assertEqual(len(te & tr), 0, reg)
            self.assertEqual(len(te & va), 0, reg)

    def test_query_is_loop_sensitive(self):
        ss = I.eval_set("val", "it32", 128)
        same = sum(I.execute([I.Ins(i.op, i.dst, i.src1, i.src2, i.imm, 0) for i in s.instrs])[0][s.query_reg] == s.target for s in ss)
        self.assertLess(same / len(ss), 0.2)

    @unittest.skipUnless(os.path.exists(CORE), "çekirdek yok")
    def test_hand_pc_exact(self):
        pc = ProgramCore(load_core(CORE), N=48, w_pc_init=hand_walsh(), param="walsh")
        for reg in ("iid", "it32", "nested", "loop_in_if", "zero", "noloop"):
            ss = I.eval_set("val", reg, 16)
            Mem, v = program_memory(ss, 48)
            with torch.no_grad():
                o = pc(Mem, v, 2 * max(len(s.pcs) for s in ss) + 32, record=True)
            got = values(o["M"]).gather(1, torch.tensor([[s.query_reg] for s in ss])).squeeze(1)
            self.assertTrue(bool((got == torch.tensor([s.target for s in ss])).all()), reg)
            for i, s in enumerate(ss):                                   # PC izi oracle izine birebir eşit
                seq = s.pcs[1:] + [len(s.instrs)]
                self.assertEqual(o["pcs"][i, :len(seq)].argmax(-1).tolist(), seq, reg)

    @unittest.skipUnless(os.path.exists(CORE), "çekirdek yok")
    def test_noloop_equals_base_core(self):
        """Döngüsüz programlarda program çekirdeği = V5.2b token-senkron çekirdek (aynı son durum)."""
        from research.v5_2.train_core_v52 import direct_packets
        core = load_core(CORE)
        pc = ProgramCore(core, N=48, w_pc_init=hand_walsh(), param="walsh")
        ss = I.eval_set("val", "noloop", 32)
        Mem, v = program_memory(ss, 48)
        with torch.no_grad():
            o = pc(Mem, v, 48 + 2)
            P, vc = direct_packets([s.instrs for s in ss])
            tr, st = core.run(P, vc)
        self.assertLess((o["M"] - st["M"]).abs().max().item(), 1e-4)


if __name__ == "__main__":
    unittest.main()
