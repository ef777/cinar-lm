"""Unit tests for ÇINAR V5-A Neural Execution oracle, leak-free OOD splits & all 6 models."""
import os
import random
import sys
import unittest

import torch

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from research.v5.v5a_execution.oracle import (  # noqa: E402
    OP2ID, Instr, execute_oracle, render_python, render_turkish, sample_regime_batch,
)
from research.v5.v5a_execution.models import build_v5a_model  # noqa: E402


class TestV5AExecution(unittest.TestCase):
    def test_oracle_matches_real_python_execution_including_nested_if(self):
        # Verify our independent oracle matches actual Python exec on random & nested heldout programs!
        for regime in ("iid", "ood_num", "ood_struct", "ood_regs8"):
            _, samples = sample_regime_batch(regime, batch_size=12, seed=4242)
            for s in samples:
                py_code = render_python(s.instrs, s.query_reg)
                tr_txt = render_turkish(s.instrs, s.query_reg)
                self.assertTrue(len(tr_txt) > 10)
                # Execute rendered Python in isolated namespace with r0..r{R-1}=0
                ns = {f"r{i}": 0 for i in range(s.n_regs)}
                printed = []
                exec(py_code, {"__builtins__": {"print": lambda v: printed.append(v)}}, ns)
                self.assertEqual(printed[-1], s.target, msg=f"Oracle vs Python mismatch on {regime}:\n{py_code}")

    def test_div_mod_by_zero_domain_and_nested_else(self):
        prog = [
            Instr(OP2ID["SET"], dst=0, imm=10),
            Instr(OP2ID["SET"], dst=1, imm=0),
            Instr(OP2ID["MOD"], dst=2, src1=0, src2=1),   # mod by 0 -> 0!
            Instr(OP2ID["IF_GT"], src1=0, src2=1),        # true
            Instr(OP2ID["IF_EQ"], src1=0, src2=1),        # false (nested!)
            Instr(OP2ID["SET"], dst=3, imm=55),
            Instr(OP2ID["ELSE"]),                         # true (nested!)
            Instr(OP2ID["ADDI"], dst=3, src1=0, imm=7),   # 17
            Instr(OP2ID["ENDIF"]),
            Instr(OP2ID["ENDIF"]),
        ]
        trace, _ = execute_oracle(prog, n_regs=4)
        self.assertEqual(trace[-1][2], 0)
        self.assertEqual(trace[-1][3], 17)

    def test_zero_hash_leakage_across_train_and_ood_regimes(self):
        _, tr_s = sample_regime_batch("train", 256, seed=1001)
        tr_hashes = {s.prog_hash for s in tr_s}
        for reg in ("iid", "ood_len32", "ood_regs8", "ood_num", "ood_struct", "ood_combined"):
            _, ev_s = sample_regime_batch(reg, 64, seed=9001)
            overlap = tr_hashes.intersection({s.prog_hash for s in ev_s})
            self.assertEqual(len(overlap), 0, msg=f"Hash overlap detected for {reg}!")

    def test_all_six_models_forward_backward_and_ood_register_count(self):
        batch4, _ = sample_regime_batch("iid", 4, seed=11)
        batch8, _ = sample_regime_batch("ood_regs8", 4, seed=22)
        for name in ("cinar_bit_alu", "cinar_simplex_cpu", "cinar_tensor_cpu_core", "cinar_tensor_cpu", "cinar_torus_alu", "learned_soft_alu", "v4_monoid_slot", "gru", "transformer"):
            m = build_v5a_model(name)
            out4 = m(batch4, return_trace=(name in ("cinar_bit_alu", "cinar_simplex_cpu", "cinar_tensor_cpu_core", "cinar_tensor_cpu", "cinar_torus_alu", "learned_soft_alu")))
            self.assertEqual(out4["logits"].shape, (4, 64))
            loss = torch.nn.functional.cross_entropy(out4["logits"], batch4["targets"]) + 0.01 * out4["aux_ent"]
            loss.backward()
            # Must also run cleanly on unseen R=8 registers without crashing!
            with torch.no_grad():
                out8 = m(batch8)
            self.assertEqual(out8["logits"].shape, (4, 64))
            self.assertGreater(m.state_bytes(4), 0)


if __name__ == "__main__":
    unittest.main()
