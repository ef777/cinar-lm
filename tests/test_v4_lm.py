"""Unit tests & XPU compatibility verification for ÇINAR v4-LM modules & NL reasoning/code tasks."""
import os
import random
import sys
import unittest

import torch

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from cinar_sohbet import CinarSohbetModel  # noqa: E402
from research.v4.v4_lm.modules import CinarV4LM, parallel_affine_scan  # noqa: E402
from research.v4.v4_lm.nl_tasks import sample_nl_example, verify_python_function  # noqa: E402


class TestV4LM(unittest.TestCase):
    def test_parallel_affine_scan_matches_sequential(self):
        torch.manual_seed(0)
        B, T, K, D = 3, 19, 6, 8
        A = torch.softmax(torch.randn(B, T, K, K), dim=-1) * 0.8
        B_in = torch.randn(B, T, K, D)
        S_par = parallel_affine_scan(A, B_in)
        S_seq = []
        s = torch.zeros(B, K, D)
        for t in range(T):
            s = torch.matmul(A[:, t], s) + B_in[:, t]
            S_seq.append(s)
        S_seq = torch.stack(S_seq, dim=1)
        self.assertLess((S_par - S_seq).abs().max().item(), 1e-5)

    def test_v4_lm_causality_and_backward(self):
        torch.manual_seed(1)
        m = CinarV4LM(
            V=256, d=64, n=6, h=4, hg=4, T_max=64, w_pencere=16,
            hp_katmanlar=[2], hp_m=6, use_monoid=True, use_slot=True, use_stack=True, use_think=True,
        )
        m.eval()
        x1 = torch.randint(0, 256, (2, 16))
        x2 = x1.clone()
        x2[:, 10:] = (x2[:, 10:] + 7) % 256
        with torch.no_grad():
            y1 = m(x1)
            y2 = m(x2)
        # Strict causality: mutating tokens >= 10 MUST NOT affect logits at positions < 10!
        self.assertLess((y1[:, :10] - y2[:, :10]).abs().max().item(), 1e-5)

        m.train()
        logits = m(x1)
        loss = torch.nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1), x1[:, 1:].flatten()) + 0.01 * m.aux_entropy_loss()
        loss.backward()
        prof = m.memory_profile(256)
        self.assertGreater(prof["fixed_core_bytes"], 0)
        self.assertGreater(prof["dynamic_stack_bytes"], 0)
        self.assertGreater(prof["params_v4_added"], 0)

    def test_v32_to_v4_surgical_weight_grafting(self):
        # Verify 100% of V3.2 CinarSohbetModel weights load 1-to-1 into CinarV4LM!
        v32 = CinarSohbetModel(V=512, d=64, n=6, h=4, hg=4, T_max=64, w_pencere=16, hp_katmanlar=[2, 4], hp_m=6)
        v4 = CinarV4LM(
            V=512, d=64, n=6, h=4, hg=4, T_max=64, w_pencere=16, hp_katmanlar=[2, 4], hp_m=6,
            use_monoid=True, use_slot=True, use_stack=True, use_think=True,
        )
        sd_old = v32.state_dict()
        sd_new = v4.state_dict()
        matched = {k: v for k, v in sd_old.items() if k in sd_new and v.shape == sd_new[k].shape}
        self.assertEqual(len(matched), len(sd_old), "Every single V3.2 tensor must graft 1-to-1 into CinarV4LM!")
        v4.load_state_dict(matched, strict=False)

    def test_all_nl_reasoning_and_code_tasks(self):
        rng = random.Random(2026)
        for dom in ["nl_perm", "nl_vars", "nl_arith", "nl_bool", "nl_geom", "nl_graph", "code_exec", "code_gen", "code_fix"]:
            for ood in (False, True):
                ex = sample_nl_example(rng, dom, ood=ood)
                self.assertTrue(len(ex.prompt) > 10 and len(ex.answer) > 0, msg=f"{dom} ood={ood}")
                if ex.test_cases:
                    self.assertTrue(verify_python_function(ex.answer, ex.test_cases), msg=f"Reference failed on {dom} ood={ood}")

    def test_comprehensive_code_suite_and_buggy_failures(self):
        from research.v4.v4_lm.code_tasks import CODE_GENERATORS, verify_python_function as verify_code
        rng = random.Random(9090)
        for dom, fn in CODE_GENERATORS.items():
            for ood in (False, True):
                for _ in range(15):
                    ex = fn(rng, ood=ood)
                    self.assertTrue(len(ex.prompt) > 15 and len(ex.answer) > 0)
                    if ex.test_cases:
                        ok, msg = verify_code(ex.answer, ex.fn_name, ex.test_cases)
                        self.assertTrue(ok, msg=f"{dom} ood={ood} reference failed: {msg}\n{ex.answer}")
                    if ex.buggy_code is not None:
                        ok_bug, _ = verify_code(ex.buggy_code, ex.fn_name, ex.test_cases)
                        self.assertFalse(ok_bug, msg=f"{dom} buggy code unexpectedly passed!\n{ex.buggy_code}")


if __name__ == "__main__":
    unittest.main()
