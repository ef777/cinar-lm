import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from research.v5.v5b_routing import compositional_tasks as C  # noqa: E402
from research.v5_2.p5_compose import tasks5 as T5  # noqa: E402
from research.v5_2.p5_compose.model5 import SL, CinarControlledAlgebra  # noqa: E402


class TestP5(unittest.TestCase):
    def test_factor_states_match_oracle(self):
        for reg in T5.ALL_REGIMES:
            b = T5.eval_batch("val", reg, 64)
            _, f, v = T5.factor_states(b["tokens"], b["lens"])
            for i, (row, l) in enumerate(zip(b["tokens"].tolist(), b["lens"].tolist())):
                _, _, fid, val = C.execute_v5b_oracle(row[: l + 1])
                self.assertEqual((fid, val), (int(f[i]), int(v[i])))

    def test_control_excludes_target_slice(self):
        torch.manual_seed(0)
        m = CinarControlledAlgebra(ctrl="others")
        S = torch.randn(4, 32)
        x = torch.randn(4, 64)
        for e, (a, b) in enumerate(SL):
            S2 = S.clone()
            S2[:, a:b] = torch.randn(4, b - a)        # yalnız hedef dilimi değiştir
            src1 = torch.cat([S[:, :a], S[:, b:]], -1)
            src2 = torch.cat([S2[:, :a], S2[:, b:]], -1)
            self.assertTrue(torch.equal(m.ctrl_net[e](src1), m.ctrl_net[e](src2)))
            y, _ = m._apply(e, S, x)
            self.assertTrue(torch.equal(y[:, :a], S[:, :a]) and torch.equal(y[:, b:], S[:, b:]))   # diğer dilimler değişmez

    def test_sparse_equals_dense_hard_routing(self):
        torch.manual_seed(1)
        m = CinarControlledAlgebra(mode="sparse_topk").eval()
        b = T5.eval_batch("val", "ood_comp4", 16)
        with torch.no_grad():
            o1 = m(b)["logits"]
            m.mode = "sparse_topk"
            m.train()
            o2 = m(b)["logits"]          # eğitim yolu: ST one-hot ileri geçiş = sert yönlendirme
        self.assertTrue(torch.allclose(o1, o2, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
