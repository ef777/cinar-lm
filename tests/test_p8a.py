import sys
import types
import unittest

import torch

sys.path.insert(0, ".")
from research.v5_2.v52p_model import evidence_gate  # noqa: E402
from research.v5_2.v52_model import NOP, NUM_OPS  # noqa: E402


def packets(ev_mask):
    B, T = ev_mask.shape
    op = torch.zeros(B, T, NUM_OPS)
    op[..., NOP] = 1.0
    op[ev_mask] = 0.0
    op[..., 1] = ev_mask.float()
    return {"op": op}


class TestEvidenceGate(unittest.TestCase):
    def test_off_is_identity(self):
        inj = torch.randn(2, 5, 3)
        be = types.SimpleNamespace(min_events=0)
        self.assertTrue(torch.equal(evidence_gate(be, inj, packets(torch.zeros(2, 5, dtype=torch.bool)), torch.ones(2, 5), None, {}), inj))

    def test_no_events_no_injection_and_causal(self):
        ev = torch.tensor([[False, False, True, False, False], [False] * 5])
        inj = torch.randn(2, 5, 3)
        be = types.SimpleNamespace(min_events=1)
        out = evidence_gate(be, inj, packets(ev), torch.ones(2, 5), None, {})
        self.assertTrue(torch.equal(out[0, :2], torch.zeros(2, 3)))
        self.assertTrue(torch.equal(out[0, 2:], inj[0, 2:]))
        self.assertTrue(torch.equal(out[1], torch.zeros(5, 3)))

    def test_streaming_counter_matches_full(self):
        torch.manual_seed(0)
        ev = torch.rand(3, 12) < 0.2
        inj = torch.randn(3, 12, 4)
        be = types.SimpleNamespace(min_events=2)
        full = evidence_gate(be, inj, packets(ev), torch.ones(3, 12), None, {})
        st, outs = {}, []
        for a, b in ((0, 5), (5, 9), (9, 12)):
            aux = {"state": dict(st)}
            outs.append(evidence_gate(be, inj[:, a:b], packets(ev[:, a:b]), torch.ones(3, b - a), st, aux))
            st = aux["state"]
        self.assertTrue(torch.equal(torch.cat(outs, 1), full))


if __name__ == "__main__":
    unittest.main()
