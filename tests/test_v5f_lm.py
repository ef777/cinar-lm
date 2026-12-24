"""Unit tests for ÇINAR V5-F Unified `CinarV5LM` + Surgical Weight Compatibility + True O(1) Streaming."""
import unittest
import torch

from research.v4.v4_lm.modules import CinarV4LM
from research.v5.v5f_lm.cinar_v5_lm import CinarV5LM


class TestV5FLM(unittest.TestCase):
    def test_v4_to_v5_surgical_graft_and_memory_gate(self):
        cfg = dict(V=512, d=64, n=6, h=4, hg=4, T_max=128, w_pencere=16, hp_katmanlar=[2], hp_m=6, stack_cap=8, k_think=2)
        m4 = CinarV4LM(**cfg)
        m5 = CinarV5LM(**cfg, use_v5_exec=True, use_v5_router=True, use_v5_act=True)
        missing, unexpected = m5.load_state_dict(m4.state_dict(), strict=False)
        self.assertEqual(len(unexpected), 0)
        self.assertGreater(len(missing), 0)

        # Forward + backward + adaptive think
        x = torch.randint(0, 512, (2, 24))
        lg = m5(x, adaptive_think=True)
        self.assertEqual(lg.shape, (2, 24, 512))
        (lg.pow(2).mean() + m5.aux_v5_loss()).backward()

        # Memory ratio check at 160M scale config (no weight alloc, just profile check on tiny d vs 160M ratio)
        p4 = m4.memory_profile(128)
        p5 = m5.memory_profile(128)
        self.assertLessEqual(p5["total_state_bytes_at_L"], int(1.25 * p4["total_state_bytes_at_L"]))

    def test_true_o1_ring_buffer_streaming_constant_cache_size(self):
        cfg = dict(V=256, d=64, n=4, h=4, hg=4, T_max=64, w_pencere=16, hp_katmanlar=[2], hp_m=6, stack_cap=8, k_think=2)
        m5 = CinarV5LM(**cfg, use_v5_exec=True, use_v5_router=True, use_v5_act=True)
        m5.eval()
        cache = m5.init_stream_cache(batch_size=1, dtype=torch.float32)
        # Stream 128 tokens (> T_max=64, > w_pencere=16) in chunks of 32 + 4 decode tokens!
        for _ in range(4):
            lg, cache = m5.stream_forward(torch.randint(0, 256, (1, 32)), cache, adaptive_think=True)
        for _ in range(4):
            lg, cache = m5.stream_forward(lg.argmax(-1), cache, adaptive_think=True)
        self.assertEqual(cache["pos"], 132)
        # Verify SWA ring buffer stayed STRICTLY W=16!
        for entry in cache["swa"].values():
            self.assertEqual(entry["k"].shape[2], 16)
            self.assertEqual(entry["filled"], 16)


if __name__ == "__main__":
    unittest.main()
