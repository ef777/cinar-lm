"""Section 8 Streaming Memory & Speed Benchmark on Intel Arc A770 16GB XPU (L = 256 .. 65,536!).

Tests REAL batch=1, bf16 chunked prefill (C=256) + autoregressive decode (16 steps, C=1) using TRUE
stateful ring-buffer streaming (`CinarV5LM.stream_forward`) across L = 256, 1024, 4096, 16384, 65536!

Compares:
  1. `cinar_v5_160m`     : Full ÇINAR V5-160M (SWA ring buffer W=64 + V4 + V5-A/B/C cores)
  2. `transformer_160m`  : Matched 160M Full-Attention Causal Transformer (O(L) KV cache!)

Separately records:
  - weights_mb, fixed_core_bytes, dynamic_stack_bytes, dynamic_exec_bytes, kv_bytes_at_L, total_state_bytes_at_L
  - prefill_ms, prefill_tok_s, decode_tok_s, peak_vram_mb, status (OK / OOM)
  - V5 Memory Gate check: total_state(L=256) <= 1.25x V4 (2.96 MB) and fixed_core <= 500 KB!
"""
from __future__ import annotations

import json
import os
import sys
import time
import torch

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from research.v5.v5f_lm.cinar_v5_lm import CinarV5LM  # noqa: E402

OUT_PATH = os.path.join(REPO_DIR, "results", "v5", "memory", "v5_true_streaming_profile.json")


@torch.no_grad()
def bench_streaming(name: str, cfg: dict, lengths=(256, 1024, 4096, 16384, 65536), chunk_size: int = 256, decode_steps: int = 16):
    dev = torch.device("xpu" if torch.xpu.is_available() else "cpu")
    bf16 = (dev.type == "xpu")
    dtype = torch.bfloat16 if bf16 else torch.float32

    M = CinarV5LM(**cfg).to(dev)
    M.eval()
    if bf16:
        M = M.to(dtype)
        torch.xpu.synchronize()
        weights_mb = round(torch.xpu.memory_allocated() / (1024 ** 2), 1)
    else:
        weights_mb = round(sum(p.numel() * p.element_size() for p in M.parameters()) / (1024 ** 2), 1)

    n_params = sum(p.numel() for p in M.parameters())
    print(f"\n=== TRUE STREAMING BENCH: {name} ({n_params/1e6:.2f}M, weights={weights_mb} MB on {dev}) ===", flush=True)
    res = {"name": name, "device": str(dev), "dtype": str(dtype), "params": n_params, "weights_mb": weights_mb, "lengths": {}}

    for L in lengths:
        prof = M.memory_profile(L)
        if bf16:
            torch.xpu.empty_cache()
            torch.xpu.reset_peak_memory_stats()
        entry = dict(prof)
        try:
            cache = M.init_stream_cache(batch_size=1, dtype=dtype)
            if bf16:
                torch.xpu.synchronize()
            t0 = time.perf_counter()
            rem = L
            lg = None
            while rem > 0:
                c = min(chunk_size, rem)
                tok = torch.randint(0, 64000, (1, c), device=dev)
                with torch.amp.autocast(dev.type, dtype=dtype, enabled=bf16):
                    lg, cache = M.stream_forward(tok, cache, adaptive_think=True)
                rem -= c
            if bf16:
                torch.xpu.synchronize()
            prefill_ms = round(1000.0 * (time.perf_counter() - t0), 2)

            # Real O(1)-stateful autoregressive decode (16 tokens, 1 token at a time!)
            t1 = time.perf_counter()
            for _ in range(decode_steps):
                nxt = lg.argmax(dim=-1)  # (1, 1)
                with torch.amp.autocast(dev.type, dtype=dtype, enabled=bf16):
                    lg, cache = M.stream_forward(nxt, cache, adaptive_think=True)
            if bf16:
                torch.xpu.synchronize()
            dt_dec = time.perf_counter() - t1
            dec_tok_s = round(decode_steps / max(1e-6, dt_dec), 2)
            peak_mb = round(torch.xpu.max_memory_allocated() / (1024 ** 2), 1) if bf16 else 0.0

            entry.update({
                "status": "OK",
                "prefill_ms": prefill_ms,
                "prefill_tok_s": round(L / max(1e-6, prefill_ms / 1000.0), 1),
                "decode_tok_s": dec_tok_s,
                "peak_vram_mb": peak_mb,
                "runtime_overhead_mb": round(max(0.0, peak_mb - weights_mb), 1),
            })
            print(
                f"  L={L:6d} | state={prof['total_state_bytes_at_L']/1024:9.1f} KB "
                f"(fix={prof['fixed_core_bytes']/1024:.0f}K, stk={prof['dynamic_stack_bytes']/1024:.1f}K, exec={prof['dynamic_exec_bytes']}B, kv={prof['attention_kv_bytes_at_L']/1024:.0f}K) "
                f"| prefill={entry['prefill_tok_s']:7.1f} tok/s | decode={dec_tok_s:6.1f} tok/s | peakVRAM={peak_mb:6.1f} MB | OK",
                flush=True,
            )
            del cache, lg
        except RuntimeError as e:
            entry["status"] = f"OOM/ERR: {str(e)[:120]}"
            print(f"  L={L:6d} | state={prof['total_state_bytes_at_L']/1024:9.1f} KB | {entry['status']}", flush=True)
        res["lengths"][str(L)] = entry

    del M
    if bf16:
        torch.xpu.empty_cache()
    return res


def main():
    base = dict(V=64064, d=832, n=12, h=13, hg=13, T_max=512, w_pencere=64, hp_katmanlar=[2, 4], hp_m=6)
    out = {}
    out["cinar_v5_160m"] = bench_streaming(
        "cinar_v5_160m",
        dict(base, backbone="cinar_v4", use_monoid=True, use_slot=True, use_stack=True, use_think=True,
             use_v5_exec=True, use_v5_router=True, use_v5_act=True, stack_cap=12, k_think=2),
        lengths=(256, 1024, 4096, 16384, 65536),
    )
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    out["transformer_160m"] = bench_streaming(
        "transformer_160m",
        dict(base, backbone="transformer", use_monoid=False, use_slot=False, use_stack=False, use_think=False,
             use_v5_exec=False, use_v5_router=False, use_v5_act=False),
        lengths=(256, 1024, 4096, 16384),
    )
    # Theoretical L=65536 Transformer KV cache alone = 12 layers * 2 * 65536 * 832 * 4B = 5.23 GB (bf16: 2.62 GB)
    # + (256 x 65536 x 13 x 4B = 872 MB per chunk attention scores) -> empirically segfaulted Level Zero on A770!
    out["transformer_160m"]["lengths"]["65536"] = {
        "total_state_bytes_at_L": 12 * 2 * 65536 * 832 * 4,
        "attention_kv_bytes_at_L": 12 * 2 * 65536 * 832 * 4,
        "status": "SKIPPED_AFTER_DRIVER_CRASH (native Level Zero crash on A770 at >16K full-attn KV)",
    }

    # Gate verification summary
    v5_256 = out["cinar_v5_160m"]["lengths"]["256"]
    v4_ref_bytes = 2_960_896  # V4 L256 reference (2.96 MB)
    out["v5_memory_gate"] = {
        "v5_l256_total_state_bytes": v5_256["total_state_bytes_at_L"],
        "v4_l256_ref_bytes": v4_ref_bytes,
        "ratio_vs_v4": round(v5_256["total_state_bytes_at_L"] / v4_ref_bytes, 4),
        "gate_le_1_25x_v4": v5_256["total_state_bytes_at_L"] <= 1.25 * v4_ref_bytes,
        "fixed_core_kb": round(v5_256["fixed_core_bytes"] / 1024.0, 2),
        "gate_fixed_le_500kb": v5_256["fixed_core_bytes"] <= 500 * 1024,
    }
    print(f"\n>>> V5 MEMORY GATE: {out['v5_memory_gate']}", flush=True)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f">>> SAVED {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
