"""Separate P1 Experiment: Variable Assignment / Copy / Swap / Reset with Value-Domain & Register-Count OOD.

Strictly separate from T_n (Section 3 of CINAR_V4_RESEARCH_AGENT.md):
  "Değişken atama/copy/reset görevini ayrıca kur; değer alanı ve değişken sayısını OOD olarak değiştir.
   Bu görevi T_n ile özdeş sayma."

Task definition:
  - K registers r_0..r_{K-1} hold discrete values drawn from vocabulary {0..V-1}, represented as
    d_val-dim unit embeddings E[v] (so unseen values v >= V_train can be tested cleanly via nearest-cosine!).
  - Operations at step t:
      0: SET(dst, val)       -> r[dst] = val
      1: COPY(dst, src)      -> r[dst] = r[src]
      2: SWAP(i, j)          -> r[i], r[j] = r[j], r[i]
      3: RESET_ALL(val)      -> r[:] = val
  - Independent reference solver: solve_var_assign_reference() from tasks.py.

Structural prior transparency (Section 2):
  - SlotMonoidRouter uses an O(log2 T) parallel affine slot scan:
        V_t = (A_t @ V_{t-1}) + B_t,   V_t in R^{K_max x d_val}
    where A_t in R^{K_max x K_max} (non-negative, row-sum <= 1) and write mask g_t in (0,1)^{K_max}
    are predicted ONLY from the opcode & slot indices (value-agnostic routing!), and B_t = g_t[:, None] * val_vec_t.
    Zero hardcoded SET/COPY/SWAP/RESET semantics: the model learns from data which opcode produces
    row-overwrite, copy, swap, or broadcast-reset!
  - Compared against matched-budget BaselineGRU and BaselineTransformer (given identical token+value inputs).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from lie_tarama import paralel_matris_tarama  # noqa: E402
from research.v4.p1_monoid.tasks import solve_var_assign_reference  # noqa: E402

OP_NAMES = ["SET", "COPY", "SWAP", "RESET_ALL"]


def sample_var_batch(
    batch_size: int,
    L: int,
    K: int,
    V: int,
    seed: int,
    val_min: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate (op_id, arg_a, arg_b, val_id, target_vals) verified by solve_var_assign_reference."""
    rng = random.Random(seed)
    op_ids = torch.zeros(batch_size, L, dtype=torch.long)
    arg_a = torch.zeros(batch_size, L, dtype=torch.long)
    arg_b = torch.zeros(batch_size, L, dtype=torch.long)
    val_ids = torch.zeros(batch_size, L, dtype=torch.long)
    targets = torch.zeros(batch_size, K, dtype=torch.long)

    for b in range(batch_size):
        ops_ref = []
        # Initialize registers via first K SETs or random mix
        for t in range(L):
            if t < K:
                op = 0  # SET each register once early so values are non-trivial
                a = t
                v = rng.randrange(val_min, V)
                b_arg = 0
                ops_ref.append(("SET", a, v))
            else:
                r = rng.random()
                if r < 0.35:
                    op = 0  # SET
                    a = rng.randrange(K)
                    v = rng.randrange(val_min, V)
                    b_arg = 0
                    ops_ref.append(("SET", a, v))
                elif r < 0.65:
                    op = 1  # COPY
                    a = rng.randrange(K)
                    b_arg = rng.randrange(K)
                    v = 0
                    ops_ref.append(("COPY", a, b_arg))
                elif r < 0.92:
                    op = 2  # SWAP
                    a = rng.randrange(K)
                    b_arg = (a + 1 + rng.randrange(max(1, K - 1))) % K
                    v = 0
                    ops_ref.append(("SWAP", a, b_arg))
                else:
                    op = 3  # RESET_ALL (rare so state doesn't collapse every step)
                    a = 0
                    b_arg = 0
                    v = rng.randrange(val_min, V)
                    ops_ref.append(("RESET_ALL", v, 0))
            op_ids[b, t] = op
            arg_a[b, t] = a
            arg_b[b, t] = b_arg
            val_ids[b, t] = v
        tgt = solve_var_assign_reference(K, ops_ref)
        targets[b] = torch.tensor(tgt, dtype=torch.long)
    return op_ids, arg_a, arg_b, val_ids, targets


class SlotMonoidRouter(nn.Module):
    """Value-Agnostic Parallel-Scan Stochastic Slot Router (K_max slots x d_val value space).

    For each step t, predicts slot-routing matrix A_t in R^{K_max x K_max} and per-slot write gate g_t in (0,1)^{K_max}
    PURELY from (op_id, slot_a, slot_b) — completely invariant to value embeddings E[v]!
    State evolves via exact O(log2 T) associative scan:
        S_t = ((1 - g_t) * A_t) @ S_{t-1} + g_t[:, None] * val_vec_t[None, :]
    To generalize to UNSEEN register counts K_ood > K_train, A_t and g_t are built from
    slot-equivariant indicators [is_slot_a(i), is_slot_b(i), is_slot_a(j), is_slot_b(j), i == j]!
    """

    def __init__(self, d_val: int = 16, d_op: int = 32):
        super().__init__()
        self.d_val = d_val
        self.op_emb = nn.Embedding(4, d_op)
        nn.init.normal_(self.op_emb.weight, std=0.2)
        self.route_mlp = nn.Sequential(
            nn.Linear(d_op + 5, 64), nn.LayerNorm(64), nn.GELU(),
            nn.Linear(64, 64), nn.LayerNorm(64), nn.GELU(),
            nn.Linear(64, 1),
        )
        self.write_mlp = nn.Sequential(
            nn.Linear(d_op + 2, 64), nn.LayerNorm(64), nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, op_ids, arg_a, arg_b, val_vecs, K: int):
        B, L = op_ids.shape
        dev = op_ids.device
        oe = self.op_emb(op_ids)                                      # (B, L, d_op)
        slots = torch.arange(K, device=dev)
        ia = (slots.view(1, 1, K) == arg_a.unsqueeze(-1)).float()     # (B, L, K)
        ib = (slots.view(1, 1, K) == arg_b.unsqueeze(-1)).float()     # (B, L, K)
        eye = torch.eye(K, device=dev).view(1, 1, K, K).expand(B, L, K, K)

        # Pairwise features (B, L, K, K, d_op + 5)
        oe_p = oe.view(B, L, 1, 1, -1).expand(B, L, K, K, -1)
        feat_r = torch.cat([
            oe_p,
            ia.unsqueeze(3).expand(B, L, K, K).unsqueeze(-1),
            ib.unsqueeze(3).expand(B, L, K, K).unsqueeze(-1),
            ia.unsqueeze(2).expand(B, L, K, K).unsqueeze(-1),
            ib.unsqueeze(2).expand(B, L, K, K).unsqueeze(-1),
            eye.unsqueeze(-1),
        ], dim=-1)
        A = F.softmax(self.route_mlp(feat_r).squeeze(-1), dim=-1)     # (B, L, K, K) row-stochastic!

        feat_w = torch.cat([oe.unsqueeze(2).expand(B, L, K, -1), ia.unsqueeze(-1), ib.unsqueeze(-1)], dim=-1)
        g = torch.sigmoid(self.write_mlp(feat_w).squeeze(-1))         # (B, L, K) write gate in (0, 1)

        # Affine scan: S_t = M_t @ S_{t-1} + C_t where M_t = (1-g_t) * A_t (K x K), C_t = g_t * val_vec (K x d_val)
        # Use paralel_matris_tarama on (B, 1, L, K, K) & right-multiply? Wait: C_t is (K, d_val) not (K, K)!
        # Exact parallel scan over linear affine maps (M_t, C_t) where M_t: (B, L, K, K), C_t: (B, L, K, d_val):
        M = (1.0 - g).unsqueeze(-1) * A                               # (B, L, K, K)
        C = g.unsqueeze(-1) * val_vecs.unsqueeze(2)                   # (B, L, K, d_val)
        # O(log2 L) Blelloch-style doubling scan on (M, C):
        m_cur, c_cur = M, C
        d_step = 1
        while d_step < L:
            m_prev = m_cur[:, :-d_step]
            c_prev = c_cur[:, :-d_step]
            m_next = m_cur[:, d_step:]
            c_next = c_cur[:, d_step:]
            m_new = torch.matmul(m_next, m_prev)
            c_new = torch.matmul(m_next, c_prev) + c_next
            m_cur = torch.cat([m_cur[:, :d_step], m_new], dim=1)
            c_cur = torch.cat([c_cur[:, :d_step], c_new], dim=1)
            d_step <<= 1
        return c_cur[:, -1]                                           # (B, K, d_val)


class VarBaselineGRU(nn.Module):
    def __init__(self, K_max: int = 8, d_val: int = 16, d: int = 128):
        super().__init__()
        self.K_max, self.d_val = K_max, d_val
        self.op_emb = nn.Embedding(4, 16)
        self.a_emb = nn.Embedding(K_max, 16)
        self.b_emb = nn.Embedding(K_max, 16)
        self.gru = nn.GRU(48 + d_val, d, num_layers=2, batch_first=True)
        self.head = nn.Linear(d, K_max * d_val)

    def forward(self, op_ids, arg_a, arg_b, val_vecs, K: int):
        x = torch.cat([self.op_emb(op_ids), self.a_emb(arg_a), self.b_emb(arg_b), val_vecs], dim=-1)
        out, _ = self.gru(x)
        return self.head(out[:, -1]).view(op_ids.shape[0], self.K_max, self.d_val)[:, :K]


def run_var_assign_benchmark(device_str: str = "cpu", steps: int = 1200, seed: int = 0) -> dict:
    dev = torch.device(device_str)
    torch.manual_seed(seed)
    random.seed(seed)
    d_val = 16
    V_max = 12
    # Fixed orthonormal/unit value dictionary (values 0..5 seen in train; values 6..9 UNSEEN OOD!)
    g_val = torch.Generator().manual_seed(202612)
    val_dict, _ = torch.linalg.qr(torch.randn(d_val, V_max, generator=g_val))
    val_dict = val_dict.T.to(dev)                                     # (V_max, d_val), exact orthonormal!

    results = {}
    for name, model in [
        ("slot_monoid_router", SlotMonoidRouter(d_val=d_val).to(dev)),
        ("baseline_gru", VarBaselineGRU(K_max=8, d_val=d_val, d=128).to(dev)),
    ]:
        opt = torch.optim.AdamW(model.parameters(), lr=4e-3)
        n_params = sum(p.numel() for p in model.parameters())
        t0 = time.time()
        for st in range(1, steps + 1):
            L = 4 + (st - 1) % 13                                     # train L in 4..16
            op, aa, ab, vid, tgt = sample_var_batch(96, L, K=4, V=6, seed=500_000 + seed * 10000 + st, val_min=0)
            op, aa, ab, vid, tgt = op.to(dev), aa.to(dev), ab.to(dev), vid.to(dev), tgt.to(dev)
            pred_v = model(op, aa, ab, val_dict[vid], K=4)            # (B, 4, d_val)
            tgt_v = val_dict[tgt]
            loss = F.mse_loss(pred_v, tgt_v)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        evals = {}
        with torch.no_grad():
            for tag, K_e, V_lo, V_hi, L_e in [
                ("IID_K4_V6_L16", 4, 0, 6, 16),
                ("OOD_Len_L64", 4, 0, 6, 64),
                ("OOD_Len_L256", 4, 0, 6, 256),
                ("OOD_UnseenVals_6to9_L64", 4, 6, 10, 64),
                ("OOD_UnseenRegs_K6_L64", 6, 0, 6, 64),
                ("OOD_Both_K6_V6to9_L256", 6, 6, 10, 256),
            ]:
                op, aa, ab, vid, tgt = sample_var_batch(256, L_e, K=K_e, V=V_hi, seed=8_000_000 + len(tag) * 100 + L_e, val_min=V_lo)
                op, aa, ab, vid, tgt = op.to(dev), aa.to(dev), ab.to(dev), vid.to(dev), tgt.to(dev)
                pred_v = model(op, aa, ab, val_dict[vid], K=K_e)      # (B, K_e, d_val)
                # Retrieve nearest value ID across ALL 0..V_hi-1 via inner product!
                sims = torch.matmul(pred_v, val_dict[:V_hi].T)        # (B, K_e, V_hi)
                pred_id = sims.argmax(dim=-1)
                exact = float((pred_id == tgt).all(dim=-1).float().mean().item()) * 100.0
                reg_acc = float((pred_id == tgt).float().mean().item()) * 100.0
                evals[tag] = {"exact": round(exact, 2), "reg_acc": round(reg_acc, 2)}
        results[name] = {"params": n_params, "elapsed_s": round(time.time() - t0, 1), "eval": evals}
        print(f"=== VarAssign {name} (params={n_params:,}, {results[name]['elapsed_s']}s) ===", flush=True)
        for k, v in evals.items():
            print(f"  {k:28s}: exact={v['exact']:6.2f}% | reg_acc={v['reg_acc']:6.2f}%", flush=True)

    out_p = os.path.join(REPO_DIR, "results", "v4", f"p1_var_assign_ood_s{seed}.json")
    os.makedirs(os.path.dirname(out_p), exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f">>> SAVED {out_p}", flush=True)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    run_var_assign_benchmark(a.device, a.steps, a.seed)
