"""ÇINAR V5-B Compositional Multi-Operator Routing Architectures (ZERO Task-ID, ZERO Oracle Routing!).

Compares 4 controlled equal-budget architectures on 3..16-operator cross-domain compositions:
  1. `cinar_sparse_topk`  : TRUE conditional top-1 sparse dispatch across 4 algebraic state operators
                            (Orthogonal Perm Expert + Orthogonal SO(3) Geom Expert + Modular Arith Expert +
                             Cross-Domain Coupling Expert) — executes ONLY the selected expert per token
                            at inference (measuring REAL wall-clock & FLOP savings!), trained via
                            Straight-Through Top-1 + load-balancing entropy!
  2. `cinar_dense_soft`   : V4-style dense soft-weighted combination running ALL 4 experts every step.
  3. `ffn_moe`            : Classic Top-1 FFN Mixture-of-Experts (4 generic MLP experts, equal params).
  4. `transformer`        : Equal-parameter causal Transformer control (XPU-native).

Also supports causal intervention (`ablate_expert=e`) at eval to verify true expert specialization!
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from research.v5.v5a_execution.multiformat_exec import XpuAttnBlock
from research.v5.v5b_routing.compositional_tasks import NUM_CLASSES, VOCAB_SIZE


# ---------------------------------------------------------------------------
# Algebraic Expert Operators (acting on a unified latent state S = [s_perm, s_geom, s_arith])
# ---------------------------------------------------------------------------

class OrthogonalExpert(nn.Module):
    """Learns orthogonal Householder-pair transformations in SO(m) on its state slice (det=+1, zero drift!)."""

    def __init__(self, d_in: int, m: int):
        super().__init__()
        self.m = m
        self.u_proj = nn.Linear(d_in, m, bias=False)
        self.v_proj = nn.Linear(d_in, m, bias=False)
        self.anchor = nn.Parameter(torch.randn(m) * 0.1)

    def forward(self, state: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        # state: (N, m) -> H(v) H(u) state (exact det=+1 orthogonal update!)
        u = F.normalize(self.u_proj(x) + self.anchor, dim=-1, eps=1e-6)
        v = F.normalize(self.v_proj(x) + self.anchor, dim=-1, eps=1e-6)
        s1 = state - 2.0 * (state * u).sum(dim=-1, keepdim=True) * u
        s2 = s1 - 2.0 * (s1 * v).sum(dim=-1, keepdim=True) * v
        return s2


class ModularCircleExpert(nn.Module):
    """Learns SO(2)^4 multi-scale circle rotations on modular arithmetic slice (zero norm drift!)."""

    def __init__(self, d_in: int, n_circles: int = 4):
        super().__init__()
        self.k = n_circles
        self.ang_net = nn.Sequential(nn.Linear(d_in, 48), nn.SiLU(), nn.Linear(48, n_circles))
        self.reset_g = nn.Linear(d_in, 1)
        self.reset_v = nn.Linear(d_in, 2 * n_circles)

    def forward(self, state: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        # state: (N, 2*k) reshaped as (N, k, 2)
        N = state.shape[0]
        z = state.view(N, self.k, 2)
        theta = self.ang_net(x)  # (N, k)
        c, s = torch.cos(theta), torch.sin(theta)
        rx = c * z[..., 0] - s * z[..., 1]
        ry = s * z[..., 0] + c * z[..., 1]
        z_rot = torch.stack([rx, ry], dim=-1)
        g = torch.sigmoid(self.reset_g(x)).view(N, 1, 1)
        z_set = F.normalize(self.reset_v(x).view(N, self.k, 2), dim=-1, eps=1e-6)
        z_out = F.normalize((1.0 - g) * z_rot + g * z_set, dim=-1, eps=1e-6)
        return z_out.view(N, 2 * self.k)


class CrossDomainCouplingExpert(nn.Module):
    """Learns cross-domain read/write coupling across ALL 3 algebraic state slices simultaneously!"""

    def __init__(self, d_in: int, d_state: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in + d_state, 128), nn.SiLU(),
            nn.Linear(128, 128), nn.SiLU(),
            nn.Linear(128, d_state),
        )
        self.gate = nn.Sequential(nn.Linear(d_in + d_state, 64), nn.SiLU(), nn.Linear(64, d_state))

    def forward(self, state: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([state, x], dim=-1)
        g = torch.sigmoid(self.gate(inp))
        cand = torch.tanh(self.net(inp))
        return (1.0 - g) * state + g * cand


# ---------------------------------------------------------------------------
# 1 & 2. CinarRoutedAlgebraicModel (TRUE Sparse Top-1 Dispatch vs Dense Soft Gate)
# ---------------------------------------------------------------------------

class CinarRoutedAlgebraicModel(nn.Module):
    """Unified multi-algebraic state machine with learned task-ID-free router (`sparse_topk` or `dense_soft`).

    Unified state S = [s_perm (16), s_geom (8), s_arith (8)] = 32 floats (128 BYTES total!!):
      - Expert 0: OrthogonalExpert(m=16) on s_perm slice (leaves other slices untouched!)
      - Expert 1: OrthogonalExpert(m=8)  on s_geom slice (leaves other slices untouched!)
      - Expert 2: ModularCircleExpert(k=4 -> 8) on s_arith slice (leaves other slices untouched!)
      - Expert 3: CrossDomainCouplingExpert(d_state=32) reading/writing across ALL 3 slices!
    """

    def __init__(self, d: int = 64, mode: str = "sparse_topk"):
        super().__init__()
        assert mode in ("sparse_topk", "dense_soft")
        self.mode = mode
        self.d = d
        self.d_perm, self.d_geom, self.d_arith = 16, 8, 8
        self.d_state = self.d_perm + self.d_geom + self.d_arith  # 32 floats = 128 bytes!

        self.tok_emb = nn.Embedding(VOCAB_SIZE, d, padding_idx=0)
        self.router = nn.Sequential(nn.Linear(d, 48), nn.SiLU(), nn.Linear(48, 4))

        self.exp_perm = OrthogonalExpert(d, self.d_perm)
        self.exp_geom = OrthogonalExpert(d, self.d_geom)
        self.exp_arith = ModularCircleExpert(d, n_circles=4)
        self.exp_cross = CrossDomainCouplingExpert(d, self.d_state)

        self.init_state_p = nn.Parameter(torch.randn(1, self.d_state) * 0.1)
        with torch.no_grad():
            # Clean unit-norm initializations for each algebraic slice
            self.init_state_p[:, :16] = F.normalize(self.init_state_p[:, :16], dim=-1)
            self.init_state_p[:, 16:24] = F.normalize(self.init_state_p[:, 16:24], dim=-1)
            z = torch.zeros(1, 4, 2); z[..., 0] = 1.0
            self.init_state_p[:, 24:32] = z.view(1, 8)

        self.readout = nn.Sequential(nn.Linear(self.d_state + d, 96), nn.SiLU(), nn.Linear(96, NUM_CLASSES))

    def state_bytes(self) -> int:
        return self.d_state * 4

    def _apply_expert(self, e_idx: int, S: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if e_idx == 0:
            s_p = self.exp_perm(S[:, :16], x)
            return torch.cat([s_p, S[:, 16:]], dim=-1)
        elif e_idx == 1:
            s_g = self.exp_geom(S[:, 16:24], x)
            return torch.cat([S[:, :16], s_g, S[:, 24:]], dim=-1)
        elif e_idx == 2:
            s_a = self.exp_arith(S[:, 24:32], x)
            return torch.cat([S[:, :24], s_a], dim=-1)
        else:
            s_c = self.exp_cross(S, x)
            # Re-normalize algebraic slices to prevent drift after cross-domain coupling!
            p = F.normalize(s_c[:, :16], dim=-1, eps=1e-6)
            g = F.normalize(s_c[:, 16:24], dim=-1, eps=1e-6)
            a = F.normalize(s_c[:, 24:32].view(-1, 4, 2), dim=-1, eps=1e-6).view(-1, 8)
            return torch.cat([p, g, a], dim=-1)

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        ablate_expert: Optional[int] = None,
        return_routes: bool = False,
    ) -> Dict[str, torch.Tensor]:
        toks = batch["tokens"]  # (B, T)
        B, T = toks.shape
        dev = toks.device
        x_all = self.tok_emb(toks)  # (B, T, d)

        S = self.init_state_p.expand(B, -1).clone()
        r_logits_all = self.router(x_all)  # (B, T, 4)
        r_probs_all = F.softmax(r_logits_all, dim=-1)  # (B, T, 4)
        is_pad = (toks == 0)
        is_q = (toks >= 18)  # query tokens do not mutate state!
        no_mut = (is_pad | is_q).unsqueeze(-1)

        route_ids = r_probs_all.argmax(dim=-1)  # (B, T)
        active_experts_executed = 0

        for t in range(T):
            xt = x_all[:, t]
            pt = r_probs_all[:, t]  # (B, 4)
            if self.mode == "sparse_topk" and not self.training:
                # TRUE CONDITIONAL SPARSE DISPATCH AT INFERENCE (executes ONLY dispatched items per expert!)
                # Compute tiny 1D index list on CPU to avoid PyTorch XPU .nonzero() AssertHandler!
                S_new = S.clone()
                rt_cpu = route_ids[:, t].cpu()
                for e in range(4):
                    if ablate_expert == e:
                        continue
                    idx_cpu = (rt_cpu == e).nonzero(as_tuple=False).squeeze(-1)
                    if idx_cpu.numel() > 0:
                        idx = idx_cpu.to(dev)
                        active_experts_executed += int(idx.numel())
                        y_e = self._apply_expert(e, S.index_select(0, idx), xt.index_select(0, idx))
                        S_new.index_copy_(0, idx, y_e.to(S_new.dtype))
            else:
                # Training (Straight-Through Top-1 for sparse_topk, or dense soft gate)
                if self.mode == "sparse_topk":
                    hard = F.one_hot(route_ids[:, t], num_classes=4).float()
                    w = hard - pt.detach() + pt  # exact Straight-Through Top-1!
                else:
                    w = pt
                S_acc = torch.zeros_like(S)
                for e in range(4):
                    we = w[:, e:e + 1]
                    if ablate_expert == e:
                        S_e = S  # causal intervention: expert e bypassed (identity)!
                    else:
                        S_e = self._apply_expert(e, S, xt)
                        active_experts_executed += B
                    S_acc = S_acc + we * S_e
                S_new = S_acc

            S = torch.where(no_mut[:, t], S, S_new)

        # Readout at query token
        q_emb = x_all.gather(1, batch["lens"].view(B, 1, 1).expand(B, 1, x_all.shape[-1])).squeeze(1)
        logits = self.readout(torch.cat([S, q_emb], dim=-1))

        # Load-balancing + router-sharpness auxiliary loss (prevents router collapse!)
        valid_m = (~(is_pad | is_q)).float()  # (B, T)
        mean_p = (r_probs_all * valid_m.unsqueeze(-1)).sum(dim=(0, 1)) / valid_m.sum().clamp_min(1.0)
        load_bal = ((mean_p - 0.25) ** 2).sum() * 4.0  # encourages all 4 experts active!
        tok_ent = (-(r_probs_all * r_probs_all.clamp_min(1e-7).log()).sum(-1) * valid_m).sum() / valid_m.sum().clamp_min(1.0)

        out = {
            "logits": logits,
            "aux_loss": 0.5 * load_bal + 0.05 * tok_ent,
            "expert_calls_per_tok": active_experts_executed / max(1, B * T),
        }
        if return_routes:
            out["route_ids"] = route_ids
        return out


# ---------------------------------------------------------------------------
# 3. Classic Top-1 FFN-MoE Control (4 Generic MLP Experts, Equal Params!)
# ---------------------------------------------------------------------------

class FFNMoEControl(nn.Module):
    def __init__(self, d: int = 64, d_state: int = 48):
        super().__init__()
        self.d_state = d_state
        self.tok_emb = nn.Embedding(VOCAB_SIZE, d, padding_idx=0)
        self.router = nn.Linear(d, 4)
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(d + d_state, 64), nn.SiLU(), nn.Linear(64, d_state), nn.Tanh())
            for _ in range(4)
        ])
        self.init_s = nn.Parameter(torch.zeros(1, d_state))
        self.readout = nn.Sequential(nn.Linear(d_state + d, 96), nn.SiLU(), nn.Linear(96, NUM_CLASSES))

    def state_bytes(self) -> int:
        return self.d_state * 4

    def forward(self, batch: Dict[str, torch.Tensor], ablate_expert: Optional[int] = None, return_routes: bool = False) -> Dict[str, torch.Tensor]:
        toks = batch["tokens"]
        B, T = toks.shape
        dev = toks.device
        x_all = self.tok_emb(toks)
        S = self.init_s.expand(B, -1).clone()
        r_probs = F.softmax(self.router(x_all), dim=-1)
        r_ids = r_probs.argmax(-1)
        no_mut = ((toks == 0) | (toks >= 18)).unsqueeze(-1)
        calls = 0
        for t in range(T):
            xt = x_all[:, t]
            pt = r_probs[:, t]
            hard = F.one_hot(r_ids[:, t], num_classes=4).float()
            w = hard - pt.detach() + pt
            S_acc = torch.zeros_like(S)
            for e in range(4):
                Se = S if ablate_expert == e else self.experts[e](torch.cat([S, xt], dim=-1))
                S_acc = S_acc + w[:, e:e + 1] * Se
                calls += B
            S = torch.where(no_mut[:, t], S, S_acc)
        q_emb = x_all.gather(1, batch["lens"].view(B, 1, 1).expand(B, 1, x_all.shape[-1])).squeeze(1)
        valid_m = (~no_mut.squeeze(-1)).float()
        mean_p = (r_probs * valid_m.unsqueeze(-1)).sum((0, 1)) / valid_m.sum().clamp_min(1.0)
        load_bal = ((mean_p - 0.25) ** 2).sum() * 4.0
        out = {"logits": self.readout(torch.cat([S, q_emb], dim=-1)), "aux_loss": 0.5 * load_bal, "expert_calls_per_tok": 1.0}
        if return_routes:
            out["route_ids"] = r_ids
        return out


# ---------------------------------------------------------------------------
# 4. Equal-Parameter Causal Transformer Control (100% XPU-native!)
# ---------------------------------------------------------------------------

class V5BTransformerControl(nn.Module):
    def __init__(self, d: int = 64, layers: int = 3, max_len: int = 256):
        super().__init__()
        self.d = d
        self.layers = layers
        self.tok_emb = nn.Embedding(VOCAB_SIZE, d, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList([XpuAttnBlock(d, n_heads=4) for _ in range(layers)])
        self.head = nn.Linear(d, NUM_CLASSES)

    def state_bytes(self, seq_len: int = 32) -> int:
        return self.layers * 2 * seq_len * self.d * 4

    def forward(self, batch: Dict[str, torch.Tensor], ablate_expert: Optional[int] = None, return_routes: bool = False) -> Dict[str, torch.Tensor]:
        toks = batch["tokens"]
        B, T = toks.shape
        pos = torch.arange(T, device=toks.device).clamp_max(self.pos_emb.num_embeddings - 1)
        h = self.tok_emb(toks) + self.pos_emb(pos).unsqueeze(0)
        for blk in self.blocks:
            h = blk(h, causal=True)
        q_h = h.gather(1, batch["lens"].view(B, 1, 1).expand(B, 1, h.shape[-1])).squeeze(1)
        return {"logits": self.head(q_h), "aux_loss": h.new_zeros(()), "expert_calls_per_tok": 1.0}
