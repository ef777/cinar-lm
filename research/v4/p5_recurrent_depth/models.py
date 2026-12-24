"""P5 Latent-Space Recurrent-Depth Reasoning Models (Section 7 of CINAR_V4_RESEARCH_AGENT.md).

Core Equation:
    h_{k+1} = F_theta(h_k, x_anchor, A)     (weight-tied latent thinking block!)

Models:
  1. `cinar_recurrent_reasoner`:
       - Input encoder produces anchor state x_0 from node features (src/dst/degree) — NO graph solver!
       - Shared weight-tied recurrent reasoning block F_theta applies K_think steps of gated residual
         message passing + self-state update WITH persistent input injection x_0 (prevents forgetting
         and representation collapse over 64-128 thinking steps!).
       - Learned Halting Head q_k = sigmoid(w_halt(h_k[dst])) for adaptive compute:
         easy short-hop problems halt early, hard OOD long-hop problems think for 16-64+ steps!
       - Supports BOTH final-only supervision AND intermediate supervision ablation (Section 7!).
  2. `fixed_depth_mpnn` (Non-recurrent deep baseline: K_fixed distinct layers, cannot extend at test time).
  3. `graph_transformer` (Global attention baseline with adjacency bias — tests fixed-depth Transformer).
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class CinarRecurrentReasoner(nn.Module):
    """Weight-Tied Latent-Space Recurrent-Depth Reasoner with Input Injection & Learned Halting."""

    def __init__(self, d: int = 96, use_halting: bool = True):
        super().__init__()
        self.d = d
        self.use_halting = use_halting

        self.in_enc = nn.Sequential(
            nn.Linear(3, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        # Weight-tied latent reasoning step F_theta(h_k, x_0, A)
        self.msg_proj = nn.Linear(d, d, bias=False)
        self.self_proj = nn.Linear(d, d, bias=False)
        self.inj_proj = nn.Linear(d, d, bias=False)
        self.gate_net = nn.Sequential(
            nn.Linear(3 * d, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.upd_net = nn.Sequential(
            nn.Linear(3 * d, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.ln = nn.LayerNorm(d)

        # Shared readout head (can be evaluated at ANY thinking step k = 1..128!)
        self.readout = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.SiLU(),
            nn.Linear(d, 2),
        )
        # Learned halting head: predicts P(halt at step k | h_k[dst], h_k[src])
        self.halt_head = nn.Sequential(
            nn.Linear(2 * d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 1),
        )

    def _read_pair(self, h: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
        B, _, D = h.shape
        hs = h.gather(1, src.view(B, 1, 1).expand(B, 1, D)).squeeze(1)
        ht = h.gather(1, dst.view(B, 1, 1).expand(B, 1, D)).squeeze(1)
        return torch.cat([hs, ht], dim=-1)

    def forward(
        self,
        adj: torch.Tensor,
        node_feat: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        n_steps: int = 8,
        return_all_steps: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        x0 = self.in_enc(node_feat)  # (B, N, d)
        h = x0.clone()

        deg = adj.sum(dim=-1, keepdim=True).clamp_min(1.0)
        adj_norm = adj / deg
        edge_mask = (adj > 0.5).unsqueeze(-1)  # (B, N, N, 1)
        has_nbr = (adj.sum(dim=-1, keepdim=True) > 0.5)

        step_logits: List[torch.Tensor] = []
        halt_probs: List[torch.Tensor] = []
        deltas: List[torch.Tensor] = []
        step_max_deltas: List[torch.Tensor] = []

        for _ in range(n_steps):
            h_msg = self.msg_proj(h)  # (B, N, d)
            # Tropical MAX + MEAN neighbor aggregation (prevents 1/deg^d over-smoothing across 32+ hops!)
            m_max = h_msg.unsqueeze(1).expand(-1, h.shape[1], -1, -1).masked_fill(~edge_mask, -1e4).max(dim=2).values
            m_max = torch.where(has_nbr, m_max, torch.zeros_like(m_max))
            m_mean = torch.bmm(adj_norm, h_msg)
            cat = torch.cat([self.self_proj(h), m_max + 0.25 * m_mean, self.inj_proj(x0)], dim=-1)
            g = torch.sigmoid(self.gate_net(cat))
            cand = self.upd_net(cat)
            h_next = self.ln((1.0 - g) * h + g * cand)
            diff_sq = (h_next - h).pow(2)
            deltas.append(diff_sq.mean())
            step_max_deltas.append(diff_sq.mean(dim=-1).sqrt().max(dim=-1).values.detach())  # (B,) max node delta
            h = h_next

            if return_all_steps or self.use_halting:
                pair = self._read_pair(h, src, dst)
                step_logits.append(self.readout(pair))
                halt_probs.append(torch.sigmoid(self.halt_head(pair)).squeeze(-1))  # (B,)

        final_logits = step_logits[-1] if step_logits else self.readout(self._read_pair(h, src, dst))
        aux: Dict[str, torch.Tensor] = {
            "last_delta": deltas[-1] if deltas else torch.zeros((), device=h.device),
            "state_var": h.detach().var(dim=(0, 1)).mean(),
        }
        if step_logits:
            aux["step_logits"] = torch.stack(step_logits, dim=1)  # (B, K, 2)
            aux["halt_probs"] = torch.stack(halt_probs, dim=1)    # (B, K)
            aux["step_max_deltas"] = torch.stack(step_max_deltas, dim=1)  # (B, K)
        return final_logits, aux

    def state_bytes(self, n_nodes: int = 32) -> int:
        return n_nodes * self.d * 4


class FixedDepthTransformerP5(nn.Module):
    """Fixed-depth Graph Transformer baseline (cannot scale latent thinking steps at test time!)."""

    def __init__(self, d: int = 96, layers: int = 4, heads: int = 4):
        super().__init__()
        self.d = d
        self.layers = layers
        self.in_enc = nn.Sequential(nn.Linear(3, d), nn.SiLU(), nn.Linear(d, d))
        self.adj_bias = nn.Parameter(torch.ones(heads) * 2.0)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "ln1": nn.LayerNorm(d),
                "qkv": nn.Linear(d, 3 * d, bias=False),
                "proj": nn.Linear(d, d, bias=False),
                "ln2": nn.LayerNorm(d),
                "ff": nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)),
            })
            for _ in range(layers)
        ])
        self.heads = heads
        self.readout = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, 2))

    def forward(
        self,
        adj: torch.Tensor,
        node_feat: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        n_steps: int = 4,
        return_all_steps: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, N, _ = node_feat.shape
        H = self.heads
        dh = self.d // H
        h = self.in_enc(node_feat)
        bias = adj.unsqueeze(1) * self.adj_bias.view(1, H, 1, 1)  # (B, H, N, N)
        for blk in self.blocks:
            x = blk["ln1"](h)
            q, k, v = blk["qkv"](x).chunk(3, dim=-1)
            q = q.view(B, N, H, dh).transpose(1, 2)
            k = k.view(B, N, H, dh).transpose(1, 2)
            v = v.view(B, N, H, dh).transpose(1, 2)
            att = (q @ k.transpose(-1, -2)) / (dh ** 0.5) + bias
            att = F.softmax(att, dim=-1)
            out = (att @ v).transpose(1, 2).reshape(B, N, self.d)
            h = h + blk["proj"](out)
            h = h + blk["ff"](blk["ln2"](h))
        hs = h.gather(1, src.view(B, 1, 1).expand(B, 1, self.d)).squeeze(1)
        ht = h.gather(1, dst.view(B, 1, 1).expand(B, 1, self.d)).squeeze(1)
        pair = torch.cat([hs, ht], dim=-1)
        return self.readout(pair), {"state_var": h.detach().var(dim=(0, 1)).mean()}

    def state_bytes(self, n_nodes: int = 32) -> int:
        return self.layers * n_nodes * self.d * 4
