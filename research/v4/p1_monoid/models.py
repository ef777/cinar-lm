"""P1 Models: Four ÇINAR Semigroup Candidates + Three Matched Baselines (Transformer, GRU, DeltaProduct).

All models map token sequences x: (B, T) -> image logits (B, n, n) predicting (f_L(0), ..., f_L(n-1)),
avoiding any n^n classification head so the exact same architecture scales seamlessly from T3 to T6+.

Candidates:
  - cinar_ortho   (C0): Unmodified Anchored Polar HP-SO(m) (pure orthogonal control — Theorem 1 test)
  - cinar_sc      (C1): Selective Contraction M_t = (Q_t D_t) M_{t-1} + B_t (Charter #2 — Theorem 2 test)
  - cinar_monoid  (C2): Column-Stochastic Semigroup S_t = A_t S_{t-1}, A_t >= 0, 1^T A_t = 1 (Theorem 3!)
  - cinar_dual    (C3): Dual Semigroup (half Anchored HP-SO(m) heads + half Column-Stochastic heads)
Baselines:
  - transformer       : Full causal self-attention + RoPE
  - gru               : Multi-layer GRU
  - deltaproduct      : Householder/Delta-rule state update (CiftHafizaBlok tur='delta')
"""
from __future__ import annotations

import math
import os
import sys
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from katmanlar import CiftHafizaBlok, KademeliDikkatBlok, Norm  # noqa: E402
from lie_tarama import paralel_matris_tarama  # noqa: E402
from sinav_s5_s6_geometri import householder_pair_so  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Semigroup Parallel-Scan Core Layers (All O(log2 T) Associative Scans!)
# ---------------------------------------------------------------------------

class OrthogonalScanCore(nn.Module):
    """C0: Unmodified Polar Anchored HP-SO(m) scan: S_t = Q_t S_{t-1}, Q_t in SO(m)."""

    def __init__(self, d: int, m: int = 6, hg: int = 8, dv_max: float = 0.5):
        super().__init__()
        self.m, self.hg, self.dv_max = int(m), int(hg), float(dv_max)
        self.n_geom = 2 * m + 1
        self.blok_kanal = self.n_geom + 1  # +1 scalar reset gate (same as v3.2)
        self.proj = nn.Linear(d, hg * self.blok_kanal, bias=True)
        self.eksen = nn.Parameter(F.normalize(torch.randn(hg, m), dim=-1))
        with torch.no_grad():
            self.proj.bias.zero_()
            w_v = self.proj.weight.view(hg, self.blok_kanal, d)
            bi = self.proj.bias.view(hg, self.blok_kanal)
            w_v[:, m : 2 * m, :].mul_(0.05)
            bi[:, 2 * m] = -0.3
            bi[:, -1] = torch.linspace(2.5, 5.5, hg)
        self.cik = nn.Linear(hg * m * m, d, bias=False)
        nn.init.normal_(self.cik.weight, std=0.01)

    def state_floats(self) -> int:
        return self.hg * self.m * self.m

    def operators(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L, _ = x.shape
        p = self.proj(x).view(B, L, self.hg, self.blok_kanal).transpose(1, 2).float()
        Q = householder_pair_so(p[..., : self.n_geom], self.m, 1, eksen=self.eksen, polar=True, dv_max=self.dv_max)
        lam = torch.sigmoid(p[..., -1:]).unsqueeze(-1)
        I_m = torch.eye(self.m, device=x.device, dtype=torch.float32).view(1, 1, 1, self.m, self.m)
        return lam * Q, (1.0 - lam) * I_m, Q

    def forward(self, x: torch.Tensor, return_state: bool = False):
        B, L, _ = x.shape
        M, C, _ = self.operators(x)
        P = paralel_matris_tarama(M, C)
        s = P.transpose(1, 2).reshape(B, L, self.hg * self.m * self.m)
        y = self.cik(s.to(x.dtype))
        return (y, s) if return_state else y


class SelectiveContractionScanCore(nn.Module):
    """C1 (Charter #2): M_t = (Q_t D_t) M_{t-1} + B_t.

    - Q_t in SO(m) (Polar Anchored HP-SO(m))
    - D_t = diag(sigmoid(g_t)) in (0, 1)^m (selective coordinate contraction / erasure)
    - B_t = (I - D_t) @ U_t, where U_t is a bounded rank-1/full write matrix (tanh-bounded)
    - Stability: ||Q_t D_t||_2 <= 1 unconditionally; when D_t -> I_m, reduces identically to C0!
    """

    def __init__(self, d: int, m: int = 6, hg: int = 8, dv_max: float = 0.5):
        super().__init__()
        self.m, self.hg, self.dv_max = int(m), int(hg), float(dv_max)
        self.n_geom = 2 * m + 1
        # Channels per head: n_geom (Q) + m (diag D_t) + 2*m (rank-1 write u_w v_w^T)
        self.blok_kanal = self.n_geom + 3 * m
        self.proj = nn.Linear(d, hg * self.blok_kanal, bias=True)
        self.eksen = nn.Parameter(F.normalize(torch.randn(hg, m), dim=-1))
        with torch.no_grad():
            self.proj.bias.zero_()
            w_v = self.proj.weight.view(hg, self.blok_kanal, d)
            bi = self.proj.bias.view(hg, self.blok_kanal)
            w_v[:, m : 2 * m, :].mul_(0.05)
            bi[:, 2 * m] = -0.3
            # Initialize D_t near identity (~0.95) so reversible paths start preserved
            bi[:, self.n_geom : self.n_geom + m] = 3.0
        self.cik = nn.Linear(hg * m * m, d, bias=False)
        nn.init.normal_(self.cik.weight, std=0.01)

    def state_floats(self) -> int:
        return self.hg * self.m * self.m

    def operators(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, _ = x.shape
        p = self.proj(x).view(B, L, self.hg, self.blok_kanal).transpose(1, 2).float()
        Q = householder_pair_so(p[..., : self.n_geom], self.m, 1, eksen=self.eksen, polar=True, dv_max=self.dv_max)
        g = p[..., self.n_geom : self.n_geom + self.m]
        d_vec = torch.sigmoid(g)                                    # (B, hg, L, m) in (0, 1)
        u_w = torch.tanh(p[..., self.n_geom + self.m : self.n_geom + 2 * self.m])
        v_w = torch.tanh(p[..., self.n_geom + 2 * self.m : self.n_geom + 3 * self.m])
        # M_t = Q_t @ diag(d_vec)
        M = Q * d_vec.unsqueeze(-2)                                 # scales columns j by d_vec[j]
        # B_t = diag(1 - d_vec) @ (u_w v_w^T)  -> bounded write into erased subspace!
        erase = (1.0 - d_vec).unsqueeze(-1)
        B_mat = erase * (u_w.unsqueeze(-1) * v_w.unsqueeze(-2))
        return M, B_mat

    def forward(self, x: torch.Tensor, return_state: bool = False):
        B, L, _ = x.shape
        M, C = self.operators(x)
        P = paralel_matris_tarama(M, C)
        s = P.transpose(1, 2).reshape(B, L, self.hg * self.m * self.m)
        y = self.cik(s.to(x.dtype))
        return (y, s) if return_state else y


class ColumnStochasticMonoidCore(nn.Module):
    """C2 (Theorem 3 — Convex-Residual Column-Stochastic Semigroup S_m):

    A_t = (1 - alpha_t) * I_m + alpha_t * softmax_col(inv_t * W(x_t)),
      where alpha_t = sigmoid(g_t) in (0, 1) (column-wise gate: 1 per column!).
    - Convex combination of I_m in S_m and softmax_col(.) in S_m -> ALWAYS in S_m (A_t >= 0, 1^T A_t = 1^T)!
    - Unconditional L1-isometry: ||A_t||_1 = 1.000000 and ||S_t||_1 = 1.000000 for ALL L -> infinity!
    - Zero softmax saturation at init: raw logits start near 0 (maximal softmax gradient 1/m everywhere),
      while alpha_t starts ~0.25 so A_0^L does not vanish over L=12..16!
    - Exact O(log2 T) parallel associative scan with C_t = 0.
    """

    def __init__(self, d: int, m: int = 6, hg: int = 8):
        super().__init__()
        self.m, self.hg = int(m), int(hg)
        # m*m transition logits + m per-column update gates alpha_t (selectively update 1 col for merge, 2 for swap, m for reset!)
        self.proj = nn.Linear(d, hg * (m * m + m), bias=True)
        self.log_temp = nn.Parameter(torch.full((1, hg, 1, 1, 1), -2.5))
        with torch.no_grad():
            self.proj.bias.zero_()
            bi = self.proj.bias.view(hg, m * m + m)
            bi[:, m * m :] = -1.1                                    # sigmoid(-1.1) ~= 0.25
        self.cik = nn.Linear(hg * m * m, d, bias=False)
        nn.init.normal_(self.cik.weight, std=0.01)

    def state_floats(self) -> int:
        return self.hg * self.m * self.m

    def operators(self, x: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        p = self.proj(x).view(B, L, self.hg, self.m * self.m + self.m).transpose(1, 2).float()
        raw = p[..., : self.m * self.m].view(B, self.hg, L, self.m, self.m)
        alpha = torch.sigmoid(p[..., self.m * self.m :]).unsqueeze(-2)  # (B, hg, L, 1, m) per-column gate!
        I_m = torch.eye(self.m, device=x.device, dtype=torch.float32).view(1, 1, 1, self.m, self.m)
        inv_t = 1.0 + 23.0 * torch.sigmoid(self.log_temp)
        P_target = F.softmax(inv_t * raw, dim=-2)
        A = (1.0 - alpha) * I_m + alpha * P_target
        # Column entropy H(A) >= 0; equals 0 iff every column is an exact 0/1 extreme point of S_m!
        self._last_col_entropy = -(A * (A.clamp_min(1e-7)).log()).sum(dim=-2).mean()
        return A

    def forward(self, x: torch.Tensor, return_state: bool = False):
        B, L, _ = x.shape
        A = self.operators(x)
        P = paralel_matris_tarama(A, torch.zeros_like(A))
        s = P.transpose(1, 2).reshape(B, L, self.hg * self.m * self.m)
        y = self.cik(s.to(x.dtype))
        return (y, s) if return_state else y


class DualSemigroupCore(nn.Module):
    """C3: Unified Dual-Semigroup Multi-Head Core (Half SO(m) + Half Column-Stochastic S_m).

    Preserves 100% of reversible Lie-group / continuous-rotation capacity (SO(m) heads)
    AND 100% of irreversible transformation-monoid capacity (S_m heads) in ONE O(log2 T) parallel scan
    with identical O(1) recurrent state size (hg * m^2 floats).
    """

    def __init__(self, d: int, m: int = 6, hg: int = 8, dv_max: float = 0.5):
        super().__init__()
        assert hg >= 2 and hg % 2 == 0, "DualSemigroupCore requires even hg >= 2"
        self.m, self.hg = int(m), int(hg)
        self.hg_half = hg // 2
        self.ortho = OrthogonalScanCore(d, m=m, hg=self.hg_half, dv_max=dv_max)
        self.monoid = ColumnStochasticMonoidCore(d, m=m, hg=self.hg_half)
        # Replace separate output projections with one unified projection for cleanliness
        self.ortho.cik = nn.Identity()
        self.monoid.cik = nn.Identity()
        self.cik = nn.Linear(hg * m * m, d, bias=False)
        nn.init.normal_(self.cik.weight, std=0.01)

    def state_floats(self) -> int:
        return self.hg * self.m * self.m

    def forward(self, x: torch.Tensor, return_state: bool = False):
        B, L, _ = x.shape
        M_o, C_o, _ = self.ortho.operators(x)
        A_m = self.monoid.operators(x)
        self._last_col_entropy = self.monoid._last_col_entropy
        # Fuse both head groups into ONE single O(log2 T) parallel scan call!
        M = torch.cat([M_o, A_m], dim=1)                             # (B, hg, L, m, m)
        C = torch.cat([C_o, torch.zeros_like(A_m)], dim=1)
        P = paralel_matris_tarama(M, C)
        s = P.transpose(1, 2).reshape(B, L, self.hg * self.m * self.m)
        y = self.cik(s.to(x.dtype))
        return (y, s) if return_state else y


# ---------------------------------------------------------------------------
# 2. Unified Block & Full P1 Model Wrapper (All 7 Architectures!)
# ---------------------------------------------------------------------------

class SemigroupBlock(nn.Module):
    def __init__(self, d: int, core: nn.Module):
        super().__init__()
        self.n1 = Norm(d)
        self.core = core
        self.n2 = Norm(d)
        dh = int(d * 8 // 3)
        self.g = nn.Linear(d, dh, bias=False)
        self.u = nn.Linear(d, dh, bias=False)
        self.o = nn.Linear(dh, d, bias=False)

    def forward(self, x: torch.Tensor, return_state: bool = False):
        if return_state:
            c, s = self.core(self.n1(x), return_state=True)
            x = x + c
            h = self.n2(x)
            return x + self.o(F.silu(self.g(h)) * self.u(h)), s
        x = x + self.core(self.n1(x))
        h = self.n2(x)
        return x + self.o(F.silu(self.g(h)) * self.u(h))


class P1MonoidModel(nn.Module):
    """Unified wrapper for all 7 P1 models outputting (B, n_domain, n_domain) image logits."""

    def __init__(
        self,
        arch: str,
        vocab_size: int,
        n_domain: int,
        d: int = 128,
        n_layers: int = 4,
        h: int = 4,
        m: int = 6,
        hg: int = 8,
        T_max: int = 4128,
        swa_w: int = 8,
    ):
        super().__init__()
        self.arch = arch
        self.n_domain = int(n_domain)
        self.d = int(d)
        self.n_layers = int(n_layers)
        self.m = int(m)
        self.hg = int(hg)
        self.swa_w = int(swa_w)

        self.emb = nn.Embedding(vocab_size, d)
        nn.init.normal_(self.emb.weight, std=0.02)

        self.gru: Optional[nn.GRU] = None
        self.blocks = nn.ModuleList()

        if arch == "gru":
            # Match parameter budget (~1M) by widening GRU hidden size slightly if needed
            self.gru_hidden = int(round(d * 1.5))
            self.gru = nn.GRU(d, self.gru_hidden, num_layers=n_layers, batch_first=True)
            self.gru_proj = nn.Linear(self.gru_hidden, d, bias=False)
        else:
            for idx in range(n_layers):
                if arch == "transformer":
                    self.blocks.append(KademeliDikkatBlok(d, h=h, tam=True))
                elif idx % 2 == 1:
                    self.blocks.append(KademeliDikkatBlok(d, h=h, tam=False, w_varsayilan=swa_w))
                elif arch == "deltaproduct":
                    self.blocks.append(CiftHafizaBlok(d, tur="delta"))
                elif arch == "cinar_ortho":
                    self.blocks.append(SemigroupBlock(d, OrthogonalScanCore(d, m=m, hg=hg)))
                elif arch == "cinar_sc":
                    self.blocks.append(SemigroupBlock(d, SelectiveContractionScanCore(d, m=m, hg=hg)))
                elif arch == "cinar_monoid":
                    self.blocks.append(SemigroupBlock(d, ColumnStochasticMonoidCore(d, m=m, hg=hg)))
                elif arch == "cinar_dual":
                    self.blocks.append(SemigroupBlock(d, DualSemigroupCore(d, m=m, hg=hg)))
                else:
                    raise ValueError(f"Unknown P1 architecture: {arch}")

        self.norm_f = Norm(d)
        # Compositional image-vector head: predicts n_domain slots x n_domain values (NO n^n head!)
        self.head = nn.Linear(d, n_domain * n_domain, bias=False)

        dh = d // h
        freq = torch.outer(torch.arange(T_max).float(), 10000.0 ** (-torch.arange(0, dh, 2).float() / dh))
        self.register_buffer("co", freq.cos(), persistent=False)
        self.register_buffer("si", freq.sin(), persistent=False)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def recurrent_state_floats(self, seq_len: int = 256) -> int:
        """Exact recurrent state size in float32 elements (O(1) for recurrent models, O(T) KV for Transformer)."""
        if self.arch == "gru":
            return self.n_layers * self.gru_hidden
        if self.arch == "transformer":
            return self.n_layers * 2 * seq_len * self.d
        if self.arch == "deltaproduct":
            return sum(b.durum_boyutu() for b in self.blocks if isinstance(b, CiftHafizaBlok))
        return sum(b.core.state_floats() for b in self.blocks if isinstance(b, SemigroupBlock))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Returns (logits: (B, n_domain, n_domain), state_last: (B, hg*m*m) or None)."""
        B, L = x.shape
        z = self.emb(x) * math.sqrt(self.d) * 0.5
        state_last = None

        if self.arch == "gru":
            assert self.gru is not None
            out, _ = self.gru(z)
            last = self.gru_proj(out[:, -1])
            state_last = out[:, -1].float()
        else:
            for idx, b in enumerate(self.blocks):
                if isinstance(b, SemigroupBlock):
                    if idx == 0:
                        z, s0 = b(z, return_state=True)
                        state_last = s0[:, -1]
                    else:
                        z = b(z)
                elif isinstance(b, CiftHafizaBlok):
                    z = b(z)
                else:
                    w_dyn = 0 if self.arch == "transformer" else self.swa_w
                    z = b(z, self.co[:L], self.si[:L], w_dinamik=w_dyn, tumu_ayni=True)
            last = z[:, -1]
            if state_last is None:
                state_last = last.float()

        logits = self.head(self.norm_f(last)).view(B, self.n_domain, self.n_domain)
        return logits, state_last


def active_per_head_proto_ce(
    state: torch.Tensor,
    keys: torch.Tensor,
    hg: int,
    m: int,
    tau: float = 0.04,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compositional active-batch LOO ProtoCE (no n^n prototype table!).

    Groups batch items sharing the exact same final function key k(y) via torch.unique(keys).
    Runs per-head for hg*m*m semigroup states, or single-space for GRU/Transformer/DP.
    """
    B, D = state.shape
    uniq, y_loc = torch.unique(keys, return_inverse=True)
    K_loc = uniq.numel()
    hot = F.one_hot(y_loc, K_loc).float()
    n = hot.sum(0)
    valid_cls = (n >= 2).float().unsqueeze(0)
    sample_ok = (hot * valid_cls).sum(-1)
    if sample_ok.sum() < 1.0:
        z = state.new_zeros(())
        return z, z

    loo_scale = (n / (n - 1.0).clamp_min(1.0)).square().unsqueeze(0)

    def _one_space(h_mat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        d_sp = h_mat.shape[-1]
        centers = (hot.T @ h_mat) / n.clamp_min(1.0)[:, None]
        h2 = h_mat.square().mean(-1, keepdim=True)
        c2 = centers.square().mean(-1).unsqueeze(0)
        d2 = (h2 + c2 - 2.0 * (h_mat @ centers.T) / d_sp).clamp_min(0.0)
        d2_loo = d2 * (1.0 + hot * (loo_scale - 1.0))
        logits_p = (-d2_loo / tau) * valid_cls + (1.0 - valid_cls) * (-1e4)
        logp = F.log_softmax(logits_p, dim=-1)
        pce = (-(hot * logp).sum(-1) * sample_ok).sum() / sample_ok.sum().clamp_min(1.0)
        win = ((d2 * hot).sum(-1) * sample_ok).sum() / sample_ok.sum().clamp_min(1.0)
        return pce, win

    if D == hg * m * m:
        heads = state.float().view(B, hg, m * m)
        p_sum, w_sum = state.new_zeros(()), state.new_zeros(())
        for hi in range(hg):
            pk, wk = _one_space(heads[:, hi, :])
            p_sum = p_sum + pk
            w_sum = w_sum + wk
        return p_sum / hg, w_sum / hg

    # Normalize flat hidden state (GRU/DP/Transformer) for fair Euclidean ProtoCE
    h_norm = state.float() / state.float().pow(2).mean(-1, keepdim=True).add(1e-6).sqrt() * math.sqrt(1.0 / m)
    return _one_space(h_norm)


def hamming_isometry_loss(
    state: torch.Tensor,
    targets: torch.Tensor,
    hg: int,
    m: int,
) -> torch.Tensor:
    """Zero-Distortion Hamming Anti-Collapse Hinge Loss (basis-invariant, 0 hardcoded rules).

    Penalizes ONLY when distinct functions (y_i != y_j) get closer than their exact S_m distance
        d2_true(y_i, y_j) = (2 / m^2) * Hamming(y_i, y_j).
    Paired with eq_w * win (linear pull on y_i == y_j) and ent_w * H(A_t):
    - Exact 0/1 monoid vertices achieve global minimum 0.000000 with ZERO Hamming distortion.
    - Constant-matrix collapse (d2_pred -> 0) incurs large linear penalty -> 100% impossible!
    """
    B, D = state.shape
    ham = (targets.unsqueeze(1) != targets.unsqueeze(0)).float().sum(dim=-1)
    d2_true = (2.0 / float(m * m)) * ham
    diff_mask = (ham > 0).float()
    denom = diff_mask.sum().clamp_min(1.0)

    if D == hg * m * m:
        heads = state.float().view(B, hg, m * m)
        loss_s = state.new_zeros(())
        for hi in range(hg):
            h_i = heads[:, hi, :]
            h2 = h_i.square().mean(-1, keepdim=True)
            d2_pred = (h2 + h2.T - 2.0 * (h_i @ h_i.T) / float(m * m)).clamp_min(0.0)
            loss_s = loss_s + (F.relu(d2_true - d2_pred) * diff_mask).sum() / denom
        return loss_s / hg

    h_norm = state.float() / state.float().pow(2).mean(-1, keepdim=True).add(1e-6).sqrt() * math.sqrt(1.0 / m)
    h2 = h_norm.square().mean(-1, keepdim=True)
    d2_pred = (h2 + h2.T - 2.0 * (h_norm @ h_norm.T) / float(h_norm.shape[-1])).clamp_min(0.0)
    return (F.relu(d2_true - d2_pred) * diff_mask).sum() / denom
