"""P2 Continuous Geometric Reasoning Models: SO(2), SO(3), and SE(3).

Architectural & Epistemic Hygiene (Section 4 of CINAR_V4_RESEARCH_AGENT.md):
  "Rodrigues/quaternion formülünü doğrudan modele gömmek öğrenme iddiasını değiştirir;
   analitik yapı verilmiş ve öğrenilmiş dönüşüm deneylerini ayır."

Therefore we strictly separate:
  [A. Learned-Generator Geometric Cores (ZERO Rodrigues / Hamilton formulas)]
  1. `cinar_lie_exp`   : Generic MLP maps raw continuous input x_t -> skew-symmetric Omega_t in so(m),
                         then generic matrix_exp(Omega_t) in SO(m), O(log2 T) exact parallel scan
                         S_t = G_t @ S_{t-1}, bilinear equivariant readout R_hat = sum_h W_out S_L W_in R_0.
                         Works for ANY angle including theta = pi (no Cayley singularity!).
  2. `cinar_lie_cayley`: Same learned MLP -> skew-symmetric Omega_t, mapped via Cayley transform
                         (I + Omega/2)^{-1} (I - Omega/2) (existing CINAR Cayley map).
                         Explicit ablation: exposes the theta -> pi Cayley singularity on unseen_angle_ood!
  3. `cinar_hp`        : Unmodified CINAR Householder-Product HP-SO(m):
                         G_t = H(u_{t,1}) @ H(u_{t,2}) in SO(m), learned purely from MLP(x_t).
                         By Cartan-Dieudonne, 2 reflections span ALL of SO(3) including theta = pi!
  4. `cinar_lie_bilinear`: Learned bilinear generator Omega_t = sum_k phi_k(x_t) E_k with generic
                         learned basis E_k in so(m) (still zero Rodrigues formula, tests whether
                         homogeneous/bilinear features unlock unseen-angle extrapolation |theta| > pi/2!).

  [B. Analytic Upper-Reference (EXPLICITLY LABELED ANALYTIC PRIOR — NOT A LEARNED MODEL)]
  5. `analytic_rodrigues_scan`: Exact Rodrigues/axis-angle formula + float32 parallel scan.
                         Separates representation-learning error from float32 long-chain numerical drift!

  [C. Equal-Budget Non-Geometric & Linear-Attention Baselines]
  6. `deltaproduct`    : Continuous-input DeltaProduct (k=2 Householder reflections in d_head memory,
                         S_t = H2 H1 S_{t-1} + beta k v^T).
  7. `gru`             : Matched-budget GRU over continuous step inputs + R_0 init.
  8. `transformer`     : Matched-budget causal Transformer with RoPE over [R_0_token, step_1..step_L].

  [D. Continuous Geodesic Contrastive Loss (Continuous ProtoCE Extension)]
  - `geodesic_contrastive_loss(S_final, R_true)`:
      Pulls internal geometric states S_a, S_b together when their true composed rotations R_a, R_b
      are close (e.g. multi-path equivalent chains / inverse-cancel), pushes distant rotations apart
      proportional to true geodesic distance, AND logs state variance to guard against collapse.
"""
from __future__ import annotations

import math
import os
import sys
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from lie_tarama import paralel_matris_tarama  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact O(log2 T) Parallel Matrix Scan (FP32 / FP64 Precision Switchable)
# ---------------------------------------------------------------------------

def exact_so_scan(G: torch.Tensor, use_fp64: bool = False) -> torch.Tensor:
    """Exact left-multiplicative scan S_t = G_t @ ... @ G_1 in FP32 or FP64.

    Args:
        G: (B, T, H, m, m) step rotation matrices
        use_fp64: if True, run scan in float64 to measure FP32 vs FP64 drift!
    Returns:
        S_last: (B, H, m, m) final composed matrices in float32 (or float64 if use_fp64)
    """
    orig_dtype = G.dtype
    if use_fp64:
        G_work = G.to(torch.float64)
        # Parallel prefix product in fp64 (pure PyTorch Blelloch/Hillis-Steele)
        B, T, H, m, _ = G_work.shape
        S = G_work
        step = 1
        while step < T:
            left = S[:, step:]
            right = S[:, :-step]
            S = torch.cat([S[:, :step], torch.matmul(left, right)], dim=1)
            step *= 2
        return S[:, -1]
    else:
        G_work = G.float()
        B, T, H, m, _ = G_work.shape
        S = G_work
        step = 1
        while step < T:
            left = S[:, step:]
            right = S[:, :-step]
            S = torch.cat([S[:, :step], torch.matmul(left, right)], dim=1)
            step *= 2
        return S[:, -1].to(orig_dtype)


def skew_from_vec(v: torch.Tensor, m: int) -> torch.Tensor:
    """Map (..., m*(m-1)//2) unconstrained vector -> exact skew-symmetric (..., m, m) matrix."""
    shape = v.shape[:-1]
    M = torch.zeros((*shape, m, m), dtype=v.dtype, device=v.device)
    idx = 0
    for i in range(m):
        for j in range(i + 1, m):
            M[..., i, j] = v[..., idx]
            M[..., j, i] = -v[..., idx]
            idx += 1
    return M


def cayley_so(Omega: torch.Tensor) -> torch.Tensor:
    """Cayley transform: (I + Omega/2)^{-1} (I - Omega/2) in SO(m)."""
    m = Omega.shape[-1]
    I = torch.eye(m, dtype=Omega.dtype, device=Omega.device)
    half = 0.5 * Omega
    return torch.linalg.solve(I + half, I - half)


def householder_mat(u: torch.Tensor) -> torch.Tensor:
    """Householder reflection I - 2 u u^T / ||u||^2."""
    u = F.normalize(u, dim=-1, eps=1e-7)
    m = u.shape[-1]
    I = torch.eye(m, dtype=u.dtype, device=u.device)
    return I - 2.0 * u.unsqueeze(-1) * u.unsqueeze(-2)


# ---------------------------------------------------------------------------
# 2. Input Encoders (Continuous Axis-Angle / Quaternion / Sign-Invariant Quat)
# ---------------------------------------------------------------------------

def encode_step_features(
    axes: torch.Tensor,
    angles: torch.Tensor,
    quats: torch.Tensor,
    input_repr: str = "axis_angle",
) -> torch.Tensor:
    """Build raw step input tensor (B, L, d_in) WITHOUT Rodrigues formula.

    Supported input_repr:
      - 'axis_angle' : [u_x, u_y, u_z, theta] (4D raw continuous)
      - 'rotvec'     : [theta * u_x, theta * u_y, theta * u_z] (3D continuous rotation vector)
      - 'quat'       : [w, x, y, z] (4D canonical unit quaternion)
      - 'quat_even'  : outer-product upper triangle of q (10D, strictly invariant to q ~ -q!)
    """
    if input_repr == "axis_angle":
        return torch.cat([axes, angles.unsqueeze(-1)], dim=-1)  # (B, L, 4)
    elif input_repr == "rotvec":
        return axes * angles.unsqueeze(-1)  # (B, L, 3)
    elif input_repr == "quat":
        return quats  # (B, L, 4)
    elif input_repr == "quat_even":
        # 10 unique products q_i * q_j (i <= j): strictly invariant under q -> -q!
        feats = []
        for i in range(4):
            for j in range(i, 4):
                feats.append(quats[..., i] * quats[..., j])
        return torch.stack(feats, dim=-1)  # (B, L, 10)
    else:
        raise ValueError(f"Unknown input_repr: {input_repr}")


def input_dim_for_repr(input_repr: str) -> int:
    return {"axis_angle": 4, "rotvec": 3, "quat": 4, "quat_even": 10}[input_repr]


# ---------------------------------------------------------------------------
# 3. Learned Geometric Cores (CINAR Lie-Exp / Cayley / HP / Bilinear)
# ---------------------------------------------------------------------------

class CinarSO3Model(nn.Module):
    """Learned Continuous Geometric SO(3) Composition Model.

    ZERO Rodrigues or Hamilton quaternion formulas anywhere inside forward()!
    Maps raw input features x_t -> skew-symmetric Omega_t (or Householder vectors) via generic MLP
    (or generic homogeneous linear map for 'cinar_lie_linear'), applies generic SO(m) map
    (matrix_exp / cayley / 2-Householder), composes via exact O(log2 T) parallel scan,
    and reads out R_hat = sum_h W_out_h @ S_L_h @ W_in_h @ R_0 (or MLP readout ablation).
    """

    def __init__(
        self,
        arch: str = "cinar_lie_exp",
        input_repr: str = "axis_angle",
        d: int = 128,
        m: int = 3,
        hg: int = 4,
        readout: str = "bilinear",
    ):
        super().__init__()
        self.arch = arch
        self.input_repr = input_repr
        self.m = m
        self.hg = hg
        self.readout_mode = readout
        d_in = input_dim_for_repr(input_repr)
        self.n_skew = m * (m - 1) // 2

        if arch in ("cinar_lie_exp", "cinar_lie_cayley"):
            # Generic 3-layer MLP with SiLU (zero analytic rotation formula!)
            self.gen_net = nn.Sequential(
                nn.Linear(d_in, d),
                nn.SiLU(),
                nn.Linear(d, d),
                nn.SiLU(),
                nn.Linear(d, hg * self.n_skew),
            )
        elif arch == "cinar_lie_bilinear":
            # Generic bias-free linear + quadratic + odd-tanh residual -> Omega(0)=0, zero O(L) phase drift!
            # ZERO Rodrigues formula: discovers bilinear Lie algebra map purely from data!
            self.lin_branch = nn.Linear(d_in, hg * self.n_skew, bias=False)
            self.quad_branch = nn.Linear(d_in * d_in, hg * self.n_skew, bias=False)
            self.mlp_branch = nn.Sequential(
                nn.Linear(d_in, d, bias=False),
                nn.Tanh(),
                nn.Linear(d, hg * self.n_skew, bias=False),
            )
            nn.init.zeros_(self.mlp_branch[-1].weight)
        elif arch == "cinar_hp":
            # Unmodified CINAR Householder-Product HP-SO(m): 2 reflections per step per head
            self.gen_net = nn.Sequential(
                nn.Linear(d_in, d),
                nn.SiLU(),
                nn.Linear(d, d),
                nn.SiLU(),
                nn.Linear(d, hg * 2 * m),
            )
        else:
            raise ValueError(f"Unknown CinarSO3Model arch: {arch}")

        # Bilinear equivariant readout: R_hat = sum_h W_out[h] @ S_L[h] @ W_in[h] @ R_0
        # Randomly initialized — discovers any conjugate basis Q automatically!
        if readout == "bilinear":
            self.W_in = nn.Parameter(torch.randn(hg, m, 3) / math.sqrt(hg * m))
            self.W_out = nn.Parameter(torch.randn(hg, 3, m) / math.sqrt(hg * m))
        elif readout == "mlp":
            self.mlp_head = nn.Sequential(
                nn.Linear(hg * m * m + 9, d),
                nn.SiLU(),
                nn.Linear(d, d),
                nn.SiLU(),
                nn.Linear(d, 9),
            )
        else:
            raise ValueError(f"Unknown readout: {readout}")

    def step_matrices(self, x: torch.Tensor) -> torch.Tensor:
        """Compute step orthogonal matrices G_t: (B, L, H, m, m) in SO(m)."""
        B, L, d_in = x.shape
        if self.arch == "cinar_lie_exp":
            raw = self.gen_net(x).view(B, L, self.hg, self.n_skew)
            Omega = skew_from_vec(raw, self.m)
            return torch.linalg.matrix_exp(Omega)
        elif self.arch == "cinar_lie_cayley":
            raw = self.gen_net(x).view(B, L, self.hg, self.n_skew)
            Omega = skew_from_vec(raw, self.m)
            return cayley_so(Omega)
        elif self.arch == "cinar_lie_bilinear":
            outer = (x.unsqueeze(-1) * x.unsqueeze(-2)).reshape(B, L, d_in * d_in)
            mlp_out = 0.05 * self.mlp_branch(x)
            self._last_mlp_reg = mlp_out.pow(2).mean()
            raw = (self.lin_branch(x) + self.quad_branch(outer) + mlp_out).view(
                B, L, self.hg, self.n_skew
            )
            Omega = skew_from_vec(raw, self.m)
            return torch.linalg.matrix_exp(Omega)
        elif self.arch == "cinar_hp":
            uv = self.gen_net(x).view(B, L, self.hg, 2, self.m)
            H1 = householder_mat(uv[..., 0, :])
            H2 = householder_mat(uv[..., 1, :])
            return torch.matmul(H1, H2)
        raise RuntimeError(self.arch)

    def forward(
        self,
        axes: torch.Tensor,
        angles: torch.Tensor,
        quats: torch.Tensor,
        init_R: torch.Tensor,
        probe_v: torch.Tensor,
        use_fp64_scan: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        x = encode_step_features(axes, angles, quats, self.input_repr)
        G = self.step_matrices(x)  # (B, L, H, m, m)
        S_last = exact_so_scan(G, use_fp64=use_fp64_scan).float()  # (B, H, m, m)

        R0 = init_R.float()  # (B, 3, 3)
        if self.readout_mode == "bilinear":
            # W_in: (H, m, 3), R0: (B, 3, 3) -> Z0: (B, H, m, 3)
            Z0 = torch.einsum("hmj,bjk->bhmk", self.W_in, R0)
            ZL = torch.matmul(S_last, Z0)  # (B, H, m, 3)
            R_pred = torch.einsum("him,bhmk->bik", self.W_out, ZL)  # (B, 3, 3)
        else:
            B = R0.shape[0]
            feat = torch.cat([S_last.reshape(B, -1), R0.reshape(B, 9)], dim=-1)
            R_pred = self.mlp_head(feat).view(B, 3, 3)

        w_pred = torch.matmul(R_pred, probe_v.float().unsqueeze(-1)).squeeze(-1)
        aux = {"S_last": S_last, "G": G}
        if hasattr(self, "_last_mlp_reg"):
            aux["mlp_reg"] = self._last_mlp_reg
        return R_pred, w_pred, aux

    def state_bytes(self, seq_len: int = 256) -> int:
        # Exact recurrent state: H * m * m float32 matrices!
        return self.hg * self.m * self.m * 4


# ---------------------------------------------------------------------------
# 4. Analytic Upper-Reference (EXPLICIT PRIOR — Separates Numerical Drift)
# ---------------------------------------------------------------------------

class AnalyticRodriguesScan(nn.Module):
    """EXPLICIT ANALYTIC PRIOR upper reference (NOT a learned architecture!).

    Computes Rodrigues matrix in FP32 and runs the exact parallel scan in FP32 (or FP64)
    to measure pure floating-point drift at L=16..4096.
    """

    def __init__(self):
        super().__init__()
        self._dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(
        self,
        axes: torch.Tensor,
        angles: torch.Tensor,
        quats: torch.Tensor,
        init_R: torch.Tensor,
        probe_v: torch.Tensor,
        use_fp64_scan: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        u = F.normalize(axes.float(), dim=-1, eps=1e-7)
        th = angles.float()
        c = torch.cos(th)[..., None, None]
        s = torch.sin(th)[..., None, None]
        ux, uy, uz = u[..., 0], u[..., 1], u[..., 2]
        z = torch.zeros_like(ux)
        K = torch.stack([
            torch.stack([z, -uz, uy], dim=-1),
            torch.stack([uz, z, -ux], dim=-1),
            torch.stack([-uy, ux, z], dim=-1),
        ], dim=-2)
        I = torch.eye(3, dtype=torch.float32, device=u.device).expand_as(K)
        G = (I + s * K + (1.0 - c) * torch.matmul(K, K)).unsqueeze(2)  # (B, L, 1, 3, 3)
        S_last = exact_so_scan(G, use_fp64=use_fp64_scan)[:, 0].float()
        R_pred = torch.matmul(S_last, init_R.float())
        w_pred = torch.matmul(R_pred, probe_v.float().unsqueeze(-1)).squeeze(-1)
        return R_pred, w_pred, {"S_last": S_last.unsqueeze(1)}

    def state_bytes(self, seq_len: int = 256) -> int:
        return 9 * 4


# ---------------------------------------------------------------------------
# 5. Equal-Budget Baselines: DeltaProduct, GRU, Transformer
# ---------------------------------------------------------------------------

class ContinuousDeltaProductSO3(nn.Module):
    """Equal-budget DeltaProduct baseline (k=2 Householder reflections in d_h-dim delta state)."""

    def __init__(self, input_repr: str = "axis_angle", d: int = 128, heads: int = 4, n_hh: int = 2):
        super().__init__()
        self.input_repr = input_repr
        self.d = d
        self.heads = heads
        self.dh = d // heads
        self.n_hh = n_hh
        d_in = input_dim_for_repr(input_repr)

        self.in_proj = nn.Sequential(nn.Linear(d_in, d), nn.SiLU(), nn.Linear(d, d))
        self.init_proj = nn.Linear(9, d)
        self.k_proj = nn.Linear(d, n_hh * d, bias=False)
        self.v_proj = nn.Linear(d, n_hh * d, bias=False)
        self.b_proj = nn.Linear(d, n_hh * heads)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.out_head = nn.Sequential(
            nn.Linear(d + 9, d),
            nn.SiLU(),
            nn.Linear(d, 9),
        )

    def forward(
        self,
        axes: torch.Tensor,
        angles: torch.Tensor,
        quats: torch.Tensor,
        init_R: torch.Tensor,
        probe_v: torch.Tensor,
        use_fp64_scan: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        x = encode_step_features(axes, angles, quats, self.input_repr)
        B, L, _ = x.shape
        R0_flat = init_R.float().reshape(B, 9)
        h = self.in_proj(x)  # (B, L, d)
        q_init = self.init_proj(R0_flat)  # (B, d)

        ks = self.k_proj(h).view(B, L, self.n_hh, self.heads, self.dh)
        ks = F.normalize(ks, dim=-1, eps=1e-6)
        vs = self.v_proj(h).view(B, L, self.n_hh, self.heads, self.dh)
        betas = 2.0 * torch.sigmoid(self.b_proj(h)).view(B, L, self.n_hh, self.heads)

        S = torch.zeros(B, self.heads, self.dh, self.dh, device=x.device, dtype=torch.float32)
        for t in range(L):
            for j in range(self.n_hh):
                kt = ks[:, t, j]  # (B, H, dh)
                vt = vs[:, t, j]
                bt = betas[:, t, j].unsqueeze(-1)  # (B, H, 1)
                Sk = torch.einsum("bhij,bhj->bhi", S, kt)
                delta = bt * (vt - Sk)
                S = S + torch.einsum("bhi,bhj->bhij", delta, kt)

        q = self.q_proj(q_init).view(B, self.heads, self.dh)
        read = torch.einsum("bhij,bhj->bhi", S, q).reshape(B, self.d)
        R_pred = self.out_head(torch.cat([read, R0_flat], dim=-1)).view(B, 3, 3)
        w_pred = torch.matmul(R_pred, probe_v.float().unsqueeze(-1)).squeeze(-1)
        return R_pred, w_pred, {"S_last": S}

    def state_bytes(self, seq_len: int = 256) -> int:
        return self.heads * self.dh * self.dh * 4


class ContinuousGRUSO3(nn.Module):
    """Equal-budget GRU baseline for continuous SO(3) composition."""

    def __init__(self, input_repr: str = "axis_angle", d: int = 128, layers: int = 2):
        super().__init__()
        self.input_repr = input_repr
        self.d = d
        self.layers = layers
        d_in = input_dim_for_repr(input_repr)
        self.in_proj = nn.Sequential(nn.Linear(d_in, d), nn.SiLU(), nn.Linear(d, d))
        self.init_h = nn.Linear(9, layers * d)
        self.gru = nn.GRU(d, d, num_layers=layers, batch_first=True)
        self.out_head = nn.Sequential(nn.Linear(d + 9, d), nn.SiLU(), nn.Linear(d, 9))

    def forward(
        self,
        axes: torch.Tensor,
        angles: torch.Tensor,
        quats: torch.Tensor,
        init_R: torch.Tensor,
        probe_v: torch.Tensor,
        use_fp64_scan: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        x = encode_step_features(axes, angles, quats, self.input_repr)
        B = x.shape[0]
        R0_flat = init_R.float().reshape(B, 9)
        h0 = self.init_h(R0_flat).view(B, self.layers, self.d).transpose(0, 1).contiguous()
        inp = self.in_proj(x)
        out, h_n = self.gru(inp, h0)
        last = out[:, -1]
        R_pred = self.out_head(torch.cat([last, R0_flat], dim=-1)).view(B, 3, 3)
        w_pred = torch.matmul(R_pred, probe_v.float().unsqueeze(-1)).squeeze(-1)
        return R_pred, w_pred, {"S_last": h_n[-1]}

    def state_bytes(self, seq_len: int = 256) -> int:
        return self.layers * self.d * 4


class ContinuousTransformerSO3(nn.Module):
    """Equal-budget causal Transformer baseline for continuous SO(3) composition."""

    def __init__(self, input_repr: str = "axis_angle", d: int = 128, layers: int = 2, heads: int = 4, max_len: int = 4100):
        super().__init__()
        self.input_repr = input_repr
        self.d = d
        self.layers = layers
        d_in = input_dim_for_repr(input_repr)
        self.in_proj = nn.Linear(d_in, d)
        self.init_proj = nn.Linear(9, d)
        self.pos_emb = nn.Embedding(max_len, d)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=heads, dim_feedforward=2 * d,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.ln_f = nn.LayerNorm(d)
        self.out_head = nn.Linear(d, 9)

    def forward(
        self,
        axes: torch.Tensor,
        angles: torch.Tensor,
        quats: torch.Tensor,
        init_R: torch.Tensor,
        probe_v: torch.Tensor,
        use_fp64_scan: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        x = encode_step_features(axes, angles, quats, self.input_repr)
        B, L, _ = x.shape
        R0_tok = self.init_proj(init_R.float().reshape(B, 9)).unsqueeze(1)
        seq = torch.cat([R0_tok, self.in_proj(x)], dim=1)  # (B, L+1, d)
        pos = torch.arange(L + 1, device=x.device).clamp_max(self.pos_emb.num_embeddings - 1)
        h = seq + self.pos_emb(pos).unsqueeze(0)
        causal_mask = torch.triu(torch.ones(L + 1, L + 1, device=x.device, dtype=torch.bool), diagonal=1)
        h = self.encoder(h, mask=causal_mask)
        last = self.ln_f(h[:, -1])
        R_pred = self.out_head(last).view(B, 3, 3)
        w_pred = torch.matmul(R_pred, probe_v.float().unsqueeze(-1)).squeeze(-1)
        return R_pred, w_pred, {"S_last": last}

    def state_bytes(self, seq_len: int = 256) -> int:
        # KV cache: 2 * layers * (seq_len + 1) * d * 4 bytes
        return 2 * self.layers * (seq_len + 1) * self.d * 4


# ---------------------------------------------------------------------------
# 6. Continuous Geodesic Contrastive Equivalence Loss (Continuous ProtoCE)
# ---------------------------------------------------------------------------

def geodesic_contrastive_loss(
    S_last: torch.Tensor,
    R_true: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Continuous ProtoCE: aligns latent state geometry with true SO(3) geodesic geometry!

    For batch elements (i, j):
      - True SO(3) Frobenius distance squared: d_true(i,j)^2 = ||R_true[i] - R_true[j]||_F^2 in [0, 8].
      - Latent state distance squared (mean across heads): d_lat(i,j)^2 = mean_h ||S[i,h] - S[j,h]||_F^2.
      - Metric-isometry loss: MSE(d_lat_norm, d_true_norm) pulls equivalent chains (d_true=0 -> d_lat=0)
        together AND repels distinct rotations proportionally (zero representation collapse!).
      - Also reports state variance to verify non-collapse per Section 4.
    """
    B = R_true.shape[0]
    Rt = R_true.float().reshape(B, 9)
    # Pairwise squared Euclidean distance in R^9 (native broadcast, avoids XPU torch.cdist backward assert!)
    d_true = (Rt.unsqueeze(1) - Rt.unsqueeze(0)).pow(2).sum(dim=-1) / 8.0  # normalized to [0, 1]

    if S_last.ndim == 4:
        # (B, H, m, m) — max squared chordal dist on SO(m) for 1-axis SO(3) subgroup is 8.0!
        H, m = S_last.shape[1], S_last.shape[2]
        Sf = S_last.reshape(B, H, m * m)
        diffs = Sf.unsqueeze(1) - Sf.unsqueeze(0)  # (B, B, H, m*m)
        d_lat = diffs.pow(2).sum(dim=-1).mean(dim=-1) / 8.0
    else:
        Sf = S_last.reshape(B, -1)
        Sf_n = F.normalize(Sf, dim=-1, eps=1e-6)
        d_lat = (Sf_n.unsqueeze(1) - Sf_n.unsqueeze(0)).pow(2).sum(dim=-1) / 4.0

    # Mask diagonal
    eye = torch.eye(B, device=S_last.device, dtype=torch.bool)
    loss = F.mse_loss(d_lat[~eye], d_true[~eye])
    state_var = float(S_last.detach().var(dim=0).mean().item())
    return loss, {"geo_proto_loss": float(loss.detach().item()), "state_var": state_var}


def build_p2_model(
    arch: str,
    input_repr: str = "axis_angle",
    d: int = 128,
    m: int = 3,
    hg: int = 4,
    readout: str = "bilinear",
) -> nn.Module:
    if arch in ("cinar_lie_exp", "cinar_lie_cayley", "cinar_lie_bilinear", "cinar_hp"):
        return CinarSO3Model(arch=arch, input_repr=input_repr, d=d, m=m, hg=hg, readout=readout)
    elif arch == "analytic_rodrigues":
        return AnalyticRodriguesScan()
    elif arch == "deltaproduct":
        return ContinuousDeltaProductSO3(input_repr=input_repr, d=d, heads=4, n_hh=2)
    elif arch == "gru":
        return ContinuousGRUSO3(input_repr=input_repr, d=d, layers=2)
    elif arch == "transformer":
        return ContinuousTransformerSO3(input_repr=input_repr, d=d, layers=2, heads=4)
    raise ValueError(f"Unknown P2 arch: {arch}")
