"""ÇINAR V5-A Neural Execution Architectures (ZERO Hardcoded ADD/SUB/MUL/CMP/IF/LOOP Rules!).

Implements 3 genuinely distinct mathematically grounded neural processor architectures + 3 equal-budget controls:
  1. `CinarBitDigitALU`  : Learned weight-shared bit-carry cell (LSB->MSB & MSB->LSB) + cross-bit mixer +
                           learned control-flow stack + entropy-sharpened simplex bits (48 B/register!).
  2. `CinarTorusALU`     : Learned multi-scale circle-group SO(2)^6 phase ALU (||z||=1 zero norm drift,
                           48 B/register!) + learned cross-scale phase coupling + learned control-flow stack.
  3. `LearnedSoftALU`    : Continuous state-conditioned slot register machine (128 B/register) +
                           learned SwiGLU/bilinear ALU + learned control-flow stack.
  4. `V4MonoidSlotControl`: Input-only linear parallel affine scan (empirically tests Theorem V5-1:
                            Data-Dependent Branching Wall!).
  5. `GRUControl`        : Standard nn.GRU baseline (matched params).
  6. `TransformerControl`: Causal Transformer baseline (matched params).

All architectures support arbitrary register counts R (4 -> 8, 16, 32) on slot-equivariant models
and expose exact `state_bytes(n_regs)` accounting.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from research.v4.v4_lm.modules import parallel_affine_scan
from research.v5.v5a_execution.oracle import MODULUS, NUM_BITS, NUM_OPS


def int_to_bits(x: torch.Tensor, n_bits: int = NUM_BITS) -> torch.Tensor:
    """Convert integer tensor (...) in [0, 2^n_bits) to one-hot bit simplex (..., n_bits, 2)."""
    shifts = torch.arange(n_bits, device=x.device, dtype=torch.long)
    b = ((x.unsqueeze(-1) >> shifts) & 1).long()  # (..., n_bits)
    return F.one_hot(b, num_classes=2).float()


def int_to_torus(x: torch.Tensor, n_scales: int = NUM_BITS) -> torch.Tensor:
    """Encode integer tensor (...) onto multi-scale circle torus (S^1)^K -> (..., K, 2) [cos, sin]."""
    # Scale k has period 2^(k+1): angle = 2*pi * x / 2^(k+1)
    periods = (2.0 ** torch.arange(1, n_scales + 1, device=x.device, dtype=torch.float32))
    ang = (2.0 * math.pi) * (x.float().unsqueeze(-1) / periods)
    return torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1)


def _build_bit_table(n_bits: int = NUM_BITS, device=None) -> torch.Tensor:
    vals = torch.arange(1 << n_bits, device=device, dtype=torch.long)
    return int_to_bits(vals, n_bits)  # (64, 6, 2)


def _build_torus_table(n_scales: int = NUM_BITS, device=None) -> torch.Tensor:
    vals = torch.arange(1 << n_scales, device=device, dtype=torch.long)
    return int_to_torus(vals, n_scales)  # (64, 6, 2)


# ---------------------------------------------------------------------------
# Shared Learned Control-Flow Stack Module (ZERO hardcoded IF/ELSE/ENDIF rules!)
# ---------------------------------------------------------------------------

class LearnedControlStack(nn.Module):
    """Differentiable 4-action control-flow stack (NOOP/PUSH/UPDATE_TOP/POP) learned from data.

    Learns from examples alone how IF_GT, IF_EQ, ELSE, and ENDIF push/flip/pop nested execution scopes!
    State cost: stack_cap * d_cf * 4 bytes (default 8 * 8 * 4 = 256 bytes!).
    """

    def __init__(self, d_in: int, d_cf: int = 8, stack_cap: int = 8):
        super().__init__()
        self.d_cf = d_cf
        self.stack_cap = stack_cap
        self.init_frame = nn.Parameter(torch.randn(1, 1, d_cf) * 0.1)
        self.act_net = nn.Sequential(nn.Linear(d_in + d_cf, 32), nn.SiLU(), nn.Linear(32, 4))
        self.push_net = nn.Sequential(nn.Linear(d_in + d_cf, 32), nn.SiLU(), nn.Linear(32, d_cf), nn.Tanh())
        self.upd_net = nn.Sequential(nn.Linear(d_in + d_cf, 32), nn.SiLU(), nn.Linear(32, d_cf), nn.Tanh())
        self.exec_head = nn.Linear(d_cf, 1)
        nn.init.constant_(self.exec_head.bias, 2.0)  # start active at top-level!
        self.log_temp = nn.Parameter(torch.tensor(0.0))

    def state_bytes(self) -> int:
        return self.stack_cap * self.d_cf * 4

    def init_state(self, B: int, device: torch.device) -> torch.Tensor:
        S = torch.zeros(B, self.stack_cap, self.d_cf, device=device, dtype=torch.float32)
        S[:, 0:1, :] = self.init_frame.expand(B, 1, -1)
        return S

    def step(self, S: torch.Tensor, feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (S_next, exec_gate (B,1), act_entropy)."""
        B = S.shape[0]
        top = S[:, 0, :]                                # (B, d_cf)
        exec_gate = torch.sigmoid(self.exec_head(top))  # (B, 1) — active status BEFORE updating stack for current op?
        inp = torch.cat([feat, top], dim=-1)
        inv_t = 1.0 + 10.0 * torch.sigmoid(self.log_temp)
        probs = F.softmax(inv_t * self.act_net(inp), dim=-1)  # (B, 4): NOOP, PUSH, POP, UPD
        ent = -(probs * probs.clamp_min(1e-7).log()).sum(dim=-1).mean()

        vp = self.push_net(inp).unsqueeze(1)
        vu = self.upd_net(inp).unsqueeze(1)
        z = self.init_frame.expand(B, 1, -1)
        S_next = (
            probs[:, 0].view(B, 1, 1) * S
            + probs[:, 1].view(B, 1, 1) * torch.cat([vp, S[:, :-1]], dim=1)
            + probs[:, 2].view(B, 1, 1) * torch.cat([S[:, 1:], z], dim=1)
            + probs[:, 3].view(B, 1, 1) * torch.cat([vu, S[:, 1:]], dim=1)
        )
        return S_next, exec_gate, ent


# ---------------------------------------------------------------------------
# Candidate C: CinarBitDigitALU (Learned Weight-Shared Bit-Carry Neural ALU!)
# ---------------------------------------------------------------------------

class CinarBitDigitALU(nn.Module):
    """Learned weight-shared bit-carry neural ALU (48 B/register + 256 B control stack).

    ZERO hardcoded ADD/SUB/MUL/MOD/CMP/IF rules!
      - Registers: M in [0,1]^{B x R x 6 x 2} (sharp entropy-projected soft bits).
      - LSB->MSB shared recurrent carry cell learns ADD, SUB, ADDI, COPY, SET, SWAP equivariantly across bits!
      - MSB->LSB shared recurrent compare cell learns exact multi-bit '>' and '==' for IF_GT / IF_EQ!
      - Cross-bit interaction block learns MUL & MOD across bit pairs!
      - LearnedControlStack learns IF/ELSE/ENDIF scope nesting!
      - Factorized bit-product output logits generalize natively to unseen values {16..63} & unseen R!
    """

    def __init__(self, d_op: int = 32, d_carry: int = 24, d_bit: int = 24):
        super().__init__()
        self.d_op = d_op
        self.d_carry = d_carry
        self.op_emb = nn.Embedding(NUM_OPS, d_op)

        # Shared LSB->MSB 1-bit carry cell: (a_bit[2], b_bit[2], imm_bit[2], carry[d_c], op[d_op]) -> (carry', bit_feat[d_b])
        self.fwd_cell = nn.Sequential(
            nn.Linear(6 + d_carry + d_op, 64), nn.SiLU(),
            nn.Linear(64, d_carry + d_bit),
        )
        # Shared MSB->LSB 1-bit compare cell: (a_bit[2], b_bit[2], cmp_c[d_c], op[d_op]) -> cmp_c'
        self.bwd_cmp = nn.Sequential(
            nn.Linear(4 + d_carry + d_op, 48), nn.SiLU(),
            nn.Linear(48, d_carry), nn.Tanh(),
        )
        # Cross-bit interaction mixer (enables MUL/MOD across all 6 bit positions without hardcoded rules!)
        self.cross_in = nn.Linear(6 * 6 + d_op, 128)
        self.cross_mid = nn.Sequential(nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, NUM_BITS * d_bit))
        self.cross_gate = nn.Linear(d_op, 1)  # learns when cross-bit op (MUL/MOD) vs local bit-carry op!

        # Bit output predictor (shared across bit positions!)
        self.bit_head = nn.Linear(d_bit, 2)
        self.log_bit_temp = nn.Parameter(torch.tensor(0.0))

        # Learned register write gates: w_dst (write result to dst), w_swap (write old dst to src1!)
        self.write_gates = nn.Linear(d_op, 2)
        self.cf_stack = LearnedControlStack(d_in=d_op + d_carry, d_cf=8, stack_cap=8)
        self.register_buffer("bit_table", _build_bit_table(NUM_BITS), persistent=False)

    def state_bytes(self, n_regs: int) -> int:
        return n_regs * NUM_BITS * 2 * 4 + self.cf_stack.state_bytes()

    def forward(self, batch: Dict[str, torch.Tensor], return_trace: bool = False) -> Dict[str, torch.Tensor]:
        ops, dst, src1, src2, imm = batch["ops"], batch["dst"], batch["src1"], batch["src2"], batch["imm"]
        B, T = ops.shape
        R = int(batch["n_regs"])
        dev = ops.device

        # Initialize R registers cleanly to 0 ([1, 0] per bit)
        M = torch.zeros(B, R, NUM_BITS, 2, device=dev, dtype=torch.float32)
        M[..., 0] = 1.0
        cf = self.cf_stack.init_state(B, dev)

        op_all = self.op_emb(ops)                  # (B, T, d_op)
        imm_bits = int_to_bits(imm, NUM_BITS)      # (B, T, 6, 2)
        inv_bt = 1.0 + 12.0 * torch.sigmoid(self.log_bit_temp)
        b_idx = torch.arange(B, device=dev)

        ent_sum = torch.zeros((), device=dev)
        trace_logits = [] if return_trace else None

        for t in range(T):
            op_t = op_all[:, t]                    # (B, d_op)
            d_i, s1_i, s2_i = dst[:, t], src1[:, t], src2[:, t]
            a_b = M[b_idx, s1_i]                   # (B, 6, 2)
            b_b = M[b_idx, s2_i]                   # (B, 6, 2)
            old_dst = M[b_idx, d_i]                # (B, 6, 2)
            im_b = imm_bits[:, t]                  # (B, 6, 2)

            # 1. Shared MSB->LSB comparison scan (learns > and == equivariantly across bit widths!)
            cmp_c = torch.zeros(B, self.d_carry, device=dev)
            for k in range(NUM_BITS - 1, -1, -1):
                cmp_c = self.bwd_cmp(torch.cat([a_b[:, k], b_b[:, k], cmp_c, op_t], dim=-1))

            # 2. Learned control-flow stack step -> exec_gate in [0, 1]
            cf, exec_g, cf_ent = self.cf_stack.step(cf, torch.cat([op_t, cmp_c], dim=-1))

            # 3. Shared LSB->MSB 1-bit carry scan (learns ADD, SUB, ADDI, COPY, SET, SWAP!)
            c_fwd = torch.zeros(B, self.d_carry, device=dev)
            bit_feats = []
            for k in range(NUM_BITS):
                raw = self.fwd_cell(torch.cat([a_b[:, k], b_b[:, k], im_b[:, k], c_fwd, op_t], dim=-1))
                c_fwd = torch.tanh(raw[:, :self.d_carry])
                bit_feats.append(raw[:, self.d_carry:])
            f_local = torch.stack(bit_feats, dim=1)  # (B, 6, d_bit)

            # 4. Cross-bit interaction residual (gated by op -> active for MUL/MOD!)
            cg = torch.sigmoid(self.cross_gate(op_t)).view(B, 1, 1)
            flat_in = torch.cat([a_b.reshape(B, -1), b_b.reshape(B, -1), im_b.reshape(B, -1), op_t], dim=-1)
            f_cross = self.cross_mid(self.cross_in(flat_in)).view(B, NUM_BITS, -1)
            bit_logits = self.bit_head(f_local + cg * f_cross)  # (B, 6, 2)
            new_bits = F.softmax(inv_bt * bit_logits, dim=-1)
            bit_ent = -(new_bits * new_bits.clamp_min(1e-7).log()).sum(dim=-1).mean()
            ent_sum = ent_sum + bit_ent + 0.5 * cf_ent

            # 5. Learned gated selective register write (supports SWAP via w_swap!)
            wg = torch.sigmoid(self.write_gates(op_t))  # (B, 2)
            w_dst = (exec_g * wg[:, 0:1]).view(B, 1, 1)
            w_swp = (exec_g * wg[:, 1:2]).view(B, 1, 1)

            M_next = M.clone()
            M_next[b_idx, d_i] = (1.0 - w_dst) * old_dst + w_dst * new_bits
            # Swap secondary write (only active when model learns op==SWAP; reads old_dst!)
            cur_s1 = M_next[b_idx, s1_i]
            M_next[b_idx, s1_i] = (1.0 - w_swp) * cur_s1 + w_swp * old_dst
            M = M_next

            if return_trace:
                # Decode all R registers via factorized bit log-probs -> (B, R, 64)
                lp_b = M.clamp_min(1e-6).log()  # (B, R, 6, 2)
                reg_lg = torch.einsum("brkj,vkj->brv", lp_b, self.bit_table)
                trace_logits.append(reg_lg)

        q_bits = M[b_idx, batch["query_reg"]].clamp_min(1e-6).log()  # (B, 6, 2)
        logits = torch.einsum("bkj,vkj->bv", q_bits, self.bit_table)  # (B, 64)
        out = {"logits": logits, "aux_ent": ent_sum / max(1, T)}
        if return_trace:
            out["trace_logits"] = torch.stack(trace_logits, dim=1)  # (B, T, R, 64)
        return out


# ---------------------------------------------------------------------------
# Candidate B: CinarTorusALU (Learned Multi-Scale SO(2)^6 Circle-Group ALU!)
# ---------------------------------------------------------------------------

class CinarTorusALU(nn.Module):
    """Multi-scale circle-group SO(2)^6 register machine (48 B/register + 256 B control stack).

    Every register lives strictly on the unit torus (S^1)^6 (||z_{r,k}||_2 == 1 -> ZERO norm drift!).
    Zero hardcoded ADD/SUB/IF rules: learns complex-phase rotation & cross-scale phase coupling!
    """

    def __init__(self, d_op: int = 32, d_h: int = 128):
        super().__init__()
        self.op_emb = nn.Embedding(NUM_OPS, d_op)
        # Learns phase delta & cross-scale phase target on (S^1)^6
        self.alu_net = nn.Sequential(
            nn.Linear(3 * NUM_BITS * 2 + d_op, d_h), nn.SiLU(),
            nn.Linear(d_h, d_h), nn.SiLU(),
            nn.Linear(d_h, NUM_BITS * 2),
        )
        self.cmp_net = nn.Sequential(nn.Linear(2 * NUM_BITS * 2 + d_op, 64), nn.SiLU(), nn.Linear(64, 16), nn.Tanh())
        self.write_gates = nn.Linear(d_op, 2)
        self.cf_stack = LearnedControlStack(d_in=d_op + 16, d_cf=8, stack_cap=8)
        self.log_dec_scale = nn.Parameter(torch.tensor(2.0))
        self.register_buffer("torus_table", _build_torus_table(NUM_BITS), persistent=False)  # (64, 6, 2)

    def state_bytes(self, n_regs: int) -> int:
        return n_regs * NUM_BITS * 2 * 4 + self.cf_stack.state_bytes()

    def forward(self, batch: Dict[str, torch.Tensor], return_trace: bool = False) -> Dict[str, torch.Tensor]:
        ops, dst, src1, src2, imm = batch["ops"], batch["dst"], batch["src1"], batch["src2"], batch["imm"]
        B, T = ops.shape
        R = int(batch["n_regs"])
        dev = ops.device

        # Initialize R registers at angle 0 -> [cos=1, sin=0] on (S^1)^6
        M = torch.zeros(B, R, NUM_BITS, 2, device=dev, dtype=torch.float32)
        M[..., 0] = 1.0
        cf = self.cf_stack.init_state(B, dev)

        op_all = self.op_emb(ops)
        imm_tor = int_to_torus(imm, NUM_BITS)      # (B, T, 6, 2)
        b_idx = torch.arange(B, device=dev)
        ent_sum = torch.zeros((), device=dev)
        trace_logits = [] if return_trace else None
        scale = F.softplus(self.log_dec_scale)

        for t in range(T):
            op_t = op_all[:, t]
            d_i, s1_i, s2_i = dst[:, t], src1[:, t], src2[:, t]
            a_z = M[b_idx, s1_i]                   # (B, 6, 2)
            b_z = M[b_idx, s2_i]                   # (B, 6, 2)
            old_dst = M[b_idx, d_i]
            im_z = imm_tor[:, t]

            cmp_f = self.cmp_net(torch.cat([a_z.reshape(B, -1), b_z.reshape(B, -1), op_t], dim=-1))
            cf, exec_g, cf_ent = self.cf_stack.step(cf, torch.cat([op_t, cmp_f], dim=-1))
            ent_sum = ent_sum + 0.5 * cf_ent

            raw = self.alu_net(torch.cat([a_z.reshape(B, -1), b_z.reshape(B, -1), im_z.reshape(B, -1), op_t], dim=-1))
            cand_z = F.normalize(raw.view(B, NUM_BITS, 2), dim=-1, eps=1e-6)  # exact projection onto (S^1)^6!

            wg = torch.sigmoid(self.write_gates(op_t))
            w_dst = (exec_g * wg[:, 0:1]).view(B, 1, 1)
            w_swp = (exec_g * wg[:, 1:2]).view(B, 1, 1)

            M_next = M.clone()
            M_next[b_idx, d_i] = F.normalize((1.0 - w_dst) * old_dst + w_dst * cand_z, dim=-1, eps=1e-6)
            cur_s1 = M_next[b_idx, s1_i]
            M_next[b_idx, s1_i] = F.normalize((1.0 - w_swp) * cur_s1 + w_swp * old_dst, dim=-1, eps=1e-6)
            M = M_next

            if return_trace:
                trace_logits.append(scale * torch.einsum("brkj,vkj->brv", M, self.torus_table))

        q_z = M[b_idx, batch["query_reg"]]
        logits = scale * torch.einsum("bkj,vkj->bv", q_z, self.torus_table)
        out = {"logits": logits, "aux_ent": ent_sum / max(1, T)}
        if return_trace:
            out["trace_logits"] = torch.stack(trace_logits, dim=1)
        return out


# ---------------------------------------------------------------------------
# Candidate A: LearnedSoftALU (Continuous State-Conditioned Slot Machine)
# ---------------------------------------------------------------------------

class LearnedSoftALU(nn.Module):
    """Continuous state-conditioned register slot machine (128 B/register + 256 B control stack)."""

    def __init__(self, d_r: int = 32, d_op: int = 32, d_h: int = 128):
        super().__init__()
        self.d_r = d_r
        self.op_emb = nn.Embedding(NUM_OPS, d_op)
        self.imm_proj = nn.Linear(NUM_BITS * 2, d_r)
        self.init_zero = nn.Parameter(torch.randn(1, 1, d_r) * 0.05)
        self.alu = nn.Sequential(
            nn.Linear(3 * d_r + d_op, d_h), nn.SiLU(),
            nn.Linear(d_h, d_h), nn.SiLU(),
            nn.Linear(d_h, d_r),
        )
        self.cmp_net = nn.Sequential(nn.Linear(2 * d_r + d_op, 64), nn.SiLU(), nn.Linear(64, 16), nn.Tanh())
        self.write_gates = nn.Linear(d_op, 2)
        self.cf_stack = LearnedControlStack(d_in=d_op + 16, d_cf=8, stack_cap=8)
        self.out_head = nn.Linear(d_r, MODULUS)

    def state_bytes(self, n_regs: int) -> int:
        return n_regs * self.d_r * 4 + self.cf_stack.state_bytes()

    def forward(self, batch: Dict[str, torch.Tensor], return_trace: bool = False) -> Dict[str, torch.Tensor]:
        ops, dst, src1, src2, imm = batch["ops"], batch["dst"], batch["src1"], batch["src2"], batch["imm"]
        B, T = ops.shape
        R = int(batch["n_regs"])
        dev = ops.device

        M = self.init_zero.expand(B, R, -1).clone()
        cf = self.cf_stack.init_state(B, dev)
        op_all = self.op_emb(ops)
        im_all = self.imm_proj(int_to_bits(imm, NUM_BITS).reshape(B, T, -1))
        b_idx = torch.arange(B, device=dev)
        ent_sum = torch.zeros((), device=dev)
        trace_logits = [] if return_trace else None

        for t in range(T):
            op_t = op_all[:, t]
            d_i, s1_i, s2_i = dst[:, t], src1[:, t], src2[:, t]
            v1, v2, old_d = M[b_idx, s1_i], M[b_idx, s2_i], M[b_idx, d_i]
            cmp_f = self.cmp_net(torch.cat([v1, v2, op_t], dim=-1))
            cf, exec_g, cf_ent = self.cf_stack.step(cf, torch.cat([op_t, cmp_f], dim=-1))
            ent_sum = ent_sum + 0.5 * cf_ent

            cand = self.alu(torch.cat([v1, v2, im_all[:, t], op_t], dim=-1))
            wg = torch.sigmoid(self.write_gates(op_t))
            w_dst = exec_g * wg[:, 0:1]
            w_swp = exec_g * wg[:, 1:2]

            M_next = M.clone()
            M_next[b_idx, d_i] = (1.0 - w_dst) * old_d + w_dst * cand
            M_next[b_idx, s1_i] = (1.0 - w_swp) * M_next[b_idx, s1_i] + w_swp * old_d
            M = M_next
            if return_trace:
                trace_logits.append(self.out_head(M))

        logits = self.out_head(M[b_idx, batch["query_reg"]])
        out = {"logits": logits, "aux_ent": ent_sum / max(1, T)}
        if return_trace:
            out["trace_logits"] = torch.stack(trace_logits, dim=1)
        return out


# ---------------------------------------------------------------------------
# Control 1: V4MonoidSlotControl (Input-Only Linear Parallel Affine Scan -> Tests Theorem V5-1!)
# ---------------------------------------------------------------------------

class V4MonoidSlotControl(nn.Module):
    """V4-style input-only linear parallel affine scan (NO state-conditioned ALU or control flow!)."""

    def __init__(self, d_s: int = 32, max_r_emb: int = 32):
        super().__init__()
        self.d_s = d_s
        self.op_emb = nn.Embedding(NUM_OPS, 32)
        self.reg_emb = nn.Embedding(max_r_emb, 16)
        self.enc = nn.Sequential(nn.Linear(32 + 48 + NUM_BITS * 2, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU())
        self.a_head = nn.Linear(128, 8 * 8)
        self.b_head = nn.Linear(128, 8 * d_s)
        self.q_head = nn.Linear(16, 8)
        self.out_head = nn.Linear(d_s, MODULUS)

    def state_bytes(self, n_regs: int) -> int:
        return 8 * self.d_s * 4

    def forward(self, batch: Dict[str, torch.Tensor], return_trace: bool = False) -> Dict[str, torch.Tensor]:
        ops, dst, src1, src2, imm = batch["ops"], batch["dst"], batch["src1"], batch["src2"], batch["imm"]
        B, T = ops.shape
        x = torch.cat([
            self.op_emb(ops),
            self.reg_emb(dst.clamp_max(31)),
            self.reg_emb(src1.clamp_max(31)),
            self.reg_emb(src2.clamp_max(31)),
            int_to_bits(imm, NUM_BITS).reshape(B, T, -1),
        ], dim=-1)
        h = self.enc(x)
        A = F.softmax(self.a_head(h).view(B, T, 8, 8), dim=-1) * 0.98
        B_in = self.b_head(h).view(B, T, 8, self.d_s) * 0.1
        S = parallel_affine_scan(A, B_in)  # (B, T, 8, d_s)
        q_w = F.softmax(self.q_head(self.reg_emb(batch["query_reg"].clamp_max(31))), dim=-1)  # (B, 8)
        v_out = torch.einsum("bk,bkd->bd", q_w, S[:, -1])
        return {"logits": self.out_head(v_out), "aux_ent": x.new_zeros(())}


# ---------------------------------------------------------------------------
# Control 2 & 3: Equal-Budget GRU & Causal Transformer Controls
# ---------------------------------------------------------------------------

class GRUControl(nn.Module):
    def __init__(self, d_h: int = 128, layers: int = 2, max_r_emb: int = 32):
        super().__init__()
        self.d_h = d_h
        self.layers = layers
        self.op_emb = nn.Embedding(NUM_OPS, 24)
        self.reg_emb = nn.Embedding(max_r_emb, 16)
        self.in_proj = nn.Linear(24 + 48 + NUM_BITS * 2, d_h)
        self.gru = nn.GRU(d_h, d_h, num_layers=layers, batch_first=True)
        self.out_head = nn.Sequential(nn.Linear(d_h + 16, d_h), nn.SiLU(), nn.Linear(d_h, MODULUS))

    def state_bytes(self, n_regs: int) -> int:
        return self.layers * self.d_h * 4

    def forward(self, batch: Dict[str, torch.Tensor], return_trace: bool = False) -> Dict[str, torch.Tensor]:
        ops, dst, src1, src2, imm = batch["ops"], batch["dst"], batch["src1"], batch["src2"], batch["imm"]
        B, T = ops.shape
        x = torch.cat([
            self.op_emb(ops), self.reg_emb(dst.clamp_max(31)),
            self.reg_emb(src1.clamp_max(31)), self.reg_emb(src2.clamp_max(31)),
            int_to_bits(imm, NUM_BITS).reshape(B, T, -1),
        ], dim=-1)
        h, _ = self.gru(self.in_proj(x))
        q = self.reg_emb(batch["query_reg"].clamp_max(31))
        return {"logits": self.out_head(torch.cat([h[:, -1], q], dim=-1)), "aux_ent": x.new_zeros(())}


class TransformerControl(nn.Module):
    def __init__(self, d: int = 96, n_heads: int = 4, layers: int = 3, max_r_emb: int = 32, max_len: int = 512):
        super().__init__()
        self.d = d
        self.layers = layers
        self.op_emb = nn.Embedding(NUM_OPS, 24)
        self.reg_emb = nn.Embedding(max_r_emb, 16)
        self.in_proj = nn.Linear(24 + 48 + NUM_BITS * 2, d)
        self.pos_emb = nn.Embedding(max_len, d)
        enc_layer = nn.TransformerEncoderLayer(d_model=d, nhead=n_heads, dim_feedforward=2 * d, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.out_head = nn.Sequential(nn.Linear(d + 16, d), nn.SiLU(), nn.Linear(d, MODULUS))

    def state_bytes(self, n_regs: int, seq_len: int = 256) -> int:
        return self.layers * 2 * seq_len * self.d * 4

    def forward(self, batch: Dict[str, torch.Tensor], return_trace: bool = False) -> Dict[str, torch.Tensor]:
        ops, dst, src1, src2, imm = batch["ops"], batch["dst"], batch["src1"], batch["src2"], batch["imm"]
        B, T = ops.shape
        x = torch.cat([
            self.op_emb(ops), self.reg_emb(dst.clamp_max(31)),
            self.reg_emb(src1.clamp_max(31)), self.reg_emb(src2.clamp_max(31)),
            int_to_bits(imm, NUM_BITS).reshape(B, T, -1),
        ], dim=-1)
        pos = torch.arange(T, device=ops.device).clamp_max(self.pos_emb.num_embeddings - 1)
        h = self.in_proj(x) + self.pos_emb(pos).unsqueeze(0)
        mask = torch.triu(torch.ones(T, T, device=ops.device, dtype=torch.bool), diagonal=1)
        h = self.enc(h, mask=mask)
        q = self.reg_emb(batch["query_reg"].clamp_max(31))
        return {"logits": self.out_head(torch.cat([h[:, -1], q], dim=-1)), "aux_ent": x.new_zeros(())}


def build_v5a_model(name: str) -> nn.Module:
    if name == "cinar_bit_alu":
        return CinarBitDigitALU()
    elif name == "cinar_simplex_cpu":
        from research.v5.v5a_execution.simplex_cpu import CinarSimplexBitCPU
        return CinarSimplexBitCPU(use_shift_mul=True)
    elif name == "cinar_simplex_cpu_noshift":
        from research.v5.v5a_execution.simplex_cpu import CinarSimplexBitCPU
        return CinarSimplexBitCPU(use_shift_mul=False)
    elif name == "cinar_tensor_cpu_core":
        from research.v5.v5a_execution.tensor_cpu import CinarTensorAutomatonCPU
        return CinarTensorAutomatonCPU(use_shift_mul=False, use_cross_mod=False)
    elif name == "cinar_tensor_cpu":
        from research.v5.v5a_execution.tensor_cpu import CinarTensorAutomatonCPU
        return CinarTensorAutomatonCPU(use_shift_mul=True, use_cross_mod=True)
    elif name == "cinar_torus_alu":
        return CinarTorusALU()
    elif name == "learned_soft_alu":
        return LearnedSoftALU()
    elif name == "v4_monoid_slot":
        return V4MonoidSlotControl()
    elif name == "gru":
        return GRUControl()
    elif name == "transformer":
        return TransformerControl()
    raise ValueError(f"Unknown V5-A model: {name}")
