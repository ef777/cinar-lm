r"""ÇINAR V5-G Köprü: düz LM token akışı -> token-senkron, donmuş V5-A öğrenilmiş işlemci.

Çıkarımda: ham metin -> (ekintok + rakam bölme) -> nedensel SWA gövde -> her token'da yumuşak komut paketi
-> donmuş `CinarTensorAutomatonCPU` çekirdeği her token'da bir adım. Satır bölme / ayrıştırıcı / Python / oracle YOK.
Eğitimde (yalnız eğitim): token-düzeyi hizalama etiketleri (parse) + olay konumlarında yazmaç izi (trace).

Tasarım ve ön kayıtlı kapılar: research/v5/v5g_bridge/DESIGN.md
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
TOK_DIR = r"E:\code\turkce_llm\tok"
TOK_YOL = r"E:\code\turkce_llm\tok\t4\a8b.ekt"
CPU_CORE = r"E:\cinar_cikti\v5\v5a_execution\v5a_cinar_tensor_cpu_core_final_mm0_s0.pt"
OUT_W = r"E:\cinar_cikti\v5\v5g_bridge"
for p in (REPO_DIR, TOK_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from katmanlar import Norm, rope_uygula  # noqa: E402
from research.v5.v5a_execution.models import _build_bit_table  # noqa: E402
from research.v5.v5a_execution.oracle import (  # noqa: E402
    MODULUS, NUM_BITS, NUM_OPS, OP2ID, OP_NAMES, ProgramSample, execute_oracle, hash_program,
    sample_heldout_structural_program, sample_random_program,
)
from research.v5.v5a_execution.tensor_cpu import TensorControlStack  # noqa: E402

V_TOK = 64064
SORU_TOK, CEVAP_TOK, PAD_TOK = 64020, 64021, 64022
NOP = OP2ID["NOP"]
ENDIF = OP2ID["ENDIF"]
R_MAX = 8
PROMPT = {"python": "Aşağıdaki Python kodunun çıktısı nedir?\n", "turkish": "Aşağıdaki talimatları sırayla uygula.\n"}

# Hangi argüman hangi komut için anlamlı (eğitim-içi hizalama maskesi)
_USES_DST = {OP2ID[o] for o in ("SET", "COPY", "SWAP", "ADD", "SUB", "ADDI", "MUL", "MOD")}
_USES_S1 = {OP2ID[o] for o in ("COPY", "SWAP", "ADD", "SUB", "ADDI", "MUL", "MOD", "IF_GT", "IF_EQ")}
_USES_S2 = {OP2ID[o] for o in ("ADD", "SUB", "MUL", "MOD", "IF_GT", "IF_EQ")}
_USES_IMM = {OP2ID[o] for o in ("SET", "ADDI")}
# v4c "çağrı kuralı": donmuş V5-A çekirdeği kontrol komutlarını HEP dst=0 (ELSE/ENDIF için src=0) ile gördü.
# ELSE/ENDIF takas kapısı eğitimde gradyan almadığı için 0.5'te kaldı -> bu alanlar da etiketlenir (yalnız eğitim).
_CTRL_DST0 = {OP2ID[o] for o in ("IF_GT", "IF_EQ", "ELSE", "ENDIF")}
_CTRL_SRC0 = {OP2ID[o] for o in ("ELSE", "ENDIF")}


# ---------------------------------------------------------------------------
# 1. Tokenizer: ekintok + rakam bölme (ofsetli)
# ---------------------------------------------------------------------------

class DigitTokenizer:
    """ekintok + her rakam ayrı token. `encode` token id'leri ve karakter ofsetlerini döndürür."""

    def __init__(self, tok=None):
        if tok is None:
            from ekintok import Tokenizer
            tok = Tokenizer(TOK_YOL)
        self.tok = tok
        self._cache: Dict[str, Tuple[List[int], List[int]]] = {}

    def _piece(self, s: str) -> Tuple[List[int], List[int]]:
        hit = self._cache.get(s)
        if hit is None:
            ids = [int(i) for i in self.tok.kodla(s)]
            lens = [len(self.tok.coz([i])) for i in ids]
            if sum(lens) != len(s) or self.tok.coz(ids) != s:
                raise ValueError(f"ekintok ofset uyumsuzluğu: {s!r}")
            hit = (ids, lens)
            self._cache[s] = hit
        return hit

    def encode(self, text: str) -> Tuple[List[int], List[int], List[int]]:
        ids: List[int] = []
        starts: List[int] = []
        ends: List[int] = []
        pos = 0
        for piece in re.split(r"(\d)", text):
            if not piece:
                continue
            p_ids, p_lens = self._piece(piece)
            for i, ln in zip(p_ids, p_lens):
                ids.append(i)
                starts.append(pos)
                ends.append(pos + ln)
                pos += ln
        return ids, starts, ends

    def decode(self, ids: List[int]) -> str:
        return self.tok.coz(ids)


# ---------------------------------------------------------------------------
# 2. Ham metin + token-düzeyi hizalama etiketleri (etiketler YALNIZ eğitim/teşhis içindir)
# ---------------------------------------------------------------------------

@dataclass
class Event:
    op: int
    dst: int = 0
    src1: int = 0
    src2: int = 0
    imm: int = 0
    trace: List[int] = field(default_factory=list)


@dataclass
class Rendered:
    text: str
    ids: List[int]
    ev_pos: List[int]          # her olayın token konumu
    events: List[Event]
    target: int
    query_reg: int
    n_regs: int


def _stmt_py(ins) -> str:
    op = OP_NAMES[ins.op]
    if op == "SET":
        return f"r{ins.dst} = {ins.imm}"
    if op == "COPY":
        return f"r{ins.dst} = r{ins.src1}"
    if op == "SWAP":
        return f"r{ins.dst}, r{ins.src1} = r{ins.src1}, r{ins.dst}"
    if op == "ADD":
        return f"r{ins.dst} = (r{ins.src1} + r{ins.src2}) % 64"
    if op == "SUB":
        return f"r{ins.dst} = (r{ins.src1} - r{ins.src2}) % 64"
    if op == "ADDI":
        return f"r{ins.dst} = (r{ins.src1} + {ins.imm}) % 64"
    if op == "IF_GT":
        return f"if r{ins.src1} > r{ins.src2}:"
    if op == "IF_EQ":
        return f"if r{ins.src1} == r{ins.src2}:"
    raise ValueError(op)


def _stmt_tr(ins) -> str:
    op = OP_NAMES[ins.op]
    return {
        "SET": lambda: f"r{ins.dst} değerini {ins.imm} yap",
        "COPY": lambda: f"r{ins.dst} değişkenine r{ins.src1} kopyala",
        "SWAP": lambda: f"r{ins.dst} ile r{ins.src1} takas et",
        "ADD": lambda: f"r{ins.dst} = (r{ins.src1} + r{ins.src2}) mod 64",
        "SUB": lambda: f"r{ins.dst} = (r{ins.src1} - r{ins.src2}) mod 64",
        "ADDI": lambda: f"r{ins.dst} = (r{ins.src1} + {ins.imm}) mod 64",
        "IF_GT": lambda: f"EĞER r{ins.src1} > r{ins.src2} İSE:",
        "IF_EQ": lambda: f"EĞER r{ins.src1} == r{ins.src2} İSE:",
        "ELSE": lambda: "DEĞİLSE:",
        "ENDIF": lambda: "BİTİR",
    }[op]()


def _ev(ins, trace_row) -> Event:
    return Event(ins.op, ins.dst, ins.src1, ins.src2, ins.imm, list(trace_row))


def render_sample(s: ProgramSample, fmt: str, tk: DigitTokenizer) -> Rendered:
    """Program -> tam ham metin; metin BÜTÜN olarak tokenlanır, etiketler karakter ofsetleriyle eşlenir."""
    head = PROMPT[fmt]
    # (karakter_konumu, tür, olay): tür "end" -> o karakteri içeren token; "start" -> o karakterden başlayan k. token
    marks: List[Tuple[int, str, int, Event]] = []
    zero_trace = [0] * s.n_regs
    last_trace = zero_trace
    if fmt == "python":
        body: List[str] = []
        cur = len(head)
        indent = 0
        pending: List[Event] = []
        for i, ins in enumerate(s.instrs):
            op = ins.op
            if op == NOP:
                continue
            if op == ENDIF:
                indent = max(0, indent - 1)
                pending.append(_ev(ins, s.trace[i]))
                continue
            if op == OP2ID["ELSE"]:
                indent = max(0, indent - 1)
                line = "    " * indent + "else:"
                indent += 1
            else:
                line = "    " * indent + _stmt_py(ins)
                if op in (OP2ID["IF_GT"], OP2ID["IF_EQ"]):
                    indent += 1
            for k, e in enumerate(pending):
                marks.append((cur, "start", k, e))
            pending = []
            marks.append((cur + len(line), "end", 0, _ev(ins, s.trace[i])))  # '\n' karakteri
            body.append(line + "\n")
            cur += len(line) + 1
            last_trace = s.trace[i]
        # Kapanmamış bloklar: print satırı girintisiz -> Python anlamında örtük ENDIF (yazmaçları değiştirmez)
        open_depth = indent
        for _ in range(open_depth):
            pending.append(Event(ENDIF, trace=list(s.trace[-1] if s.trace else zero_trace)))
        for k, e in enumerate(pending):
            marks.append((cur, "start", k, e))
        text = head + "".join(body) + f"print(r{s.query_reg})"
    elif fmt == "turkish":
        clauses = [(i, ins) for i, ins in enumerate(s.instrs) if ins.op != NOP]
        text = head
        for j, (i, ins) in enumerate(clauses):
            text += ("; " if j > 0 else "") + _stmt_tr(ins)
            marks.append((len(text), "end", 0, _ev(ins, s.trace[i])))   # ';' veya '.' karakteri
        text += f". Son durumda r{s.query_reg} kaçtır?"
    else:
        raise ValueError(fmt)

    ids, starts, ends = tk.encode(text)
    ev_pos: List[int] = []
    events: List[Event] = []
    used = set()
    for c, kind, k, e in marks:
        if kind == "end":
            t = next(ti for ti in range(len(ids)) if starts[ti] <= c < ends[ti])
        else:
            first = next(ti for ti in range(len(ids)) if starts[ti] >= c)
            t = first + k
        if t in used or t >= len(ids):
            raise ValueError(f"olay çakışması t={t} metin={text!r}")
        used.add(t)
        ev_pos.append(t)
        events.append(e)
    # Olaylar token sırasına göre (işlemci sırası = token sırası)
    order = sorted(range(len(ev_pos)), key=lambda j: ev_pos[j])
    ev_pos = [ev_pos[j] for j in order]
    events = [events[j] for j in order]
    full = [SORU_TOK] + ids + [CEVAP_TOK]
    return Rendered(text, full, [p + 1 for p in ev_pos], events, s.target, s.query_reg, s.n_regs)


def pack(rs: List[Rendered], lit_mask: Optional[List[float]] = None, conv: bool = True) -> Dict[str, torch.Tensor]:
    """SOLA dolgu: tüm diziler [CEVAP] ile T-1'de biter."""
    B = len(rs)
    T = max(len(r.ids) for r in rs)
    ids = torch.full((B, T), PAD_TOK, dtype=torch.long)
    valid = torch.zeros(B, T)
    op_t = torch.full((B, T), NOP, dtype=torch.long)
    dst_t = torch.full((B, T), -100, dtype=torch.long)
    s1_t = torch.full((B, T), -100, dtype=torch.long)
    s2_t = torch.full((B, T), -100, dtype=torch.long)
    imm_t = torch.full((B, T, NUM_BITS), -100, dtype=torch.long)
    imm_v = torch.zeros(B, T, dtype=torch.long)
    tr_t = torch.full((B, T, R_MAX), -100, dtype=torch.long)
    q_t = torch.zeros(B, dtype=torch.long)
    tgt = torch.zeros(B, dtype=torch.long)
    for b, r in enumerate(rs):
        off = T - len(r.ids)
        ids[b, off:] = torch.tensor(r.ids)
        valid[b, off:] = 1.0
        for p, e in zip(r.ev_pos, r.events):
            t = off + p
            op_t[b, t] = e.op
            if e.op in _USES_DST or (conv and e.op in _CTRL_DST0):
                dst_t[b, t] = e.dst
            if e.op in _USES_S1 or (conv and e.op in _CTRL_SRC0):
                s1_t[b, t] = e.src1
            if e.op in _USES_S2 or (conv and e.op in _CTRL_SRC0):
                s2_t[b, t] = e.src2
            if e.op in _USES_IMM:
                imm_t[b, t] = torch.tensor([(e.imm >> k) & 1 for k in range(NUM_BITS)])
            imm_v[b, t] = e.imm
            tr_t[b, t, : r.n_regs] = torch.tensor(e.trace)
        q_t[b] = r.query_reg
        tgt[b] = r.target
    # Dolgu konumları: op etiketi NOP ama kayıp dışı
    op_t = torch.where(valid > 0, op_t, torch.full_like(op_t, -100))
    lit = torch.tensor(lit_mask if lit_mask is not None else [0.0] * B)
    return {"ids": ids, "valid": valid, "op": op_t, "dst": dst_t, "src1": s1_t, "src2": s2_t,
            "imm_bits": imm_t, "imm": imm_v, "trace": tr_t, "query": q_t, "target": tgt, "lit": lit}


# ---------------------------------------------------------------------------
# 3. Gövde: ÇINAR SWA blok matematiği, parçalı (L x L maske yok)
# ---------------------------------------------------------------------------

class SwaBlock(nn.Module):
    """KademeliDikkatBlok ile aynı matematik (RMSNorm, qk-norm, RoPE, SwiGLU), tüm kafalar W pencereli, parçalı."""

    def __init__(self, d: int, h: int = 4):
        super().__init__()
        self.h, self.dh = h, d // h
        self.n1, self.n2 = Norm(d), Norm(d)
        self.qn, self.kn = Norm(self.dh), Norm(self.dh)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.o.weight)
        m = (d * 8 // 3 + 63) // 64 * 64
        self.w13 = nn.Linear(d, 2 * m, bias=False)
        self.w2 = nn.Linear(m, d, bias=False)
        nn.init.zeros_(self.w2.weight)

    def forward(self, x, co, si, key_bias, W: int = 64, C: int = 256):
        B, T, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q = rope_uygula(self.qn(q), co[:T], si[:T])
        k = rope_uygula(self.kn(k), co[:T], si[:T])
        outs = []
        for s in range(0, T, C):
            e = min(T, s + C)
            ks = max(0, s - W + 1)
            qi = torch.arange(s, e, device=x.device)[:, None]
            kj = torch.arange(ks, e, device=x.device)[None, :]
            fark = qi - kj
            band = torch.where((fark >= 0) & (fark < W), 0.0, -1e4)
            sc = (q[:, :, s:e].float() @ k[:, :, ks:e].float().transpose(-1, -2)) * (self.dh ** -0.5)
            sc = sc + band[None, None] + key_bias[:, None, None, ks:e]
            outs.append(sc.softmax(-1).to(v.dtype) @ v[:, :, ks:e])
        att = torch.cat(outs, dim=2).transpose(1, 2).reshape(B, T, d)
        x = x + self.o(att)
        g, u = self.w13(self.n2(x)).chunk(2, dim=-1)
        return x + self.w2(F.silu(g) * u)


class BridgeBody(nn.Module):
    def __init__(self, d: int = 192, n: int = 4, h: int = 4, W: int = 64, T_max: int = 8192):
        super().__init__()
        self.d, self.W = d, W
        self.gom = nn.Embedding(V_TOK, d)
        nn.init.normal_(self.gom.weight, std=0.02)
        dh = d // h
        f = torch.outer(torch.arange(T_max).float(), 10000.0 ** (-torch.arange(0, dh, 2).float() / dh))
        self.register_buffer("co", f.cos(), persistent=False)
        self.register_buffer("si", f.sin(), persistent=False)
        self.blocks = nn.ModuleList([SwaBlock(d, h) for _ in range(n)])
        self.out_norm = Norm(d)

    def forward(self, ids, valid):
        z = self.gom(ids) * math.sqrt(self.d) * 0.5
        key_bias = (1.0 - valid) * -1e4
        for blk in self.blocks:
            z = blk(z, self.co, self.si, key_bias, W=self.W)
        return self.out_norm(z)


class PacketHeads(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.op = nn.Linear(d, NUM_OPS)
        self.dst = nn.Linear(d, R_MAX)
        self.s1 = nn.Linear(d, R_MAX)
        self.s2 = nn.Linear(d, R_MAX)
        self.imm = nn.Linear(d, NUM_BITS * 2)
        self.q = nn.Linear(d, R_MAX)
        with torch.no_grad():
            self.op.bias.zero_()
            self.op.bias[NOP] = 3.0   # başlangıçta çoğu token NOP

    def forward(self, h):
        B, T, _ = h.shape
        return {"op": self.op(h), "dst": self.dst(h), "src1": self.s1(h), "src2": self.s2(h),
                "imm": self.imm(h).view(B, T, NUM_BITS, 2), "q": self.q(h[:, -1])}


# ---------------------------------------------------------------------------
# 4. Token-senkron donmuş V5-A işlemcisi
# ---------------------------------------------------------------------------

class TokenSyncCPU(nn.Module):
    """V5-A `CinarTensorAutomatonCPU` çekirdeği (aynı parametre adları), yumuşak paketlerle her token'da bir adım."""

    def __init__(self, n_carry: int = 4, n_cmp: int = 3):
        super().__init__()
        self.n_carry, self.n_cmp = n_carry, n_cmp
        self.sel_imm = nn.Parameter(torch.zeros(NUM_OPS, 1))
        self.W_fwd = nn.Parameter(torch.randn(NUM_OPS, 2 + n_carry, 4 * n_carry) * 0.15)
        self.W_cmp = nn.Parameter(torch.randn(NUM_OPS, n_cmp, 4 * n_cmp) * 0.2)
        self.write_logits = nn.Parameter(torch.zeros(NUM_OPS, 2))
        self.cf_stack = TensorControlStack(NUM_OPS, n_cmp=n_cmp, n_states=4, stack_cap=8)
        self.register_buffer("bit_table", _build_bit_table(NUM_BITS), persistent=False)
        self.inv_t = 12.0
        self.st_gate = True   # v2: ileri geçişte sert 0/1 adım kapısı, geri geçişte yumuşak gradyan

    def load_core(self, path: str = CPU_CORE) -> int:
        sd = torch.load(path, map_location="cpu", weights_only=False)["model"]
        cur = self.state_dict()
        n = 0
        for k, v in sd.items():
            if k in cur and cur[k].shape == v.shape:
                cur[k] = v
                n += 1
        self.load_state_dict(cur)
        return n

    def state_bytes(self, R: int = R_MAX) -> int:
        return R * NUM_BITS * 2 * 4 + self.cf_stack.state_bytes()

    def forward(self, P: Dict[str, torch.Tensor], valid: torch.Tensor, want_trace: bool = False):
        """P: p_op (B,T,OPS), p_dst/p_s1/p_s2 (B,T,R), p_im (B,T,6,2), p_q (B,R) — olasılıklar."""
        p_op, p_dst, p_s1, p_s2, p_im, p_q = P["op"], P["dst"], P["src1"], P["src2"], P["imm"], P["q"]
        B, T, _ = p_op.shape
        R = p_dst.shape[-1]
        dev = p_op.device
        it = self.inv_t
        nc, nm = self.n_carry, self.n_cmp
        # Yapısal NOP kapısı: (1 - p_NOP) * geçerli
        act = (1.0 - p_op[..., NOP]) * valid                                          # (B,T)
        if self.st_gate:
            # Eğitim == çıkarım: adım ya tam atılır ya hiç atılmaz (straight-through)
            act = (act > 0.5).float() + act - act.detach()
        W_f_all = torch.matmul(p_op, self.W_fwd.reshape(NUM_OPS, -1)).view(B, T, 2 + nc, 4 * nc)
        W_c_all = torch.matmul(p_op, self.W_cmp.reshape(NUM_OPS, -1)).view(B, T, nm, 4 * nm)
        sel_all = torch.sigmoid(it * torch.matmul(p_op, self.sel_imm))
        wg_all = torch.sigmoid(it * torch.matmul(p_op, self.write_logits))
        W_act_all = torch.matmul(p_op, self.cf_stack.W_act.reshape(NUM_OPS, -1)).view(B, T, 4, 4)
        W_push_all = torch.matmul(p_op, self.cf_stack.W_push.reshape(NUM_OPS, -1)).view(B, T, 4, nm * 4)
        W_upd_all = torch.matmul(p_op, self.cf_stack.W_upd.reshape(NUM_OPS, -1)).view(B, T, 4, 4)

        M = torch.zeros(B, R, NUM_BITS, 2, device=dev)
        M[..., 0] = 1.0
        cf = self.cf_stack.init_state(B, dev)
        root = torch.zeros(B, 1, 4, device=dev)
        root[:, :, 0] = 1.0
        trace = []
        for t in range(T):
            a_t = act[:, t].view(B, 1, 1)
            M_flat = M.reshape(B, R, NUM_BITS * 2)
            a_b = torch.bmm(p_s1[:, t:t + 1], M_flat).view(B, NUM_BITS, 2)
            b_b = torch.bmm(p_s2[:, t:t + 1], M_flat).view(B, NUM_BITS, 2)
            old_dst = torch.bmm(p_dst[:, t:t + 1], M_flat).view(B, NUM_BITS, 2)
            # karşılaştırma otomatı (LSB->MSB)
            W_c = W_c_all[:, t]
            cmp_s = torch.zeros(B, nm, device=dev)
            cmp_s[:, 0] = 1.0
            for k in range(NUM_BITS):
                q_k = (a_b[:, k, :, None, None] * b_b[:, k, None, :, None] * cmp_s[:, None, None, :]).reshape(B, 4 * nm, 1)
                cmp_s = F.softmax(it * torch.bmm(W_c, q_k).squeeze(-1), dim=-1)
            # kontrol yığını
            top = cf[:, 0, :]
            exec_g = torch.sigmoid(it * self.cf_stack.exec_head(top))
            ct = (cmp_s[:, :, None] * top[:, None, :]).reshape(B, -1, 1)
            top_col = top.unsqueeze(-1)
            act_p = F.softmax(it * torch.bmm(W_act_all[:, t], top_col).squeeze(-1), dim=-1)
            vp = F.softmax(it * torch.bmm(W_push_all[:, t], ct).squeeze(-1), dim=-1).unsqueeze(1)
            vu = F.softmax(it * torch.bmm(W_upd_all[:, t], top_col).squeeze(-1), dim=-1).unsqueeze(1)
            cf_new = (act_p[:, 0].view(B, 1, 1) * cf
                      + act_p[:, 1].view(B, 1, 1) * torch.cat([vp, cf[:, :-1]], dim=1)
                      + act_p[:, 2].view(B, 1, 1) * torch.cat([cf[:, 1:], root], dim=1)
                      + act_p[:, 3].view(B, 1, 1) * torch.cat([vu, cf[:, 1:]], dim=1))
            cf = a_t * cf_new + (1.0 - a_t) * cf
            # taşıma otomatı (LSB->MSB)
            al = sel_all[:, t].unsqueeze(-1)
            rhs_b = (1.0 - al) * b_b + al * p_im[:, t]
            W_f = W_f_all[:, t]
            c_s = torch.zeros(B, nc, device=dev)
            c_s[:, 0] = 1.0
            bits = []
            for k in range(NUM_BITS):
                u_k = (a_b[:, k, :, None, None] * rhs_b[:, k, None, :, None] * c_s[:, None, None, :]).reshape(B, 4 * nc, 1)
                raw = torch.bmm(W_f, u_k).squeeze(-1)
                bits.append(F.softmax(it * raw[:, :2], dim=-1))
                c_s = F.softmax(it * raw[:, 2:], dim=-1)
            new_bits = torch.stack(bits, dim=1)
            # yazmaç yazımı (NOP kapılı)
            w_d = (exec_g * wg_all[:, t, 0:1]).unsqueeze(-1) * a_t
            w_s = (exec_g * wg_all[:, t, 1:2]).unsqueeze(-1) * a_t
            g_dst = p_dst[:, t].view(B, R, 1, 1) * w_d.unsqueeze(1)
            g_s1 = p_s1[:, t].view(B, R, 1, 1) * w_s.unsqueeze(1)
            same = (p_dst[:, t] * p_s1[:, t]).sum(-1).view(B, 1, 1, 1)
            g_s1 = g_s1 * (1.0 - same)
            M = (1.0 - g_dst) * M + g_dst * new_bits.unsqueeze(1)
            M = (1.0 - g_s1) * M + g_s1 * old_dst.unsqueeze(1)
            if want_trace:
                trace.append(M.reshape(B, R, NUM_BITS * 2))
        tbl = self.bit_table.reshape(MODULUS, NUM_BITS * 2)
        q_bits = torch.bmm(p_q.unsqueeze(1), M.reshape(B, R, NUM_BITS * 2)).squeeze(1).clamp_min(1e-6).log()
        out = {"logits": q_bits @ tbl.t()}
        if want_trace:
            out["trace_logits"] = torch.stack(trace, dim=1).clamp_min(1e-6).log() @ tbl.t()   # (B,T,R,64)
        return out


# ---------------------------------------------------------------------------
# 5. Modeller
# ---------------------------------------------------------------------------

class BridgeModel(nn.Module):
    """Gövde + paket başları + donmuş token-senkron işlemci."""

    def __init__(self, d: int = 192, n: int = 4, use_cpu: bool = True):
        super().__init__()
        self.body = BridgeBody(d=d, n=n)
        self.heads = PacketHeads(d)
        self.use_cpu = use_cpu
        if use_cpu:
            self.proc = TokenSyncCPU()
        else:
            self.ans = nn.Linear(d, MODULUS)
        self.fe_t = 1.0
        self.hard = False   # çıkarımda modelin kendi argmax kararlarıyla tek-sıcak paketler (açgözlü çözümleme)

    def packets(self, lg: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        if self.hard and not self.training:
            return {k: F.one_hot(v.argmax(-1), v.shape[-1]).to(v.dtype) for k, v in lg.items()}
        f = self.fe_t
        return {k: F.softmax(f * v, dim=-1) for k, v in lg.items()}

    @torch.no_grad()
    def select_events(self, P: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, List[List[int]]]:
        """İşlemcinin adım atacağı token'lar: modelin kendi kararı p_NOP < 0.5.
        Eğitimde ayrıca etiketli olay konumları eklenir (yalnız eğitim). Diğer token'lar tam NOP (kimlik) sayılır."""
        sel = P["op"][..., NOP] < 0.5
        if self.training:
            sel = sel | ((b["op"] >= 0) & (b["op"] != NOP))
        sel = (sel & (b["valid"] > 0)).cpu()
        rows = [torch.nonzero(r, as_tuple=False).flatten().tolist() for r in sel]
        B = len(rows)
        K = max(1, max(len(r) for r in rows))
        idx = torch.zeros(B, K, dtype=torch.long)
        vc = torch.zeros(B, K)
        for i, r in enumerate(rows):
            if r:
                idx[i, : len(r)] = torch.tensor(r)
                vc[i, : len(r)] = 1.0
        dev = P["op"].device
        return idx.to(dev), vc.to(dev), rows

    def forward(self, b: Dict[str, torch.Tensor], want_trace: bool = False, skip: bool = True):
        h = self.body(b["ids"], b["valid"])
        lg = self.heads(h)
        out: Dict = {}
        if self.use_cpu:
            P = self.packets(lg)
            if skip:
                idx, vc, rows = self.select_events(P, b)
                B, K = idx.shape
                Pc = {}
                for k, v in P.items():
                    if k == "q":
                        Pc[k] = v
                    elif v.dim() == 3:
                        Pc[k] = v.gather(1, idx.view(B, K, 1).expand(B, K, v.shape[-1]))
                    else:
                        Pc[k] = v.gather(1, idx.view(B, K, 1, 1).expand(B, K, v.shape[2], v.shape[3]))
                out = self.proc(Pc, vc, want_trace=want_trace)
                out["ev_idx"], out["ev_valid"], out["ev_rows"] = idx, vc, rows
            else:
                out = self.proc(P, b["valid"], want_trace=want_trace)
        else:
            out = {"logits": self.ans(h[:, -1])}
        out["parse"] = lg
        return out


def oracle_packets(b: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Etiketlerden one-hot paketler (tavan ölçümü; eğitimsiz)."""
    op = b["op"].clamp_min(0)
    oh = lambda x, n: F.one_hot(x.clamp_min(0), n).float()  # noqa: E731
    imm_bits = torch.stack([(b["imm"] >> k) & 1 for k in range(NUM_BITS)], dim=-1)
    return {"op": oh(op, NUM_OPS), "dst": oh(b["dst"], R_MAX), "src1": oh(b["src1"], R_MAX),
            "src2": oh(b["src2"], R_MAX), "imm": oh(imm_bits, 2), "q": oh(b["query"], R_MAX)}


def parse_loss(lg, b, ev_w: float = 1.0) -> torch.Tensor:
    ce = lambda x, y, n: F.cross_entropy(x.reshape(-1, n), y.reshape(-1), ignore_index=-100)  # noqa: E731
    w_op = torch.full((NUM_OPS,), float(ev_w), device=lg["op"].device)
    w_op[NOP] = 1.0   # v2: nadir olay token'ları (IF/ENDIF...) NOP kalabalığında kaybolmasın
    l_op = F.cross_entropy(lg["op"].reshape(-1, NUM_OPS), b["op"].reshape(-1), weight=w_op, ignore_index=-100)
    return (l_op + ce(lg["dst"], b["dst"], R_MAX) + ce(lg["src1"], b["src1"], R_MAX)
            + ce(lg["src2"], b["src2"], R_MAX) + ce(lg["imm"], b["imm_bits"], 2) + F.cross_entropy(lg["q"], b["query"]))


# ---------------------------------------------------------------------------
# 6. Veri rejimleri
# ---------------------------------------------------------------------------

REGIMES = {
    #  ad      : (L, R, lo, hi, struct)
    "iid": (16, 4, 0, 15, False),
    "len32": (32, 4, 0, 15, False),
    "len64": (64, 4, 0, 15, False),
    "len128": (128, 4, 0, 15, False),
    "struct": (24, 4, 0, 15, True),
    "num": (16, 4, 16, 63, False),
}


def make_samples(rng: random.Random, n: int, L: int, R: int, lo: int, hi: int, struct: bool) -> List[ProgramSample]:
    return [
        sample_heldout_structural_program(rng, n_regs=R, length=L, val_lo=lo, val_hi=hi, include_mul_mod=False)
        if struct else
        sample_random_program(rng, n_regs=R, length=L, val_lo=lo, val_hi=hi, allow_branch=True, include_mul_mod=False)
        for _ in range(n)
    ]


def drop_else(rng: random.Random, s: ProgramSample, p: float) -> ProgramSample:
    """v4d (yalnız eğitim verisi): olasılık p ile ELSE dalını (ELSE..ENDIF arası) çıkar, oracle ile yeniden yürüt."""
    if p <= 0:
        return s
    out, i, changed = [], 0, False
    ins_l = s.instrs
    while i < len(ins_l):
        if ins_l[i].op == OP2ID["ELSE"] and rng.random() < p:
            j = i + 1
            while j < len(ins_l) and ins_l[j].op != ENDIF:
                j += 1
            i, changed = j, True   # ENDIF korunur (varsa)
            continue
        out.append(ins_l[i])
        i += 1
    if not changed:
        return s
    trace, emask = execute_oracle(out, s.n_regs)
    q = s.query_reg
    return ProgramSample(out, s.n_regs, trace, emask, q, trace[-1][q], s.family + "_noelse", hash_program(out, s.n_regs))


def to_dev(b, dev):
    return {k: v.to(dev) for k, v in b.items()}


@torch.no_grad()
def evaluate(model: Optional[BridgeModel], tk: DigitTokenizer, dev, n: int, regimes: List[str], fmts=("python", "turkish"),
             oracle_cpu: Optional[TokenSyncCPU] = None, skip: bool = True) -> Dict[str, float]:
    if model is not None:
        model.eval()
    res = {}
    for fmt in fmts:
        for reg in regimes:
            L, R, lo, hi, st = REGIMES[reg]
            rng = random.Random(990_000 + 7919 * list(REGIMES).index(reg) + (0 if fmt == "python" else 1))
            bs = 64 if L <= 32 else (24 if L <= 64 else 8)
            ok = 0
            seg_ok = 0
            has_seg = False
            for off in range(0, n, bs):
                cur = min(bs, n - off)
                b = to_dev(pack([render_sample(s, fmt, tk) for s in make_samples(rng, cur, L, R, lo, hi, st)]), dev)
                if oracle_cpu is not None:
                    lg = oracle_cpu(oracle_packets(b), b["valid"])["logits"]
                else:
                    out = model(b, skip=skip)
                    lg = out["logits"]
                    if "ev_rows" in out:
                        # Teşhis: modelin seçtiği adım konumları == etiketli olay konumları (tam eşleşme)
                        has_seg = True
                        lab = ((b["op"] >= 0) & (b["op"] != NOP)).cpu()
                        for i, r in enumerate(out["ev_rows"]):
                            seg_ok += int(r == torch.nonzero(lab[i], as_tuple=False).flatten().tolist())
                ok += int((lg.argmax(-1) == b["target"]).sum().item())
            res[f"{fmt}_{reg}"] = round(100.0 * ok / n, 2)
            if has_seg:
                res[f"seg_{fmt}_{reg}"] = round(100.0 * seg_ok / n, 2)
    if model is not None:
        model.train()
    return res


# ---------------------------------------------------------------------------
# 7. Eğitim
# ---------------------------------------------------------------------------

def train(args) -> Dict:
    dev = torch.device("xpu" if args.device == "xpu" and torch.xpu.is_available() else "cpu")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    tk = DigitTokenizer()
    use_cpu = args.model != "body_aux"
    model = BridgeModel(d=args.d, n=args.n, use_cpu=use_cpu).to(dev)
    if use_cpu:
        nk = model.proc.load_core(args.cpu_core)
        model.proc.st_gate = bool(args.st_gate)
        for p in model.proc.parameters():
            p.requires_grad_(False)
        print(f"  [CPU] {nk} donmuş V5-A tensörü yüklendi: {args.cpu_core}", flush=True)
    n_par = sum(p.numel() for p in model.parameters())
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_emb = model.body.gom.weight.numel()
    print(f"=== V5-G {args.model} seed={args.seed} dev={dev} params={n_par:,} (eğitilen {n_tr:,}, gömme {n_emb:,}) "
          f"parse_w={args.parse_w} trace_w={args.trace_w} lit={args.lit_frac} ===", flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    t0 = time.time()
    hist = []
    fmts = ["python", "turkish"]
    for st in range(1, args.steps + 1):
        frac = min(1.0, st / max(1.0, args.steps * 0.7))
        model.fe_t = 1.0 + 5.0 * frac
        if use_cpu:
            # v3: sert kapı yalnız segmentasyon öğrenildikten sonra (son %(1-st_from))
            model.proc.st_gate = bool(args.st_gate) and (st / args.steps >= args.st_from)
        lr = args.lr * min(1.0, st / 100) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * st / args.steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        rng = random.Random(70_000_000 + args.seed * 1_000_003 + st)
        fmt = fmts[st % 2]
        L = rng.randint(4, 16)
        n_lit = int(round(args.batch_size * args.lit_frac))
        samps = make_samples(rng, args.batch_size - n_lit, L, 4, 0, 15, False)
        samps += make_samples(rng, n_lit, L, 4, 0, 63, False)
        lit = [0.0] * (args.batch_size - n_lit) + [1.0] * n_lit
        if args.no_else_p > 0:
            samps = [drop_else(rng, s_, args.no_else_p) for s_ in samps]
        b = to_dev(pack([render_sample(s, fmt, tk) for s in samps], lit, conv=bool(args.conv)), dev)
        want_tr = use_cpu and args.trace_w > 0
        keep = 1.0 - b["lit"]
        if use_cpu and args.ce_w == 0 and args.trace_w == 0:
            # v4: yalnız parse (çekirdek eğitimde hiç koşmaz; çıkarım aynı: ham metin -> paket -> donmuş işlemci)
            out = {"parse": model.heads(model.body(b["ids"], b["valid"]))}
            ce = torch.zeros((), device=dev)
        else:
            out = model(b, want_trace=want_tr, skip=bool(args.skip))
            ce = (F.cross_entropy(out["logits"], b["target"], reduction="none") * keep).sum() / keep.sum().clamp_min(1.0)
        loss = args.ce_w * ce
        lp = parse_loss(out["parse"], b, args.ev_w) if args.parse_w > 0 else torch.zeros((), device=dev)
        loss = loss + args.parse_w * lp
        if want_tr:
            tr = b["trace"]
            if "ev_idx" in out:
                idx, vc = out["ev_idx"], out["ev_valid"]
                tr = tr.gather(1, idx.view(idx.shape[0], idx.shape[1], 1).expand(-1, -1, tr.shape[-1]))
                tr = torch.where(vc.unsqueeze(-1) > 0, tr, torch.full_like(tr, -100))
            tr_tgt = torch.where(keep.view(-1, 1, 1) > 0, tr, torch.full_like(tr, -100))
            ltr = F.cross_entropy(out["trace_logits"].reshape(-1, MODULUS), tr_tgt.reshape(-1), ignore_index=-100)
            loss = loss + args.trace_w * ltr
        opt.zero_grad(set_to_none=True)
        if torch.isfinite(loss):
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if st % args.log_every == 0 or st == 1:
            ev = evaluate(model, tk, dev, 64, ["iid", "len32", "struct"], skip=bool(args.skip)) if st % args.log_every == 0 else {}
            sn = round(time.time() - t0, 1)
            print(f"  st={st:5d}/{args.steps} ({sn:7.1f}s) ce={ce.item():.3f} parse={float(lp):.3f} | {ev}", flush=True)
            if ev:
                hist.append({"step": st, "sn": sn, **ev})

    regs = ["iid", "len32", "len64", "struct", "num"] + (["len128"] if args.len128 else [])
    final = evaluate(model, tk, dev, args.n_eval, regs, skip=bool(args.skip))
    final_hard = {}
    if use_cpu:
        model.hard = True   # modelin kendi argmax kararlarıyla tek-sıcak paketler
        final_hard = evaluate(model, tk, dev, args.n_eval, regs, skip=bool(args.skip))
        model.hard = False
        print(f">>> FINAL-HARD: {final_hard}", flush=True)
    el = round(time.time() - t0, 1)
    print(f">>> FINAL ({el}s): {final}", flush=True)
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(OUT_W, exist_ok=True)
    name = f"v5g_{args.model}{args.tag}_s{args.seed}"
    rec = {"model": args.model, "seed": args.seed, "args": vars(args), "params": n_par, "params_trainable": n_tr,
           "params_embedding": n_emb, "cpu_state_bytes": model.proc.state_bytes() if use_cpu else 0,
           "elapsed_s": el, "history": hist, "final_eval": final, "final_eval_hard": final_hard, "n_eval": args.n_eval}
    with open(os.path.join(args.out_dir, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2, ensure_ascii=False)
    torch.save({"model": model.state_dict(), "args": vars(args)}, os.path.join(OUT_W, name + ".pt"))
    print(f">>> SAVED {name}", flush=True)
    return rec


def run_oracle(args) -> Dict:
    dev = torch.device("xpu" if args.device == "xpu" and torch.xpu.is_available() else "cpu")
    tk = DigitTokenizer()
    cpu = TokenSyncCPU().to(dev)
    cpu.load_core(args.cpu_core)
    regs = ["iid", "len32", "len64", "struct", "num"] + (["len128"] if args.len128 else [])
    t0 = time.time()
    res = evaluate(None, tk, dev, args.n_eval, regs, oracle_cpu=cpu)
    rec = {"model": "oracle_packet", "final_eval": res, "n_eval": args.n_eval, "elapsed_s": round(time.time() - t0, 1)}
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "v5g_oracle_packet.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2, ensure_ascii=False)
    print(f">>> ORACLE-PACKET TAVAN: {res}", flush=True)
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bridge", choices=["bridge", "body_aux", "oracle_packet"])
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch_size", type=int, default=48)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--parse_w", type=float, default=1.0)
    ap.add_argument("--ce_w", type=float, default=1.0, help="v4: 0 ise (trace_w=0 ile) yalnız-parse eğitimi")
    ap.add_argument("--no_else_p", type=float, default=0.0, help="v4d keşif: eğitimde ELSE dalını çıkarma olasılığı")
    ap.add_argument("--conv", type=int, default=1, help="v4c: kontrol komutlarının kullanılmayan alanlarını çekirdek kuralıyla (0) etiketle (v1-v4=0)")
    ap.add_argument("--trace_w", type=float, default=1.0)
    ap.add_argument("--lit_frac", type=float, default=0.0)
    ap.add_argument("--ev_w", type=float, default=10.0, help="v2: olay token op-kaybı ağırlığı (v1=1)")
    ap.add_argument("--st_gate", type=int, default=1, help="v2: sert adım kapısı (v1=0)")
    ap.add_argument("--st_from", type=float, default=0.6, help="v3: sert kapının açıldığı eğitim oranı (v2=0)")
    ap.add_argument("--skip", type=int, default=1, help="1: işlemci yalnız modelin seçtiği token larda adım atar")
    ap.add_argument("--n_eval", type=int, default=256)
    ap.add_argument("--len128", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--cpu_core", default=CPU_CORE)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--out_dir", default=os.path.join(REPO_DIR, "results", "v5", "v5g_bridge"))
    a = ap.parse_args()
    if a.model == "oracle_packet":
        run_oracle(a)
    else:
        train(a)
