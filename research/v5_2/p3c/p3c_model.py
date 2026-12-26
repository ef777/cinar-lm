r"""P3c-b: donmuş 161M LM -> ParserC (SWA, W=256; token başına E=4 mikro-işlem yuvası; Horner-256 sabit okuyucu) -> program belleği
-> ProgramCore8 (donmuş çekirdek + REM v3 + ISA-8 W_pc, P3a-c'den) DUR'a kadar -> sorgulanan yazmaç -> işaretli ondalık özellik ->
okuma MLP'si -> LM'nin kendi `cik` başı cevabı üretir. Çıkarımda etiket/oracle/derleyici/Python YOK.

imm (yuva başına): p = g_lit·L + g_neg·Neg(L) + g_const·softmax(c) ; L = Horner mandalı (son okunan sayı, Z_256), Neg: v ↦ −v (sabit
permütasyon), g = softmax(kaynak başı). Eğitimde okuma MLP'si altın değerle (tek-sıcak) beslenir; değerlendirmede çekirdek çıktısıyla.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from research.v5_2.p3c import isa8 as I
from research.v5_2.p3c.core8 import B8, R16, ProgramCore8, bits_table
from research.v5_2.v52_model import PACKET_T, Parser

MODV = I.MOD
E = 4
NO = I.N_OPS
N_FEAT = 2 + 2 + 10 + 10          # işaret, yüzler (0/1), onlar, birler


def signed_dec_matrix() -> torch.Tensor:
    m = torch.zeros(MODV, N_FEAT)
    for u in range(MODV):
        v = I.s8(u)
        a = abs(v)
        m[u, int(v < 0)] = 1.0
        m[u, 2 + a // 100] = 1.0
        m[u, 4 + (a // 10) % 10] = 1.0
        m[u, 14 + a % 10] = 1.0
    return m


class Horner256(nn.Module):
    """Z_256 üzerinde afin-monoid sayı okuyucu + mandal (V5.2a+ HornerReader'ın 256 değerli hâli)."""

    def __init__(self, d: int):
        super().__init__()
        self.act = nn.Linear(d, 3)
        self.dig = nn.Linear(d, 10)
        self.latch = nn.Linear(d, 1)
        with torch.no_grad():
            self.act.bias.copy_(torch.tensor([0.0, 0.0, 2.0]))
            self.latch.bias.fill_(-2.0)
        m10 = torch.zeros(MODV, MODV)
        for x in range(MODV):
            m10[x, (10 * x) % MODV] = 1.0
        self.register_buffer("m10", m10, persistent=False)
        idx = torch.tensor([[(y - dd) % MODV for dd in range(10)] for y in range(MODV)], dtype=torch.long)
        self.register_buffer("conv_idx", idx.flatten(), persistent=False)

    def forward(self, a: torch.Tensor):
        B, T, _ = a.shape
        with torch.autocast(a.device.type, enabled=False):
            a = a.float()
            pa = F.softmax(self.act(a), dim=-1)
            dl = self.dig(a)
            pd = F.softmax(dl, dim=-1)
            g = torch.sigmoid(self.latch(a))
            Dpad = F.pad(pd, (0, MODV - 10))
            v = torch.zeros(B, MODV, device=a.device)
            v[:, 0] = 1.0
            L = v.clone()
            outs = []
            for t in range(T):
                u = v @ self.m10
                conv = (u.index_select(1, self.conv_idx).view(B, MODV, 10) * pd[:, t, None, :]).sum(-1)
                v = pa[:, t, 0:1] * Dpad[:, t] + pa[:, t, 1:2] * conv + pa[:, t, 2:3] * v
                L = g[:, t] * v + (1.0 - g[:, t]) * L
                outs.append(L)
            return torch.stack(outs, 1), dl


class ParserC(Parser):
    def __init__(self, d_lm: int, n_feats: int, d: int = 256, n: int = 2, h: int = 4, W: int = 256):
        super().__init__(d_lm=d_lm, n_feats=n_feats, d=d, n=n, h=h, W=W)
        del self.heads
        self.h_op = nn.Linear(d, E * NO)
        self.h_dst = nn.Linear(d, E * R16)
        self.h_s1 = nn.Linear(d, E * R16)
        self.h_s2 = nn.Linear(d, E * R16)
        self.h_loop = nn.Linear(d, E * 2)
        self.h_isrc = nn.Linear(d, E * 3)
        self.h_iconst = nn.Linear(d, E * MODV)
        self.h_q = nn.Linear(d, R16)
        self.reader = Horner256(d)
        with torch.no_grad():
            self.h_op.bias.view(E, NO).zero_()
            self.h_op.bias.view(E, NO)[:, 0] = 3.0

    def forward(self, feats, valid):
        a = self.mix(feats)
        T = a.shape[1]
        from research.v5_2.v52_model import _rope_table
        co, si = _rope_table(0, T, self.d // self.h, a.device)
        key_bias = (1.0 - valid) * -1e4
        for blk in self.blocks:
            a = blk(a, co, si, key_bias, W=self.W)
        a = self.out_norm(a)
        B = a.shape[0]
        lg = {"op": self.h_op(a).view(B, T, E, NO), "dst": self.h_dst(a).view(B, T, E, R16),
              "src1": self.h_s1(a).view(B, T, E, R16), "src2": self.h_s2(a).view(B, T, E, R16),
              "loop": self.h_loop(a).view(B, T, E, 2), "isrc": self.h_isrc(a).view(B, T, E, 3),
              "iconst": self.h_iconst(a).view(B, T, E, MODV), "q": self.h_q(a)}
        L, dl = self.reader(a)
        lg["imm_L"] = L
        lg["digit"] = dl
        return a, lg


def imm_dist(lg: Dict[str, torch.Tensor], neg_idx: torch.Tensor) -> torch.Tensor:
    """(B,T,E,256) yuva başına sabit dağılımı."""
    L = lg["imm_L"].float().unsqueeze(2)                                 # (B,T,1,256)
    Ln = L.index_select(-1, neg_idx)
    g = F.softmax(lg["isrc"].float(), dim=-1)
    pc = F.softmax(lg["iconst"].float(), dim=-1)
    return g[..., 0:1] * L + g[..., 1:2] * Ln + g[..., 2:3] * pc


class BackEndC(nn.Module):
    def __init__(self, kind: str, d: int, d_lm: int, hidden: int = 512, prog: Optional[ProgramCore8] = None):
        super().__init__()
        self.kind = kind
        self.prog = prog
        if prog is not None:
            for p in prog.parameters():
                p.requires_grad_(False)
        self.r_in = nn.Linear(N_FEAT + d, hidden)
        self.r_out = nn.Linear(hidden, d_lm)
        nn.init.zeros_(self.r_out.weight)
        nn.init.zeros_(self.r_out.bias)
        self.gate = nn.Linear(d, 1)
        with torch.no_grad():
            self.gate.bias.fill_(-4.0)
        self.register_buffer("dec", signed_dec_matrix(), persistent=False)
        self.register_buffer("bit_tab", bits_table(MODV, B8), persistent=False)
        self.register_buffer("neg_idx", torch.tensor([(-u) % MODV for u in range(MODV)]), persistent=False)

    # --- paketler ve program belleği
    def packets(self, lg):
        P = {k: F.softmax(PACKET_T * lg[k].float(), dim=-1) for k in ("op", "dst", "src1", "src2")}
        P["loop"] = F.softmax(PACKET_T * lg["loop"].float(), dim=-1)
        pim = imm_dist(lg, self.neg_idx)
        P["imm"] = torch.einsum("btev,vkc->btekc", pim, self.bit_tab)
        return P

    @torch.no_grad()
    def program(self, P, valid, N: int):
        """Seçilen yuvalar (op≠NOP argmax) token-sonra-yuva sırasıyla sıkıştırılır -> (Mem, vslot, n_ev)."""
        B, T, Ee, _ = P["op"].shape
        dev = valid.device
        sel = ((P["op"].argmax(-1) != 0) & (valid > 0).unsqueeze(-1)).reshape(B, T * Ee).cpu()
        rows = [torch.nonzero(sel[i], as_tuple=False).flatten() for i in range(B)]
        K = max(1, max(len(r) for r in rows))
        overflow = [len(r) > N for r in rows]
        idx = torch.zeros(B, N, dtype=torch.long)
        vs = torch.zeros(B, N + 1)
        for i, r in enumerate(rows):
            r = r[:N]
            idx[i, :len(r)] = r
            vs[i, :len(r)] = 1.0
        idx, vs = idx.to(dev), vs.to(dev)
        Mem = {}
        for k, dim in (("op", NO), ("dst", R16), ("src1", R16), ("src2", R16), ("loop", 2)):
            v = P[k].float().reshape(B, T * Ee, dim).gather(1, idx.view(B, N, 1).expand(B, N, dim))
            pad = torch.zeros(B, 1, dim, device=dev)
            pad[..., 0] = 1.0
            v = torch.cat([v, pad], 1)
            empty = (vs == 0).float().unsqueeze(-1)
            base = torch.zeros(dim, device=dev)
            base[0] = 1.0
            Mem[k] = empty * base + (1 - empty) * v
        v = P["imm"].float().reshape(B, T * Ee, B8, 2).gather(1, idx.view(B, N, 1, 1).expand(B, N, B8, 2))
        v = torch.cat([v, torch.zeros(B, 1, B8, 2, device=dev)], 1)
        base = torch.zeros(B8, 2, device=dev)
        base[:, 0] = 1.0
        empty = (vs == 0).float().view(B, N + 1, 1, 1)
        Mem["imm"] = empty * base + (1 - empty) * v
        return Mem, vs, torch.tensor([len(r) for r in rows]), torch.tensor(overflow)

    @torch.no_grad()
    def run_core(self, P, valid, cap_steps: int = 1024):
        Mem, vs, n_ev, ovf = self.program(P, valid, self.prog.N)
        o = self.prog(Mem, vs, cap_steps, halt_every=16)
        return o, n_ev, ovf

    def value_dist(self, M: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """M (B,16,8,2), q (B,T,16) -> (B,T,256)."""
        B = M.shape[0]
        bits = torch.einsum("btr,brkc->btkc", q.float(), M.float())
        logp = bits.clamp_min(1e-6).log().reshape(B, -1, B8 * 2) @ self.bit_tab.reshape(MODV, B8 * 2).t()
        return torch.softmax(logp, -1)

    def forward(self, a, lg, valid, p_val: Optional[torch.Tensor] = None):
        """p_val (B,T,256): eğitimde altın değer (tek-sıcak), değerlendirmede çekirdekten. noproc: yok sayılır."""
        B, T, _ = a.shape
        if self.kind == "noproc" or p_val is None:
            feat = torch.zeros(B, T, N_FEAT, device=a.device)
            a_in = a
        else:
            feat = p_val.float() @ self.dec
            a_in = a.detach()
        r_in = torch.cat([feat, a_in.float()], -1)
        g_logit = self.gate(a_in.float()).squeeze(-1)
        inj = torch.sigmoid(g_logit).unsqueeze(-1) * self.r_out(F.silu(self.r_in(r_in)))
        return inj, {"gate_logit": g_logit}


def parse_loss_c(lg, b, ev_w: float = 10.0, digit_w: float = 1.0, neg_idx: Optional[torch.Tensor] = None):
    from research.v5_2.train_v52a import ce_safe
    from research.v5_2.v52p_model import DIGIT_IDS
    w_op = torch.full((NO,), float(ev_w), device=lg["op"].device)
    w_op[0] = 1.0
    l = (ce_safe(lg["op"], b["op"], weight=w_op) + ce_safe(lg["dst"], b["dst"]) + ce_safe(lg["src1"], b["src1"])
         + ce_safe(lg["src2"], b["src2"]) + ce_safe(lg["loop"], b["loop"]) + ce_safe(lg["q"], b["q_pos"]))
    m = (b["imm"] != -100).float()
    if float(m.sum()) > 0:
        pim = imm_dist(lg, neg_idx)
        pl = pim.gather(-1, b["imm"].clamp_min(0).unsqueeze(-1)).squeeze(-1)
        l = l + (-(pl.clamp_min(1e-6).log()) * m).sum() / m.sum()
        l = l + ce_safe(lg["isrc"], b["imm_src"])
    ids = b["ids"]
    is_dig = (ids >= DIGIT_IDS[0]) & (ids <= DIGIT_IDS[-1])
    dlab = torch.where(is_dig, ids - DIGIT_IDS[0], torch.full_like(ids, -100))
    return l + digit_w * ce_safe(lg["digit"], dlab)
