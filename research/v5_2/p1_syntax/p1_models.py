r"""ÇINAR V5.2 P1 model varyantları: flat / softstack / counter (IndentScan) / counter_ctx / rule (eğitimsiz referans)."""
from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from research.v5.v5g_bridge.bridge import BridgeBody, Norm
from research.v5_2.p1_syntax.p1_data import N_CNT, UNIT_ID

N_OPS = 13
D_CTR = 16
SHIFTS = (-2, -1, 0, 1, 2)          # v1 (ön kayıt)
SHIFTS_V2 = (-2, -1, 0)              # Ek 2: pozitif öteleme yok (sayaçları atlayan kısa yol kapatıldı)


class Body(BridgeBody):
    """Küçük pilot gövde. Kompakt sözlük: sabit token kümesi -> yerel indeks (bilinmeyen -> 0). Verimlilik içindir."""

    def __init__(self, vocab_ids, **kw):
        super().__init__(**kw)
        self.gom = nn.Embedding(len(vocab_ids) + 1, self.d)
        nn.init.normal_(self.gom.weight, std=0.02)
        remap = torch.zeros(64064, dtype=torch.long)
        remap[torch.tensor(sorted(vocab_ids))] = torch.arange(1, len(vocab_ids) + 1)
        self.register_buffer("remap", remap, persistent=True)

    def forward(self, ids, valid):
        e = self.gom(self.remap[ids]) * math.sqrt(self.d) * 0.5
        z = e
        key_bias = (1.0 - valid) * -1e4
        for blk in self.blocks:
            z = blk(z, self.co, self.si, key_bias, W=self.W)
        return self.out_norm(z), e


def _mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))


class IndentScan(nn.Module):
    """Z_D üzerinde iki öğrenilmiş ötelemeli sayaç (c: satır girintisi, p: önceki satır) + öteleme-eşdeğişimli fark okuması."""

    def __init__(self, d_in: int, D: int = D_CTR, shifts=SHIFTS):
        super().__init__()
        self.D = D
        self.shifts = tuple(shifts)
        self.act = nn.Linear(d_in, 3)       # koru / sıfırla / +1   (c)
        self.latch = nn.Linear(d_in, 1)     # p <- c
        self.gate = nn.Linear(d_in, 1)      # sayım kapısı
        self.shift = nn.Linear(d_in, len(self.shifts))
        with torch.no_grad():
            self.act.bias.copy_(torch.tensor([2.0, 0.0, 0.0]))
            self.latch.bias.fill_(-2.0)
            self.gate.bias.fill_(-2.0)
            self.shift.bias.copy_(torch.tensor([3.0 if x == 0 else 0.0 for x in self.shifts]))
        K = 2 * D - 1
        Md = torch.zeros(D * D, K)
        for i in range(D):
            for j in range(D):
                Md[i * D + j, i - j + D - 1] = 1.0           # Δ = p_idx − c_idx
        self.register_buffer("Mdiag", Md, persistent=False)
        Ss = torch.zeros(len(self.shifts), K, K)
        for si, s in enumerate(self.shifts):
            for k in range(K):
                if 0 <= k + s < K:
                    Ss[si, k, k + s] = 1.0
        self.register_buffer("Ss", Ss, persistent=False)
        R = torch.zeros(K, D)
        for k in range(K):
            v = k - (D - 1)
            R[k, max(0, min(D - 1, v))] = 1.0                 # v<=0 -> 0 (doğrultma), v>=D -> D-1
        self.register_buffer("Rect", R, persistent=False)

    def forward(self, f: torch.Tensor, aux: Optional[Dict] = None) -> torch.Tensor:
        B, T, _ = f.shape
        D = self.D
        a = torch.softmax(self.act(f).float(), -1)
        l = torch.sigmoid(self.latch(f).float())
        g = torch.sigmoid(self.gate(f).float())
        s = torch.softmax(self.shift(f).float(), -1)
        c = torch.zeros(B, D, device=f.device)
        c[:, 0] = 1.0
        p = c.clone()
        d0 = c.clone()
        cs, ps = [], []
        for t in range(T):
            p = l[:, t] * c + (1.0 - l[:, t]) * p
            sh = torch.cat([torch.zeros(B, 1, device=f.device), c[:, :-2], c[:, -2:].sum(-1, keepdim=True)], dim=1)
            c = a[:, t, 0:1] * c + a[:, t, 1:2] * d0 + a[:, t, 2:3] * sh
            cs.append(c)
            ps.append(p)
        C = torch.stack(cs, 1)
        P = torch.stack(ps, 1)
        O = (P.unsqueeze(-1) * C.unsqueeze(-2)).reshape(B, T, D * D)
        Dl = O @ self.Mdiag                                            # (B,T,2D-1)
        m = s[..., 0:1] * (Dl @ self.Ss[0])
        for si in range(1, len(self.shifts)):
            m = m + s[..., si:si + 1] * (Dl @ self.Ss[si])
        n = m @ self.Rect                                              # (B,T,D)
        q = g * n
        q = torch.cat([q[..., :1] + (1.0 - g), q[..., 1:]], -1)
        if aux is not None:
            aux["c"], aux["p"] = C, P
            aux["g"] = g                                               # sayım kapısı (V5.2b iterasyon 2 ara gözetimi için)
        return torch.log(q.clamp_min(1e-6))


class SoftStackTagger(nn.Module):
    """V4 CinarSoftStack denklemleri, token başına çıktı (NOOP/PUSH/POP/UPDATE_TOP)."""

    def __init__(self, d_in: int, d: int = 64, d_s: int = 32, K: int = 16):
        super().__init__()
        self.d, self.d_s, self.K = d, d_s, K
        self.inp = nn.Linear(d_in, d)
        self.ctrl = nn.GRUCell(d + 2 * d_s, d)
        self.act_head = _mlp(d + d + 2 * d_s, d, 4)
        self.push_net = nn.Sequential(nn.Linear(d + d + d_s, d), nn.SiLU(), nn.Linear(d, d_s), nn.LayerNorm(d_s))
        self.upd_net = nn.Sequential(nn.Linear(d + d + d_s, d), nn.SiLU(), nn.Linear(d, d_s), nn.LayerNorm(d_s))

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        B, T, _ = f.shape
        x = self.inp(f)
        h = torch.zeros(B, self.d, device=f.device)
        M = torch.zeros(B, self.K, self.d_s, device=f.device)
        outs = []
        for t in range(T):
            r0, r1 = M[:, 0], M[:, 1]
            h = self.ctrl(torch.cat([x[:, t], r0, r1], -1), h)
            a = torch.softmax(self.act_head(torch.cat([x[:, t], h, r0, r1], -1)), -1)
            v_push = self.push_net(torch.cat([x[:, t], h, r0], -1))
            v_upd = self.upd_net(torch.cat([x[:, t], h, r0], -1))
            push = torch.cat([v_push.unsqueeze(1), M[:, :-1]], 1)
            pop = torch.cat([M[:, 1:], torch.zeros(B, 1, self.d_s, device=f.device)], 1)
            upd = torch.cat([v_upd.unsqueeze(1), M[:, 1:]], 1)
            M = a[:, 0, None, None] * M + a[:, 1, None, None] * push + a[:, 2, None, None] * pop + a[:, 3, None, None] * upd
            outs.append(torch.cat([h, M[:, 0], M[:, 1]], -1))
        return torch.stack(outs, 1)


class P1Model(nn.Module):
    def __init__(self, variant: str, vocab_ids, d: int = 128, n: int = 3):
        super().__init__()
        self.variant = variant
        self.body = Body(vocab_ids, d=d, n=n, h=4, W=64, T_max=4096)
        self.e_norm = Norm(d)
        fin = 3 * d
        if variant == "softstack":
            self.stack = SoftStackTagger(fin)
            fin = fin + 64 + 2 * 32
        self.op_head = _mlp(fin, d, N_OPS)
        if variant in ("flat", "flat_cov", "softstack"):
            self.cnt_head = _mlp(fin, d, N_CNT)
        elif variant == "counter":
            self.scan = IndentScan(2 * d)
        elif variant == "counter_ctx":
            self.scan = IndentScan(3 * d)
        elif variant == "counter2":          # Ek 2
            self.scan = IndentScan(2 * d, shifts=SHIFTS_V2)
        elif variant == "counter2_ctx":      # Ek 2
            self.scan = IndentScan(3 * d, shifts=SHIFTS_V2)
        else:
            raise ValueError(variant)

    def forward(self, ids, valid, aux: Optional[Dict] = None):
        h, e = self.body(ids, valid)
        e = self.e_norm(e)
        e_prev = F.pad(e[:, :-1], (0, 0, 1, 0))
        f = torch.cat([h, e, e_prev], -1)
        if self.variant == "softstack":
            f = torch.cat([f, self.stack(f)], -1)
        op_lp = F.log_softmax(self.op_head(f).float(), -1)
        if self.variant in ("counter", "counter2"):
            cnt_lp = self.scan(torch.cat([e, e_prev], -1), aux)
        elif self.variant in ("counter_ctx", "counter2_ctx"):
            cnt_lp = self.scan(f, aux)
        else:
            cnt_lp = F.log_softmax(self.cnt_head(f).float(), -1)
        return op_lp, cnt_lp


class RulePrior:
    """Eğitimsiz ayrık referans (elle token kimlikleri) — yalnız sayım; öğrenme iddiası yok."""

    def __init__(self, tk):
        self.nl = set()
        for i in range(64064):
            try:
                if tk.tok.coz([i]).endswith("\n"):
                    self.nl.add(i)
            except Exception:
                pass
        self.else_ids = {int(tk.tok.kodla("else:")[0])}

    def counts(self, ids):
        out = []
        c = p = 0
        first = False
        for t in ids:
            t = int(t)
            v = 0
            if t in self.nl:
                p, c, first = c, 0, True
            elif t == UNIT_ID:
                c += 1
            elif first:
                v = max(0, p - c - (1 if t in self.else_ids else 0))
                first = False
            out.append(v)
        return out
