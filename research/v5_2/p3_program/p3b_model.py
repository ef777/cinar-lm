r"""P3b: 161M köprüsü + program belleği. ParserL = ParserB + döngü biti başı; BackEndL = BackEndB olay listesi -> program belleği ->
ProgramCore (P3a W_pc, donmuş) DUR'a kadar (uyarlamalı) -> son durumdan okuma. Çıkarımda oracle/etiket yok.

Okuma: son olaydan SONRAKİ konumlar (soru/cevap token'ları) programın son durumunu, önceki konumlar token-senkron izi okur.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from research.v5_2.p3_program.p3_core import ProgramCore
from research.v5_2.v52_model import MODULUS, NOP, NUM_BITS, NUM_OPS, R_MAX
from research.v5_2.v52b.v52b_model import ENDIF, BackEndB, ParserB, parse_loss52b
from research.v5_2.v52p_model import N_DEC

N_SLOTS = 64
S_CAP = 2048


class ParserL(ParserB):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.loop_head = nn.Linear(self.d, 2)

    def forward(self, feats, valid):
        a, lg = super().forward(feats, valid)
        lg["loop"] = self.loop_head(a.float())
        return a, lg


class BackEndL(BackEndB):
    def __init__(self, *args, w_pc: Optional[torch.Tensor] = None, **kw):
        super().__init__(*args, **kw)
        self.prog = None
        if self.core is not None:
            self.prog = ProgramCore(self.core, N=N_SLOTS, w_pc_init=w_pc if w_pc is not None else torch.zeros(NUM_OPS, 2, 4),
                                    param="walsh")
            self.prog.W_pc.requires_grad_(False)

    def packets(self, lg):
        P = super().packets(lg)
        P["loop"] = F.softmax(lg["loop"].float(), dim=-1) if "loop" in lg else None
        return P

    @torch.no_grad()
    def core_values(self, P, valid, train_ev=None, state=None, cnt=None):
        B, T = valid.shape
        dev = valid.device
        sel = P["op"][..., NOP] < 0.5
        if train_ev is not None:
            sel = sel | train_ev
        sel = (sel & (valid > 0)).cpu()
        cc = torch.zeros(B, T, dtype=torch.long) if cnt is None else (cnt.clamp_min(0) * (valid > 0).long()).cpu()
        rows, kinds = [], []
        for i in range(B):
            pos = torch.nonzero(sel[i] | (cc[i] > 0), as_tuple=False).flatten().tolist()
            r, kd = [], []
            for t in pos:
                k = int(cc[i, t])
                r += [t] * k
                kd += [1] * k
                if bool(sel[i, t]):
                    r.append(t)
                    kd.append(0)
            rows.append(r)
            kinds.append(kd)
        K = max(1, max(len(r) for r in rows))
        assert K <= N_SLOTS, f"program belleği taştı: {K} > {N_SLOTS}"
        idx = torch.zeros(B, K, dtype=torch.long)
        vc = torch.zeros(B, K)
        isend = torch.zeros(B, K)
        for i, (r, kd) in enumerate(zip(rows, kinds)):
            if r:
                idx[i, :len(r)] = torch.tensor(r)
                vc[i, :len(r)] = 1.0
                isend[i, :len(r)] = torch.tensor(kd, dtype=torch.float32)
        idx, vc, isend = idx.to(dev), vc.to(dev), isend.to(dev)
        Pc = {}
        for k in ("op", "dst", "src1", "src2"):
            v = P[k].float()
            Pc[k] = v.gather(1, idx.view(B, K, 1).expand(B, K, v.shape[-1]))
        v = P["imm"].float()
        Pc["imm"] = v.gather(1, idx.view(B, K, 1, 1).expand(B, K, v.shape[2], v.shape[3]))
        lpv = P.get("loop")
        if lpv is None:
            lpv = torch.zeros(B, T, 2, device=dev)
            lpv[..., 0] = 1.0
        Pc["loop"] = lpv.float().gather(1, idx.view(B, K, 1).expand(B, K, 2))
        e = isend.view(B, K, 1)
        op_e = torch.zeros(NUM_OPS, device=dev)
        op_e[ENDIF] = 1.0
        r0 = torch.zeros(R_MAX, device=dev)
        r0[0] = 1.0
        im0 = torch.zeros(NUM_BITS, 2, device=dev)
        im0[:, 0] = 1.0
        l0 = torch.tensor([1.0, 0.0], device=dev)
        Pc["op"] = e * op_e + (1 - e) * Pc["op"]
        for k in ("dst", "src1", "src2"):
            Pc[k] = e * r0 + (1 - e) * Pc[k]
        Pc["imm"] = e.unsqueeze(-1) * im0 + (1 - e.unsqueeze(-1)) * Pc["imm"]
        Pc["loop"] = e * l0 + (1 - e) * Pc["loop"]
        # (1) token-senkron iz (son olaydan önceki konumlar için; döngü YOK)
        st0 = self.core.init_state(B, dev)
        M0 = st0["M"].reshape(B, 1, R_MAX, NUM_BITS * 2).float()
        tr, _ = self.core.run({k: Pc[k] for k in ("op", "dst", "src1", "src2", "imm")}, vc, st0)
        full = torch.cat([M0, tr], dim=1)
        posr = torch.arange(T, device=dev)
        n_t = ((idx[:, None, :] <= posr[None, :, None]) & (vc[:, None, :] > 0)).sum(-1)
        st_t = full.gather(1, n_t.view(B, T, 1, 1).expand(B, T, R_MAX, NUM_BITS * 2))
        # (2) program belleği + PC: DUR'a kadar (uyarlamalı, en çok S_CAP iç adım)
        S1 = N_SLOTS + 1
        Mem = {}
        for k in ("op", "dst", "src1", "src2", "loop"):
            pad = torch.zeros(B, S1 - K, Pc[k].shape[-1], device=dev)
            if k == "op":
                pad[..., NOP] = 1.0
            elif k == "loop":
                pad[..., 0] = 1.0
            else:
                pad[..., 0] = 1.0
            Mem[k] = torch.cat([Pc[k], pad], 1)
        padi = torch.zeros(B, S1 - K, NUM_BITS, 2, device=dev)
        padi[..., 0] = 1.0
        Mem["imm"] = torch.cat([Pc["imm"], padi], 1)
        vslot = torch.cat([vc, torch.zeros(B, S1 - K, device=dev)], 1)
        o = self.prog(Mem, vslot, S_CAP, halt_every=32)
        Mf = o["M"].reshape(B, 1, R_MAX, NUM_BITS * 2).float()
        last = (idx * (vc > 0).long()).max(1).values                                  # son olayın konumu
        after = (posr[None, :] >= last[:, None]).float().view(B, T, 1, 1)
        st_t = after * Mf + (1 - after) * st_t
        bits = (P["q"].float().unsqueeze(-1) * st_t).sum(2)
        tbl = self.core.bit_table.reshape(MODULUS, NUM_BITS * 2)
        logp = bits.clamp_min(1e-6).log() @ tbl.t()
        halted = 1.0 - (o["p"] * (vslot * (1.0 - Mem["op"][..., NOP]))).sum(-1)
        return torch.softmax(logp, dim=-1), rows, {"halted": halted, "steps_run": o["steps_run"]}


def parse_loss_p3b(lg, b, ev_w: float = 10.0, digit_w: float = 1.0, aux_w: float = 1.0, loop_w: float = 1.0,
                   cnt_gate_w: float = 0.0):
    from research.v5_2.train_v52a import ce_safe
    l = parse_loss52b(lg, b, ev_w, digit_w, aux_w, cnt_gate_w)   # cnt_gate_w > 0: DESIGN_P3b Ek 2 (V5.2b it2 mekanizması)
    if "loop" in b and loop_w > 0:
        l = l + loop_w * ce_safe(lg["loop"], b["loop"])
    return l
