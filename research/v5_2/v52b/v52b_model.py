r"""ÇINAR V5.2b model: ParserB (= ParserP + IndentScan) ve BackEndB (VE-monoidi çekirdek + tek token'da çoklu ENDIF olay döngüsü).

Çıkarımda (etiketsiz) tüm adımlar tensör işlemleri; olay listesi modelin kendi kararlarından (p_NOP < 0,5 ve argmax sayım) kurulur.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from research.v5_2.p1_syntax.p1_models import SHIFTS_V2, IndentScan
from research.v5_2.v52_model import MODULUS, NOP, NUM_BITS, NUM_OPS, R_MAX
from research.v5_2.v52p_model import N_DEC, BackEndP, ParserP, evidence_gate, parse_loss52p
from research.v5.v5a_execution.oracle import OP2ID

ENDIF = OP2ID["ENDIF"]


class ParserB(ParserP):
    def __init__(self, *args, d_e: int = 128, **kw):
        super().__init__(*args, **kw)
        self.e_proj = nn.Linear(self.proj.in_features, d_e)
        self.scan = IndentScan(self.d + 2 * d_e, shifts=SHIFTS_V2)

    def forward(self, feats, valid):
        a, lg = super().forward(feats, valid)
        with torch.autocast(a.device.type, enabled=False):
            e = feats[0].float()
            e = e * torch.rsqrt(e.pow(2).mean(-1, keepdim=True) + 1e-6)
            ep = self.e_proj(e)
            ep_prev = F.pad(ep[:, :-1], (0, 0, 1, 0))
            aux: Dict = {}
            lg["cnt"] = self.scan(torch.cat([a.float(), ep, ep_prev], -1), aux)
            lg["_c"], lg["_p"], lg["_g"] = aux["c"], aux["p"], aux["g"]
        return a, lg


class BackEndB(BackEndP):
    def __init__(self, kind: str = "bridge", d: int = 256, d_lm: int = 832, hidden: int = 512, core_seed: int = 0,
                 core_sd: Optional[Dict[str, torch.Tensor]] = None, core_flags: Optional[Dict] = None,
                 stack_cap: int = 12, codec: str = "decimal"):
        super().__init__(kind, d=d, d_lm=d_lm, hidden=hidden, core_seed=core_seed, core_sd=core_sd, codec=codec)
        if self.core is not None:
            for k, v in (core_flags or {}).items():
                setattr(self.core, k, bool(v))
            self.core.cf_stack.stack_cap = stack_cap
            self.core.snap = False

    @torch.no_grad()
    def core_values(self, P: Dict[str, torch.Tensor], valid: torch.Tensor, train_ev: Optional[torch.Tensor] = None,
                    state: Optional[Dict] = None, cnt: Optional[torch.Tensor] = None):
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
        # ENDIF mikro-olayları: sabit paket (op=ENDIF; kullanılmayan alanlar 0 — çağrı kuralı)
        e = isend.view(B, K, 1)
        op_e = torch.zeros(NUM_OPS, device=dev)
        op_e[ENDIF] = 1.0
        r0 = torch.zeros(R_MAX, device=dev)
        r0[0] = 1.0
        im0 = torch.zeros(NUM_BITS, 2, device=dev)
        im0[:, 0] = 1.0
        Pc["op"] = e * op_e + (1 - e) * Pc["op"]
        for k in ("dst", "src1", "src2"):
            Pc[k] = e * r0 + (1 - e) * Pc[k]
        Pc["imm"] = e.unsqueeze(-1) * im0 + (1 - e.unsqueeze(-1)) * Pc["imm"]
        if state is None:
            state = self.core.init_state(B, dev)
        M0 = state["M"].reshape(B, 1, R_MAX, NUM_BITS * 2).float()
        tr, new_state = self.core.run(Pc, vc, state)
        full = torch.cat([M0, tr], dim=1)
        posr = torch.arange(T, device=dev)
        n_t = ((idx[:, None, :] <= posr[None, :, None]) & (vc[:, None, :] > 0)).sum(-1)
        st_t = full.gather(1, n_t.view(B, T, 1, 1).expand(B, T, R_MAX, NUM_BITS * 2))
        bits = (P["q"].float().unsqueeze(-1) * st_t).sum(2)
        tbl = self.core.bit_table.reshape(MODULUS, NUM_BITS * 2)
        logp = bits.clamp_min(1e-6).log() @ tbl.t()
        return torch.softmax(logp, dim=-1), rows, new_state

    def forward(self, a: torch.Tensor, lg: Dict[str, torch.Tensor], valid: torch.Tensor,
                train_ev: Optional[torch.Tensor] = None, oracle_P: Optional[Dict[str, torch.Tensor]] = None,
                state: Optional[Dict] = None, cnt: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict]:
        B, T, _ = a.shape
        aux: Dict = {}
        if self.core is not None:
            a_in = a.detach()
            P = oracle_P if oracle_P is not None else self.packets(lg)
            if cnt is None:
                cnt = lg["cnt"].argmax(-1) if "cnt" in lg else None      # modelin KENDİ sayımı (çıkarım)
            p_val, rows, new_state = self.core_values(P, valid, train_ev, state, cnt)
            aux.update({"p_val": p_val, "ev_rows": rows, "state": new_state})
            r_in = torch.cat([p_val @ self.dec_mat, a_in.float()], dim=-1)
        else:
            a_in = a
            P = None
            r_in = torch.cat([torch.zeros(B, T, N_DEC, device=a.device), a_in.float()], dim=-1)
        g_logit = self.gate(a_in.float()).squeeze(-1)
        inj = torch.sigmoid(g_logit).unsqueeze(-1) * self.r_out(F.silu(self.r_in(r_in)))
        aux["gate_logit"] = g_logit
        # P8a kanıt kapısı (çıkarım bayrağı `min_events`, varsayılan 0 = KAPALI → V5.2b davranışı birebir)
        inj = evidence_gate(self, inj, P if self.core is not None else None, valid, state, aux)
        return inj, aux


def parse_loss52b(lg: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor], ev_w: float = 10.0, digit_w: float = 1.0,
                  aux_w: float = 1.0, cnt_gate_w: float = 0.0) -> torch.Tensor:
    l = parse_loss52p(lg, b, ev_w, digit_w)
    cnt = b["cnt"]
    m = (cnt >= 0).float()
    w = m * (1.0 + (ev_w - 1.0) * (cnt > 0).float())
    lp = lg["cnt"].float().gather(-1, cnt.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    l = l + (-(lp * w)).sum() / w.sum().clamp_min(1.0)
    if cnt_gate_w > 0 and "_g" in lg:
        # İterasyon 2 (ön kayıt DESIGN_it2.md): sayım kapısı g, mevcut sayım etiketinden doğrudan gözetilir: g → [cnt > 0].
        # Yeni bilgi yok (hedef aynı `cnt` etiketinden); sayım-0 token'larında sıfırı kaydırmayla değil kapıyla üretmeyi seçtirir.
        g = lg["_g"].float().squeeze(-1).clamp(1e-6, 1.0 - 1e-6)
        tg = (cnt > 0).float()
        bce = -(tg * g.log() + (1.0 - tg) * (1.0 - g).log())
        l = l + cnt_gate_w * (bce * w).sum() / w.sum().clamp_min(1.0)
    if aux_w > 0:
        mc = (b["c_lab"] >= 0).float()
        if float(mc.sum()) > 0:
            lc = lg["_c"].clamp_min(1e-6).log().gather(-1, b["c_lab"].clamp_min(0).unsqueeze(-1)).squeeze(-1)
            lpp = lg["_p"].clamp_min(1e-6).log().gather(-1, b["p_lab"].clamp_min(0).unsqueeze(-1)).squeeze(-1)
            l = l + aux_w * (-((lc + lpp) * mc)).sum() / mc.sum()
    return l
