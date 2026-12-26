r"""V5.2a+ (ÖN KAYIT DIŞI geliştirme; ayrı ön kayıt: research/v5_2/DESIGN_v52a_plus.md) — üç yapısal düzeltme.

Teşhisler (yalnız DOĞRULAMA kümesi / kapsamlı mantık testleri):
  (1) Çekirdek: aritmetik 0..63 4096/4096 kusursuz; öğrenilmiş karşılaştırıcı W_cmp kusurlu (IF_EQ a==b 64/64 yanlış).
      -> train_core_v52.py ile YALNIZ W_cmp hedefli eğitim (core_v2_cmp_s*.pt).
  (2) Sayı okuma (parser imm başı): bağlama bağlı ve bileşimsel değil (ADDI içindeki 16..63 sabitleri %0, görülmemiş H %39).
      -> HornerReader: Z_64 üzerinde AFİN MONOİD taraması. Her token t için öğrenilmiş eylem dağılımı
         (başlat / devam / tut), rakam dağılımı d_t (0..9) ve mandal kapısı g_t:
             v_t = p_s * D_t  +  p_c * ((10 (x) v_{t-1}) * D_t)  +  p_h * v_{t-1}         (* = Z_64 evrişimi)
             L_t = g_t * v_t + (1 - g_t) * L_{t-1}
         x -> 10x + d (mod 64) afin dönüşümleri bir monoid oluşturur; sayı, rakam dönüşümlerinin bileşkesidir.
         Sabit (öğrenilmeyen) kısım YALNIZ taban-10 çarpımı ve Z_64 toplamasıdır (yapısal önsel, açıkça belgelenir);
         hangi token'ın rakam, sayının nerede başladığı/bittiği, hangi sayının komuta ait olduğu öğrenilir.
         Olay token'ının sabit paketi = L_t'nin bit marjinalleri (çekirdek 6-bit ikili giriş bekler).
  (3) Cevap yazımı (okuma katmanı): p_val (64) -> satır başına tablo; eğitimde hiç cevap olmamış H değerlerini yazamıyor
      (oracle paketle bile num_held gen %76, reg %95). -> Ondalık çıkış kodlayıcısı: p_val'den sabit 0/1 matrislerle
      onlar (0..6) ve birler (0..9) basamağı marjinalleri; okuma katmanı yalnız bunları + konumu görür (bileşimsel).
Çıkarımda harici Python / ayrıştırıcı / oracle YOK: tüm adımlar tensör işlemleri.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from research.v5_2.v52_model import (MODULUS, NUM_BITS, PACKET_T, BackEnd, Parser)

DIGIT_IDS = tuple(range(48, 58))          # '0'..'9' (DigitTokenizer: rakamlar tek token)
N_TENS, N_UNITS = 7, 10                    # 0..63 -> onlar 0..6, birler 0..9
N_DEC = N_TENS + N_UNITS


def _bit_matrix() -> torch.Tensor:
    return torch.tensor([[(x >> k) & 1 for k in range(NUM_BITS)] for x in range(MODULUS)], dtype=torch.float32)


def _dec_matrix() -> torch.Tensor:
    m = torch.zeros(MODULUS, N_DEC)
    for x in range(MODULUS):
        m[x, x // 10] = 1.0
        m[x, N_TENS + x % 10] = 1.0
    return m


class HornerReader(nn.Module):
    """Z_64 üzerinde afin-monoid sayı okuyucu + mandal. Durum: (v, L) iki 64-boyutlu dağılım (512 B, fp32)."""

    def __init__(self, d: int):
        super().__init__()
        self.act = nn.Linear(d, 3)       # 0: başlat (v=d), 1: devam (v=10v+d), 2: tut (v=v)
        self.dig = nn.Linear(d, 10)
        self.latch = nn.Linear(d, 1)
        with torch.no_grad():
            self.act.bias.copy_(torch.tensor([0.0, 0.0, 2.0]))
            self.latch.bias.fill_(-2.0)
        m10 = torch.zeros(MODULUS, MODULUS)
        for x in range(MODULUS):
            m10[x, (10 * x) % MODULUS] = 1.0
        self.register_buffer("m10", m10, persistent=False)
        idx = torch.tensor([[(y - dd) % MODULUS for dd in range(10)] for y in range(MODULUS)], dtype=torch.long)
        self.register_buffer("conv_idx", idx.flatten(), persistent=False)

    def init_state(self, B: int, device) -> Dict[str, torch.Tensor]:
        v = torch.zeros(B, MODULUS, device=device)
        v[:, 0] = 1.0
        return {"v": v, "L": v.clone()}

    def forward(self, a: torch.Tensor, state: Optional[Dict[str, torch.Tensor]] = None
                ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        B, T, _ = a.shape
        with torch.autocast(a.device.type, enabled=False):
            a = a.float()
            pa = F.softmax(self.act(a), dim=-1)
            dl = self.dig(a)
            pd = F.softmax(dl, dim=-1)
            g = torch.sigmoid(self.latch(a))
            Dpad = F.pad(pd, (0, MODULUS - 10))
            st = state if state is not None else self.init_state(B, a.device)
            v, L = st["v"], st["L"]
            outs = []
            for t in range(T):
                u = v @ self.m10                                                     # 10*v (mod 64)
                conv = (u.index_select(1, self.conv_idx).view(B, MODULUS, 10) * pd[:, t, None, :]).sum(-1)
                v = pa[:, t, 0:1] * Dpad[:, t] + pa[:, t, 1:2] * conv + pa[:, t, 2:3] * v
                L = g[:, t] * v + (1.0 - g[:, t]) * L
                outs.append(L)
            Ls = torch.stack(outs, dim=1)
        return Ls, dl, {"v": v, "L": L}


class ParserP(Parser):
    """Parser + HornerReader (sayı okuma parse kaybıyla, parser'a akan gradyanla eğitilir)."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.reader = HornerReader(self.d)

    def forward(self, feats, valid, extra=None):
        a, lg = super().forward(feats, valid, extra=extra)
        L, dl, _ = self.reader(a)
        lg["imm_L"] = L
        lg["digit"] = dl
        return a, lg

    # -- akış (P9): halka tamponu + Horner durumu (v, L: 2 x 64 fp32 = 512 B) parçalar arasında taşınır ----------------
    def init_stream(self, B: int, device, dtype=torch.float32) -> Dict:
        c = super().init_stream(B, device, dtype=dtype)
        c["reader"] = self.reader.init_state(B, device)
        return c

    def stream(self, feats, cache: Dict, extra=None):
        a, lg = super().stream(feats, cache, extra=extra)
        L, dl, st = self.reader(a, cache.get("reader"))
        cache["reader"] = st
        lg["imm_L"] = L
        lg["digit"] = dl
        return a, lg


class BackEndP(BackEnd):
    """BackEnd + (i) Horner sabitleri, (ii) ondalık çıkış kodlayıcısı, (iii) isteğe bağlı core_v2 ağırlıkları."""

    def __init__(self, kind: str = "bridge", d: int = 256, d_lm: int = 832, hidden: int = 512, core_seed: int = 0,
                 core_sd: Optional[Dict[str, torch.Tensor]] = None, codec: str = "decimal"):
        super().__init__(kind, d=d, d_lm=d_lm, hidden=hidden, core_seed=core_seed)
        self.codec = codec
        if core_sd is not None and self.core is not None and kind == "bridge":
            self.core.load_state_dict(core_sd)
            for p in self.core.parameters():
                p.requires_grad_(False)
        self.register_buffer("bit_mat", _bit_matrix(), persistent=False)
        self.register_buffer("dec_mat", _dec_matrix(), persistent=False)
        if codec == "decimal":
            self.r_in = nn.Linear(N_DEC + d, hidden)

    def imm_from_L(self, L: torch.Tensor) -> torch.Tensor:
        p1 = (L.float() @ self.bit_mat).clamp(0.0, 1.0)
        return torch.stack([1.0 - p1, p1], dim=-1)

    def packets(self, lg: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        P = {k: F.softmax(PACKET_T * lg[k].float(), dim=-1) for k in ("op", "dst", "src1", "src2", "q")}
        P["imm"] = self.imm_from_L(lg["imm_L"].detach())
        return P

    def forward(self, a: torch.Tensor, lg: Dict[str, torch.Tensor], valid: torch.Tensor,
                train_ev: Optional[torch.Tensor] = None, oracle_P: Optional[Dict[str, torch.Tensor]] = None,
                state: Optional[Dict] = None) -> Tuple[torch.Tensor, Dict]:
        B, T, _ = a.shape
        aux: Dict = {}
        nf = N_DEC if self.codec == "decimal" else MODULUS
        if self.core is not None:
            a_in = a.detach()
            P = oracle_P if oracle_P is not None else self.packets(lg)
            p_val, rows, new_state = self.core_values(P, valid, train_ev, state)
            aux.update({"p_val": p_val, "ev_rows": rows, "state": new_state})
            feat = p_val @ self.dec_mat if self.codec == "decimal" else p_val
            r_in = torch.cat([feat, a_in.float()], dim=-1)
        else:
            a_in = a
            r_in = torch.cat([torch.zeros(B, T, nf, device=a.device), a_in.float()], dim=-1)
        g_logit = self.gate(a_in.float()).squeeze(-1)
        inj = torch.sigmoid(g_logit).unsqueeze(-1) * self.r_out(F.silu(self.r_in(r_in)))
        aux["gate_logit"] = g_logit
        inj = evidence_gate(self, inj, P if self.core is not None else None, valid, state, aux)
        return inj, aux


def evidence_gate(be, inj, P, valid, state, aux):
    """P8a kanıt kapısı (çıkarım bayrağı, varsayılan KAPALI): t konumunda, <= t konumlarında işlemciye giden olay (komut) sayısı
    `min_events`'ten azsa enjeksiyon sıfırlanır. Nedensel; akışta durum = 1 sayaç (state['n_ev'])."""
    k = getattr(be, "min_events", 0)
    if k <= 0 or P is None:
        return inj
    from research.v5_2.v52_model import NOP
    ev = ((P["op"][..., NOP] < 0.5) & (valid > 0)).float()
    base = state.get("n_ev") if (state is not None and "n_ev" in state) else torch.zeros(ev.shape[0], device=ev.device)
    n_t = base.view(-1, 1) + ev.cumsum(1)
    if "state" in aux and aux["state"] is not None:
        aux["state"]["n_ev"] = n_t[:, -1]
    aux["n_events"] = n_t
    return inj * (n_t >= k).unsqueeze(-1).to(inj.dtype)


def parse_loss52p(lg: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor], ev_w: float = 10.0,
                  digit_w: float = 1.0) -> torch.Tensor:
    """V5.2a parse kaybı (op/dst/src1/src2/q aynı) + Horner sabit NLL (yalnız SET/ADDI olaylarında) + rakam yardımcı CE."""
    from research.v5_2.train_v52a import ce_safe
    from research.v5_2.v52_model import NOP, NUM_OPS
    w_op = torch.full((NUM_OPS,), float(ev_w), device=lg["op"].device)
    w_op[NOP] = 1.0
    l = (ce_safe(lg["op"], b["op"], weight=w_op) + ce_safe(lg["dst"], b["dst"]) + ce_safe(lg["src1"], b["src1"])
         + ce_safe(lg["src2"], b["src2"]) + ce_safe(lg["q"], b["q_pos"]))
    m = (b["imm_bits"][..., 0] != -100).float()
    if float(m.sum()) > 0:
        pL = lg["imm_L"].float().gather(-1, b["imm"].clamp(0, MODULUS - 1).unsqueeze(-1)).squeeze(-1)
        l = l + (-(pL.clamp_min(1e-6).log()) * m).sum() / m.sum()
    ids = b["ids"]
    is_dig = (ids >= DIGIT_IDS[0]) & (ids <= DIGIT_IDS[-1])
    dlab = torch.where(is_dig, ids - DIGIT_IDS[0], torch.full_like(ids, -100))
    return l + digit_w * ce_safe(lg["digit"], dlab)
