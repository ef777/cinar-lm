r"""ÇINAR V5.2a — 161M `CinarV5LM` + V5-G köprüsü (donmuş V5-A işlemci) TEK modelde.

ÇIKARIM ARAYÜZÜ (etiketsiz, harici araç yok):
  token id'leri
    -> 161M LM özellikleri (gömme + 12 blok + düşünme çıkışı; `lm_features`, CinarV5LM.forward'ın birebir kopyası)
    -> Parser: katman karışımı + 2 SWA bloğu (W=64) -> token başına paket olasılıkları (op/dst/src1/src2/imm/q)
    -> olay seçimi: YALNIZ modelin kendi kararı p_NOP < 0,5
    -> donmuş `CinarTensorAutomatonCPU` (2.813 p, 512 B durum) seçilen token'larda adım atar
    -> konum başına NEDENSEL durum (t konumunda yalnız <= t olayları) -> q ile yazmaç seçimi -> 64 değerli dağılım
    -> okuma MLP'si + öğrenilen kapı -> LM'nin son gizli durumuna eklenir -> LM'nin kendi çıkış başı (cevap token'ları)
EĞİTİMDE EK (çıkarımda YOK): olay konumu/op/yazmaç/sabit/q etiketleri (parse kaybı), cevap token CE'si, kapı hedefleri.
Çekirdek her zaman `no_grad` altında koşar: hiçbir kayıp donmuş çekirdekten parser'a geri yayılmaz (V5-G reçetesi).
"""
from __future__ import annotations

import math
import os
import sys
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TOK_DIR = r"E:\code\turkce_llm\tok"
for _p in (REPO_DIR, TOK_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from katmanlar import KademeliDikkatBlok, Norm, rope_uygula  # noqa: E402
from sinav_v24_kesin import CinarV24HafizaBlok  # noqa: E402
from research.v5.v5f_lm.cinar_v5_lm import AdaptiveLatentRefiner, CinarV5LM  # noqa: E402
from research.v5.v5g_bridge.bridge import (  # noqa: E402
    CPU_CORE, MODULUS, NOP, NUM_BITS, NUM_OPS, R_MAX, SwaBlock, TokenSyncCPU,
)

from research.v5.v5a_execution.oracle import OP2ID as OP2ID_CORE  # noqa: E402

LM_CKPT_161M = r"E:\cinar_cikti\v5\cinar_160m_v5.pt"
LM_SHA256_161M = "006c9d0384b45fcb4e1a44bf00ff61359883496f6499f22983348df55e690938"
OUT_W_161M = r"E:\cinar_cikti\v5_2"
RES_ROOT_161M = os.path.join(REPO_DIR, "results", "v5_2")
# V6-B (K5, research/v6/DESIGN.md): aynı köprü kodu başka bir donmuş gövdeyle. Ortam değişkenleri YOKSA V5.2 varsayılanı birebir
# aynıdır. CINAR_LM_CKPT verilirse SHA ile birlikte AYRI ağırlık ve sonuç klasörü zorunludur (161M çıktılarının üzerine yazılmaz).
LM_CKPT = os.environ.get("CINAR_LM_CKPT", LM_CKPT_161M)
LM_SHA256 = os.environ.get("CINAR_LM_SHA256", LM_SHA256_161M)
OUT_W = os.environ.get("CINAR_OUT_W", OUT_W_161M)
RES_ROOT = os.environ.get("CINAR_RES_ROOT", RES_ROOT_161M)
if os.path.abspath(LM_CKPT) != os.path.abspath(LM_CKPT_161M):
    if "CINAR_LM_SHA256" not in os.environ:
        raise RuntimeError("CINAR_LM_CKPT verildi ama CINAR_LM_SHA256 yok")
    if os.path.abspath(OUT_W) == os.path.abspath(OUT_W_161M) or os.path.abspath(RES_ROOT) == os.path.abspath(RES_ROOT_161M):
        raise RuntimeError("başka gövdeyle CINAR_OUT_W ve CINAR_RES_ROOT ayrı klasör olmalı (161M çıktıları korunur)")
N_CORE_TENSORS = 9   # V5-A çekirdeğinden yüklenmesi gereken tensör sayısı (load_core dönüşü)
PACKET_T = 6.0       # paket softmax sıcaklığı (V5-G v4c eğitim sonu fe_t=6)


# ---------------------------------------------------------------------------
# 1. LM özellikleri (CinarV5LM.forward'ın birebir kopyası + ara çıkışlar)
# ---------------------------------------------------------------------------

def lm_features(M: CinarV5LM, x: torch.Tensor, k_think: Optional[int] = None,
                adaptive_think: bool = False) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Döner: (son gizli z, [gömme, blok_0..blok_{n-1}, düşünme çıkışı]). `M.cik(M.s(z)) == M.forward(x)` (test edilir)."""
    L = x.shape[1]
    z = M.gom(x) * math.sqrt(M.d) * 0.5
    feats = [z]
    for idx, blk in enumerate(M.b):
        if isinstance(blk, CinarV24HafizaBlok):
            z = blk(z)
        elif M.backbone == "transformer":
            z = blk(z, M.co[:L], M.si[:L], w_dinamik=0, tumu_ayni=True)
        else:
            z = blk(z, M.co[:L], M.si[:L], w_dinamik=M.w_pencere, tumu_ayni=True)
        if M.monoid_slot is not None and idx == M.v4_monoid_layer:
            z = M.monoid_slot(z)
        if M.v5_exec is not None and idx == M.v5_exec_layer:
            z = M.v5_exec(z)
        if M.soft_stack is not None and idx == M.v4_stack_layer:
            z = M.soft_stack(z)
        if M.v5_router is not None and idx == M.v5_router_layer:
            z, _ = M.v5_router(z)
        feats.append(z)
    if M.latent_refiner is not None:
        if isinstance(M.latent_refiner, AdaptiveLatentRefiner):
            z = M.latent_refiner(z, k_steps=k_think, adaptive=adaptive_think)
        else:
            z = M.latent_refiner(z, k_steps=k_think)
    feats.append(z)
    return z, feats


@torch.no_grad()
def lm_stream_features(M: CinarV5LM, x_chunk: torch.Tensor, cache: Dict, k_think: Optional[int] = None,
                       adaptive_think: bool = False) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """`CinarV5LM.stream_forward` ile aynı döngü (halka tamponlu SWA), tüm konumların özelliklerini döndürür."""
    pos_start = cache["pos"]
    z = M.gom(x_chunk) * math.sqrt(M.d) * 0.5
    feats = [z]
    for idx, blk in enumerate(M.b):
        if isinstance(blk, CinarV24HafizaBlok):
            z = blk(z)
        else:
            z = M._swa_stream_chunk(blk, z, cache["swa"][idx], pos_start)
        if M.monoid_slot is not None and idx == M.v4_monoid_layer:
            z = M.monoid_slot(z)
        if M.v5_exec is not None and idx == M.v5_exec_layer:
            z, cache["v5_exec_state"] = M.v5_exec.step_chunk(z, cache["v5_exec_state"])
        if M.soft_stack is not None and idx == M.v4_stack_layer:
            z = M.soft_stack(z)
        if M.v5_router is not None and idx == M.v5_router_layer:
            z, cache["v5_router_state"] = M.v5_router(z, cache["v5_router_state"])
        feats.append(z)
    if M.latent_refiner is not None:
        if isinstance(M.latent_refiner, AdaptiveLatentRefiner):
            z = M.latent_refiner(z, k_steps=k_think, adaptive=adaptive_think)
        else:
            z = M.latent_refiner(z, k_steps=k_think)
    feats.append(z)
    cache["pos"] = pos_start + x_chunk.shape[1]
    return z, feats


# ---------------------------------------------------------------------------
# 2. Parser: katman karışımı + SWA adaptörü + token başına paket başları
# ---------------------------------------------------------------------------

def _rope_table(pos_start: int, length: int, dh: int, device) -> Tuple[torch.Tensor, torch.Tensor]:
    pos = torch.arange(pos_start, pos_start + length, device=device, dtype=torch.float32)
    ang = torch.outer(pos, 10000.0 ** (-torch.arange(0, dh, 2, device=device, dtype=torch.float32) / dh))
    return ang.cos(), ang.sin()


class PosHeads(nn.Module):
    """V5-G PacketHeads ile aynı; tek fark: q (sorgulanan yazmaç) her konumda üretilir (nedensel okuma için)."""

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
            self.op.bias[NOP] = 3.0

    def forward(self, h: torch.Tensor) -> Dict[str, torch.Tensor]:
        B, T, _ = h.shape
        return {"op": self.op(h), "dst": self.dst(h), "src1": self.s1(h), "src2": self.s2(h),
                "imm": self.imm(h).view(B, T, NUM_BITS, 2), "q": self.q(h)}


class Parser(nn.Module):
    def __init__(self, d_lm: int = 832, n_feats: int = 14, d: int = 256, n: int = 2, h: int = 4, W: int = 64):
        super().__init__()
        self.d, self.h, self.W, self.n_feats = d, h, W, n_feats
        self.mix_w = nn.Parameter(torch.zeros(n_feats))
        self.proj = nn.Linear(d_lm, d)
        self.blocks = nn.ModuleList([SwaBlock(d, h) for _ in range(n)])
        self.out_norm = Norm(d)
        self.heads = PosHeads(d)

    def mix(self, feats: List[torch.Tensor]) -> torch.Tensor:
        assert len(feats) == self.n_feats, (len(feats), self.n_feats)
        w = torch.softmax(self.mix_w, dim=0)
        x = None
        for i, f in enumerate(feats):
            f = f.float()
            f = f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + 1e-6)   # katman başına ölçek eşitleme
            x = w[i] * f if x is None else x + w[i] * f
        return self.proj(x)

    def forward(self, feats: List[torch.Tensor], valid: torch.Tensor, extra: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        a = self.mix(feats)
        if extra is not None:      # P8b Ek 2: ek girdi kanalı (ad göstergesi); None iken eski davranış birebir
            a = a + extra.to(a.dtype)
        T = a.shape[1]
        co, si = _rope_table(0, T, self.d // self.h, a.device)
        key_bias = (1.0 - valid) * -1e4
        for blk in self.blocks:
            a = blk(a, co, si, key_bias, W=self.W)
        a = self.out_norm(a)
        return a, self.heads(a)

    # -- akış (halka tamponu, sabit bellek) --------------------------------------------------
    def init_stream(self, B: int, device, dtype=torch.float32) -> Dict:
        dh = self.d // self.h
        return {"pos": 0, "kv": [{"k": torch.zeros(B, self.h, self.W, dh, device=device, dtype=dtype),
                                  "v": torch.zeros(B, self.h, self.W, dh, device=device, dtype=dtype),
                                  "filled": 0} for _ in self.blocks]}

    def _blk_stream(self, blk: SwaBlock, x: torch.Tensor, ce: Dict, pos_start: int) -> torch.Tensor:
        B, C, d = x.shape
        co, si = _rope_table(pos_start, C, blk.dh, x.device)
        q, k, v = blk.qkv(blk.n1(x)).view(B, C, 3, blk.h, blk.dh).permute(2, 0, 3, 1, 4)
        q = rope_uygula(blk.qn(q), co, si)
        k = rope_uygula(blk.kn(k), co, si)
        filled = ce["filled"]
        if filled > 0:
            k_all = torch.cat([ce["k"][:, :, :filled].to(k.dtype), k], dim=2)
            v_all = torch.cat([ce["v"][:, :, :filled].to(v.dtype), v], dim=2)
        else:
            k_all, v_all = k, v
        L_k = k_all.shape[2]
        keep = min(self.W, L_k)
        ce["k"][:, :, :keep].copy_(k_all[:, :, -keep:])
        ce["v"][:, :, :keep].copy_(v_all[:, :, -keep:])
        ce["filled"] = keep
        qi = torch.arange(filled, filled + C, device=x.device)[:, None]
        kj = torch.arange(L_k, device=x.device)[None, :]
        diff = qi - kj
        band = torch.where((diff >= 0) & (diff < self.W), 0.0, -1e4)
        sc = (q.float() @ k_all.float().transpose(-1, -2)) * (blk.dh ** -0.5) + band[None, None]
        att = (sc.softmax(-1).to(v_all.dtype) @ v_all).transpose(1, 2).reshape(B, C, d)
        x = x + blk.o(att)
        g, u = blk.w13(blk.n2(x)).chunk(2, dim=-1)
        return x + blk.w2(F.silu(g) * u)

    def stream(self, feats: List[torch.Tensor], cache: Dict, extra: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        a = self.mix(feats)
        if extra is not None:
            a = a + extra.to(a.dtype)
        for blk, ce in zip(self.blocks, cache["kv"]):
            a = self._blk_stream(blk, a, ce, cache["pos"])
        cache["pos"] += a.shape[1]
        a = self.out_norm(a)
        return a, self.heads(a)


# ---------------------------------------------------------------------------
# 3. Durumlu donmuş çekirdek (V5-G TokenSyncCPU döngüsünün durum giriş/çıkışlı kopyası)
# ---------------------------------------------------------------------------

class StatefulCore(TokenSyncCPU):
    """Aynı parametre adları ve aynı matematik; ek olarak: başlangıç durumu alır, her olaydan sonraki durumu döndürür."""

    def init_state(self, B: int, device) -> Dict[str, torch.Tensor]:
        M = torch.zeros(B, R_MAX, NUM_BITS, 2, device=device)
        M[..., 0] = 1.0
        return {"M": M, "cf": self.cf_stack.init_state(B, device)}

    @torch.no_grad()
    def run(self, P: Dict[str, torch.Tensor], valid: torch.Tensor,
            state: Optional[Dict[str, torch.Tensor]] = None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """P: (B,K,...) sıkıştırılmış olay paketleri. Döner: iz (B,K,R,12) = her olaydan SONRAKİ yazmaç bitleri, son durum."""
        p_op, p_dst, p_s1, p_s2, p_im = P["op"], P["dst"], P["src1"], P["src2"], P["imm"]
        B, T, _ = p_op.shape
        R = p_dst.shape[-1]
        dev = p_op.device
        it = self.inv_t
        nc, nm = self.n_carry, self.n_cmp
        act = (1.0 - p_op[..., NOP]) * valid
        if self.st_gate:
            act = (act > 0.5).float()
        W_f_all = torch.matmul(p_op, self.W_fwd.reshape(NUM_OPS, -1)).view(B, T, 2 + nc, 4 * nc)
        p_cmp = p_op
        if getattr(self, "tie_cmp", False):
            # V5.2b/P2 keşif: ortak karşılaştırma monoidi — IF_EQ, IF_GT'nin karşılaştırıcı tablosunu paylaşır (itme tabloları ayrı)
            gt, eq = OP2ID_CORE["IF_GT"], OP2ID_CORE["IF_EQ"]
            p_cmp = p_op.clone()
            p_cmp[..., gt] = p_op[..., gt] + p_op[..., eq]
            p_cmp[..., eq] = 0.0
        W_c_all = torch.matmul(p_cmp, self.W_cmp.reshape(NUM_OPS, -1)).view(B, T, nm, 4 * nm)
        sel_all = torch.sigmoid(it * torch.matmul(p_op, self.sel_imm))
        wg_all = torch.sigmoid(it * torch.matmul(p_op, self.write_logits))
        W_act_all = torch.matmul(p_op, self.cf_stack.W_act.reshape(NUM_OPS, -1)).view(B, T, 4, 4)
        W_push_all = torch.matmul(p_op, self.cf_stack.W_push.reshape(NUM_OPS, -1)).view(B, T, 4, nm * 4)
        W_upd_all = torch.matmul(p_op, self.cf_stack.W_upd.reshape(NUM_OPS, -1)).view(B, T, 4, 4)
        if state is None:
            state = self.init_state(B, dev)
        M, cf = state["M"].float(), state["cf"].float()
        root = torch.zeros(B, 1, 4, device=dev)
        root[:, :, 0] = 1.0
        trace = []
        cmps = [] if getattr(self, "record_cmp", False) else None    # P2: karşılaştırıcı son durumu (eğitim gözetimi için)
        for t in range(T):
            a_t = act[:, t].view(B, 1, 1)
            M_flat = M.reshape(B, R, NUM_BITS * 2)
            a_b = torch.bmm(p_s1[:, t:t + 1], M_flat).view(B, NUM_BITS, 2)
            b_b = torch.bmm(p_s2[:, t:t + 1], M_flat).view(B, NUM_BITS, 2)
            old_dst = torch.bmm(p_dst[:, t:t + 1], M_flat).view(B, NUM_BITS, 2)
            W_c = W_c_all[:, t]
            cmp_s = torch.zeros(B, nm, device=dev)
            cmp_s[:, 0] = 1.0
            # V5.2b/P2 keşif: MSB->LSB karşılaştırma (ilk farklı bit karar verir; GT/LT soğurucu olabilir). Varsayılan LSB->MSB.
            k_order = range(NUM_BITS - 1, -1, -1) if getattr(self, "cmp_msb_first", False) else range(NUM_BITS)
            for k in k_order:
                q_k = (a_b[:, k, :, None, None] * b_b[:, k, None, :, None] * cmp_s[:, None, None, :]).reshape(B, 4 * nm, 1)
                cmp_s = F.softmax(it * torch.bmm(W_c, q_k).squeeze(-1), dim=-1)
            if cmps is not None:
                cmps.append(cmp_s)
            top = cf[:, 0, :]
            if getattr(self, "product_exec", False):
                # V5.2b-çekirdek (keşif): VE-monoidi yığın — etkinlik = tüm çerçevelerin öğrenilmiş yerel kapılarının çarpımı
                exec_g = torch.sigmoid(it * self.cf_stack.exec_head(cf)).prod(dim=1)
            else:
                exec_g = torch.sigmoid(it * self.cf_stack.exec_head(top))
            # V5.2b-çekirdek (keşif) "yerel çerçeveler": eylem ve itilen ilk durum ebeveyni OKUMAZ (kök vektörüyle hesaplanır);
            # iç içelik yalnız VE-monoidi çarpımından gelir. Güncelleme (ELSE çevirmesi) çerçevenin kendi durumuna bağlı kalır.
            ctx = root[:, 0, :] if getattr(self, "local_frames", False) else top
            ct = (cmp_s[:, :, None] * ctx[:, None, :]).reshape(B, -1, 1)
            top_col = top.unsqueeze(-1)
            act_p = F.softmax(it * torch.bmm(W_act_all[:, t], ctx.unsqueeze(-1)).squeeze(-1), dim=-1)
            vp = F.softmax(it * torch.bmm(W_push_all[:, t], ct).squeeze(-1), dim=-1).unsqueeze(1)
            vu = F.softmax(it * torch.bmm(W_upd_all[:, t], top_col).squeeze(-1), dim=-1).unsqueeze(1)
            cf_new = (act_p[:, 0].view(B, 1, 1) * cf
                      + act_p[:, 1].view(B, 1, 1) * torch.cat([vp, cf[:, :-1]], dim=1)
                      + act_p[:, 2].view(B, 1, 1) * torch.cat([cf[:, 1:], root], dim=1)
                      + act_p[:, 3].view(B, 1, 1) * torch.cat([vu, cf[:, 1:]], dim=1))
            cf = a_t * cf_new + (1.0 - a_t) * cf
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
            w_d = (exec_g * wg_all[:, t, 0:1]).unsqueeze(-1) * a_t
            w_s = (exec_g * wg_all[:, t, 1:2]).unsqueeze(-1) * a_t
            g_dst = p_dst[:, t].view(B, R, 1, 1) * w_d.unsqueeze(1)
            g_s1 = p_s1[:, t].view(B, R, 1, 1) * w_s.unsqueeze(1)
            same = (p_dst[:, t] * p_s1[:, t]).sum(-1).view(B, 1, 1, 1)
            g_s1 = g_s1 * (1.0 - same)
            M = (1.0 - g_dst) * M + g_dst * new_bits.unsqueeze(1)
            M = (1.0 - g_s1) * M + g_s1 * old_dst.unsqueeze(1)
            if getattr(self, "snap", False):
                # V5.2a+ (ön kayıt dışı): simpleks köşe yansıtması — her olaydan sonra bit ve yığın durumları en yakın köşeye
                M = F.one_hot(M.argmax(-1), 2).float()
                cf = F.one_hot(cf.argmax(-1), cf.shape[-1]).float()
            trace.append(M.reshape(B, R, NUM_BITS * 2))
        tr = torch.stack(trace, dim=1) if trace else torch.zeros(B, 0, R, NUM_BITS * 2, device=dev)
        if cmps is not None:
            return tr, {"M": M, "cf": cf, "cmp": torch.stack(cmps, dim=1)}
        return tr, {"M": M, "cf": cf}


# ---------------------------------------------------------------------------
# 4. Arka uç: olay seçimi + çekirdek + nedensel okuma + kapılı enjeksiyon
# ---------------------------------------------------------------------------

def packets_from_logits(lg: Dict[str, torch.Tensor], hard: bool = False) -> Dict[str, torch.Tensor]:
    if hard:
        return {k: F.one_hot(v.argmax(-1), v.shape[-1]).float() for k, v in lg.items()}
    return {k: F.softmax(PACKET_T * v.float(), dim=-1) for k, v in lg.items()}


def oracle_packets52(b: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Etiketlerden tek-sıcak paketler (YALNIZ tavan ölçümü). q: sorgulanan yazmaç, tüm konumlarda."""
    oh = lambda x, n: F.one_hot(x.clamp_min(0), n).float()  # noqa: E731
    imm_bits = torch.stack([(b["imm"] >> k) & 1 for k in range(NUM_BITS)], dim=-1)
    B, T = b["ids"].shape
    q = oh(b["query"], R_MAX)[:, None, :].expand(B, T, R_MAX)
    return {"op": oh(b["op"], NUM_OPS), "dst": oh(b["dst"], R_MAX), "src1": oh(b["src1"], R_MAX),
            "src2": oh(b["src2"], R_MAX), "imm": oh(imm_bits, 2), "q": q}


class BackEnd(nn.Module):
    """kind: 'bridge' (eğitilmiş V5-A çekirdeği), 'randproc' (rastgele başlatılmış donmuş çekirdek), 'noproc' (çekirdek yok)."""

    def __init__(self, kind: str = "bridge", d: int = 256, d_lm: int = 832, hidden: int = 512,
                 core_path: str = CPU_CORE, core_seed: int = 0):
        super().__init__()
        assert kind in ("bridge", "randproc", "noproc"), kind
        self.kind = kind
        if kind == "noproc":
            self.core = None
        else:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(10_007 + core_seed)
                core = StatefulCore()
            if kind == "bridge":
                n = core.load_core(core_path)
                assert n == N_CORE_TENSORS, f"V5-A çekirdeği eksik yüklendi: {n}"
            core.st_gate = False
            for p in core.parameters():
                p.requires_grad_(False)
            self.core = core
        self.r_in = nn.Linear(MODULUS + d, hidden)
        self.r_out = nn.Linear(hidden, d_lm)
        nn.init.zeros_(self.r_out.weight)
        nn.init.zeros_(self.r_out.bias)
        self.gate = nn.Linear(d, 1)
        with torch.no_grad():
            self.gate.bias.fill_(-4.0)
        self.hard = False

    @torch.no_grad()
    def core_values(self, P: Dict[str, torch.Tensor], valid: torch.Tensor, train_ev: Optional[torch.Tensor] = None,
                    state: Optional[Dict] = None) -> Tuple[torch.Tensor, List[List[int]], Dict]:
        """Döner: p_val (B,T,64) — t konumunda, YALNIZ <= t olaylarından sonra sorgulanan yazmacın değer dağılımı."""
        B, T = valid.shape
        dev = valid.device
        sel = P["op"][..., NOP] < 0.5
        if train_ev is not None:
            sel = sel | train_ev   # yalnız eğitim: etiketli olay konumları da işlemciden geçer
        sel = (sel & (valid > 0)).cpu()
        rows = [torch.nonzero(r, as_tuple=False).flatten().tolist() for r in sel]
        K = max(1, max(len(r) for r in rows))
        idx = torch.zeros(B, K, dtype=torch.long)
        vc = torch.zeros(B, K)
        for i, r in enumerate(rows):
            if r:
                idx[i, : len(r)] = torch.tensor(r)
                vc[i, : len(r)] = 1.0
        idx, vc = idx.to(dev), vc.to(dev)
        Pc = {}
        for k in ("op", "dst", "src1", "src2"):
            v = P[k]
            Pc[k] = v.gather(1, idx.view(B, K, 1).expand(B, K, v.shape[-1]))
        v = P["imm"]
        Pc["imm"] = v.gather(1, idx.view(B, K, 1, 1).expand(B, K, v.shape[2], v.shape[3]))
        if state is None:
            state = self.core.init_state(B, dev)
        M0 = state["M"].reshape(B, 1, R_MAX, NUM_BITS * 2).float()
        tr, new_state = self.core.run(Pc, vc, state)
        full = torch.cat([M0, tr], dim=1)                                       # (B, K+1, R, 12)
        pos = torch.arange(T, device=dev)
        n_t = ((idx[:, None, :] <= pos[None, :, None]) & (vc[:, None, :] > 0)).sum(-1)   # (B,T) <= t olay sayısı
        st_t = full.gather(1, n_t.view(B, T, 1, 1).expand(B, T, R_MAX, NUM_BITS * 2))  # (B,T,R,12)
        bits = (P["q"].float().unsqueeze(-1) * st_t).sum(2)                    # (B,T,12)
        tbl = self.core.bit_table.reshape(MODULUS, NUM_BITS * 2)
        logp = bits.clamp_min(1e-6).log() @ tbl.t()                            # (B,T,64)
        return torch.softmax(logp, dim=-1), rows, new_state

    def forward(self, a: torch.Tensor, lg: Dict[str, torch.Tensor], valid: torch.Tensor,
                train_ev: Optional[torch.Tensor] = None, oracle_P: Optional[Dict[str, torch.Tensor]] = None,
                state: Optional[Dict] = None) -> Tuple[torch.Tensor, Dict]:
        B, T, _ = a.shape
        aux: Dict = {}
        if self.core is not None:
            a_in = a.detach()   # parse-only: okuma/kapı kaybı parser'a akmaz
            P = oracle_P if oracle_P is not None else packets_from_logits(lg, hard=self.hard)
            p_val, rows, new_state = self.core_values(P, valid, train_ev, state)
            aux.update({"p_val": p_val, "ev_rows": rows, "state": new_state})
            r_in = torch.cat([p_val, a_in.float()], dim=-1)
        else:
            a_in = a
            r_in = torch.cat([torch.zeros(B, T, MODULUS, device=a.device), a_in.float()], dim=-1)
        g_logit = self.gate(a_in.float()).squeeze(-1)
        inj = torch.sigmoid(g_logit).unsqueeze(-1) * self.r_out(F.silu(self.r_in(r_in)))
        aux["gate_logit"] = g_logit
        if getattr(self, "min_events", 0) > 0 and self.core is not None:
            from research.v5_2.v52p_model import evidence_gate
            inj = evidence_gate(self, inj, P, valid, state, aux)
        return inj, aux


# ---------------------------------------------------------------------------
# 5. Birleşik model
# ---------------------------------------------------------------------------

class CinarV52LM(CinarV5LM):
    """161M CinarV5LM + Parser + BackEnd. `bridge_on=False` iken birebir orijinal LM (test edilir)."""

    def __init__(self, lm_cfg: Dict, kind: str = "bridge", d_a: int = 256, n_a: int = 2, core_seed: int = 0,
                 T_max: int = 2048):
        cfg = dict(lm_cfg)
        cfg["T_max"] = max(int(cfg.get("T_max", 512)), T_max)   # RoPE tablosu kalıcı değil: ağırlıklar aynı
        super().__init__(**cfg)
        self.lm_cfg = dict(lm_cfg)
        self.parser = Parser(d_lm=cfg["d"], n_feats=cfg["n"] + 2, d=d_a, n=n_a)
        self.backend = BackEnd(kind, d=d_a, d_lm=cfg["d"], core_seed=core_seed)
        self.bridge_on = True

    def bridge_modules(self) -> List[nn.Module]:
        return [self.parser, self.backend]

    def bridge_state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if k.startswith(("parser.", "backend."))}

    def lm_only_state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if not k.startswith(("parser.", "backend."))}

    def forward(self, x: torch.Tensor, k_think: Optional[int] = None, adaptive_think: bool = False,
                valid: Optional[torch.Tensor] = None, oracle_P: Optional[Dict] = None, return_aux: bool = False):
        z, feats = lm_features(self, x, k_think, adaptive_think)
        if not self.bridge_on:
            lg = self.cik(self.s(z))
            return (lg, {}) if return_aux else lg
        if valid is None:
            valid = torch.ones(x.shape, device=x.device)
        a, plg = self.parser(feats, valid, ids=x) if hasattr(self.parser, "symtab") else self.parser(feats, valid)
        inj, aux = self.backend(a, plg, valid, oracle_P=oracle_P)
        lg = self.cik(self.s(z + inj.to(z.dtype)))
        if return_aux:
            aux["parse"] = plg
            return lg, aux
        return lg

    # -- akış ---------------------------------------------------------------------------------
    def init_bridge_stream(self, batch_size: int = 1, dtype=torch.bfloat16) -> Dict:
        dev = self.gom.weight.device
        c = {"lm": self.init_stream_cache(batch_size=batch_size, dtype=dtype),
             "parser": self.parser.init_stream(batch_size, dev, dtype=dtype),
             "core": self.backend.core.init_state(batch_size, dev) if self.backend.core is not None else None}
        return c

    @torch.no_grad()
    def bridge_stream_forward(self, x_chunk: torch.Tensor, cache: Dict, k_think: Optional[int] = None,
                              adaptive_think: bool = False, all_logits: bool = False):
        z, feats = lm_stream_features(self, x_chunk, cache["lm"], k_think, adaptive_think)
        if self.bridge_on:
            a, plg = (self.parser.stream(feats, cache["parser"], ids=x_chunk) if hasattr(self.parser, "symtab")
                      else self.parser.stream(feats, cache["parser"]))
            valid = torch.ones(x_chunk.shape, device=x_chunk.device)
            inj, aux = self.backend(a, plg, valid, state=cache["core"])
            if self.backend.core is not None:
                cache["core"] = aux["state"]
            z = z + inj.to(z.dtype)
        zz = z if all_logits else z[:, -1:]
        return self.cik(self.s(zz)), cache

    def memory_profile(self, seq_len: int = 256) -> Dict[str, int]:
        prof = super().memory_profile(seq_len)
        core_b = self.backend.core.state_bytes() if self.backend.core is not None else 0
        dh = self.parser.d // self.parser.h
        kv_b = len(self.parser.blocks) * 2 * self.parser.h * self.parser.W * dh * 2   # bf16 halka tamponu
        prof["bridge_core_state_bytes"] = core_b
        prof["bridge_adapter_kv_bytes"] = kv_b
        prof["fixed_core_bytes"] += core_b
        prof["attention_kv_bytes_at_L"] += kv_b
        prof["total_state_bytes_at_L"] += core_b + kv_b
        prof["params_bridge"] = sum(p.numel() for m in self.bridge_modules() for p in m.parameters())
        prof["params_bridge_trainable"] = sum(p.numel() for m in self.bridge_modules() for p in m.parameters() if p.requires_grad)
        return prof


def load_lm_cfg_and_weights(path: str = LM_CKPT) -> Tuple[Dict, Dict[str, torch.Tensor]]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if "v5_cfg" in ck:                                           # 161M (V5-F) kaydı
        return dict(ck["v5_cfg"]), ck["model"]
    # V6 kaydı (research/v6/train_v6.py: {"model": bf16 durum sözlüğü, "cfg": ...}); ağırlıklar fp32'ye açılır
    return dict(ck["cfg"]), {k: (v.float() if v.is_floating_point() else v) for k, v in ck["model"].items()}


def build_v52(kind: str = "bridge", core_seed: int = 0, device="cpu", lm_path: str = LM_CKPT,
              bridge_sd: Optional[Dict[str, torch.Tensor]] = None, lm_sd_override: Optional[Dict[str, torch.Tensor]] = None,
              d_a: int = 256, n_a: int = 2) -> CinarV52LM:
    cfg, sd = load_lm_cfg_and_weights(lm_path)
    M = CinarV52LM(cfg, kind=kind, core_seed=core_seed, d_a=d_a, n_a=n_a)
    missing, unexpected = M.load_state_dict(sd, strict=False)
    assert not unexpected, unexpected
    assert all(k.startswith(("parser.", "backend.")) for k in missing), [k for k in missing if not k.startswith(("parser.", "backend."))][:5]
    if lm_sd_override is not None:
        mi, un = M.load_state_dict(lm_sd_override, strict=False)
        assert not un, un
    if bridge_sd is not None:
        mi, un = M.load_state_dict(bridge_sd, strict=False)
        assert not un, un
    return M.to(device)
