r"""P9 — KESİN (durumlu) akış motoru.

Bulgu (p9_equiv_probe.json): V5-F `CinarV5LM.stream_forward` bellekte O(1) ama anlamca tam ileri geçişe eşit DEĞİL:
S3/V24 hafıza blokları (LieTarama SO(5) taraması + seyrek Hipokamp delta belleği + nedensel evrişim), MonoidSlotCore
(monoid önek çarpımı + yuva afin taraması) ve NeuralSoftStackLayer (iki geçişli yığın taraması) her parçayı SIFIR durumdan
başlatıyor. Adım adım üretimde (C=1) bu modüller yalnız tek token görür.

Bu modül, aynı parametrelerle, her taramanın SON durumunu parçalar arasında taşıyan sürümleri sağlar. Tüm taramalar
ilişkisel olduğu için (afin/matris monoid) başlangıç durumlu tarama, tam dizideki taramayla matematiksel olarak AYNIDIR.
Durum boyutu L'den bağımsızdır (sabit bellek korunur). Paylaşılan kök modüller (katmanlar.py, lie_tarama.py, s3_model.py,
v4 modules.py) DEĞİŞTİRİLMEDİ; yalnız parametreleri okunur.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from lie_tarama import paralel_matris_tarama
from research.v4.v4_lm.modules import parallel_affine_scan
from research.v5.v5f_lm.cinar_v5_lm import AdaptiveLatentRefiner, CinarV24HafizaBlok


def affine_scan_init(A: torch.Tensor, B_in: torch.Tensor, S0: Optional[torch.Tensor]) -> torch.Tensor:
    """S_t = A_t S_{t-1} + B_t, S_{-1} = S0 (yoksa 0). A: (B,T,K,K), B_in: (B,T,K,D), S0: (B,K,D)."""
    if S0 is not None:
        first = torch.matmul(A[:, 0].float(), S0.float()) + B_in[:, 0].float()
        B_in = torch.cat([first.unsqueeze(1), B_in[:, 1:].float()], dim=1)
    return parallel_affine_scan(A, B_in)


def conv_with_state(cv, x: torch.Tensor, buf: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    """katmanlar.NedenselKonv (k=3) + son 2 girdinin tamponu."""
    B, L, C = x.shape
    if buf is None:
        buf = x.new_zeros(B, 2, C)
    xx = torch.cat([buf.to(x.dtype), x], dim=1)
    out = F.silu(xx[:, 2:] * cv.w0 + xx[:, 1:-1] * cv.w1 + xx[:, :-2] * cv.w2 + cv.bias)
    return out, xx[:, -2:].detach()


def delta_with_state(q, k, v, be, S0: Optional[torch.Tensor], CH: int = 64):
    """katmanlar.delta_parcali + başlangıç durumu S0 (B,H,dv,dk) ve son durum dönüşü."""
    qf, kf, vf, bf = q.float(), k.float(), v.float(), be.float()
    b, h, t, dk = kf.shape
    dv = vf.shape[-1]
    kalan = t % CH
    if kalan != 0:
        ek = CH - kalan
        qf, kf, vf, bf = (F.pad(z, (0, 0, 0, ek)) for z in (qf, kf, vf, bf))
    S = qf.new_zeros(b, h, dv, dk) if S0 is None else S0.float()
    alt = torch.tril(torch.ones(CH, CH, device=q.device, dtype=torch.float32), -1)
    I = torch.eye(CH, device=q.device, dtype=torch.float32)
    dahil = alt + I
    O = []
    for c0 in range(0, kf.shape[2], CH):
        qc, kc, vc, bc = qf[:, :, c0:c0 + CH], kf[:, :, c0:c0 + CH], vf[:, :, c0:c0 + CH], bf[:, :, c0:c0 + CH]
        Lc = (bc * (kc @ kc.transpose(-1, -2))) * alt
        rhs = bc * (vc - kc @ S.transpose(-1, -2))
        u = torch.linalg.solve_triangular(I + Lc, rhs, upper=False, unitriangular=True)
        O.append(qc @ S.transpose(-1, -2) + ((qc @ kc.transpose(-1, -2)) * dahil) @ u)
        S = S + u.transpose(-1, -2) @ kc
    out = torch.cat(O, dim=2)[:, :, :t]
    return out.to(q.dtype), S


def hipo_stream(hb, x: torch.Tensor, st: Dict) -> Tuple[torch.Tensor, Dict]:
    """katmanlar.CiftHafizaBlok(tur='hipo') durumlu: evrişim tamponu + delta belleği S."""
    assert hb.hc == 0 and hb.hh > 0, "yalnız 'hipo' türü"
    B, L, d = x.shape
    y = hb.n1(x)
    zh, conv_buf = conv_with_state(hb.conv_h, hb.qkv_h(y), st.get("conv"))
    qh, kh, vh = zh.split([hb.hh * hb.dk, hb.hh * hb.dk, hb.hh * hb.dv_h], dim=-1)
    qh = hb.seyrek_kod(qh.reshape(B, L, hb.hh, hb.dk).transpose(1, 2))
    kh = hb.seyrek_kod(kh.reshape(B, L, hb.hh, hb.dk).transpose(1, 2))
    vh = vh.reshape(B, L, hb.hh, hb.dv_h).transpose(1, 2)
    bh = torch.sigmoid(hb.beta_h(y).transpose(1, 2)[..., None])
    oh, S = delta_with_state(qh, kh, vh, bh, st.get("S"))
    x = x + hb.o(oh.transpose(1, 2).reshape(B, L, hb.hh * hb.dv_h))
    g, u = hb.w13(hb.n2(x)).chunk(2, dim=-1)
    return x + hb.w2(F.silu(g) * u), {"conv": conv_buf, "S": S}


def s3_stream(blk, x: torch.Tensor, st: Dict) -> Tuple[torch.Tensor, Dict]:
    """s3_model.CinarS3HafizaBlok durumlu: Lie SO(5) önek durumu P + Hipokamp durumu."""
    B, L, _ = x.shape
    nx = blk.n_lie(x)
    lt = blk.lie
    if type(lt).__name__ == "LieTaramaGenel":                          # V3.2 HP-SO(m) (sinav_s5_s6_geometri)
        Mo, Co, _ = lt.operator_kur(nx)
        P = paralel_matris_tarama(Mo, Co, st.get("P"))                 # (B, hg, L, m, m) float32
        s_duz = P.transpose(1, 2).reshape(B, L, lt.hg * lt.m * lt.m)   # forward ile aynı: float32 kalır
        ham = lt.cik(s_duz.to(nx.dtype))
    else:                                                              # lie_tarama.LieTarama (Givens SO(5))
        Mo, Co = lt.operator_kur(nx)
        P = paralel_matris_tarama(Mo, Co, st.get("P"))                 # (B, hg, L, 5, 5)
        s_duz = P.transpose(1, 2).reshape(B, L, lt.hg * 25).to(nx.dtype)
        ham = lt.cik(s_duz)
        if lt.cik_kapi is not None:
            ham = torch.sigmoid(lt.cik_kapi(nx)) * ham
    cik_lie = torch.sigmoid(F.linear(nx, blk.cik_kapi_w, blk.cik_kapi_b)) * ham if blk.cik_kapi_w is not None else ham
    if blk.hipo_kapi_w is not None:
        ek = torch.sigmoid(F.linear(nx, blk.hipo_kapi_w, blk.hipo_kapi_b)) * blk.durum_ek(s_duz)
    else:
        ek = blk.durum_ek(s_duz)
    out_h, hst = hipo_stream(blk.hipo, x + ek, st.get("hipo", {}))
    return out_h + cik_lie, {"P": P[:, :, -1:].float(), "hipo": hst}


def monoid_slot_stream(ms, x: torch.Tensor, st: Dict) -> Tuple[torch.Tensor, Dict]:
    """research/v4 MonoidSlotCore durumlu: monoid önek çarpımı S (B,hg,m,m) + yuva belleği (B,K,ds)."""
    B, T, d = x.shape
    h = ms.ln(x)
    feats, new = [], {}
    if ms.use_monoid:
        m, hg = ms.m_monoid, ms.hg_monoid
        raw = ms.mon_logits(h).float().view(B, T, hg, m, m)
        inv_t = (1.0 + 18.0 * torch.sigmoid(ms.mon_log_temp)).view(1, 1, hg, 1, 1)
        P_col = F.softmax(inv_t * raw, dim=-2)
        alpha = torch.sigmoid(ms.mon_alpha(h).float()).view(B, T, hg, 1, m)
        eye = torch.eye(m, device=x.device, dtype=torch.float32).view(1, 1, 1, m, m)
        S_mon = (1.0 - alpha) * eye + alpha * P_col
        step_s = 1
        while step_s < T:
            S_mon = torch.cat([S_mon[:, :step_s], torch.matmul(S_mon[:, step_s:], S_mon[:, :-step_s])], dim=1)
            step_s *= 2
        if st.get("mon") is not None:
            S_mon = torch.matmul(S_mon, st["mon"].unsqueeze(1))
        new["mon"] = S_mon[:, -1]
        feats.append(S_mon.reshape(B, T, hg * m * m).to(x.dtype))
    if ms.use_slot:
        K, ds = ms.n_slots, ms.d_slot
        P_row = F.softmax(ms.slot_route(h).float().view(B, T, K, K), dim=-1)
        gamma = torch.sigmoid(ms.slot_write_g(h).float()).view(B, T, K, 1)
        val = ms.slot_val(h).float().view(B, T, 1, ds)
        M_slot = affine_scan_init((1.0 - gamma) * P_row, gamma * val, st.get("slot"))
        new["slot"] = M_slot[:, -1]
        q_read = F.softmax(ms.slot_read_q(h).float().view(B, T, 2, K), dim=-1)
        feats.append(torch.matmul(q_read, M_slot).reshape(B, T, 2 * ds).to(x.dtype))
    g = torch.sigmoid(ms.res_gate(h))
    return x + g * ms.out_proj(torch.cat(feats, dim=-1)), new


def _stack_AB(sl, probs, v_push, v_upd):
    p0, p1, p2, p3 = (probs[..., i:i + 1].unsqueeze(-1) for i in range(4))
    A = p0 * sl._eye + p1 * sl._s_down + p2 * sl._s_up + p3 * sl._e_tail
    v_top = probs[..., 1:2] * v_push + probs[..., 3:4] * v_upd
    return A, sl._e0 * v_top.unsqueeze(-2)


def stack_stream(sl, x: torch.Tensor, st: Dict) -> Tuple[torch.Tensor, Dict]:
    """research/v4 NeuralSoftStackLayer durumlu: iki geçişin yığın durumları M1, M2 (B,K,ds); r_{t-1} = M1 tepe."""
    B, T, d = x.shape
    h = sl.ln(x)
    act_x_all = sl.act_x(h).float()
    v_push = torch.tanh(sl.push_x(h).float())
    v_upd_x = sl.upd_x(h).float()
    A1, B1 = _stack_AB(sl, F.softmax(act_x_all, dim=-1), v_push, torch.tanh(v_upd_x))
    M1 = affine_scan_init(A1, B1, st.get("M1"))
    r0 = st["M1"][:, 0, :].float() if st.get("M1") is not None else torch.zeros(B, sl.d_s, device=x.device)
    r_prev = torch.cat([r0.unsqueeze(1), M1[:, :-1, 0, :]], dim=1)
    probs2 = F.softmax(act_x_all + sl.act_r(r_prev), dim=-1)
    A2, B2 = _stack_AB(sl, probs2, v_push, torch.tanh(v_upd_x + sl.upd_r(r_prev)))
    M2 = affine_scan_init(A2, B2, st.get("M2"))
    read_seq = torch.cat([M2[:, :, 0, :], M2[:, :, 1, :]], dim=-1).to(x.dtype)
    g = torch.sigmoid(sl.res_gate(h))
    return x + g * sl.out_proj(read_seq), {"M1": M1[:, -1], "M2": M2[:, -1]}


def init_exact_cache(M, batch_size: int = 1, dtype=torch.float32) -> Dict:
    c = M.init_stream_cache(batch_size, dtype=dtype)
    c["mem"], c["monoid"], c["stack"] = {}, {}, {}
    return c


@torch.no_grad()
def exact_stream_features(M, x_chunk: torch.Tensor, cache: Dict, k_think: Optional[int] = None
                          ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """`lm_features` ile aynı özellik listesi; tüm durumlar parçalar arasında taşınır (adaptif düşünme kapalı)."""
    pos_start = cache["pos"]
    z = M.gom(x_chunk) * math.sqrt(M.d) * 0.5
    feats = [z]
    for idx, blk in enumerate(M.b):
        if isinstance(blk, CinarV24HafizaBlok):
            z, cache["mem"][idx] = s3_stream(blk, z, cache["mem"].get(idx, {}))
        else:
            z = M._swa_stream_chunk(blk, z, cache["swa"][idx], pos_start)
        if M.monoid_slot is not None and idx == M.v4_monoid_layer:
            z, cache["monoid"] = monoid_slot_stream(M.monoid_slot, z, cache["monoid"])
        if M.v5_exec is not None and idx == M.v5_exec_layer:
            z, cache["v5_exec_state"] = M.v5_exec.step_chunk(z, cache["v5_exec_state"])
        if M.soft_stack is not None and idx == M.v4_stack_layer:
            z, cache["stack"] = stack_stream(M.soft_stack, z, cache["stack"])
        if M.v5_router is not None and idx == M.v5_router_layer:
            z, cache["v5_router_state"] = M.v5_router(z, cache["v5_router_state"])
        feats.append(z)
    if M.latent_refiner is not None:
        if isinstance(M.latent_refiner, AdaptiveLatentRefiner):
            z = M.latent_refiner(z, k_steps=k_think, adaptive=False)
        else:
            z = M.latent_refiner(z, k_steps=k_think)
    feats.append(z)
    cache["pos"] = pos_start + x_chunk.shape[1]
    return z, feats


@torch.no_grad()
def exact_stream_forward(M, x_chunk: torch.Tensor, cache: Dict, all_logits: bool = False):
    z, _ = exact_stream_features(M, x_chunk, cache)
    zz = z if all_logits else z[:, -1:]
    return M.cik(M.s(zz)), cache


def state_bytes(cache: Dict) -> Dict[str, int]:
    """Taşınan durumların gerçek bayt sayısı (tensör numel × eleman boyu), bileşen başına."""
    def nb(o):
        if isinstance(o, torch.Tensor):
            return o.numel() * o.element_size()
        if isinstance(o, dict):
            return sum(nb(v) for v in o.values())
        if isinstance(o, (list, tuple)):
            return sum(nb(v) for v in o)
        return 0
    return {"swa_kv": nb(cache["swa"]), "s3_mem": nb(cache["mem"]), "monoid_slot": nb(cache["monoid"]),
            "stack": nb(cache["stack"]), "v5_exec": nb(cache.get("v5_exec_state")), "total": nb(cache)}


# ---------------------------------------------------------------------------------------------------------------
# Köprü dahil (CinarV52LM + ParserP/BackEndP): LM kesin akış + parser halka tamponu + Horner + çekirdek + kanıt sayacı
# ---------------------------------------------------------------------------------------------------------------

def init_exact_bridge_cache(M, batch_size: int = 1, dtype=torch.float32) -> Dict:
    c = M.init_bridge_stream(batch_size, dtype=dtype)
    c["lm"] = init_exact_cache(M, batch_size, dtype=dtype)
    return c


@torch.no_grad()
def exact_bridge_stream_forward(M, x_chunk: torch.Tensor, cache: Dict, all_logits: bool = False):
    z, feats = exact_stream_features(M, x_chunk, cache["lm"])
    if M.bridge_on:
        a, plg = (M.parser.stream(feats, cache["parser"], ids=x_chunk) if hasattr(M.parser, "symtab")
                  else M.parser.stream(feats, cache["parser"]))
        valid = torch.ones(x_chunk.shape, device=x_chunk.device)
        inj, aux = M.backend(a, plg, valid, state=cache["core"])
        if M.backend.core is not None:
            cache["core"] = aux["state"]
        z = z + inj.to(z.dtype)
    zz = z if all_logits else z[:, -1:]
    return M.cik(M.s(zz)), cache


def bridge_state_bytes(cache: Dict) -> Dict[str, int]:
    def nb(o):
        if isinstance(o, torch.Tensor):
            return o.numel() * o.element_size()
        if isinstance(o, dict):
            return sum(nb(v) for v in o.values())
        if isinstance(o, (list, tuple)):
            return sum(nb(v) for v in o)
        return 0
    lm = state_bytes(cache["lm"])
    par = cache["parser"]
    return {**{"lm_" + k: v for k, v in lm.items()}, "parser_kv": nb(par.get("kv")), "horner": nb(par.get("reader")),
            "core_and_evidence": nb(cache.get("core")), "total": lm["total"] + nb(par) + nb(cache.get("core"))}
