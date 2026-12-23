"""Eşit Ölçekli (~150M) Transformer ve DeltaProduct Muhakeme Karşılaştırma Bazları.

ÇINAR-150M-Akıl ile BİREBİR AYNI veri akışı (temiz Türkçe Vikipedi + Turkish-Alpaca Q&A +
Python kod çalışma izleri + 6-kategori sıfır-sızıntılı doğal Türkçe muhakeme), aynı boyutlar
(d=832, n=12, h=13) ve eşit adım/token bütçesiyle eğitilir:
  - --omurga duz      : Tam-Dikkat Transformer (~150M, O(T) KV önbellek)
  - --omurga melez_dp : Hibrit DeltaProduct NH=2 + SWAX W=64 (~150M)

Her iki bazda da adil kıyas için isteğe bağlı aynı Entropi-Kapılı SSL-ProtoCE (H < 1.95)
b[0].o ham girişine uygulanabilir (--ssl_w 0.35).
"""
import argparse
import json
import math
import os
import random
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CINAR_DIR = os.path.dirname(os.path.abspath(__file__))
CIKTI_DIR = r"E:\cinar_cikti"
VERI_DIR = r"E:\cinar_veri"
TOK_YOL = r"E:\code\turkce_llm\tok\t4\a8b.ekt"
sys.path[:0] = [CINAR_DIR, r"E:\code\turkce_llm\tok"]

from ekintok import Tokenizer  # noqa: E402
from katmanlar import Muon, Norm, CiftHafizaBlok, KademeliDikkatBlok  # noqa: E402
from cinar_sohbet import (  # noqa: E402
    V_SOHBET, SORU_TOK, CEVAP_TOK, SON_TOK, PAD_TOK,
    opt_kur, sft_yukle, sft_duz_paket, val_bpb_olc, sft_val_olc,
)
from cinar_150m_akil_v2 import v2_satir_paket as muhakeme_satir_paket, v2_sft_yigini as karma_sft_yigini  # noqa: E402
from sinav_ssl_proto import ssl_nexttok_proto_ce  # noqa: E402


class Baz150MModel(nn.Module):
    """Eşit boyutlu (d=832, n=12, h=13) Tam-Dikkat Transformer ('duz') veya Hibrit DeltaProduct ('melez_dp')."""
    def __init__(self, omurga="duz", V=V_SOHBET, d=832, n=12, h=13, T_max=512, w_pencere=64):
        super().__init__()
        self.omurga = omurga
        self.V, self.d, self.n, self.h, self.w_pencere = V, d, n, h, w_pencere
        self.gom = nn.Embedding(V, d)
        nn.init.normal_(self.gom.weight, std=0.02)
        dh = d // h
        f = torch.outer(torch.arange(T_max).float(), 10000.0 ** (-torch.arange(0, dh, 2).float() / dh))
        self.register_buffer("co", f.cos(), persistent=False)
        self.register_buffer("si", f.sin(), persistent=False)

        bl = []
        for i in range(n):
            if omurga == "duz":
                bl.append(KademeliDikkatBlok(d, h=h, tam=True))
            elif omurga == "melez_dp":
                bl.append(CiftHafizaBlok(d, tur="delta") if i % 2 == 0 else KademeliDikkatBlok(d, h=h, tam=False, w_varsayilan=w_pencere))
            else:
                raise ValueError(omurga)
        self.b = nn.ModuleList(bl)
        self.s = Norm(d)
        self.cik = nn.Linear(d, V, bias=False)
        self.cik.weight = self.gom.weight

    def durum_sayisi(self, T_ref=4096):
        top = 0
        for b in self.b:
            if isinstance(b, CiftHafizaBlok):
                top += b.durum_boyutu()
            elif b.tam:
                top += 2 * T_ref * self.d
            else:
                top += 2 * self.w_pencere * self.d
        return top

    def forward(self, x):
        L = x.shape[1]
        z = self.gom(x) * math.sqrt(self.d) * 0.5
        for b in self.b:
            if isinstance(b, CiftHafizaBlok):
                z = b(z)
            else:
                z = b(z, self.co[:L], self.si[:L], w_dinamik=self.w_pencere, tumu_ayni=True)
        return self.cik(self.s(z))


def egit_baz(omurga, adim_on=2400, adim_orta=4000, adim_sft=1600, B=8, grad_accum=3, T=256, ssl_w=0.35, ent_esik=1.95, cihaz="xpu", tohum=0):
    dev = torch.device(cihaz)
    torch.manual_seed(tohum)
    rng = random.Random(tohum)
    tok = Tokenizer(TOK_YOL)

    eg_arr = np.memmap(os.path.join(VERI_DIR, "temiz_tr_egitim.u16"), dtype=np.uint16, mode="r")
    val_arr = np.memmap(os.path.join(VERI_DIR, "temiz_tr_val.u16"), dtype=np.uint16, mode="r")
    sft_duz, sft_of, sft_cb = sft_yukle(os.path.join(VERI_DIR, "sohbet_sft_egitim.npz"))
    va_duz, va_of, va_cb = sft_yukle(os.path.join(VERI_DIR, "sohbet_sft_val.npz"))
    with np.load(r"E:\code\dusun\veri\dusun_veri.npz") as z:
        pb = z["bayt"].astype(np.int64)

    ad = f"baz_{omurga}_150m_akil"
    M = Baz150MModel(omurga=omurga, V=V_SOHBET, d=832, n=12, h=13, T_max=512, w_pencere=64).to(dev)
    n_par = sum(p.numel() for p in M.parameters())
    bf16 = (dev.type == "xpu")

    print(f"\n=== {ad.upper()} | omurga={omurga} param={n_par/1e6:.2f}M | T=4096 durum={M.durum_sayisi(4096):,} ===", flush=True)

    # Aşama 1: Eşit bütçe ön-eğitim + orta-eğitim (tek birleşik akışta toplam adim_on + adim_orta adım!)
    # İlk adim_on adım: %90 temiz TR + %10 Q&A (cinar_150m_base.pt ile birebir!)
    # Sonraki adim_orta adım: %50 TR + %12.5 Q&A + %37.5 Muhakeme/Kod + Entropi-Kapılı SSL-ProtoCE!
    top_adim = adim_on + adim_orta
    opts = opt_kur(M, lr_adam=8e-4, lr_muon=0.008, wd=0.01)

    s_boxes = {2: None, 4: None}
    scale = math.sqrt(0.20)
    def make_cap(li):
        def cap_pre(mod, inp):
            if torch.is_grad_enabled() and M.training:
                t = inp[0].float()
                rms = t.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
                s_boxes[li] = (t / rms) * scale
        return cap_pre
    hooks = [
        M.b[2].o.register_forward_pre_hook(make_cap(2)),
        M.b[4].o.register_forward_pre_hook(make_cap(4)),
    ]

    t0 = time.time()
    gecmis = []
    tr_son = len(eg_arr) - T - 2
    rng_orta = random.Random(900000 + 7 * 1009)

    for st in range(1, top_adim + 1):
        orta_faz = st > adim_on
        lr_s = min(1.0, st / 150.0) * (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * st / top_adim)))
        for o in opts:
            o.param_groups[0]["lr"] = o.param_groups[0]["lr0"] * lr_s
            o.zero_grad(set_to_none=True)

        nll_acc, pce_acc = 0.0, 0.0
        for ga in range(grad_accum):
            if not orta_faz:
                b_qa = 1 if ga == 0 else 0
                b_tr = B - b_qa
                starts = [rng.randrange(0, 15_000_000) for _ in range(b_tr)]
                x_tr = torch.tensor(np.stack([eg_arr[s:s + T + 1].astype(np.int64) for s in starts]), dtype=torch.long)
                xb = (torch.cat([x_tr, sft_duz_paket(sft_duz, sft_of, b_qa, T, rng)], dim=0) if b_qa else x_tr).to(dev)
            else:
                starts = [rng_orta.randrange(15_000_000, tr_son) for _ in range(3)]
                x_tr = torch.tensor(np.stack([eg_arr[s:s + T + 1].astype(np.int64) for s in starts]), dtype=torch.long)
                x_qa = sft_duz_paket(sft_duz, sft_of, 1, T, rng_orta)
                x_mu = muhakeme_satir_paket(tok, 4, T, rng_orta)
                xb = torch.cat([x_tr, x_qa, x_mu], dim=0).to(dev)

            s_boxes[2] = None
            s_boxes[4] = None
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
                lg = M(xb[:, :-1])
                nll = F.cross_entropy(lg.float().flatten(0, 1), xb[:, 1:].flatten())

            if orta_faz and ssl_w > 0.0 and s_boxes[2] is not None and s_boxes[4] is not None:
                with torch.no_grad():
                    lp = F.log_softmax(lg.detach().float(), dim=-1)
                    ent = -(lp.exp() * lp).sum(-1)
                    pm = ent < ent_esik
                pce2, _, _, _ = ssl_nexttok_proto_ce(s_boxes[2], xb, tau=0.04, max_k=96, max_cnt=48, pos_mask=pm)
                pce4, _, _, _ = ssl_nexttok_proto_ce(s_boxes[4], xb, tau=0.04, max_k=96, max_cnt=48, pos_mask=pm)
                loss = (nll + (0.5 * ssl_w) * (pce2 + pce4)) / grad_accum
                pce_acc += float((0.5 * (pce2 + pce4)).item()) / grad_accum
            else:
                loss = nll / grad_accum

            loss.backward()
            nll_acc += float(nll.item()) / grad_accum

        torch.nn.utils.clip_grad_norm_(M.parameters(), 1.0)
        for o in opts:
            o.step()

        if st % 800 == 0 or st == adim_on or st == top_adim:
            vbpb = val_bpb_olc(M, val_arr, pb, dev, B=8, T=256, n_batch=24, bf16=bf16)
            sn = round(time.time() - t0, 1)
            tok_s = round((st * B * grad_accum * T) / max(1.0, sn), 0)
            gecmis.append({"adim": st, "sn": sn, "tok_sn": tok_s, "nll": round(nll_acc, 4), "val_bpb": vbpb})
            print(f"  st={st:4d}/{top_adim} ({sn:6.1f}s | {tok_s:5.0f} tok/s) nll={nll_acc:.3f} pce={pce_acc:.3f} | val_BPB={vbpb:.4f}", flush=True)

    # Aşama 2: Dengeli Muhakeme + Türkçe Sohbet SFT (ÇINAR-150M-Akıl ile birebir!)
    opts_sft = opt_kur(M, lr_adam=1.5e-4, lr_muon=0.0015, wd=0.0)
    rng_sft = random.Random(950000 + 9 * 733)
    sft_gecmis = []
    for st in range(1, adim_sft + 1):
        lr_s = min(1.0, st / 80.0) * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * st / adim_sft)))
        for o in opts_sft:
            o.param_groups[0]["lr"] = o.param_groups[0]["lr0"] * lr_s
            o.zero_grad(set_to_none=True)
        for _ in range(2):
            X, Y = karma_sft_yigini(tok, sft_duz, sft_of, sft_cb, 8, T, rng_sft, muhakeme_oran=0.65)
            X, Y = X.to(dev), Y.to(dev)
            s_boxes[2] = None
            s_boxes[4] = None
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
                lg = M(X)
                ce = F.cross_entropy(lg.float().flatten(0, 1), Y.flatten(), ignore_index=-100)
            if ssl_w > 0.0 and s_boxes[2] is not None and s_boxes[4] is not None:
                with torch.no_grad():
                    lp = F.log_softmax(lg.detach().float(), dim=-1)
                    ent = -(lp.exp() * lp).sum(-1)
                    pm = (ent < ent_esik) & (Y != -100)
                tok_pad = torch.cat([X[:, :1], torch.where(Y >= 0, Y, torch.zeros_like(Y))], dim=1)
                pce2, _, _, _ = ssl_nexttok_proto_ce(s_boxes[2], tok_pad, tau=0.04, max_k=64, max_cnt=48, pos_mask=pm)
                pce4, _, _, _ = ssl_nexttok_proto_ce(s_boxes[4], tok_pad, tau=0.04, max_k=64, max_cnt=48, pos_mask=pm)
                loss = (ce + (0.5 * ssl_w) * (pce2 + pce4)) / 2
            else:
                loss = ce / 2
            loss.backward()
        torch.nn.utils.clip_grad_norm_(M.parameters(), 1.0)
        for o in opts_sft:
            o.step()
        if st % 400 == 0 or st == adim_sft:
            vl = sft_val_olc(M, va_duz, va_of, va_cb, dev, B=8, T=T, n_batch=20, bf16=bf16)
            sft_gecmis.append({"adim": st, "val_loss": vl})
            print(f"  SFT st={st:4d}/{adim_sft} | val_loss={vl:.4f}", flush=True)

    for h in hooks:
        h.remove()
    pt_yol = os.path.join(CIKTI_DIR, f"{ad}_sft.pt")
    torch.save({
        "ad": ad, "omurga": omurga,
        "cfg": {"omurga": omurga, "V": V_SOHBET, "d": 832, "n": 12, "h": 13, "T_max": 512, "w_pencere": 64},
        "param": n_par, "durum_T4096": M.durum_sayisi(4096),
        "model": {k: v.cpu() for k, v in M.state_dict().items()},
        "base_gecmis": gecmis, "sft_gecmis": sft_gecmis,
    }, pt_yol)
    print(f"  Kaydedildi: {pt_yol}", flush=True)
    return pt_yol


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--omurga", choices=["duz", "melez_dp"], required=True)
    p.add_argument("--adim_on", type=int, default=2400)
    p.add_argument("--adim_orta", type=int, default=4000)
    p.add_argument("--adim_sft", type=int, default=1600)
    p.add_argument("--ssl_w", type=float, default=0.35)
    p.add_argument("--vram", type=float, default=0.65)
    p.add_argument("--cihaz", default="xpu")
    a = p.parse_args()
    if a.cihaz == "xpu" and torch.xpu.is_available():
        torch.xpu.set_per_process_memory_fraction(a.vram)
    egit_baz(a.omurga, adim_on=a.adim_on, adim_orta=a.adim_orta, adim_sft=a.adim_sft, ssl_w=a.ssl_w, cihaz=a.cihaz)
