"""ÇINAR-v2.3 Bağımsız Faktöriyel Ablasyon: İkili Kapı (cik_kapi + hipo_kapi) vs Muon vs AdamW.

Denetimdeki 4 kritik soruyu temizce ayırır:
1) Her iki LieTarama çıkışı (cik_lie VE durum_ek -> hipo) bağımsız içerik-duyarlı kapılarla kontrol edilir.
   CPU birim testi: iki kapı da sıfırken hem cik hem durum_ek gradyanı == 0.000000 doğrulanır!
2) 3 bağımsız kol (her biri AYRI JSON dosyasına kaydedilir, eski sonuçların üstüne ASLA yazmaz):
   - v23_adamw_kapisiz      : Tüm LieTarama ağırlıkları AdamW, kapılar KAPALI -> saf AdamW etkisi
   - v23_tam_muon_ikilikapi : Tüm 2B LieTarama ağırlıkları Muon, İKİLİ KAPI AÇIK -> saf İkili Kapı etkisi
   - v23_proj_muon_ikilikapi: lie.proj Muon'da (hızlı SO(5) öğrenimi) + çıkışlar AdamW + İKİLİ KAPI AÇIK (hedef altın ayar!)
3) Türkçe tokenlar vs S3 tokenları (tüm S3 dizisi ve yalnız '=' cevap konumu) için
   cik_kapi ve hipo_kapi ortalama açıklıkları ayrı ayrı raporlanır!
"""
import argparse
import itertools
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
sys.path.insert(0, CINAR_DIR)

from katmanlar import Muon, Norm, CiftHafizaBlok, KademeliDikkatBlok  # noqa: E402
from lie_tarama import LieTarama  # noqa: E402

S3_EL = list(itertools.permutations(range(3)))
S3_IDX = {p: i for i, p in enumerate(S3_EL)}
S3_CARP = [[S3_IDX[tuple(a[b[k]] for k in range(3))] for b in S3_EL] for a in S3_EL]
BAS, ESIT, SON = 63990, 63991, 63992


class CinarV23HafizaBlok(nn.Module):
    def __init__(self, d, hg=8, ikili_kapi=True):
        super().__init__()
        self.n_lie = Norm(d)
        self.lie = LieTarama(d, hg=hg, reset_kapisi=True, cikis_kapisi=ikili_kapi)
        self.durum_ek = nn.Linear(hg * 25, d, bias=False)
        nn.init.normal_(self.durum_ek.weight, std=0.01)
        if ikili_kapi:
            self.hipo_kapi = nn.Linear(d, d, bias=True)
            nn.init.zeros_(self.hipo_kapi.weight)
            nn.init.constant_(self.hipo_kapi.bias, -3.0)
        else:
            self.hipo_kapi = None
        self.son_hipo_kapi = None
        self.hipo = CiftHafizaBlok(d, tur="hipo")

    def durum_boyutu(self):
        return self.lie.durum_boyutu() + self.hipo.durum_boyutu()

    def forward(self, x):
        nx = self.n_lie(x)
        cik_lie, s_duz = self.lie(nx, durum_dondur=True)
        if self.hipo_kapi is not None:
            hk = torch.sigmoid(self.hipo_kapi(nx))
            self.son_hipo_kapi = hk.detach()
            ek = hk * self.durum_ek(s_duz)
        else:
            self.son_hipo_kapi = None
            ek = self.durum_ek(s_duz)
        return self.hipo(x + ek) + cik_lie


class CinarV23Model(nn.Module):
    def __init__(self, V=64000, d=256, n=4, h=4, T_max=512, hg=8, ikili_kapi=True):
        super().__init__()
        self.gom = nn.Embedding(V, d)
        nn.init.normal_(self.gom.weight, std=0.02)
        dh = d // h
        f = torch.outer(torch.arange(T_max).float(), 10000.0 ** (-torch.arange(0, dh, 2).float() / dh))
        self.register_buffer("co", f.cos(), persistent=False)
        self.register_buffer("si", f.sin(), persistent=False)
        self.b = nn.ModuleList(
            CinarV23HafizaBlok(d, hg=hg, ikili_kapi=ikili_kapi) if i % 2 == 0
            else KademeliDikkatBlok(d, h=h, tam=False, w_varsayilan=8)
            for i in range(n)
        )
        self.s = Norm(d)
        self.cik = nn.Linear(d, V, bias=False)
        self.cik.weight = self.gom.weight

    def durum_sayisi(self):
        top = 0
        for b in self.b:
            if isinstance(b, CinarV23HafizaBlok):
                top += b.durum_boyutu()
            else:
                top += 2 * (8 * b.h) * b.dh
        return top

    def forward(self, x, adim_tohum=None):
        L = x.shape[1]
        z = self.gom(x) * 8.0
        if self.training:
            rng = random.Random(adim_tohum) if adim_tohum is not None else random
            w_din = 4 if rng.random() < 0.25 else rng.choice([4, 8, 16])
        else:
            w_din = 8
        for b in self.b:
            if isinstance(b, CinarV23HafizaBlok):
                z = b(z)
            else:
                z = b(z, self.co[:L], self.si[:L], w_dinamik=w_din, tumu_ayni=True)
        return self.cik(self.s(z))

    def kapi_istatistik(self, konum_maske=None):
        """Tüm hafıza katmanlarında cik_kapi ve hipo_kapi ortalama açıklığını döndürür (XPU-güvenli CPU maskesi)."""
        ck, hk = [], []
        m_cpu = konum_maske.detach().cpu() if konum_maske is not None else None
        for b in self.b:
            if isinstance(b, CinarV23HafizaBlok):
                if b.lie.son_cik_kapi is not None:
                    t = b.lie.son_cik_kapi.mean(dim=-1).cpu()
                    ck.append(float(t[m_cpu].mean()) if m_cpu is not None else float(t.mean()))
                if b.son_hipo_kapi is not None:
                    t = b.son_hipo_kapi.mean(dim=-1).cpu()
                    hk.append(float(t[m_cpu].mean()) if m_cpu is not None else float(t.mean()))
        return {
            "cik_kapi_ort": round(sum(ck) / len(ck), 4) if ck else None,
            "hipo_kapi_ort": round(sum(hk) / len(hk), 4) if hk else None,
            "cik_katmanlar": [round(v, 4) for v in ck],
            "hipo_katmanlar": [round(v, 4) for v in hk],
        }


def test_sifir_kapi_cpu():
    """Denetim doğrulaması: hem cik_kapi hem hipo_kapi tamamen 0 iken cik ve durum_ek gradyanları TAM 0.000000 olmalı!"""
    torch.manual_seed(0)
    bl = CinarV23HafizaBlok(d=64, hg=4, ikili_kapi=True)
    with torch.no_grad():
        bl.lie.cik_kapi.bias.fill_(-100.0)                       # sigmoid(-100) == 0.0
        bl.hipo_kapi.bias.fill_(-100.0)                          # sigmoid(-100) == 0.0
    x = torch.randn(2, 16, 64, requires_grad=True)
    bl(x).pow(2).sum().backward()
    g_cik = float(bl.lie.cik.weight.grad.abs().max())
    g_dur = float(bl.durum_ek.weight.grad.abs().max())
    print(f"[CPU İkili-Kapı Sızıntı Testi] cik_kapi=0 & hipo_kapi=0 iken: |grad(cik)|={g_cik:.2e}, |grad(durum_ek)|={g_dur:.2e}", flush=True)
    assert g_cik == 0.0 and g_dur == 0.0, f"Kapı sızıntısı var: {g_cik}, {g_dur}"
    print(">> İKİLİ KAPI SIZINTI TESTİ GEÇTİ (0.00e+00)!\n", flush=True)


def s3_dizi(n, r):
    e = [r.randrange(6) for _ in range(n)]
    s = 0
    for el in e:
        s = S3_CARP[s][el]
    x = [BAS] + [63950 + el for el in e] + [ESIT]
    return x + [63980 + s, SON], (len(x) - 1, 63980 + s)


def s3_yigini(adet, r, T=256, uz=8):
    X = []
    for _ in range(adet):
        d = []
        while True:
            x, _ = s3_dizi(r.randint(1, uz), r)
            if len(d) + len(x) > T + 1:
                break
            d += x
        X.append(d + [SON] * (T + 1 - len(d)))
    return torch.tensor(X, dtype=torch.long)


def kos_kol(kol_ad, ikili_kapi, muon_kipi, adim=2000, tohum=0, cihaz="xpu"):
    """muon_kipi: 'yok' (tüm Lie AdamW) | 'proj' (yalnız lie.proj Muon) | 'hepsi' (tüm 2B Lie Muon)."""
    dev = torch.device(cihaz)
    with np.load(os.environ.get("CINAR_DATA", os.path.join(CINAR_DIR, "data", "dusun_veri.npz"))) as z:
        D, web, pb = z["egitim"], z["web"].astype(np.int64), z["bayt"].astype(np.int64)
    torch.manual_seed(tohum)
    rr = random.Random(tohum)
    T, B, GS = 256, 8, 2
    M = CinarV23Model(V=64000, d=256, n=4, h=4, T_max=512, hg=8, ikili_kapi=ikili_kapi).to(dev)

    if muon_kipi == "yok":
        gv = [p for n, p in M.named_parameters() if p.ndim == 2 and "gom" not in n and ".lie." not in n and "durum_ek" not in n and "hipo_kapi" not in n]
    elif muon_kipi == "proj":
        gv = [p for n, p in M.named_parameters() if p.ndim == 2 and "gom" not in n
              and not any(k in n for k in ("lie.cik", "cik_kapi", "durum_ek", "hipo_kapi"))]
    elif muon_kipi == "hepsi":
        gv = [p for n, p in M.named_parameters() if p.ndim == 2 and "gom" not in n]
    else:
        raise ValueError(muon_kipi)
    gv_ids = {id(p) for p in gv}
    opts = [Muon(gv, 0.015), torch.optim.AdamW([p for p in M.parameters() if id(p) not in gv_ids], lr=2e-3, betas=(0.9, 0.98), weight_decay=0.0)]

    @torch.no_grad()
    def web_olc(n=160):
        X = torch.from_numpy(np.stack([web[i * T:i * T + T + 1] for i in range(n)]))
        nat, son_k = 0.0, None
        for x in X.split(16):
            x = x.to(dev)
            nat += F.cross_entropy(M(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten(), reduction="sum").item()
            if son_k is None:
                son_k = M.kapi_istatistik()
        return round(nat / math.log(2) / int(pb[X[:, 1:].numpy()].sum()), 4), son_k

    @torch.no_grad()
    def s3_olc(n, adet=120, kapi_rapor=False):
        r = random.Random(f"lm_s3_{n}")
        dogru = 0
        k_tum_ck, k_tum_hk, k_es_ck, k_es_hk = [], [], [], []
        for idx in range(adet):
            x, (k, hedef_id) = s3_dizi(n, r)
            xt = torch.tensor([x[:-1]], dtype=torch.long, device=dev)
            tahmin = int(M(xt)[0, k].argmax(-1).item())
            dogru += int(tahmin == hedef_id)
            if kapi_rapor and idx < 32:
                kt = M.kapi_istatistik()
                m_es = torch.zeros_like(xt, dtype=torch.bool)
                m_es[0, k] = True
                ke = M.kapi_istatistik(konum_maske=m_es)
                if kt["cik_kapi_ort"] is not None:
                    k_tum_ck.append(kt["cik_kapi_ort"])
                    k_es_ck.append(ke["cik_kapi_ort"])
                if kt["hipo_kapi_ort"] is not None:
                    k_tum_hk.append(kt["hipo_kapi_ort"])
                    k_es_hk.append(ke["hipo_kapi_ort"])
        acc = round(100.0 * dogru / adet, 1)
        if not kapi_rapor:
            return acc
        return acc, {
            "s3_tum_cik_kapi": round(sum(k_tum_ck) / len(k_tum_ck), 4) if k_tum_ck else None,
            "s3_tum_hipo_kapi": round(sum(k_tum_hk) / len(k_tum_hk), 4) if k_tum_hk else None,
            "s3_esit_cik_kapi": round(sum(k_es_ck) / len(k_es_ck), 4) if k_es_ck else None,
            "s3_esit_hipo_kapi": round(sum(k_es_hk) / len(k_es_hk), 4) if k_es_hk else None,
        }

    t0 = time.time()
    print(f"\n=== BAŞLIYOR: {kol_ad} | ikili_kapi={ikili_kapi} | muon_kipi={muon_kipi} | bellek={M.durum_sayisi():,} ===", flush=True)
    for i in range(adim):
        r = np.random.default_rng((tohum, i))
        X_dil = torch.from_numpy(np.stack([D[j:j + T + 1] for j in r.integers(0, len(D) - T - 1, B - GS)]).astype(np.int64))
        X = torch.cat([X_dil, s3_yigini(GS, rr, T=T, uz=8)], dim=0).to(dev)
        carpan = min((i + 1) / 100.0, 1.0) * (1.0 if i < adim / 2 else max(0.02, 2.0 * (1.0 - i / adim)))
        for o, l0 in zip(opts, (0.015, 2e-3)):
            o.param_groups[0]["lr"] = l0 * carpan
        F.cross_entropy(M(X[:, :-1], adim_tohum=(tohum * 99991 + i)).flatten(0, 1), X[:, 1:].flatten()).backward()
        nn.utils.clip_grad_norm_(M.parameters(), 1.0)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        if (i + 1) % 500 == 0:
            M.eval()
            b_ara, k_tr = web_olc(n=80)
            s_ara = {u: s3_olc(u, adet=60) for u in (8, 16, 32, 64)}
            M.train()
            print(f"  [{kol_ad} adım {i+1:4d}] BPB={b_ara} | S3={s_ara} | TR_kapi=({k_tr['cik_kapi_ort']},{k_tr['hipo_kapi_ort']}) | {time.time()-t0:.0f}s", flush=True)

    M.eval()
    bpb_son, kapi_tr = web_olc(n=160)
    s3_son = {}
    kapi_s3 = None
    for u in (8, 16, 32, 64, 128, 256):
        if u == 16:
            s3_son[u], kapi_s3 = s3_olc(u, adet=120, kapi_rapor=True)
        else:
            s3_son[u] = s3_olc(u, adet=120)

    rapor = {
        "ad": kol_ad,
        "ikili_kapi": ikili_kapi,
        "muon_kipi": muon_kipi,
        "tohum": tohum,
        "bellek": M.durum_sayisi(),
        "bpb": bpb_son,
        "s3": s3_son,
        "kapi_turkce": kapi_tr,
        "kapi_s3_16": kapi_s3,
        "sure_sn": round(time.time() - t0, 1),
    }
    os.makedirs(os.path.join(CINAR_DIR, "kos"), exist_ok=True)
    out_p = os.path.join(CINAR_DIR, "kos", f"{kol_ad}_t{tohum}.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(rapor, f, ensure_ascii=False, indent=2)
    print(f">>> BİTTİ {kol_ad}: BPB={bpb_son} | S3={s3_son}", flush=True)
    print(f"    Kapı Türkçe: {kapi_tr}", flush=True)
    print(f"    Kapı S3(16): {kapi_s3}", flush=True)
    print(f"    Kaydedildi : {out_p}", flush=True)
    return rapor


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kol", default="hepsi", choices=["hepsi", "proj_muon_ikilikapi", "tam_muon_ikilikapi", "adamw_kapisiz"])
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--cihaz", default="xpu")
    args = ap.parse_args()

    test_sifir_kapi_cpu()
    if args.cihaz == "xpu":
        torch.xpu.set_per_process_memory_fraction(0.55)

    plan = [
        ("v23_proj_muon_ikilikapi", True, "proj"),
        ("v23_tam_muon_ikilikapi", True, "hepsi"),
        ("v23_adamw_kapisiz", False, "yok"),
    ]
    for ad, ik, mk in plan:
        if args.kol == "hepsi" or ad.endswith(args.kol):
            kos_kol(ad, ikili_kapi=ik, muon_kipi=mk, tohum=args.tohum, cihaz=args.cihaz)
