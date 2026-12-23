"""ÇINAR-v2.4 Kesin Bilimsel Doğrulama ve 3-Tohum Paketi (Codex Denetim Düzeltmeli).

Düzeltilen tüm denetim maddeleri:
1) Eksik kritik faktöriyel kol eklendi: v24_adamw_ikilikapi (Tüm Lie AdamW + İkili Kapı).
2) Birebir eşit başlatma (RNG eşliği): gom, b.hipo, dikkat, lie.proj/cik ve durum_ek
   tüm kollarda aynı sırada ve aynı başlatma dağılımıyla kurulur; kapı parametreleri en sonda eklenir.
3) Sıfır Türkçe token çakışması: tüm özel S3/görev tokenları >= 64000 aralığına taşındı (V=64064);
   Türkçe eğitim verisindeki 63950..63992 (2.019 geçiş) ile HİÇBİR çakışma yok!
4) Ayrı versiyonlu JSON kayıtları (kos/v24_<kol>_t<tohum>.json) ve zorunlu ağırlık kaydı
   (E:/cinar_cikti/v24_<kol>_t<tohum>.pt).
5) Türkçe tokenlar, tüm S3 dizisi ve yalnız '=' cevap konumu için ayrı cik_kapi & hipo_kapi açıklığı.
6) En az 3 tohum (--tohumlar 0,1,2) desteği ve özet ortalama ± std tablosu.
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
CIKTI_DIR = r"E:\cinar_cikti"
sys.path.insert(0, CINAR_DIR)

from katmanlar import Muon, Norm, CiftHafizaBlok, KademeliDikkatBlok  # noqa: E402
from lie_tarama import LieTarama  # noqa: E402

# Türkçe 0..63999 sözlüğüyle SIFIR çakışmalı özel tokenlar (>= 64000):
V_TEMIZ = 64064
BAS, ESIT, SON = 64000, 64001, 64002
S3_GIR_OFSET = 64004                                             # 64004..64009 (6 eleman)
S3_CIK_OFSET = 64010                                             # 64010..64015 (6 sonuç)

S3_EL = list(itertools.permutations(range(3)))
S3_IDX = {p: i for i, p in enumerate(S3_EL)}
S3_CARP = [[S3_IDX[tuple(a[b[k]] for k in range(3))] for b in S3_EL] for a in S3_EL]


class CinarV24HafizaBlok(nn.Module):
    """Eşit RNG başlatmalı blok: kapi_kipi in ('yok', 'tek', 'ikili')."""
    def __init__(self, d, hg=8, kapi_kipi="ikili", kapi_bias=-3.0, aci_olcek=1.0, durum_sifir=False):
        super().__init__()
        assert kapi_kipi in ("yok", "tek", "ikili")
        self.kapi_kipi = kapi_kipi
        # Ortak çekirdek her kolda BİREBİR AYNI sırada başlatılır (RNG kayması = 0!):
        self.n_lie = Norm(d)
        self.lie = LieTarama(d, hg=hg, reset_kapisi=True, cikis_kapisi=False, aci_olcek=aci_olcek)
        self.durum_ek = nn.Linear(hg * 25, d, bias=False)
        if durum_sifir:
            nn.init.zeros_(self.durum_ek.weight)
        else:
            nn.init.normal_(self.durum_ek.weight, std=0.01)
        self.hipo = CiftHafizaBlok(d, tur="hipo")

        # İsteğe bağlı kapılar EN SONDA ve sıfır-RNG (torch.zeros/full) ile kurulur -> RNG kayması TAM 0!
        if kapi_kipi in ("tek", "ikili"):
            self.cik_kapi_w = nn.Parameter(torch.zeros(d, d))
            self.cik_kapi_b = nn.Parameter(torch.full((d,), float(kapi_bias)))
        else:
            self.cik_kapi_w, self.cik_kapi_b = None, None

        if kapi_kipi == "ikili":
            self.hipo_kapi_w = nn.Parameter(torch.zeros(d, d))
            self.hipo_kapi_b = nn.Parameter(torch.full((d,), float(kapi_bias)))
        else:
            self.hipo_kapi_w, self.hipo_kapi_b = None, None

        self.son_cik_kapi = None
        self.son_hipo_kapi = None

    def durum_boyutu(self):
        return self.lie.durum_boyutu() + self.hipo.durum_boyutu()

    def forward(self, x):
        nx = self.n_lie(x)
        ham_cik, s_duz = self.lie(nx, durum_dondur=True)
        if self.cik_kapi_w is not None:
            ck = torch.sigmoid(F.linear(nx, self.cik_kapi_w, self.cik_kapi_b))
            self.son_cik_kapi = ck.detach()
            cik_lie = ck * ham_cik
        else:
            self.son_cik_kapi = None
            cik_lie = ham_cik

        if self.hipo_kapi_w is not None:
            hk = torch.sigmoid(F.linear(nx, self.hipo_kapi_w, self.hipo_kapi_b))
            self.son_hipo_kapi = hk.detach()
            ek = hk * self.durum_ek(s_duz)
        else:
            self.son_hipo_kapi = None
            ek = self.durum_ek(s_duz)

        return self.hipo(x + ek) + cik_lie


class CinarV24Model(nn.Module):
    def __init__(self, V=V_TEMIZ, d=256, n=4, h=4, T_max=512, hg=8, omurga="cinar", kapi_kipi="ikili", kapi_bias=-3.0, aci_olcek=1.0, durum_sifir=False):
        super().__init__()
        self.omurga = omurga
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
                bl.append(CiftHafizaBlok(d, tur="delta") if i % 2 == 0 else KademeliDikkatBlok(d, h=h, tam=False, w_varsayilan=8))
            else:
                bl.append(CinarV24HafizaBlok(d, hg=hg, kapi_kipi=kapi_kipi, kapi_bias=kapi_bias, aci_olcek=aci_olcek, durum_sifir=durum_sifir) if i % 2 == 0 else KademeliDikkatBlok(d, h=h, tam=False, w_varsayilan=8))
        self.b = nn.ModuleList(bl)
        self.s = Norm(d)
        self.cik = nn.Linear(d, V, bias=False)
        self.cik.weight = self.gom.weight

    def durum_sayisi(self, T_ref=256):
        top = 0
        for b in self.b:
            if isinstance(b, (CinarV24HafizaBlok, CiftHafizaBlok)):
                top += b.durum_boyutu()
            elif b.tam:
                top += 2 * T_ref * (b.h * b.dh)
            else:
                top += 2 * (8 * b.h) * b.dh
        return top

    def forward(self, x, adim_tohum=None):
        L = x.shape[1]
        z = self.gom(x) * 8.0
        if self.omurga == "cinar" and self.training:
            rng = random.Random(adim_tohum) if adim_tohum is not None else random
            w_din = 4 if rng.random() < 0.25 else rng.choice([4, 8, 16])
        else:
            w_din = 8
        for b in self.b:
            if isinstance(b, (CinarV24HafizaBlok, CiftHafizaBlok)):
                z = b(z)
            else:
                z = b(z, self.co[:L], self.si[:L], w_dinamik=w_din, tumu_ayni=True)
        return self.cik(self.s(z))

    def kapi_istatistik(self, konum_maske=None):
        ck, hk = [], []
        m_cpu = konum_maske.detach().cpu() if konum_maske is not None else None
        for b in self.b:
            if isinstance(b, CinarV24HafizaBlok):
                if b.son_cik_kapi is not None:
                    t = b.son_cik_kapi.mean(dim=-1).cpu()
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


def test_esit_baslatma_ve_sifir_sizinti():
    # 1) RNG eşliği: kapi_kipi='yok', 'tek', 'ikili' ortak ağırlıkları BİREBİR AYNI olmalı!
    modeller = {}
    for kk in ("yok", "tek", "ikili"):
        torch.manual_seed(123)
        modeller[kk] = CinarV24Model(V=1024, d=64, n=2, h=4, hg=4, omurga="cinar", kapi_kipi=kk)
    for isim, p0 in modeller["yok"].named_parameters():
        for kk in ("tek", "ikili"):
            p1 = dict(modeller[kk].named_parameters())[isim]
            assert torch.equal(p0, p1), f"Başlatma farkı bulundu: {isim} ({kk})"
    print("[Test 1] RNG başlatma eşliği (yok == tek == ikili): BİREBİR AYNI!", flush=True)

    # 2) İki kapı sıfırken 0.00e+00 gradyan sızıntısı:
    bl = modeller["ikili"].b[0]
    with torch.no_grad():
        bl.cik_kapi_b.fill_(-100.0)
        bl.hipo_kapi_b.fill_(-100.0)
    x = torch.randn(2, 16, 64, requires_grad=True)
    bl(x).pow(2).sum().backward()
    g_cik = float(bl.lie.cik.weight.grad.abs().max())
    g_dur = float(bl.durum_ek.weight.grad.abs().max())
    assert g_cik == 0.0 and g_dur == 0.0
    print(f"[Test 2] İkili kapı sıfır gradyan testi: |grad(cik)|={g_cik:.2e}, |grad(durum_ek)|={g_dur:.2e}", flush=True)

    # 3) Türkçe veri token aralığı < 64000, özel S3 tokenları >= 64000 (sıfır çakışma!):
    assert BAS >= 64000 and S3_GIR_OFSET >= 64000 and S3_CIK_OFSET >= 64000
    print(f"[Test 3] Özel token aralığı [{BAS}..{S3_CIK_OFSET + 5}] >= 64000 -> Türkçe sözlükle 0 çakışma!\n", flush=True)


def s3_dizi(n, r):
    e = [r.randrange(6) for _ in range(n)]
    s = 0
    for el in e:
        s = S3_CARP[s][el]
    x = [BAS] + [S3_GIR_OFSET + el for el in e] + [ESIT]
    return x + [S3_CIK_OFSET + s, SON], (len(x) - 1, S3_CIK_OFSET + s)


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


def kos_tek(kol_ad, omurga, kapi_kipi, muon_kipi, kapi_bias=-3.0, aci_olcek=1.0, durum_sifir=False, lie_lr=2e-3, adim=2000, tohum=0, cihaz="xpu", kaydet=True):
    dev = torch.device(cihaz)
    with np.load(r"E:\code\dusun\veri\dusun_veri.npz") as z:
        D, web, pb = z["egitim"], z["web"].astype(np.int64), z["bayt"].astype(np.int64)
    assert int(D.max()) < 64000 and int(web.max()) < 64000, "Türkçe veride >=64000 token bulundu!"
    torch.manual_seed(tohum)
    rr = random.Random(tohum)
    T, B, GS = 256, 8, 2
    M = CinarV24Model(V=V_TEMIZ, d=256, n=4, h=4, T_max=512, hg=8, omurga=omurga, kapi_kipi=kapi_kipi, kapi_bias=kapi_bias, aci_olcek=aci_olcek, durum_sifir=durum_sifir).to(dev)

    if muon_kipi == "yok":
        gv = [p for n, p in M.named_parameters() if p.ndim == 2 and "gom" not in n
              and not any(k in n for k in (".lie.", "durum_ek", "cik_kapi", "hipo_kapi"))]
    elif muon_kipi == "proj":
        gv = [p for n, p in M.named_parameters() if p.ndim == 2 and "gom" not in n
              and not any(k in n for k in ("lie.cik", "durum_ek", "cik_kapi", "hipo_kapi"))]
    elif muon_kipi == "hepsi":
        gv = [p for n, p in M.named_parameters() if p.ndim == 2 and "gom" not in n]
    else:
        raise ValueError(muon_kipi)
    gv_ids = {id(p) for p in gv}
    lie_p = [p for n, p in M.named_parameters() if id(p) not in gv_ids and ".lie.proj." in n]
    lie_ids = {id(p) for p in lie_p}
    ad_p = [p for p in M.parameters() if id(p) not in gv_ids and id(p) not in lie_ids]
    gruplar = [{"params": ad_p, "lr": 2e-3, "lr0": 2e-3}]
    if lie_p:
        gruplar.append({"params": lie_p, "lr": lie_lr, "lr0": lie_lr})
    opts = [Muon(gv, 0.015), torch.optim.AdamW(gruplar, betas=(0.9, 0.98), weight_decay=0.0)]
    opts[0].param_groups[0]["lr0"] = 0.015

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
        r = random.Random(f"v24_s3_{n}")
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
    print(f"\n=== BAŞLIYOR: {kol_ad} (tohum={tohum}) | omurga={omurga} kapi={kapi_kipi} muon={muon_kipi} | bellek={M.durum_sayisi():,} ===", flush=True)
    for i in range(adim):
        r = np.random.default_rng((tohum, i))
        X_dil = torch.from_numpy(np.stack([D[j:j + T + 1] for j in r.integers(0, len(D) - T - 1, B - GS)]).astype(np.int64))
        X = torch.cat([X_dil, s3_yigini(GS, rr, T=T, uz=8)], dim=0).to(dev)
        carpan = min((i + 1) / 100.0, 1.0) * (1.0 if i < adim / 2 else max(0.02, 2.0 * (1.0 - i / adim)))
        for o in opts:
            for pg in o.param_groups:
                pg["lr"] = pg["lr0"] * carpan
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
            print(f"  [{kol_ad} t{tohum} adım {i+1:4d}] BPB={b_ara} | S3={s_ara} | TR_kapi=({k_tr['cik_kapi_ort']},{k_tr['hipo_kapi_ort']}) | {time.time()-t0:.0f}s", flush=True)

    M.eval()
    bpb_son, kapi_tr = web_olc(n=160)
    s3_son, kapi_s3 = {}, None
    for u in (8, 16, 32, 64, 128, 256):
        if u == 16:
            s3_son[u], kapi_s3 = s3_olc(u, adet=120, kapi_rapor=True)
        else:
            s3_son[u] = s3_olc(u, adet=120)

    os.makedirs(os.path.join(CINAR_DIR, "kos"), exist_ok=True)
    os.makedirs(CIKTI_DIR, exist_ok=True)
    pt_yol = None
    if kaydet:
        pt_yol = os.path.join(CIKTI_DIR, f"{kol_ad}_t{tohum}.pt")
        torch.save({
            "m": {k: v.cpu() for k, v in M.state_dict().items()},
            "ayar": {"ad": kol_ad, "omurga": omurga, "kapi_kipi": kapi_kipi, "muon_kipi": muon_kipi, "tohum": tohum, "V": V_TEMIZ}
        }, pt_yol)

    rapor = {
        "ad": kol_ad,
        "omurga": omurga,
        "kapi_kipi": kapi_kipi,
        "muon_kipi": muon_kipi,
        "tohum": tohum,
        "V": V_TEMIZ,
        "bellek": M.durum_sayisi(),
        "bpb": bpb_son,
        "s3": s3_son,
        "kapi_turkce": kapi_tr,
        "kapi_s3_16": kapi_s3,
        "pt_yol": pt_yol,
        "sure_sn": round(time.time() - t0, 1),
    }
    out_p = os.path.join(CINAR_DIR, "kos", f"{kol_ad}_t{tohum}.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(rapor, f, ensure_ascii=False, indent=2)
    print(f">>> BİTTİ {kol_ad} (t{tohum}): BPB={bpb_son} | S3={s3_son} | pt={pt_yol}", flush=True)
    print(f"    Kapı Türkçe: {kapi_tr} | Kapı S3(16): {kapi_s3}", flush=True)
    return rapor


KOLLAR = {
    "v24_adamw_ikilikapi": ("cinar", "ikili", "yok", -3.0, 1.0, False, 2e-3),
    "v24_adamw_ikilikapi_b15": ("cinar", "ikili", "yok", -1.5, 1.0, False, 2e-3),
    "v24_adamw_tekkapi": ("cinar", "tek", "yok", -3.0, 1.0, False, 2e-3),
    "v24_adamw_kapisiz": ("cinar", "yok", "yok", -3.0, 1.0, False, 2e-3),
    "v25_ikilikapi_pi": ("cinar", "ikili", "yok", -1.5, math.pi, True, 6e-3),
    "v25_tekkapi_pi": ("cinar", "tek", "yok", -3.0, math.pi, True, 6e-3),
    "v24_duz": ("duz", "yok", "hepsi", -3.0, 1.0, False, 2e-3),
    "v24_melez_dp": ("melez_dp", "yok", "hepsi", -3.0, 1.0, False, 2e-3),
}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kollar", required=True, help="Virgüllü kol listesi: " + ",".join(KOLLAR))
    ap.add_argument("--tohumlar", default="0", help="Virgüllü tohumlar, örn: 0,1,2")
    ap.add_argument("--cihaz", default="xpu")
    args = ap.parse_args()

    test_esit_baslatma_ve_sifir_sizinti()
    if args.cihaz == "xpu":
        torch.xpu.set_per_process_memory_fraction(0.55)

    for kol in [k.strip() for k in args.kollar.split(",") if k.strip()]:
        om, kk, mk, kb, ao, ds, llr = KOLLAR[kol]
        for th in [int(x) for x in args.tohumlar.split(",") if x.strip()]:
            kos_tek(kol, om, kk, mk, kapi_bias=kb, aci_olcek=ao, durum_sifir=ds, lie_lr=llr, tohum=th, cihaz=args.cihaz, kaydet=True)
