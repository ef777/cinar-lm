"""ÇINAR-v2 Kırılma Sınavı: NC^1-Tam S_5 (120 durum) ve Gerçek Türkçe Dil Modeli İçinde
Yalnız Son-Cevap Denetimli S_3 & S_5 Durum Takibi (DÜŞÜN Bulgu 28-29'un Aşılamayan Duvarı!).

Karşılaştırılan mimariler:
1) duz         : Tam Dikkat Transformer
2) delta       : DeltaProduct (NH=2, beta in (0,2)) — literatür en iyisi
3) cinar_v2    : ÇINAR-v2 (Blok-SO(5) LieTarama [80 float durum!] + Durum-Koşullu Seyrek Hipokamp + Kademeli SWAX)

Sınavlar:
- --mod saf_s5 : Saf S_5 permütasyon bileşimi (120 durum, şans %0.83!), eğitim <=16, sınav 16/32/64/128/256.
- --mod lm_s3  : Gerçek Türkçe LM (64k sözlük, web BPB) + yalnız son-cevap S_3 (eğitim <=8, sınav 8/16/32/64/128/256).
                 DÜŞÜN Bulgu 28-29'da hem Tam Dikkat hem DeltaProduct burada ŞANSTA (%15-28) kalmıştı!
- --mod lm_s5  : Gerçek Türkçe LM (64k sözlük, web BPB) + yalnız son-cevap S_5 (120 durum, şans %0.83!).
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


# ---- Grup Tabloları (S3: 6 durum, S5: 120 durum — NC^1-tam!) ----
S3_EL = list(itertools.permutations(range(3)))
S3_IDX = {p: i for i, p in enumerate(S3_EL)}
S3_CARP = [[S3_IDX[tuple(a[b[k]] for k in range(3))] for b in S3_EL] for a in S3_EL]

S5_EL = list(itertools.permutations(range(5)))
S5_IDX = {p: i for i, p in enumerate(S5_EL)}
S5_CARP = [[S5_IDX[tuple(a[b[k]] for k in range(5))] for b in S5_EL] for a in S5_EL]
S5_CARP_T = torch.tensor(S5_CARP, dtype=torch.long)


class CinarV2HafizaBlok(nn.Module):
    """ÇINAR-v2 Hafıza Bloğu: Blok-SO(5) LieTarama (80 float durum!) -> Durum-Koşullu Seyrek Hipokamp + SwiGLU."""

    def __init__(self, d, hg=8, hipo_var=True, reset_kapisi=True):
        super().__init__()
        self.n_lie = Norm(d)
        self.lie = LieTarama(d, hg=hg, reset_kapisi=reset_kapisi)
        self.hipo_var = hipo_var
        if hipo_var:
            self.hipo = CiftHafizaBlok(d, tur="hipo")
            # LieTarama tam-matris durumunun (hg*25) Hipokamp girişine bağlantısı (sıfır başlatmalı)
            self.durum_ek = nn.Linear(hg * 25, d, bias=False)
            nn.init.zeros_(self.durum_ek.weight)
        else:
            self.n2 = Norm(d)
            m = (d * 8 // 3 + 63) // 64 * 64
            self.w13 = nn.Linear(d, 2 * m, bias=False)
            self.w2 = nn.Linear(m, d, bias=False)
            nn.init.zeros_(self.w2.weight)

    def durum_boyutu(self):
        return self.lie.durum_boyutu() + (self.hipo.durum_boyutu() if self.hipo_var else 0)

    def forward(self, x, surpriz=None):
        cik_lie, s_norm = self.lie(self.n_lie(x), durum_dondur=True)
        if self.hipo_var:
            return self.hipo(x + self.durum_ek(s_norm), surpriz=surpriz) + cik_lie
        x = x + cik_lie
        g, u = self.w13(self.n2(x)).chunk(2, dim=-1)
        return x + self.w2(F.silu(g) * u)


class CinarV2Model(nn.Module):
    def __init__(self, V, d=256, n=4, h=4, T_max=1024, kol="cinar_v2", hg=16, hipo_var=True, reset_kapisi=True):
        super().__init__()
        self.kol = kol
        self.gom = nn.Embedding(V, d)
        nn.init.normal_(self.gom.weight, std=0.02)
        dh = d // h
        f = torch.outer(torch.arange(T_max).float(), 10000.0 ** (-torch.arange(0, dh, 2).float() / dh))
        self.register_buffer("co", f.cos(), persistent=False)
        self.register_buffer("si", f.sin(), persistent=False)

        bl = []
        for i in range(n):
            if kol == "duz":
                bl.append(KademeliDikkatBlok(d, h=h, tam=True))
            elif kol == "delta":
                bl.append(CiftHafizaBlok(d, tur="delta"))
            elif kol == "lie_saf":
                bl.append(CinarV2HafizaBlok(d, hg=hg, hipo_var=False, reset_kapisi=reset_kapisi))
            elif kol == "cinar_v2":
                if i % 2 == 0:
                    bl.append(CinarV2HafizaBlok(d, hg=hg, hipo_var=hipo_var, reset_kapisi=reset_kapisi))
                else:
                    bl.append(KademeliDikkatBlok(d, h=h, tam=False, w_varsayilan=16))
            elif kol == "melez_dp":
                if i % 2 == 0:
                    bl.append(CiftHafizaBlok(d, tur="delta"))
                else:
                    bl.append(KademeliDikkatBlok(d, h=h, tam=False, w_varsayilan=8))
            else:
                raise ValueError(kol)
        self.b = nn.ModuleList(bl)
        self.s = Norm(d)
        self.cik = nn.Linear(d, V, bias=False)
        if V > 4096:
            self.cik.weight = self.gom.weight
        self.w_zorla = None

    def durum_sayisi(self, T_ref=256):
        top = 0
        for b in self.b:
            if isinstance(b, (CiftHafizaBlok, CinarV2HafizaBlok)):
                top += b.durum_boyutu()
            elif b.tam:
                top += 2 * T_ref * (b.h * b.dh)
            else:
                top += 2 * sum(b.pencere_listesi()) * b.dh
        return top

    def forward(self, x, adim_tohum=None):
        L = x.shape[1]
        z = self.gom(x) * (8.0 if self.gom.num_embeddings > 4096 else 1.0)
        w_din, tumu_ayni = None, False
        if self.w_zorla is not None:
            w_din, tumu_ayni = self.w_zorla, True
        elif self.kol in ("melez_dp", "cinar_v2") and not self.training:
            w_din, tumu_ayni = 8, True                                   # eval'de tutarlı tek-düze W=8!
        elif self.kol == "melez_dp":
            w_din, tumu_ayni = 8, True
        elif self.training and self.kol == "cinar_v2":
            rng = random.Random(adim_tohum) if adim_tohum is not None else random
            tumu_ayni = True
            if rng.random() < 0.25:
                w_din = 4
            else:
                w_din = rng.choice([4, 8, 16])

        for b in self.b:
            if isinstance(b, (CiftHafizaBlok, CinarV2HafizaBlok)):
                z = b(z)
            else:
                z = b(z, self.co[:L], self.si[:L], w_dinamik=w_din, tumu_ayni=tumu_ayni)
        return self.cik(self.s(z))


# ---- 1. Saf S5 (120 durum, NC^1-tam) ----
def s5_veri(n, uz, g):
    e = torch.randint(0, 120, (n, uz), generator=g)
    y = torch.empty_like(e)
    s = torch.zeros(n, dtype=torch.long)
    for i in range(uz):
        s = S5_CARP_T[s, e[:, i]]
        y[:, i] = s
    return e + 1, y + 122                                        # girdi 1..120, hedef 122..241


def kos_saf_s5(kol, adim=4000, tohum=0, cihaz="xpu"):
    dev = torch.device(cihaz)
    torch.manual_seed(tohum)
    m_kol = "lie_saf" if kol == "cinar_v2" else kol
    M = CinarV2Model(V=256, d=128, n=2, h=4, T_max=512, kol=m_kol, hg=8, hipo_var=False, reset_kapisi=False).to(dev)
    lr0 = 3e-3 if m_kol == "lie_saf" else 1e-3
    opt = torch.optim.AdamW(M.parameters(), lr=lr0, betas=(0.9, 0.98), weight_decay=0.01)
    g = torch.Generator().manual_seed(tohum)
    t0 = time.time()
    for i in range(adim):
        lr = lr0 * min((i + 1) / 150, 1.0) * 0.5 * (1.0 + math.cos(math.pi * i / adim))
        for pg in opt.param_groups:
            pg["lr"] = lr
        # S5 (120 eleman): ilk %25 adımda kısa (2..6) ile 120 üretecin çarpımını hızlıca kavra, sonra 2..16!
        max_u = 6 if i < adim // 4 else 16
        uz = random.Random(i * 19 + tohum).randint(2, max_u)
        x, y = s5_veri(64, uz, g)
        F.cross_entropy(M(x.to(dev)).flatten(0, 1), y.to(dev).flatten()).backward()
        nn.utils.clip_grad_norm_(M.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if (i + 1) % 1000 == 0:
            M.eval()
            with torch.no_grad():
                ara = {}
                for u in (16, 32, 64, 128, 256):
                    xa, ya = s5_veri(128, u, torch.Generator().manual_seed(777 + u))
                    pa = torch.cat([M(a.to(dev)).argmax(-1).cpu() for a in xa.split(64)])
                    ara[u] = round(100.0 * float((pa[:, -1] == ya[:, -1]).float().mean().item()), 1)
            M.train()
            print(f"  [S5 | {kol:10s} adım {i+1:4d}] {ara} | {time.time()-t0:.0f}s", flush=True)

    M.eval()
    sonuc = {}
    with torch.no_grad():
        for u in (16, 32, 64, 128, 256):
            x, y = s5_veri(256, u, torch.Generator().manual_seed(777 + u))
            p = torch.cat([M(a.to(dev)).argmax(-1).cpu() for a in x.split(64)])
            sonuc[u] = round(100.0 * float((p[:, -1] == y[:, -1]).float().mean().item()), 1)
    sure = round(time.time() - t0, 1)
    print(f"[SAF S5 (120 durum, şans %0.8) | {kol:10s}] durum={M.durum_sayisi(256):,} | {sonuc} | {sure}s", flush=True)
    return {"durum": M.durum_sayisi(256), "dogruluk": sonuc, "sure_sn": sure}


# ---- 2. Gerçek Türkçe LM + Yalnız Son-Cevap S3 (veya S5) (Bulgu 28-29 Duvarı!) ----
BAS, ESIT, SON = 63990, 63991, 63992


def grup_dizi(grup, n, r):
    if grup == "s3":
        G, carp, ofset_g, ofset_c = 6, S3_CARP, 63950, 63980
    else:
        G, carp, ofset_g, ofset_c = 120, S5_CARP, 63700, 63830
    e = [r.randrange(G) for _ in range(n)]
    s = 0
    for el in e:
        s = carp[s][el]
    x = [BAS] + [ofset_g + el for el in e] + [ESIT]
    return x + [ofset_c + s, SON], (len(x) - 1, ofset_c + s)


def grup_yigini(grup, adet, r, T=256, uz=8):
    X = []
    for _ in range(adet):
        d = []
        while True:
            x, _ = grup_dizi(grup, r.randint(1, uz), r)
            if len(d) + len(x) > T + 1:
                break
            d += x
        X.append(d + [SON] * (T + 1 - len(d)))
    return torch.tensor(X, dtype=torch.long)


@torch.no_grad()
def grup_sinavi(M, grup, n, dev, adet=120):
    r = random.Random(f"lm_{grup}_{n}")
    dogru = 0
    for _ in range(adet):
        x, (k, hedef_id) = grup_dizi(grup, n, r)
        xt = torch.tensor([x[:-1]], dtype=torch.long, device=dev)
        tahmin = int(M(xt)[0, k].argmax(-1).item())
        dogru += int(tahmin == hedef_id)
    return round(100.0 * dogru / adet, 1)


def kos_lm_grup(kol, grup="s3", adim=2000, tohum=0, cihaz="xpu"):
    dev = torch.device(cihaz)
    with np.load(os.environ.get("CINAR_DATA", os.path.join(CINAR_DIR, "data", "dusun_veri.npz"))) as z:
        D, web, pb = z["egitim"], z["web"].astype(np.int64), z["bayt"].astype(np.int64)
    torch.manual_seed(tohum)
    rr = random.Random(tohum)
    T, B, GS = 256, 8, 2
    M = CinarV2Model(V=64000, d=256, n=4, h=4, T_max=512, kol=kol, hg=8, hipo_var=True, reset_kapisi=True).to(dev)
    # LieTarama çıkış/kapı ağırlıkları AdamW'de kalsın ki Muon ilk adımda gürültü patlatmasın!
    gv = [p for n, p in M.named_parameters() if p.ndim == 2 and "gom" not in n and ".lie." not in n and "durum_ek" not in n]
    gv_ids = {id(p) for p in gv}
    opts = [Muon(gv, 0.015), torch.optim.AdamW([p for p in M.parameters() if id(p) not in gv_ids], lr=2e-3, betas=(0.9, 0.98), weight_decay=0.0)]

    @torch.no_grad()
    def web_bpb(n=160):
        X = torch.from_numpy(np.stack([web[i * T:i * T + T + 1] for i in range(n)]))
        nat = 0.0
        for x in X.split(16):
            x = x.to(dev)
            nat += F.cross_entropy(M(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten(), reduction="sum").item()
        return round(nat / math.log(2) / int(pb[X[:, 1:].numpy()].sum()), 4)

    t0 = time.time()
    for i in range(adim):
        r = np.random.default_rng((tohum, i))
        X_dil = torch.from_numpy(np.stack([D[j:j + T + 1] for j in r.integers(0, len(D) - T - 1, B - GS)]).astype(np.int64))
        X = torch.cat([X_dil, grup_yigini(grup, GS, rr, T=T, uz=8)], dim=0).to(dev)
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
            ara = {u: grup_sinavi(M, grup, u, dev, adet=60) for u in (8, 16, 32, 64)}
            b_ara = web_bpb(n=80)
            M.train()
            print(f"  [LM+{grup.upper()} | {kol:10s} adım {i+1:4d}] BPB={b_ara} | {ara} | {time.time()-t0:.0f}s", flush=True)

    M.eval()
    bpb0 = web_bpb()
    sonuclar = {u: grup_sinavi(M, grup, u, dev) for u in (8, 16, 32, 64, 128, 256)}
    sure = round(time.time() - t0, 1)
    print(f"[LM+{grup.upper()} SON-CEVAP | {kol:10s}] bellek={M.durum_sayisi(256):,} | BPB={bpb0} | {sonuclar} | {sure}s", flush=True)
    return {"kol": kol, "grup": grup, "bellek": M.durum_sayisi(256), "bpb": bpb0, "dogruluk": sonuclar, "sure_sn": sure}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mod", required=True, choices=["saf_s5", "lm_s3", "lm_s5", "hepsi", "v21_hizli"])
    ap.add_argument("--cihaz", default="xpu")
    ap.add_argument("--tohum", type=int, default=0)
    args = ap.parse_args()
    if args.cihaz == "xpu":
        torch.xpu.set_per_process_memory_fraction(0.55)
    os.makedirs(os.path.join(CINAR_DIR, "kos"), exist_ok=True)
    tum = {}
    if args.mod == "v21_hizli":
        tum["lm_s3_v22"] = {"cinar_v22": kos_lm_grup("cinar_v2", grup="s3", cihaz=args.cihaz, tohum=args.tohum)}
    if args.mod in ("saf_s5", "hepsi"):
        tum["saf_s5"] = {k: kos_saf_s5(k, cihaz=args.cihaz, tohum=args.tohum) for k in ("duz", "delta", "cinar_v2")}
    if args.mod in ("lm_s3", "hepsi"):
        tum["lm_s3"] = {k: kos_lm_grup(k, grup="s3", cihaz=args.cihaz, tohum=args.tohum) for k in ("duz", "melez_dp", "cinar_v2")}
    if args.mod in ("lm_s5", "hepsi"):
        tum["lm_s5"] = {k: kos_lm_grup(k, grup="s5", cihaz=args.cihaz, tohum=args.tohum) for k in ("duz", "cinar_v2")}

    out_p = os.path.join(CINAR_DIR, "kos", f"lie_s5_{args.mod}_t{args.tohum}.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(tum, f, ensure_ascii=False, indent=2)
    print("LieTarama kırılma sınavı kaydedildi:", out_p, flush=True)
