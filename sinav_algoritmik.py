"""ÇINAR Algoritmik Genelleme ve Pencere Kararlılığı Sınavları (5 Eksenin Algoritmik 3 Ekseni):

1) --mod s3      : Değişmeli olmayan S3 permütasyon durum takibi (eğitim <=16, sınav 16/32/64/128).
                   DÜŞÜN Bulgu 30'da saf Hipokamp burada çökmüştü (%27-48), ÇINAR Korteks+Hipokamp test edilir.
2) --mod mqar    : Çoklu anahtar-değer olgusal hatırlama (V=2048, T=256, KV=64).
                   DÜŞÜN Bulgu 30'da yoğun DeltaProduct burada saf Hipokamp'ın gerisinde kalmıştı.
3) --mod dil_elde: Türkçe Dil Modeli (BPB) + 8->64/128/256/400 basamak ZOR uzun elde zinciri +
                   Farklı test pencerelerinde (W=4, 8, 32, 64, 256) kararlılık (DÜŞÜN Bulgu 32 çözümü!).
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
sys.path.insert(0, CINAR_DIR)

from katmanlar import Muon, Norm, CiftHafizaBlok, KademeliDikkatBlok, BelirsizlikKatlaBlok  # noqa: E402


class AlgoritmikModel(nn.Module):
    """Saf sinir omurgası karşılaştırması: cinar | hipo | delta | melez_sabit | duz."""
    def __init__(self, V, d=128, n=4, h=4, T_max=1024, kol="cinar", katla_tur=2):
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
            elif kol == "hipo":
                bl.append(CiftHafizaBlok(d, tur="hipo"))
            elif kol == "delta":
                bl.append(CiftHafizaBlok(d, tur="delta"))
            elif kol == "melez_sabit":
                bl.append(CiftHafizaBlok(d, tur="hipo") if i % 2 == 0 else KademeliDikkatBlok(d, h=h, tam=False, w_varsayilan=8))
            elif kol == "cinar":
                bl.append(CiftHafizaBlok(d, tur="cift") if i % 2 == 0 else KademeliDikkatBlok(d, h=h, tam=False, w_varsayilan=16))
            elif kol == "cinar_saf_hafiza":
                bl.append(CiftHafizaBlok(d, tur="cift"))
            else:
                raise ValueError(kol)
        self.b = nn.ModuleList(bl)
        self.katla = BelirsizlikKatlaBlok(d, noz=0, tur=katla_tur if kol.startswith("cinar") else 0)
        self.s = Norm(d)
        self.cik = nn.Linear(d, V, bias=False)
        if V > 4096:                                                  # dil modelinde bağlı çıkış, MQAR/S3'te ayrı çıkış (mqar.py standardı)
            self.cik.weight = self.gom.weight
        self.w_zorla = None

    def durum_sayisi(self, T_ref=256):
        top = 0
        for b in self.b:
            if isinstance(b, CiftHafizaBlok):
                top += b.durum_boyutu()
            elif b.tam:
                top += 2 * T_ref * (b.h * b.dh)
            else:
                ws = b.pencere_listesi()
                top += 2 * sum(ws) * b.dh
        return top

    def forward(self, x, adim_tohum=None):
        L = x.shape[1]
        z = self.gom(x) * (8.0 if self.gom.num_embeddings > 4096 else 1.0)
        w_din, tumu_ayni = None, False
        if self.w_zorla is not None:
            w_din, tumu_ayni = self.w_zorla, True
        elif self.kol == "melez_sabit":
            w_din, tumu_ayni = 8, True
        elif self.training and self.kol == "cinar":
            rng = random.Random(adim_tohum) if adim_tohum is not None else random
            if rng.random() < 0.20:
                w_din, tumu_ayni = 4, True
            else:
                w_din = rng.choice([4, 8, 16, 32])

        orta = len(self.b) // 2
        for i, blok in enumerate(self.b):
            if i == orta and self.katla.tur > 0:
                z = self.katla(z)
            if isinstance(blok, CiftHafizaBlok):
                z = blok(z)
            else:
                z = blok(z, self.co[:L], self.si[:L], w_dinamik=w_din, tumu_ayni=tumu_ayni)
        return self.cik(self.s(z))


# ---- 1. S3 Permütasyon Bileşimi Sınavı ----
P3 = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
S3_TAB = torch.tensor([[P3.index(tuple(P3[a][P3[b][i]] for i in range(3))) for b in range(6)] for a in range(6)])


def s3_veri(n, uz, g):
    e = torch.randint(0, 6, (n, uz), generator=g)
    y = torch.empty_like(e)
    s = torch.zeros(n, dtype=torch.long)
    for i in range(uz):
        s = S3_TAB[s, e[:, i]]
        y[:, i] = s
    return e + 1, y + 8


def kos_s3(kol, adim=3000, tohum=0, cihaz="xpu"):
    dev = torch.device(cihaz)
    torch.manual_seed(tohum)
    # Saf hafıza katmanları karşılaştırması (mqar/s3.py standardı: L=2, d=128, eğitim <=16)
    m_kol = "cinar_saf_hafiza" if kol == "cinar" else kol
    M = AlgoritmikModel(V=16, d=128, n=2, h=4, T_max=256, kol=m_kol, katla_tur=0).to(dev)
    opt = torch.optim.AdamW(M.parameters(), lr=1e-3, betas=(0.9, 0.98), weight_decay=0.1)
    g = torch.Generator().manual_seed(tohum)
    t0 = time.time()
    for i in range(adim):
        lr = 1e-3 * min((i + 1) / 150, 1.0) * 0.5 * (1.0 + math.cos(math.pi * i / adim))
        for pg in opt.param_groups:
            pg["lr"] = lr
        uz = random.Random(i * 13 + tohum).randint(4, 16)
        x, y = s3_veri(64, uz, g)
        F.cross_entropy(M(x.to(dev)).flatten(0, 1), y.to(dev).flatten()).backward()
        nn.utils.clip_grad_norm_(M.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

    M.eval()
    sonuc = {}
    with torch.no_grad():
        for u in (16, 32, 64, 128):
            x, y = s3_veri(256, u, torch.Generator().manual_seed(999 + u))
            p = torch.cat([M(a.to(dev)).argmax(-1).cpu() for a in x.split(64)])
            sonuc[u] = round(100.0 * float((p[:, -1] == y[:, -1]).float().mean().item()), 1)
    print(f"[S3 | {kol:12s}] durum={M.durum_sayisi(128):,} | 16:{sonuc[16]}% 32:{sonuc[32]}% 64:{sonuc[64]}% 128:{sonuc[128]}% | {time.time()-t0:.0f}s", flush=True)
    return sonuc


# ---- 2. MQAR Çoklu Hatırlama Sınavı ----
def mqar_veri(n, g, V=2048, T=256, kv=64):
    x = torch.zeros(n, T, dtype=torch.long)
    y = torch.full((n, T), -100, dtype=torch.long)
    yer = (T - 2 * kv) // 2
    for i in range(n):
        k = torch.randperm(V // 2 - 1, generator=g)[:kv] + 1
        v = torch.randint(V // 2, V, (kv,), generator=g)
        x[i, 0:2 * kv:2], x[i, 1:2 * kv:2] = k, v
        p = 2 * kv + 2 * torch.randperm(yer, generator=g)[:kv]
        s = torch.randperm(kv, generator=g)
        x[i, p], y[i, p] = k[s], v[s]
    return x, y


def kos_mqar(kol, adim=2500, tohum=0, cihaz="xpu"):
    dev = torch.device(cihaz)
    torch.manual_seed(tohum)
    m_kol = "cinar_saf_hafiza" if kol == "cinar" else kol
    M = AlgoritmikModel(V=2048, d=128, n=4, h=4, T_max=256, kol=m_kol, katla_tur=0).to(dev)
    lr0 = 3e-4 if kol == "delta" else 1e-3
    opt = torch.optim.AdamW(M.parameters(), lr=lr0, betas=(0.9, 0.98), weight_decay=0.1)
    g = torch.Generator().manual_seed(tohum)
    t0 = time.time()
    for i in range(adim):
        lr = lr0 * min((i + 1) / 150, 1.0) * 0.5 * (1.0 + math.cos(math.pi * i / adim))
        for pg in opt.param_groups:
            pg["lr"] = lr
        kv = random.Random(i * 7 + tohum).choice([16, 32, 64])
        x, y = mqar_veri(64, g, kv=kv)
        F.cross_entropy(M(x.to(dev)).flatten(0, 1), y.to(dev).flatten(), ignore_index=-100).backward()
        nn.utils.clip_grad_norm_(M.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

    M.eval()
    sonuc = {}
    with torch.no_grad():
        for kv in (16, 32, 64):
            x, y = mqar_veri(128, torch.Generator().manual_seed(12345 + kv), kv=kv)
            m = y != -100
            p = torch.cat([M(a.to(dev)).argmax(-1).cpu() for a in x.split(64)])
            sonuc[kv] = round(100.0 * float((p[m] == y[m]).float().mean().item()), 1)
    print(f"[MQAR | {kol:12s}] durum={M.durum_sayisi(256):,} | kv16:{sonuc[16]}% kv32:{sonuc[32]}% kv64:{sonuc[64]}% | {time.time()-t0:.0f}s", flush=True)
    return sonuc


# ---- 3. Türkçe Dil Modeli + 400 Basamak ZOR Elde + Pencere Kararlılığı (Bulgu 26 + 32) ----
RA = list(range(63950, 63960))
RB = list(range(63960, 63970))
RAKAM = list(range(63980, 63990))
BAS, SON, ESIT = 63990, 63991, 63992


def elde_dizisi(n, r, zor=False):
    a = [r.randrange(10) for _ in range(n)]
    b = [r.randrange(10) for _ in range(n)]
    if zor:
        a[0] = r.randrange(1, 10)
        b[0] = r.randrange(10 - a[0], 10)
        for i in range(1, n):
            a[i] = r.randrange(10)
            b[i] = 9 - a[i]
        if r.random() < 0.5:
            b[0] = r.randrange(0, 10 - a[0])
    c = 0
    for i in range(n):
        c = (a[i] + b[i] + c) // 10
    x = [BAS]
    for i in range(n):
        x += [RA[a[i]], RB[b[i]]]
    x.append(ESIT)
    hedef_konum = len(x) - 1
    return x + [RAKAM[c], SON], (hedef_konum, c)


def elde_yigini(adet, r, T=256, uz=8):
    X = []
    for _ in range(adet):
        d = []
        while True:
            x, _ = elde_dizisi(r.randint(1, uz), r, zor=(r.random() < 0.5))
            if len(d) + len(x) > T + 1:
                break
            d += x
        X.append(d + [SON] * (T + 1 - len(d)))
    return torch.tensor(X, dtype=torch.long)


@torch.no_grad()
def elde_sinavi(M, n, dev, adet=100):
    r = random.Random(f"cinar_zor_{n}")
    dogru = 0
    for _ in range(adet):
        x, (k, v) = elde_dizisi(n, r, zor=True)
        xt = torch.tensor([x[:-1]], dtype=torch.long, device=dev)
        tahmin = int(M(xt)[0, k].argmax(-1).item())
        dogru += int(tahmin == RAKAM[v])
    return round(100.0 * dogru / adet, 1)


def kos_dil_elde(kol, adim=1500, tohum=0, cihaz="xpu"):
    dev = torch.device(cihaz)
    with np.load(os.environ.get("CINAR_DATA", os.path.join(CINAR_DIR, "data", "dusun_veri.npz"))) as z:
        D, web, pb = z["egitim"], z["web"].astype(np.int64), z["bayt"].astype(np.int64)
    torch.manual_seed(tohum)
    rr = random.Random(tohum)
    T, B, GS = 256, 8, 2
    M = AlgoritmikModel(V=64000, d=256, n=4, h=4, T_max=1024, kol=kol, katla_tur=2).to(dev)
    gv = [p for n, p in M.named_parameters() if p.ndim == 2 and "gom" not in n]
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
        X = torch.cat([X_dil, elde_yigini(GS, rr, T=T, uz=8)], dim=0).to(dev)
        carpan = min((i + 1) / 100.0, 1.0) * (1.0 if i < adim / 2 else max(0.02, 2.0 * (1.0 - i / adim)))
        for o, l0 in zip(opts, (0.015, 2e-3)):
            o.param_groups[0]["lr"] = l0 * carpan
        kayip = F.cross_entropy(M(X[:, :-1], adim_tohum=(tohum * 99991 + i)).flatten(0, 1), X[:, 1:].flatten())
        if M.katla.tur > 0 and M.katla.son_kapi_ort is not None:
            kayip = kayip + 0.015 * M.katla.son_kapi_ort
        kayip.backward()
        nn.utils.clip_grad_norm_(M.parameters(), 1.0)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)

    M.eval()
    M.w_zorla = None
    bpb0 = web_bpb()
    uzun_elde = {u: elde_sinavi(M, u, dev) for u in (8, 64, 128, 256, 400)}
    pencereler = {}
    if kol in ("cinar", "melez_sabit"):
        for w in (4, 8, 32, 64, 256):
            M.w_zorla = w
            pencereler[w] = {"bpb": web_bpb(), "zor64": elde_sinavi(M, 64, dev)}
        M.w_zorla = None

    sure = round(time.time() - t0, 1)
    print(f"[DİL+ELDE | {kol:12s}] bellek/T256={M.durum_sayisi(256):,} | BPB={bpb0} | ZOR elde {uzun_elde} | {sure}s", flush=True)
    if pencereler:
        print(f"  Pencere taraması ({kol}): " + " | ".join(f"W={w}: BPB {v['bpb']} elde64 {v['zor64']}%" for w, v in pencereler.items()), flush=True)
    return {"kol": kol, "bellek_t256": M.durum_sayisi(256), "bpb": bpb0, "zor_elde": uzun_elde, "pencereler": pencereler, "sure_sn": sure}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mod", required=True, choices=["s3", "mqar", "dil_elde", "hepsi"])
    ap.add_argument("--cihaz", default="xpu")
    ap.add_argument("--tohum", type=int, default=0)
    args = ap.parse_args()
    if args.cihaz == "xpu":
        torch.xpu.set_per_process_memory_fraction(0.55)

    os.makedirs(os.path.join(CINAR_DIR, "kos"), exist_ok=True)
    tum_sonuc = {}
    if args.mod in ("s3", "hepsi"):
        tum_sonuc["s3"] = {k: kos_s3(k, cihaz=args.cihaz, tohum=args.tohum) for k in ("hipo", "delta", "cinar")}
    if args.mod in ("mqar", "hepsi"):
        tum_sonuc["mqar"] = {k: kos_mqar(k, cihaz=args.cihaz, tohum=args.tohum) for k in ("hipo", "delta", "cinar")}
    if args.mod in ("dil_elde", "hepsi"):
        tum_sonuc["dil_elde"] = {k: kos_dil_elde(k, cihaz=args.cihaz, tohum=args.tohum) for k in ("duz", "melez_sabit", "cinar")}

    out_f = os.path.join(CINAR_DIR, "kos", f"algoritmik_{args.mod}_t{args.tohum}.json")
    with open(out_f, "w", encoding="utf-8") as f:
        json.dump(tum_sonuc, f, ensure_ascii=False, indent=2)
    print("Algoritmik sınav sonuçları kaydedildi:", out_f, flush=True)
