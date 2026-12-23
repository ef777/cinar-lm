"""Dual-gate model and S3 generators shared by the training experiments."""
import itertools
import random
import torch
import torch.nn as nn
import torch.nn.functional as F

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


class CinarS3HafizaBlok(nn.Module):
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


class CinarS3Model(nn.Module):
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
                bl.append(CinarS3HafizaBlok(d, hg=hg, kapi_kipi=kapi_kipi, kapi_bias=kapi_bias, aci_olcek=aci_olcek, durum_sifir=durum_sifir) if i % 2 == 0 else KademeliDikkatBlok(d, h=h, tam=False, w_varsayilan=8))
        self.b = nn.ModuleList(bl)
        self.s = Norm(d)
        self.cik = nn.Linear(d, V, bias=False)
        self.cik.weight = self.gom.weight

    def durum_sayisi(self, T_ref=256):
        top = 0
        for b in self.b:
            if isinstance(b, (CinarS3HafizaBlok, CiftHafizaBlok)):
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
            if isinstance(b, (CinarS3HafizaBlok, CiftHafizaBlok)):
                z = b(z)
            else:
                z = b(z, self.co[:L], self.si[:L], w_dinamik=w_din, tumu_ayni=True)
        return self.cik(self.s(z))

    def kapi_istatistik(self, konum_maske=None):
        ck, hk = [], []
        m_cpu = konum_maske.detach().cpu() if konum_maske is not None else None
        for b in self.b:
            if isinstance(b, CinarS3HafizaBlok):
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
        modeller[kk] = CinarS3Model(V=1024, d=64, n=2, h=4, hg=4, omurga="cinar", kapi_kipi=kk)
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
