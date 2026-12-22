"""ÇINAR — EKİN + KÖK + DÜŞÜN Birleşik Dil Mimarisi Eğitim ve Değerlendirme Motoru.

Kullanım örnekleri:
  # ÇINAR tam model (XPU'da eğitim, CPU'da arka plan sayım hazırlığı):
  python cinar.py cinar_m0 --omurga cinar --d 192 --n 6 --adim 1500 --cihaz xpu --uretici 4

  # Ablasyon: aynı boyutta düz Transformer + standart KÖK (KÖK-G eşdeğeri):
  python cinar.py kokg_m0 --omurga duz --morfo_onb 0 --surpriz 0 --katla 0 --d 192 --n 6 --adim 1500 --cihaz xpu --uretici 4
"""
import argparse
import json
import math
import os
import queue
import random
import sys
import threading
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CINAR_DIR = os.path.dirname(os.path.abspath(__file__))
KOK_DIR = os.environ.get("CINAR_KOK", os.path.join(CINAR_DIR, "extras"))
VERI_DIR = os.path.join(KOK_DIR, "veri")
CIKTI_DIR = os.environ.get("CINAR_OUTPUT", os.path.join(CINAR_DIR, "checkpoints"))
sys.path[:0] = [CINAR_DIR, KOK_DIR]

from morfo import MorfoHarita, morfo_onbellek  # noqa: E402
from katmanlar import Muon, Norm, CiftHafizaBlok, KademeliDikkatBlok, BelirsizlikKatlaBlok  # noqa: E402
from lie_tarama import LieTarama  # noqa: E402


class CinarV2Blok(nn.Module):
    """ÇINAR-v2.3 Hafıza Bloğu: Tam-Matris SO(5) LieTarama + İkili İçerik-Duyarlı Kapı (cik_kapi & hipo_kapi) + Tam 4-Kafa Hipokamp."""
    def __init__(self, d, hg=8, ikili_kapi=True):
        super().__init__()
        self.n_lie = Norm(d)
        self.lie = LieTarama(d, hg=hg, reset_kapisi=True, cikis_kapisi=ikili_kapi)
        self.durum_ek = nn.Linear(hg * 25, d, bias=False)
        nn.init.normal_(self.durum_ek.weight, std=0.01)
        if ikili_kapi:
            # İkinci yol (durum_ek -> hipo) için bağımsız içerik-duyarlı kapı (kapalı başlar: -3.0 -> 0.047)
            self.hipo_kapi = nn.Linear(d, d, bias=True)
            nn.init.zeros_(self.hipo_kapi.weight)
            nn.init.constant_(self.hipo_kapi.bias, -3.0)
        else:
            self.hipo_kapi = None
        self.son_hipo_kapi = None
        self.hipo = CiftHafizaBlok(d, tur="hipo")

    def durum_boyutu(self):
        return self.lie.durum_boyutu() + self.hipo.durum_boyutu()

    def forward(self, x, surpriz=None):
        nx = self.n_lie(x)
        cik_lie, s_duz = self.lie(nx, durum_dondur=True)
        if self.hipo_kapi is not None:
            hk = torch.sigmoid(self.hipo_kapi(nx))
            self.son_hipo_kapi = hk.detach()
            ek = hk * self.durum_ek(s_duz)
        else:
            self.son_hipo_kapi = None
            ek = self.durum_ek(s_duz)
        return self.hipo(x + ek, surpriz=surpriz) + cik_lie


def arg_kur():
    ap = argparse.ArgumentParser()
    ap.add_argument("ad")
    ap.add_argument("--omurga", default="cinar_v2", choices=["cinar_v2", "cinar", "melez", "duz"],
                    help="cinar_v2: SO(5) LieTarama + Tam 4-Kafa Hipokamp + SWAX | cinar: v1 Korteks+Hipokamp | melez: DÜŞÜN W=8 | duz: Tam dikkat")
    ap.add_argument("--sayim", type=int, default=1, help="1: KÖK 525M 8-gram + Witten-Bell + önbellek + hakem kapısı")
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--bas", type=int, default=4)
    ap.add_argument("--T", type=int, default=256)
    ap.add_argument("--B", type=int, default=16)
    ap.add_argument("--adim", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--muon", type=float, default=0.015)
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--K", type=int, default=8, help="n-gram sayım derecesi")
    ap.add_argument("--onb", type=int, default=4, help="yüzey belge önbelleği derecesi (0..onb-1)")
    ap.add_argument("--gecmis", type=int, default=1024, help="belge önbelleği geçmiş penceresi")
    ap.add_argument("--f3", type=int, default=1, help="EKİN F3 bağlı morfolojik gömme")
    ap.add_argument("--gor", type=int, default=7, help="KÖK-G sayım aday devamları (0: kapalı, 7: 1..7 bağlam)")
    ap.add_argument("--gor_onb", type=int, default=1, help="belge önbelleği aday devamları")
    ap.add_argument("--yardim", type=float, default=1.0, help="karışım tuzağına karşı sinir ağının kendi NLL ağırlığı")
    # 3 Yeni ÇINAR Niteliği:
    ap.add_argument("--morfo_onb", type=int, default=3, help="Nitelik 1a: EKİN kök-transfer önbellek derecesi (0: kapalı)")
    ap.add_argument("--surpriz", type=int, default=1, help="Nitelik 1b: Anlamsal sürpriz fark vektörü (W[x_t] - mu_{t-1}) + sürpriz-kapılı Hipokamp")
    ap.add_argument("--swax", default="4,8,16,32", help="Nitelik 2b: SWAX eğitim pencereleri (boş ise sabit)")
    ap.add_argument("--w_dusur", type=float, default=0.15, help="Nitelik 2b: eğitimde tüm kafaları W=4'e daraltma olasılığı")
    ap.add_argument("--katla", type=int, default=3, help="Nitelik 3a: belirsizlik-tetiklemeli içsel katlama tur sayısı (0: kapalı)")
    ap.add_argument("--tutumlu", type=float, default=0.02, help="Nitelik 3a: kolay konumlarda katlama atlama (System 1) cezası")
    ap.add_argument("--mtp", type=float, default=0.0, help="Eğitime özel t+2 ileri-bakış yardımcı kaybı (çıkarımda 0 maliyet)")
    # Sistem & Ölçüm:
    ap.add_argument("--cihaz", default="cpu", choices=["cpu", "xpu"])
    ap.add_argument("--uretici", type=int, default=4)
    ap.add_argument("--is", dest="isp", type=int, default=4)
    ap.add_argument("--olc_her", type=int, default=500)
    ap.add_argument("--test_bayt", type=int, default=2_000_000)
    ap.add_argument("--kaydet", type=int, default=1)
    return ap


def onbellek_yuzey(Xh, L, onb_derece, mat=False):
    """KÖK yüzey parça belge önbelleği (0..onb_derece-1)."""
    B = Xh.shape[0]
    S = np.concatenate([np.full((B, onb_derece), -1, Xh.dtype), Xh], 1)
    N1 = S.shape[1]
    G = N1 - L - 1
    P_ = S[:, G + 1:]
    Tt = S[:, 1:]
    alt = np.arange(N1 - 1)[None, :] < (G + np.arange(L))[:, None]
    dk = np.cumsum(S == 0, axis=1)
    Mc = alt[None] & (dk[:, G:-1, None] == dk[:, None, :-1]) & (S[:, None, :-1] >= 0) & (Tt >= 0)[:, None, :]
    E = P_[:, :, None] == Tt[:, None, :]
    say, isa, mats = [], [], []
    for c in range(onb_derece):
        if c:
            Ad = np.full((B, N1 - 1), -1, S.dtype)
            Ad[:, c - 1:] = S[:, :N1 - c]
            Hd = S[:, G + 1 - c:G + 1 - c + L]
            Mc = Mc & (Hd[:, :, None] == Ad[:, None, :]) & (Hd >= 0)[:, :, None] & (Ad >= 0)[:, None, :]
        say.append(Mc.sum(-1))
        isa.append((Mc & E).sum(-1))
        if mat:
            mats.append(Mc.copy())
    if mat:
        return np.stack(isa).astype(np.float64), np.stack(say).astype(np.float64), np.stack(mats), np.maximum(Tt, 0).astype(np.int64)
    return np.stack(isa).astype(np.float64), np.stack(say).astype(np.float64)


class HedefLP(torch.autograd.Function):
    """Dilimli tam-sözlük log_softmax[hedef] — V x parça matrisi hiç tam tutulmaz."""
    @staticmethod
    def forward(ctx, z, W, y, dilim=2048):
        ctx.dilim = dilim
        out = torch.empty(y.shape, dtype=torch.float32, device=z.device)
        zf, Wf = z.float(), W.float()
        for i in range(0, len(y), dilim):
            lp = (zf[i:i + dilim] @ Wf.T).log_softmax(-1)
            out[i:i + dilim] = lp.gather(1, y[i:i + dilim, None])[:, 0]
        ctx.save_for_backward(z, W, y)
        return out

    @staticmethod
    def backward(ctx, g):
        z, W, y = ctx.saved_tensors
        dilim = ctx.dilim
        zf, Wf, gf = z.float(), W.float(), g.float()[:, None]
        gz = torch.empty_like(zf)
        gW = torch.zeros_like(Wf)
        for i in range(0, len(y), dilim):
            a = zf[i:i + dilim]
            p = (a @ Wf.T).softmax(-1)
            gi = gf[i:i + dilim]
            d_ = -p * gi
            d_.scatter_add_(1, y[i:i + dilim, None], gi)
            gz[i:i + dilim] = d_ @ Wf
            gW += d_.T @ a
        return gz.to(z.dtype), gW.to(W.dtype), None, None


class CinarSistem:
    """Veri, Sayım Hafızası, Morfo-İskelet Haritası ve ÇINAR Modelini bir arada tutan bağlam."""

    def __init__(self, A):
        self.A = A
        self.bayt = np.load(os.path.join(VERI_DIR, "bayt.npy"))
        self.V = len(self.bayt)
        self.egitim = np.load(os.path.join(VERI_DIR, "egitim.npy"), mmap_mode="r")
        self.morfo = MorfoHarita(VERI_DIR) if A.morfo_onb > 0 else None

        if A.sayim:
            from ngram2 import Hafiza
            self.haf = Hafiza(A.K, yol=os.path.join(VERI_DIR, "ngb"))
            self.K = self.haf.K
            self.nuz = self.K + 1 + A.onb + A.morfo_onb
            self.noz = 3 * self.K + 2 * A.onb + 2 * A.morfo_onb
            self.wb_idx = self.K                                 # Witten-Bell her zaman geçerli uzman indeksi
            if A.gor > 0:
                from devam import Devam
                self.dvm = Devam(A.gor, yol=os.path.join(VERI_DIR, "dv"))
            else:
                self.dvm = None
        else:
            self.haf, self.dvm = None, None
            self.K, self.nuz, self.noz, self.wb_idx = 0, 0, 0, 0

    def sayim_hesap(self, X, bdb, Xh=None):
        """X: (B, L+1) int64 -> [lp, oz, ge, gt, gp, mc, tt, surpriz].
        Tüm geçerlilik maskeleri ve sürpriz sinyali %100 NEDENSELdir (hedef X[:, t+1]'e bakmaz).
        """
        A = self.A
        if not A.sayim:
            return [None] * 8
        L = X.shape[1] - 1
        chw, ch, ay = self.haf.sorgu(X, bdb)
        chw, ch, ay = chw.astype(np.float64), ch.astype(np.float64), ay.astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            ml = np.where(ch > 0, chw / np.maximum(ch, 1), 0.0)
            wb = np.full(ch.shape[1:], 1.0 / self.V)
            for k in range(self.K):
                lam = np.where(ch[k] > 0, ch[k] / np.maximum(ch[k] + ay[k], 1), 0.0)
                wb = lam * ml[k] + (1 - lam) * wb
            lp_wb = np.log(np.maximum(wb, 1e-30)).astype(np.float32)    # (B, L)

            uz = [np.log(ml).astype(np.float32), lp_wb[None]]
            ozl = [np.log1p(ch).astype(np.float32), np.log1p(ay).astype(np.float32), (ch > 0).astype(np.float32)]
            ge = [ch > 0, np.ones((1,) + ch.shape[1:], bool)]

            mc, tt = None, None
            if A.onb > 0:
                r_ = onbellek_yuzey(X if Xh is None else Xh, L, A.onb, mat=bool(A.gor_onb))
                isa, say = r_[:2]
                if A.gor_onb:
                    mc, tt = r_[2], r_[3]
                p_onb = np.where(say > 0, isa / np.maximum(say, 1), 0.0)
                uz.append(np.log(p_onb).astype(np.float32))
                ozl += [np.log1p(say).astype(np.float32), (say > 0).astype(np.float32)]
                ge.append(say > 0)

            if A.morfo_onb > 0:
                lp_m, oz_m, ge_m = morfo_onbellek(X if Xh is None else Xh, L, self.morfo, derece=A.morfo_onb)
                uz.append(lp_m)
                ozl.append(oz_m)
                ge.append(ge_m)

        lp = np.concatenate(uz, axis=0)                                  # (NUZ, B, L)
        oz = np.ascontiguousarray(np.concatenate(ozl, axis=0).transpose(1, 2, 0))  # (B, L, NOZ)
        gecer = np.concatenate(ge, axis=0)                               # (NUZ, B, L)

        # Nedensel Sürpriz u_t: konum t'de az önce gelen girdi X[:, t]'nin t-1 adımındaki WB sürprizi!
        # t=0 için 0; t>=1 için -lp_wb[:, t-1] -> yalnız X[:, 0..t]'ye bağlıdır, X[:, t+1]'e ASLA bakmaz!
        surpriz = np.zeros((X.shape[0], L), np.float32)
        if L > 1:
            surpriz[:, 1:] = np.clip(-lp_wb[:, :-1], 0.0, 15.0) / 10.0

        gt, gp = None, None
        if self.dvm is not None:
            gt, gp, _ = self.dvm.sorgu(X, bdb)

        return [lp, oz, gecer, gt, gp, mc, tt, surpriz]


class CinarModel(nn.Module):
    def __init__(self, sis: CinarSistem):
        super().__init__()
        self.A = A = sis.A
        self.V = V = sis.V
        self.sayim = bool(A.sayim)
        self.nuz, self.noz = sis.nuz, sis.noz
        d, h = A.d, A.bas
        self.dilim = 1024 if A.cihaz == "cpu" else 3072

        # EKİN bağlı morfolojik gömme (W = g + sum_j F3)
        self.g = nn.Embedding(V, d)
        nn.init.normal_(self.g.weight, std=0.02)
        if A.f3:
            tab = np.load(os.path.join(VERI_DIR, "N8b_F3.npz"))["tablo"]
            self.register_buffer("tab", torch.from_numpy(tab.astype(np.int64)), persistent=False)
            self.f3 = nn.Parameter(torch.zeros(int(tab.max()) + 1, d))

        dh = d // h
        f = torch.outer(torch.arange(max(A.T, 2048)).float(), 10000.0 ** (-torch.arange(0, dh, 2).float() / dh))
        self.register_buffer("co", f.cos(), persistent=False)
        self.register_buffer("si", f.sin(), persistent=False)

        # Sayım özellikleri + Adaylar + Anlamsal Sürpriz Fark Vektörü projeksiyonları
        if self.sayim:
            self.ozg = nn.Linear(self.noz, d, bias=False)
            nn.init.zeros_(self.ozg.weight)
            self.on = nn.Parameter(torch.zeros(self.noz))
            self.oo = nn.Parameter(torch.ones(self.noz))

            nk = A.gor + (A.onb if A.gor_onb else 0) + (A.gor if (A.surpriz and A.gor > 0) else 0)
            self.nk = nk
            if nk > 0:
                self.gp_gir = nn.Linear(nk * d, d, bias=False)
                self.gp_orta = nn.Linear(nk * d, d, bias=False)
                nn.init.zeros_(self.gp_gir.weight)
                nn.init.zeros_(self.gp_orta.weight)
            if A.surpriz:
                self.surp_emb = nn.Linear(1, d, bias=False)
                nn.init.zeros_(self.surp_emb.weight)

            # Öğrenilmiş Hakem Kapısı (NOZ + gizli durum + nedensel sürpriz -> NUZ + 1)
            kapi_gir = self.noz + d + (1 if A.surpriz else 0)
            self.kapi = nn.Sequential(
                nn.Linear(kapi_gir, 128),
                nn.GELU(),
                nn.Linear(128, self.nuz + 1)
            )
        else:
            self.nk = 0

        # Gövde katmanları: ÇINAR-v2 | ÇINAR-v1 | DÜŞÜN Melez | Düz Transformer
        katmanlar = []
        for i in range(A.n):
            if A.omurga == "duz":
                katmanlar.append(KademeliDikkatBlok(d, h=h, tam=True))
            elif A.omurga == "melez":
                if i % 2 == 0:
                    katmanlar.append(CiftHafizaBlok(d, tur="hipo"))
                else:
                    katmanlar.append(KademeliDikkatBlok(d, h=h, tam=False, w_varsayilan=8))
            elif A.omurga == "cinar":
                if i % 2 == 0:
                    katmanlar.append(CiftHafizaBlok(d, tur="cift"))
                else:
                    katmanlar.append(KademeliDikkatBlok(d, h=h, tam=False, w_varsayilan=16))
            else:  # cinar_v2
                if i % 2 == 0:
                    katmanlar.append(CinarV2Blok(d, hg=8))
                else:
                    katmanlar.append(KademeliDikkatBlok(d, h=h, tam=False, w_varsayilan=16))
        self.b = nn.ModuleList(katmanlar)

        # Nitelik 3a: Gövde ortası Belirsizlik-Tetiklemeli İçsel Katlama
        self.katla = BelirsizlikKatlaBlok(d, noz=self.noz if self.sayim else 0, tur=A.katla if A.omurga.startswith("cinar") else 0)
        self.s = Norm(d)
        if A.mtp > 0:
            self.mtp_proj = nn.Sequential(Norm(d), nn.Linear(d, d, bias=False))
            nn.init.zeros_(self.mtp_proj[1].weight)
        else:
            self.mtp_proj = None

        self.swax_list = [int(v) for v in A.swax.split(",") if v.strip()] if (A.omurga.startswith("cinar") and A.swax) else []
        self.w_zorla = None
        self.son_noron = None
        self.son_mtp = None
        self.son_z = None

    def W(self):
        w = self.g.weight
        if self.A.f3:
            f = self.f3.index_fill(0, torch.zeros(1, dtype=torch.long, device=self.f3.device), 0.0)
            for j in range(self.tab.shape[1]):
                w = w + F.embedding(self.tab[:, j], f)
        return w

    def aday_ve_surpriz_vektoru(self, X, W, gt, gp, mc, tt):
        """İleri aday beklentisi mu_t VE Nitelik 1b Anlamsal Sürpriz Fark Vektörü e_t = W[X_t] - mu_{t-1}.
        %100 nedenseldir: konum t'deki e_t yalnız t-1 adımının beklentisini ve şu anki girdi X_t'yi kullanır!
        """
        A = self.A
        v = []
        if A.gor > 0 and gt is not None:
            # gt, gp: (J, B, L, KA) -> mu: (B, L, J, d)
            e = F.embedding(gt, W) * 8.0
            mu = (e * gp[..., None]).sum(dim=-2).permute(1, 2, 0, 3)   # (B, L, J, d)
            v.append(mu.flatten(2))                                    # (B, L, J*d)
            if A.surpriz:
                # Konum t>=1 için t-1'deki geçerli beklenti mu[:, :-1, :, :] ile gerçekte gelen W[X[:, 1:]] farkı!
                wx = (F.embedding(X, W) * 8.0)[:, :, None, :]          # (B, L, 1, d)
                gec_once = (gp.sum(dim=-1) > 0).permute(1, 2, 0)       # (B, L, J)
                fark = torch.zeros_like(mu)
                if X.shape[1] > 1:
                    fark[:, 1:] = (wx[:, 1:] - mu[:, :-1]) * gec_once[:, :-1, :, None]
                v.append(fark.flatten(2))                              # (B, L, J*d)
        if A.gor_onb and mc is not None:
            mf = mc.to(W.dtype)
            mf = mf / mf.sum(dim=-1, keepdim=True).clamp_min(1.0)
            eo = F.embedding(tt, W) * 8.0
            v.append(torch.einsum("cbln,bnd->blcd", mf, eo).flatten(2))
        return torch.cat(v, dim=-1) if v else None

    def govde_gecis(self, X, W, oz_n=None, ad=None, surpriz=None, adim_tohum=None):
        A = self.A
        L = X.shape[1]
        z = F.embedding(X, W) * 8.0
        if self.sayim and oz_n is not None:
            z = z + self.ozg(oz_n)
        if ad is not None and self.nk > 0:
            z = z + self.gp_gir(ad)
        if self.sayim and A.surpriz and surpriz is not None:
            z = z + self.surp_emb(surpriz[..., None])

        # SWAX pencere seçimi (yalnız eğitimde rastgele; eval'de deterministik)
        w_din, tumu_ayni = None, False
        if self.w_zorla is not None:
            w_din, tumu_ayni = self.w_zorla, True
        elif A.omurga == "melez":
            w_din, tumu_ayni = 8, True
        elif self.training and self.swax_list:
            rng = random.Random(adim_tohum) if adim_tohum is not None else random
            tumu_ayni = (A.omurga == "cinar_v2")
            if rng.random() < A.w_dusur:
                w_din, tumu_ayni = 4, True
            else:
                w_din = rng.choice(self.swax_list)

        orta = len(self.b) // 2
        for i, blok in enumerate(self.b):
            if i == orta:
                if ad is not None and self.nk > 0:
                    z = z + self.gp_orta(ad)
                z = self.katla(z, oz=oz_n, surpriz=surpriz)
            if isinstance(blok, (CiftHafizaBlok, CinarV2Blok)):
                z = blok(z, surpriz=surpriz if (A.surpriz and A.omurga.startswith("cinar")) else None)
            else:
                z = blok(z, self.co[:L], self.si[:L], w_dinamik=w_din, tumu_ayni=tumu_ayni)
        z = self.s(z)
        self.son_z = z
        return z

    def forward(self, X, Y, lp=None, oz=None, ge=None, gt=None, gp=None, mc=None, tt=None, surpriz=None, adim_tohum=None):
        """Parça başına negatif log-olasılık (nat): (B, L)."""
        B, L = Y.shape
        W = self.W()
        oz_n = ((oz - self.on) * self.oo * 0.3) if (self.sayim and oz is not None) else None
        ad = self.aday_ve_surpriz_vektoru(X, W, gt, gp, mc, tt) if (self.sayim and self.nk > 0) else None
        z = self.govde_gecis(X, W, oz_n=oz_n, ad=ad, surpriz=surpriz, adim_tohum=adim_tohum)

        nlp = HedefLP.apply(z.reshape(-1, self.A.d), W, Y.reshape(-1), self.dilim).view(B, L)
        self.son_noron = -nlp
        if self.mtp_proj is not None and self.training and L > 1:
            z2 = self.s(z[:, :-1] + self.mtp_proj(z[:, :-1]))
            self.son_mtp = -HedefLP.apply(z2.reshape(-1, self.A.d), W, Y[:, 1:].reshape(-1), self.dilim).mean()
        else:
            self.son_mtp = None
        if not self.sayim:
            return -nlp

        kapi_parca = [oz_n, z]
        if self.A.surpriz and surpriz is not None:
            kapi_parca.append(surpriz[..., None])
        gl = self.kapi(torch.cat(kapi_parca, dim=-1)).permute(2, 0, 1)    # (NUZ+1, B, L)
        gecer = torch.cat([ge, torch.ones_like(ge[:1], dtype=torch.bool)], dim=0)
        lpu = torch.cat([lp, nlp[None]], dim=0)
        gl = gl.masked_fill(~gecer, -1e9)
        lw = gl.log_softmax(dim=0)
        return -torch.logsumexp(lw + lpu.clamp_min(-1e4), dim=0)


def tens_cevir(ek, dev):
    return [None if e is None else torch.from_numpy(e).to(dev) for e in ek]


def egit_ve_olc(A):
    if A.cihaz == "xpu":
        assert torch.xpu.is_available(), "XPU bulunamadı!"
        torch.xpu.set_per_process_memory_fraction(0.55)
    dev = torch.device(A.cihaz)
    torch.set_num_threads(A.isp)
    torch.manual_seed(A.tohum)

    os.makedirs(os.path.join(CINAR_DIR, "kos"), exist_ok=True)
    os.makedirs(CIKTI_DIR, exist_ok=True)
    yol = os.path.join(CINAR_DIR, "kos", A.ad)
    buyuk_yol = os.path.join(CIKTI_DIR, A.ad)
    log_f = open(yol + ".log", "w", encoding="utf-8")

    def yaz(*msg):
        s = " ".join(str(x) for x in msg)
        print(s, flush=True)
        log_f.write(s + "\n")
        log_f.flush()

    sis = CinarSistem(A)
    m = CinarModel(sis).to(dev)
    govde_p = sum(p.numel() for n, p in m.named_parameters() if n.startswith(("b.", "katla.")))
    toplam_p = sum(p.numel() for p in m.parameters())
    haf_durum = sum(b.durum_boyutu() for b in m.b if isinstance(b, (CiftHafizaBlok, CinarV2Blok)))
    yaz(f"== ÇINAR: {A.ad} | omurga={A.omurga} d={A.d} n={A.n} morfo_onb={A.morfo_onb} surpriz={A.surpriz} katla={A.katla}")
    yaz(f"Parametre: toplam {toplam_p / 1e6:.2f}M | gövde {govde_p / 1e6:.2f}M | sabit hafıza durumu {haf_durum:,} float")

    # lie.proj (Givens açı üreticisi) Muon'da hızlı öğrenir; çıkış/kapı ağırlıkları (lie.cik, cik_kapi, durum_ek, hipo_kapi) AdamW'de temiz kalır
    mu_p = [p for n, p in m.named_parameters()
            if A.muon > 0 and n.startswith(("b.", "katla.")) and p.ndim == 2
            and not any(k in n for k in ("lie.cik", "cik_kapi", "durum_ek", "hipo_kapi"))]
    mu_ids = {id(p) for p in mu_p}
    ad_p = [p for p in m.parameters() if id(p) not in mu_ids]
    opts = [torch.optim.AdamW(ad_p, lr=A.lr, betas=(0.9, 0.98), weight_decay=0.0)]
    if mu_p:
        opts.append(Muon(mu_p, lr=A.muon))
    for o in opts:
        for g in o.param_groups:
            g["lr0"] = g["lr"]

    def parti_hazirla(adim_no):
        r = np.random.default_rng((A.tohum, adim_no))
        G = A.gecmis
        Xh = np.stack([np.asarray(sis.egitim[i - G:i + A.T + 1]) for i in r.integers(G, len(sis.egitim) - A.T - 1, A.B)]).astype(np.int64)
        X = Xh[:, G:]
        ek = sis.sayim_hesap(X, True, Xh)
        return X, ek

    def uretici_is(q, bas_i, aralik):
        try:
            for a in range(bas_i, A.adim, aralik):
                q.put((a, parti_hazirla(a)))
            q.put(None)
        except BaseException as h:
            q.put(("HATA", h))

    DEV_BAYT = 300_000

    def test_parcalar(isim, sinir_bayt, yalniz_dev=False):
        z = np.load(os.path.join(VERI_DIR, f"test_{isim}.npz"))
        ids = z["ids"].astype(np.int64)
        cs = np.cumsum(sis.bayt[ids])
        if isim == "web":
            kes = int(np.searchsorted(cs, cs[-1] - DEV_BAYT))
            if yalniz_dev:
                return ids[kes:]
            ids, cs = ids[:kes], cs[:kes]
        n = int(np.searchsorted(cs, sinir_bayt))
        return ids[:max(n, A.T + 2)]

    @torch.no_grad()
    def olc_akis(ids):
        m.eval()
        T, adm, G = A.T, A.T // 2, A.gecmis
        y = np.zeros(len(ids), np.float64)
        pencereler = [(s, min(s + T, len(ids) - 1)) for s in range(0, max(1, len(ids) - 1), adm)]
        yigin_boy = 24
        for q0 in range(0, len(pencereler), yigin_boy):
            P_ = pencereler[q0:q0 + yigin_boy]
            Xh = np.full((len(P_), G + T + 1), -1, np.int64)
            for i, (a, b) in enumerate(P_):
                g0 = max(0, a - G)
                Xh[i, G - (a - g0):G] = ids[g0:a]
                Xh[i, G:G + b - a + 1] = ids[a:b + 1]
            X = np.where(Xh[:, G:] < 0, 0, Xh[:, G:])
            Xh[:, G:] = X
            ek = tens_cevir(sis.sayim_hesap(X, False, Xh), dev)
            l = m(torch.from_numpy(X[:, :-1]).to(dev), torch.from_numpy(X[:, 1:]).to(dev), *ek).float().cpu().numpy()
            for i, (a, b) in enumerate(P_):
                s = 0 if a == 0 else T - adm
                y[a + 1 + s:b + 1] = l[i, s:b - a]
        m.train()
        return y

    def bpb_hesapla(ids):
        y = olc_akis(ids)
        return float(y[1:].sum() / math.log(2) / sis.bayt[ids[1:]].sum())

    dev_ids = test_parcalar("web", 0, yalniz_dev=True)
    q = queue.Queue(maxsize=3 * max(1, A.uretici))
    for w in range(A.uretici):
        threading.Thread(target=uretici_is, args=(q, w, A.uretici), daemon=True).start()

    egri, t0 = [], time.time()
    kay_ort, kapi_iz, bitti, sayac = 0.0, 0.0, 0, 0
    tum_param = list(m.parameters())

    while True:
        it = q.get()
        if it is None:
            bitti += 1
            if bitti == A.uretici:
                break
            continue
        if it[0] == "HATA":
            raise it[1]
        gercek_adim, (X, ek_np) = it
        adim, sayac = sayac, sayac + 1
        u = adim / max(1, A.adim)
        lr_carpan = min((adim + 1) / min(200, max(10, A.adim // 5)), 1.0) * (1.0 if u < 0.6 else max(0.03, (1.0 - u) / 0.4))
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["lr0"] * lr_carpan

        Xt = torch.from_numpy(X).to(dev)
        ek = tens_cevir(ek_np, dev)
        ana_kayip = m(Xt[:, :-1], Xt[:, 1:], *ek, adim_tohum=(A.tohum * 1000003 + gercek_adim)).mean()
        toplam_kayip = ana_kayip
        if A.yardim > 0 and A.sayim:
            toplam_kayip = toplam_kayip + A.yardim * m.son_noron.mean()
        if A.mtp > 0 and m.son_mtp is not None:
            toplam_kayip = toplam_kayip + A.mtp * m.son_mtp
        if m.katla.tur > 0 and A.tutumlu > 0 and m.katla.son_kapi_ort is not None:
            toplam_kayip = toplam_kayip + A.tutumlu * m.katla.son_kapi_ort
            kapi_iz = 0.95 * kapi_iz + 0.05 * float(m.katla.son_kapi_ort.detach()) if adim else float(m.katla.son_kapi_ort.detach())

        toplam_kayip.backward()
        torch.nn.utils.clip_grad_norm_(tum_param, 1.0)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)

        if not math.isfinite(ana_kayip.item()):
            yaz("!! NaN tespit edildi, durduruluyor!")
            raise SystemExit(1)
        kay_ort = 0.98 * kay_ort + 0.02 * ana_kayip.item() if adim else ana_kayip.item()
        if (adim + 1) % 100 == 0:
            hiz = (adim + 1) * A.B * A.T / max(1e-3, time.time() - t0)
            ek_bilgi = f" | katla_aktif %{100 * kapi_iz:.1f}" if m.katla.tur > 0 else ""
            yaz(f"adım {adim + 1}/{A.adim} | nat {kay_ort:.4f} | {(time.time() - t0) / 60:.1f} dk | {hiz:,.0f} parça/sn{ek_bilgi}")
        if (adim + 1) % A.olc_her == 0 or (adim + 1) == A.adim:
            dv_bpb = bpb_hesapla(dev_ids)
            egri.append((adim + 1, (adim + 1) * A.B * A.T, round(dv_bpb, 5), round((time.time() - t0) / 60, 2)))
            yaz(f"  >> ÖLÇÜM adım {adim + 1} | dev-web BPB: {dv_bpb:.4f}")

    if A.kaydet:
        torch.save({"m": {k: v.cpu() for k, v in m.state_dict().items()}, "ayar": vars(A)}, buyuk_yol + ".pt")

    rapor = {
        "ad": A.ad,
        "ayar": vars(A),
        "parametre": toplam_p,
        "govde": govde_p,
        "hafiza_durumu": haf_durum,
        "katla_aktif_oran": round(kapi_iz, 4),
        "dk": round((time.time() - t0) / 60, 2),
        "egri": egri,
        "bpb": {},
        "bpb_temiz": {},
    }

    for t_isim in ("web", "wiki", "haber", "bozuk"):
        ids = test_parcalar(t_isim, A.test_bayt)
        y = olc_akis(ids)
        rapor["bpb"][t_isim] = round(float(y[1:].sum() / math.log(2) / sis.bayt[ids[1:]].sum()), 4)
        kp = os.path.join(VERI_DIR, f"kirli_{t_isim}.npy")
        if os.path.exists(kp):
            kirli = np.load(kp)[:len(ids)]
            tm = ~kirli
            tm[0] = False
            rapor["bpb_temiz"][t_isim] = round(float(y[tm].sum() / math.log(2) / sis.bayt[ids[tm]].sum()), 4)

    @torch.no_grad()
    def kisa_ciftler(diziler):
        m.eval()
        sirali = sorted(range(len(diziler)), key=lambda i: len(diziler[i]))
        out = np.zeros(len(diziler))
        for q0 in range(0, len(sirali), 64):
            grp = sirali[q0:q0 + 64]
            uz = max(len(diziler[i]) for i in grp)
            X = np.zeros((len(grp), uz), np.int64)
            for j, idx in enumerate(grp):
                X[j, :len(diziler[idx])] = diziler[idx]
            ek = tens_cevir(sis.sayim_hesap(X, False), dev)
            l = m(torch.from_numpy(X[:, :-1]).to(dev), torch.from_numpy(X[:, 1:]).to(dev), *ek).float().cpu().numpy()
            for j, idx in enumerate(grp):
                out[idx] = l[j, :len(diziler[idx]) - 1].sum()
        return out

    for c_isim in ("uyum", "ek_sirasi"):
        cp = os.path.join(VERI_DIR, f"cift_{c_isim}.npz")
        if os.path.exists(cp):
            z = np.load(cp)
            L_list = np.split(z["ids"], np.cumsum(z["uz"])[:-1])
            puanlar = kisa_ciftler(L_list)
            rapor[c_isim] = round(100.0 * float(np.mean(puanlar[0::2] < puanlar[1::2])), 2)

    with open(yol + ".json", "w", encoding="utf-8") as f:
        json.dump(rapor, f, ensure_ascii=False, indent=2)
    yaz("SONUÇ:", A.ad, "BPB:", rapor["bpb"], "| Temiz:", rapor["bpb_temiz"],
        f"| uyum: {rapor.get('uyum')} ek_sirasi: {rapor.get('ek_sirasi')} | {rapor['dk']} dk")
    log_f.close()
    return rapor


if __name__ == "__main__":
    egit_ve_olc(arg_kur().parse_args())
