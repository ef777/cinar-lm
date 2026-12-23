"""ÇINAR Sinir Gövdesi — DÜŞÜN + 3 Yeni Nitelik (XPU & CPU tam uyumlu).

Bileşenler:
1) Norm & Muon: Newton-Schulz dikleştirmeli Muon + RMSNorm.
2) delta_parcali: Parça içi (CH=64) birim alt-üçgen çözüm (solve_triangular) ile NaN'sız,
   A770 XPU dostu sabit durumlu Delta kuralı.
3) CiftHafizaBlok (Nitelik 1b + Nitelik 2a):
   - Cebirsel Kutup (Korteks): Yoğun dik anahtarlar, NH=2 yansıma alt-adımı, beta in (0, 2)
     Householder yansıması -> S3, sayaç, elde ve mantıksal durum takibi.
   - Durum-Koşullu Epizodik Kutup (Hipokamp): Okuma sorgusu Korteks çıktısıyla koşullandırılır
     (q_h <- q_h + W_ch(o_korteks)), anahtarlar 128 boyutlu ReLU + Top-8 seyrek koda açılır,
     yazma hızı beta_h in (0, 1) nedensel sürpriz skoru u_t ile sürülür!
4) KademeliDikkatBlok (Nitelik 2b):
   - Kafalar farklı pencere boylarına bölünür: Kafa 0 sabit W=4 (algoritmik darboğaz),
     Kafa 1 W=8, diğer kafalar SWAX rastgele pencere + %15 Pencere Düşürme (tüm kafalar W=4).
   - Elle yazılmış RoPE + nedensel maske (XPU SDPA geri-yayılım hatasından %100 muaf).
5) BelirsizlikKatlaBlok (Nitelik 3a):
   - Gövde ortasında paylaşımlı O(log d) üssel-bakışlı (2^r) içsel katlama çekirdeği.
   - Yalnız bağlam belirsizliği / sürprizi yüksek konumlarda (g_{t,r} -> 1) devreye girer;
     kolay konumlarda (%75-80) tutumluluk cezasıyla kapı kapanır (System 1 / System 2).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def ns5(G, adim=5):
    """Newton-Schulz dikleştirme (Muon)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16() if G.device.type == "xpu" else G.float()
    tr = X.size(-2) > X.size(-1)
    if tr:
        X = X.mT
    X = X / (X.norm() + 1e-7)
    for _ in range(adim):
        A_ = X @ X.mT
        X = a * X + (b * A_ + c * (A_ @ A_)) @ X
    X = X.mT if tr else X
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.015, momentum=0.95):
        super().__init__(params, dict(lr=lr, momentum=momentum))

    @torch.no_grad()
    def step(self):
        for gr in self.param_groups:
            for p in gr["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "m" not in st:
                    st["m"] = torch.zeros_like(p)
                m_ = st["m"]
                m_.mul_(gr["momentum"]).add_(p.grad)
                g = p.grad.add(m_, alpha=gr["momentum"])
                p.add_(ns5(g) * max(1.0, p.size(0) / p.size(1)) ** 0.5, alpha=-gr["lr"])


class Norm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return self.w * (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype)


def rope_uygula(x, co, si):
    """x: (B, H, L, dh), co/si: (L, dh//2)."""
    a, b = x.float().chunk(2, dim=-1)
    c = co[:x.shape[2]][None, None, :, :]
    s = si[:x.shape[2]][None, None, :, :]
    return torch.cat([a * c - b * s, a * s + b * c], dim=-1).to(x.dtype)


def delta_parcali(q, k, v, be, CH=64):
    """Parçalı Delta kuralı: birim alt-üçgen sistem çözümü (solve_triangular, sabit CHxCH XPU kararlı).
    Son parça CH'den kısaysa sıfırla CH'ye tamamlanır (alt-üçgen sistemde sıfır dolgu çözümü ve S'yi hiç değiştirmez).
    q, k: (B, H, T, dk), v: (B, H, T, dv), be: (B, H, T, 1).
    """
    qf, kf, vf, bf = q.float(), k.float(), v.float(), be.float()
    b, h, t, dk = kf.shape
    dv = vf.shape[-1]
    kalan = t % CH
    if kalan != 0:
        ek = CH - kalan
        qf = F.pad(qf, (0, 0, 0, ek))
        kf = F.pad(kf, (0, 0, 0, ek))
        vf = F.pad(vf, (0, 0, 0, ek))
        bf = F.pad(bf, (0, 0, 0, ek))
    t_tam = kf.shape[2]
    S = qf.new_zeros(b, h, dv, dk)
    alt = torch.tril(torch.ones(CH, CH, device=q.device, dtype=torch.float32), -1)
    I = torch.eye(CH, device=q.device, dtype=torch.float32)
    dahil = alt + I
    O = []
    for c0 in range(0, t_tam, CH):
        qc = qf[:, :, c0:c0 + CH]
        kc = kf[:, :, c0:c0 + CH]
        vc = vf[:, :, c0:c0 + CH]
        bc = bf[:, :, c0:c0 + CH]
        Lc = (bc * (kc @ kc.transpose(-1, -2))) * alt
        rhs = bc * (vc - kc @ S.transpose(-1, -2))
        u = torch.linalg.solve_triangular(I + Lc, rhs, upper=False, unitriangular=True)
        O.append(qc @ S.transpose(-1, -2) + ((qc @ kc.transpose(-1, -2)) * dahil) @ u)
        S = S + u.transpose(-1, -2) @ kc
    cik = torch.cat(O, dim=2)
    if kalan != 0:
        cik = cik[:, :, :t]
    return cik.to(q.dtype)


class NedenselKonv(nn.Module):
    """Kısa nedensel derinlik-ayrık 1B evrişim (k=3): saf bitişik kaydırma-çarpma (oneDNN grup-konv XPU hatasından muaf)."""
    def __init__(self, c):
        super().__init__()
        std = (1.0 / 3.0) ** 0.5
        self.w0 = nn.Parameter(torch.empty(1, 1, c).uniform_(-std, std))
        self.w1 = nn.Parameter(torch.empty(1, 1, c).uniform_(-std, std))
        self.w2 = nn.Parameter(torch.empty(1, 1, c).uniform_(-std, std))
        self.bias = nn.Parameter(torch.zeros(1, 1, c))

    def forward(self, x):
        B, L, C = x.shape
        x1 = torch.cat([x.new_zeros(B, 1, C), x[:, :-1]], dim=1) if L > 1 else x.new_zeros(B, L, C)
        if L > 2:
            x2 = torch.cat([x.new_zeros(B, 2, C), x[:, :-2]], dim=1)
        elif L == 2:
            x2 = torch.cat([x.new_zeros(B, 2, C)], dim=1)
        else:
            x2 = x.new_zeros(B, L, C)
        return F.silu(x * self.w0 + x1 * self.w1 + x2 * self.w2 + self.bias)


class CiftHafizaBlok(nn.Module):
    """Durum-Koşullu Çift-Kutuplu Hafıza Bloğu (Korteks + Hipokamp) + SwiGLU.
    tur:
      - 'cift'  : Cebirsel Korteks (yoğun, NH=2, beta in (0,2)) -> Epizodik Hipokamp (seyrek Top-8, sürpriz kapılı)
      - 'hipo'  : Yalnız seyrek Hipokamp (DÜŞÜN ablasyonu)
      - 'delta' : Yalnız yoğun DeltaProduct NH=2 beta in (0,2) (DeltaProduct ablasyonu)
    """
    def __init__(self, d, tur="cift", dk=64, dv=32, mh=128, sk=8, nh_korteks=2):
        super().__init__()
        self.tur = tur
        self.dk, self.dv, self.mh, self.sk = dk, dv, mh, sk
        self.n1, self.n2 = Norm(d), Norm(d)

        if tur == "cift":
            self.hc, self.hh, self.nh = 2, 2, nh_korteks
            self.dv_c, self.dv_h = dv, dv                            # 2*64*32 + 2*128*32 = 12,288 durum
        elif tur == "hipo":
            self.hc, self.hh, self.nh = 0, 4, 1
            self.dv_c, self.dv_h = dv, dv                            # 4*128*32 = 16,384 durum
        elif tur == "delta":
            self.hc, self.hh, self.nh = 4, 0, nh_korteks
            self.dv_c, self.dv_h = 64, dv                            # 4*64*64 = 16,384 durum (adil tam kapasite)
        else:
            raise ValueError(f"Bilinmeyen hafıza türü: {tur}")

        if self.hc > 0:
            cc = self.hc * (dk + self.nh * (dk + self.dv_c))
            self.qkv_c = nn.Linear(d, cc, bias=False)
            self.conv_c = NedenselKonv(cc)
            self.beta_c = nn.Linear(d, self.hc * self.nh)

        if self.hh > 0:
            ch = self.hh * (dk + dk + self.dv_h)
            self.qkv_h = nn.Linear(d, ch, bias=False)
            self.conv_h = NedenselKonv(ch)
            self.beta_h = nn.Linear(d, self.hh)
            self.ac = nn.Parameter(torch.randn(self.hh, dk, mh) / (dk ** 0.5))
            # Sürpriz yazma kazancı (her Hipokamp başı için öğrenilen ölçek)
            self.surp_w = nn.Parameter(torch.ones(1, self.hh, 1, 1) * 0.8)
            if self.hc > 0:
                # Korteks durumu -> Hipokamp sorgu koşullaması (sıfır başlatmalı)
                self.c_to_h = nn.Linear(self.hc * self.dv_c, self.hh * dk, bias=False)
                nn.init.zeros_(self.c_to_h.weight)

        cik_d = self.hc * self.dv_c + self.hh * self.dv_h
        self.o = nn.Linear(cik_d, d, bias=False)
        nn.init.zeros_(self.o.weight)

        m = (d * 8 // 3 + 63) // 64 * 64
        self.w13 = nn.Linear(d, 2 * m, bias=False)
        self.w2 = nn.Linear(m, d, bias=False)
        nn.init.zeros_(self.w2.weight)

    def durum_boyutu(self):
        """Çıkarımda bu katmanın sakladığı sabit durum sayısı (bağlam uzunluğu T'den bağımsız!)."""
        return self.hc * self.dk * self.dv_c + self.hh * self.mh * self.dv_h

    def seyrek_kod(self, z):
        """z: (B, Hh, L, dk) -> (B, Hh, L, mh) Top-sk ReLU L2-birim seyrek kod."""
        e = F.relu(torch.einsum("bhtd,hdm->bhtm", z, self.ac))
        esik = e.topk(self.sk, dim=-1).values[..., -1:]
        e = e * (e >= esik)
        return F.normalize(e, dim=-1, eps=1e-6)

    def forward(self, x, surpriz=None):
        """x: (B, L, d), surpriz: (B, L) nedensel sürpriz skoru veya None."""
        B, L, d = x.shape
        y = self.n1(x)
        parcalar = []
        o_c_duz = None

        if self.hc > 0:
            zc = self.conv_c(self.qkv_c(y))
            qc, kc, vc = zc.split([self.hc * self.dk, self.nh * self.hc * self.dk, self.nh * self.hc * self.dv_c], dim=-1)
            qc = F.normalize(qc.reshape(B, L, self.hc, self.dk).transpose(1, 2), dim=-1, eps=1e-6)
            kc = F.normalize(kc.reshape(B, L * self.nh, self.hc, self.dk).transpose(1, 2), dim=-1, eps=1e-6)
            vc = vc.reshape(B, L * self.nh, self.hc, self.dv_c).transpose(1, 2)
            # beta_c in (0, 2): Householder yansımaları (negatif özdeğer / permütasyon takibi)
            bc = (2.0 * torch.sigmoid(self.beta_c(y))).reshape(B, L * self.nh, self.hc).transpose(1, 2)[..., None]
            if self.nh > 1:
                son_m = qc.new_tensor([0.0] * (self.nh - 1) + [1.0]).view(1, 1, 1, self.nh, 1)
                qc_adim = (qc[:, :, :, None, :] * son_m).flatten(2, 3)
                oc_tam = delta_parcali(qc_adim, kc, vc, bc).reshape(B, self.hc, L, self.nh, self.dv_c)
                oc = (oc_tam * son_m).sum(dim=3)
            else:
                oc = delta_parcali(qc, kc, vc, bc)
            o_c_duz = oc.transpose(1, 2).reshape(B, L, self.hc * self.dv_c)
            parcalar.append(o_c_duz)

        if self.hh > 0:
            zh = self.conv_h(self.qkv_h(y))
            qh, kh, vh = zh.split([self.hh * self.dk, self.hh * self.dk, self.hh * self.dv_h], dim=-1)
            if o_c_duz is not None:
                # Durum-koşullu anı çağırma: Korteks durumu Hipokamp sorgusunu yönlendirir
                qh = qh + self.c_to_h(o_c_duz)
            qh = self.seyrek_kod(qh.reshape(B, L, self.hh, self.dk).transpose(1, 2))
            kh = self.seyrek_kod(kh.reshape(B, L, self.hh, self.dk).transpose(1, 2))
            vh = vh.reshape(B, L, self.hh, self.dv_h).transpose(1, 2)
            bh_logit = self.beta_h(y).transpose(1, 2)[..., None]         # (B, Hh, L, 1)
            if surpriz is not None:
                # Sürpriz-kapılı yazma: şaşırtıcı parçalar güçlü, rutin ekler zayıf yazılır
                u = surpriz[:, None, :, None] - 0.35
                bh_logit = bh_logit + self.surp_w * u
            bh = torch.sigmoid(bh_logit)
            oh = delta_parcali(qh, kh, vh, bh)
            parcalar.append(oh.transpose(1, 2).reshape(B, L, self.hh * self.dv_h))

        x = x + self.o(torch.cat(parcalar, dim=-1))
        g, u = self.w13(self.n2(x)).chunk(2, dim=-1)
        return x + self.w2(F.silu(g) * u)


class KademeliDikkatBlok(nn.Module):
    """Kafa-Kademeli SWAX Dar Pencere Dikkat Bloğu (ya da tam dikkat referansı).
    tam=False iken:
      - Kafa 0: W=4 sabit algoritmik darboğaz
      - Kafa 1: W=8 yerel pencere
      - Kafa 2..H-1: SWAX dinamik pencere (varsayılan 16; eğitimde {4,8,16,32} + %15 tümü W=4 düşürme)
    """
    def __init__(self, d, h=4, tam=False, w_varsayilan=16):
        super().__init__()
        assert d % h == 0 and (d // h) % 2 == 0
        self.h = h
        self.dh = d // h
        self.tam = tam
        self.w_varsayilan = w_varsayilan
        self.olcek = self.dh ** -0.5

        self.n1, self.n2 = Norm(d), Norm(d)
        self.qn, self.kn = Norm(self.dh), Norm(self.dh)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.o.weight)

        m = (d * 8 // 3 + 63) // 64 * 64
        self.w13 = nn.Linear(d, 2 * m, bias=False)
        self.w2 = nn.Linear(m, d, bias=False)
        nn.init.zeros_(self.w2.weight)

    def pencere_listesi(self, w_dinamik=None, tumu_ayni=False):
        if self.tam:
            return [10**9] * self.h
        if tumu_ayni and w_dinamik is not None:
            return [int(w_dinamik)] * self.h
        wd = int(w_dinamik or self.w_varsayilan)
        p = []
        for i in range(self.h):
            if i == 0:
                p.append(min(4, wd) if wd <= 4 else 4)
            elif i == 1:
                p.append(min(8, wd) if wd <= 4 else 8)
            else:
                p.append(wd)
        return p

    def maske_kur(self, L, cihaz, w_dinamik=None, tumu_ayni=False):
        idx = torch.arange(L, device=cihaz)
        fark = idx[:, None] - idx[None, :]                               # (L, L): i - j
        if self.tam:
            gecer = (fark >= 0)[None, None, :, :]
        else:
            ws = torch.tensor(self.pencere_listesi(w_dinamik, tumu_ayni), device=cihaz)[:, None, None]
            gecer = ((fark[None, :, :] >= 0) & (fark[None, :, :] < ws))[None, :, :, :]
        return torch.where(gecer, 0.0, -1e4)

    def forward(self, x, co, si, w_dinamik=None, tumu_ayni=False):
        B, L, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, L, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q = rope_uygula(self.qn(q), co, si)
        k = rope_uygula(self.kn(k), co, si)
        maske = self.maske_kur(L, x.device, w_dinamik=w_dinamik, tumu_ayni=tumu_ayni)
        skor = (q.float() @ k.float().transpose(-1, -2)) * self.olcek + maske
        cik = (skor.softmax(dim=-1).to(v.dtype) @ v).transpose(1, 2).reshape(B, L, d)
        x = x + self.o(cik)
        g, u = self.w13(self.n2(x)).chunk(2, dim=-1)
        return x + self.w2(F.silu(g) * u)


class BelirsizlikKatlaBlok(nn.Module):
    """Nitelik 3a: Belirsizlik-Tetiklemeli İçsel Katlama Çekirdeği (System 1 / System 2).
    Her konum t için yalnız nedensel geçmişten (z_t, bağlam özellikleri oz_t, sürpriz u_t)
    bir zorluk skoru s_t üretilir. Monoton eşiklerle r = 0..tur-1 için kapı:
      g_{t, r} = sigmoid((s_t - esik_r) * 2.0)
    Eğitimde tutumluluk kaybı mean(g) ile kolay konumların (~%75-80) katlamayı atlaması (g -> 0),
    zor/belirsiz konumların ise üssel mesafeli (2^r) katlamayla derinleşmesi öğrenilir.
    """
    def __init__(self, d, noz=0, tur=3):
        super().__init__()
        self.tur = tur
        self.noz = noz
        giris_d = d + noz + 1
        self.zorluk = nn.Sequential(
            nn.Linear(giris_d, 64),
            nn.SiLU(),
            nn.Linear(64, 1)
        )
        # Başlangıçta ortalama kapı ~0.25 olsun (çoğu konum System 1'de hızlı geçsin)
        nn.init.constant_(self.zorluk[-1].bias, -0.5)
        self.ham_aralik = nn.Parameter(torch.ones(tur) * 0.7)

        self.gir_n = Norm(d)
        self.tur_gom = nn.Parameter(torch.zeros(tur, 1, 1, d))
        self.bos_not = nn.Parameter(torch.zeros(1, 1, d))
        self.a = nn.Linear(2 * d, d, bias=False)
        self.b = nn.Linear(2 * d, d, bias=False)
        self.c = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.c.weight)
        self.son_kapi_ort = None

    def esikler(self):
        return torch.cumsum(F.softplus(self.ham_aralik), dim=0) - 0.4

    def forward(self, x, oz=None, surpriz=None):
        if self.tur <= 0:
            self.son_kapi_ort = x.new_zeros(())
            return x
        B, L, d = x.shape
        parcalar = [x.detach()]
        if self.noz > 0:
            parcalar.append(oz if oz is not None else x.new_zeros(B, L, self.noz))
        parcalar.append(surpriz[..., None] if surpriz is not None else x.new_zeros(B, L, 1))
        s = self.zorluk(torch.cat(parcalar, dim=-1))                     # (B, L, 1) %100 nedensel
        es = self.esikler()                                              # (tur,)

        st = x
        kapilar = []
        for r in range(self.tur):
            g = torch.sigmoid((s - es[r]) * 2.0)                         # (B, L, 1)
            kapilar.append(g)
            k = 2 ** r
            u = self.gir_n(st + self.tur_gom[r])
            if k < L:
                onc = torch.cat([self.bos_not.expand(B, k, d), u[:, :-k]], dim=1)
            else:
                onc = self.bos_not.expand(B, L, d)
            z = torch.cat([u, onc], dim=-1)
            delta = self.c(F.silu(self.a(z)) * self.b(z))
            st = st + g * delta

        self.son_kapi_ort = torch.stack(kapilar, dim=0).mean()
        return st
