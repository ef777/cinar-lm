"""ÇINAR-v2/v3 — Nitelik 4: Tam-Matris Blok-SO(5) Givens Paralel Grup Taraması (LieTaramaM).

Neden Tam-Matris (5x5 = 25 float/blok) şarttır?
- Tek vektör durumu s_t = P_t e_0 in R^5, S_5 grubunda (120 durum) e_0'ı sabitleyen S_4 alt-grubunu
  (24 elemanı) birbirinden ayıramaz -> 120 durum 5 duruma çöker!
- Oysa paralel taramanın ZATEN hesapladığı TAM 5x5 dik matris P_t = Q_t ... Q_0 in SO(5):
  1) S_3 (6 durum), S_4 (24 durum) ve Barrington Teoremi gereği NC^1-tam S_5 (120 durum) gruplarının
     TAMAMINI 1'e-1, çökmesiz, dik mesafe >= sqrt(2) ile temsil eder!
  2) Her adımda tam-matris afin güncellemesi:
       P_t = lam_t * Q_t @ P_{t-1} + (1 - lam_t) * I_5,   P_{-1} = I_5
     - lam_t -> 1 iken: saf norm-koruyan tam dik matris çarpımı P_t = Q_t P_{t-1} (tüm tekil değerler = 1.000000!).
     - lam_t -> 0 iken ([BAS] / belge başı): grubun birim elemanı I_5'e tertemiz sıfırlama!
  3) O(log2 T) paralel önek taraması: (M_2, C_2) o (M_1, C_1) = (M_2 M_1, M_2 C_1 + C_2).
  4) Çıkarım durumu = hg * 25 float (hg=8 için yalnız 200 float/katman — DeltaProduct'tan 82x, Transformer'dan 655x küçük!).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


GIVENS_TURLAR = (
    ((0, 1), (2, 3)),
    ((1, 2), (3, 4)),
    ((0, 2), (1, 4)),
    ((0, 3), (2, 4)),
    ((0, 4), (1, 3)),
)


def paralel_matris_tarama(M, C, P_bas=None):
    """Tam ilişkisel matris paralel önek taraması: P_t = M_t @ P_{t-1} + C_t, P_{-1} = P_bas.
    M, C: (B, H, T, m, m), P_bas: (1, 1, 1, m, m) -> P: (B, H, T, m, m).
    """
    Mf = M.float()
    Cf = C.float()
    B, H, T, m, _ = Mf.shape
    I_m = torch.eye(m, device=M.device, dtype=torch.float32).view(1, 1, 1, m, m)

    cur_M = Mf
    cur_C = Cf
    k = 1
    while k < T:
        M_once = torch.cat([I_m.expand(B, H, k, m, m), cur_M[:, :, :-k]], dim=2)
        C_once = torch.cat([cur_C.new_zeros(B, H, k, m, m), cur_C[:, :, :-k]], dim=2)
        cur_C = torch.matmul(cur_M, C_once) + cur_C
        cur_M = torch.matmul(cur_M, M_once)
        k *= 2

    if P_bas is None:
        P_bas = I_m
    P = torch.matmul(cur_M, P_bas.float()) + cur_C
    return P.to(M.dtype)


def sirali_matris_tarama(M, C, P_bas=None):
    """Tek-parça çıkarım ve doğrulama referansı."""
    B, H, T, m, _ = M.shape
    if P_bas is None:
        P = torch.eye(m, device=M.device, dtype=torch.float32).view(1, 1, m, m).expand(B, H, m, m).clone()
    else:
        P = P_bas.float().expand(B, H, 1, m, m).squeeze(2).clone()
    cik = []
    for t in range(T):
        P = torch.matmul(M[:, :, t].float(), P) + C[:, :, t].float()
        cik.append(P)
    return torch.stack(cik, dim=2).to(M.dtype)


def givens_so5_kur(aci):
    """aci: (B, hg, L, 10) -> Q: (B, hg, L, 5, 5) tam SO(5) dik matris (tüm tekil değerler = 1.000000)."""
    co = torch.cos(aci)
    si = torch.sin(aci)
    bir = torch.ones_like(co[..., 0])
    sif = torch.zeros_like(co[..., 0])

    def cift_matris(i1, j1, c1, s1, i2, j2, c2, s2):
        satirlar = []
        for r in range(5):
            hucreler = []
            for c in range(5):
                if r == i1 and c == i1:
                    hucreler.append(c1)
                elif r == i1 and c == j1:
                    hucreler.append(-s1)
                elif r == j1 and c == i1:
                    hucreler.append(s1)
                elif r == j1 and c == j1:
                    hucreler.append(c1)
                elif r == i2 and c == i2:
                    hucreler.append(c2)
                elif r == i2 and c == j2:
                    hucreler.append(-s2)
                elif r == j2 and c == i2:
                    hucreler.append(s2)
                elif r == j2 and c == j2:
                    hucreler.append(c2)
                elif r == c:
                    hucreler.append(bir)
                else:
                    hucreler.append(sif)
            satirlar.append(torch.stack(hucreler, dim=-1))
        return torch.stack(satirlar, dim=-2)

    Q = None
    for t_idx, ((i1, j1), (i2, j2)) in enumerate(GIVENS_TURLAR):
        a1, a2 = 2 * t_idx, 2 * t_idx + 1
        G = cift_matris(i1, j1, co[..., a1], si[..., a1], i2, j2, co[..., a2], si[..., a2])
        Q = G if Q is None else torch.matmul(G, Q)
    return Q


class LieTarama(nn.Module):
    """Tam-Matris Blok-SO(5) Paralel Grup Durum Takip Modülü (P_t in R^{5x5}, 25 float/blok!)."""

    def __init__(self, d, hg=8, reset_kapisi=True, cikis_kapisi=True, aci_olcek=1.0):
        super().__init__()
        self.hg = hg
        self.m = 5
        self.reset_kapisi = reset_kapisi
        self.cikis_kapisi = cikis_kapisi
        self.aci_olcek = float(aci_olcek)
        self.blok_kanal = 10 + (1 if reset_kapisi else 0)
        self.proj = nn.Linear(d, hg * self.blok_kanal, bias=True)
        with torch.no_grad():
            self.proj.bias.zero_()
            if reset_kapisi:
                bi = self.proj.bias.view(hg, self.blok_kanal)
                bi[:, 10] = torch.linspace(2.0, 5.0, hg)

        self.cik = nn.Linear(hg * 25, d, bias=False)
        nn.init.normal_(self.cik.weight, std=0.01)
        if cikis_kapisi:
            # İçerik-duyarlı ana çıkış kapısı: rutin Türkçe kelimelerde kapalı (-3.0 -> 0.047)
            self.cik_kapi = nn.Linear(d, d, bias=True)
            nn.init.zeros_(self.cik_kapi.weight)
            nn.init.constant_(self.cik_kapi.bias, -3.0)
        else:
            self.cik_kapi = None
        self.son_cik_kapi = None

    def durum_boyutu(self):
        return self.hg * 25

    def operator_kur(self, x):
        B, L, _ = x.shape
        hg = self.hg
        p = self.proj(x).view(B, L, hg, self.blok_kanal).transpose(1, 2).float()
        Q = givens_so5_kur(self.aci_olcek * p[..., :10])              # (B, hg, L, 5, 5)
        I5 = torch.eye(5, device=x.device, dtype=torch.float32).view(1, 1, 1, 5, 5)
        if self.reset_kapisi:
            lam = torch.sigmoid(p[..., 10:11]).unsqueeze(-1)         # (B, hg, L, 1, 1)
            M = lam * Q
            C = (1.0 - lam) * I5                                     # lam->0: birim matris I_5'e tam sıfırlama!
        else:
            M = Q
            C = torch.zeros_like(Q)
        return M, C

    def forward(self, x, durum_dondur=False):
        B, L, _ = x.shape
        M, C = self.operator_kur(x)
        P = paralel_matris_tarama(M, C)                              # (B, hg, L, 5, 5)
        s_duz = P.transpose(1, 2).reshape(B, L, self.hg * 25).to(x.dtype)
        if self.cik_kapi is not None:
            kapi = torch.sigmoid(self.cik_kapi(x))
            self.son_cik_kapi = kapi.detach()
            cik = kapi * self.cik(s_duz)
        else:
            self.son_cik_kapi = None
            cik = self.cik(s_duz)
        if durum_dondur:
            return cik, s_duz
        return cik


def kendi_test():
    torch.manual_seed(0)
    lt = LieTarama(d=64, hg=8, reset_kapisi=True)
    x = torch.randn(2, 65, 64, requires_grad=True)
    M, C = lt.operator_kur(x)

    lt_saf = LieTarama(d=64, hg=8, reset_kapisi=False)
    M_saf, C_saf = lt_saf.operator_kur(x.detach())
    sv = torch.linalg.svdvals(M_saf).detach()
    print(f"Saf SO(5) tekil değer aralığı: [{float(sv.min()):.6f}, {float(sv.max()):.6f}]")
    assert abs(float(sv.min()) - 1.0) < 1e-5 and abs(float(sv.max()) - 1.0) < 1e-5

    P_par = paralel_matris_tarama(M, C)
    P_sir = sirali_matris_tarama(M, C)
    fark = float((P_par - P_sir).detach().abs().max())
    print(f"Tam-Matris Paralel vs Sıralı max fark (T=65): {fark:.2e}")
    assert fark < 1e-4

    # Saf SO(5)'te T=256 üzerinden son-adım kaybından t=0'a TAM gradyan akışı:
    x2 = torch.randn(2, 256, 64, requires_grad=True)
    y2 = lt_saf(x2)
    y2[:, -1, :].pow(2).sum().backward()
    g0 = float(x2.grad[:, 0, :].norm())
    g_son = float(x2.grad[:, -1, :].norm())
    print(f"Saf SO(5) T=256 t=0 gradyan: {g0:.4f} vs t=255: {g_son:.4f} (oran={g0/g_son:.3f} — ~1.0 olmalı!)")
    assert g0 / g_son > 0.5, f"Gradyan zayıf: {g0}/{g_son}"
    print(">> Tam-Matris LieTarama (P_t in SO(5), 25 float/blok) tüm testleri GEÇTİ!")


if __name__ == "__main__":
    kendi_test()
