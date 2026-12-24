"""ÇINAR Geometrik v3.2: S5 (120 durum) & S6 (720 durum) Tam Çözüm ve DeltaProduct Kıyası.

Teşhis (s5_cinar_gen5_t0.pt CPU spektral denetimi):
  1) Eski global ProtoCE 16 kafayı tek vektörde birleştirdiği için 15/16 kafa pariteye veya
     kısmi alt-gruplara (Head 3 & 14: Q(s1)=I_5; Head 4: Q(id)=-I_4+1, id_err=0.80) kaçıyordu.
     -> Çözüm 1: Kafa-Başına (Per-Head) LOO ProtoCE — her kafa bağımsız sadık homomorfizma öğrenir!
  2) Givens 10-açılı çarpımda R(s_i)=det(s_i)P_{s_i} = {-1,-1,-1,-1,+1} 10B kıvrık torusta zor
     yakınsarken, Cartan-Dieudonne Çift-Householder SO(m) parametrizasyonu:
       Q_t = prod_{j=1}^k H(u_j) H(v_j) in SO(m),   H(u) = I_m - 2 u u^T  (||u||=1)
     HER zaman det=+1 ve tüm tekil değerler = 1.000000 (DeltaProduct'ın 1-beta özdeğer erimesi YOK!),
     O(log2 T) paralel önek taraması ve S_n -> SO(n+1) (P (+) det(P)) için tek çiftle (k=1) tam temsil verir!
  3) Hiçbir S5/S6 kuralı koda gömülmez: model tüm Coxeter ilişkilerini yalnız son-durum + ProtoCE'den keşfeder.
"""
import argparse
import itertools
import json
import math
import os
import random
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

CINAR_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = r"C:\Users\efe\cinar-lm"
CIKTI_DIR = os.environ.get("CINAR_OUTPUT", r"E:\cinar_cikti")
sys.path.insert(0, REPO_DIR)

from katmanlar import Norm, KademeliDikkatBlok, CiftHafizaBlok, Muon  # noqa: E402
from lie_tarama import paralel_matris_tarama, sirali_matris_tarama, givens_so5_kur  # noqa: E402


def householder_pair_so(vec, m, k_cift, eksen=None, polar=False, sabit_eksen=False, dv_max=0.5):
    """vec: (B, hg, L, n_geom) -> Q: (B, hg, L, m, m) in SO(m).

    Her çift H(u) H(v) = (I - 2 u u^T)(I - 2 v v^T):
      - det(H(u) H(v)) = (-1)(-1) = +1  (kesin SO(m))
      - Tüm tekil değerler = 1.000000   (sıfır özdeğer erimesi!)
      - eksen (hg, m) verilirse: v_t = norm(r_h + dv_max * dv / sqrt(||dv||^2 + 1)) -> ||r_h + dv_s|| >= 1-dv_max (NaN imkânsız!).
      - polar=True (Polar Anchored HP-SO(m)): u_t = norm(cos(theta)*v_t + sin(theta)*w_perp_hat),
        theta = (pi/2)*sigmoid(a_t) -> ||H(u)H(v)-I||_F^2 = 8 sin^2(theta) tüm (0, pi/2) boyunca kesin eyer-noktasız!
      - sabit_eksen=True: v_t = r_h (dv=0).
    """
    B, hg, L, _ = vec.shape
    if polar:
        assert eksen is not None
        r = F.normalize(eksen.float(), dim=-1, eps=1e-4).view(1, hg, 1, m)
        stride = (m + 1) if sabit_eksen else (2 * m + 1)
        p = vec.float().view(B, hg, L, k_cift, stride)
        v_list = []
        for j in range(k_cift):
            w_raw = p[..., j, :m]
            if sabit_eksen:
                v_hat = r.expand(B, hg, L, m)
                a_t = p[..., j, m : m + 1]
            else:
                dv = p[..., j, m : 2 * m]
                a_t = p[..., j, 2 * m : 2 * m + 1]
                dv_s = dv_max * dv / (dv.square().sum(-1, keepdim=True) + 1.0).sqrt()
                v_hat = F.normalize(r + dv_s, dim=-1, eps=1e-4)
            w_perp = w_raw - (w_raw * v_hat).sum(-1, keepdim=True) * v_hat
            w_hat = w_perp / (w_perp.square().sum(-1, keepdim=True) + 1e-6).sqrt()
            theta = (0.5 * math.pi) * torch.sigmoid(a_t)
            u_hat = F.normalize(torch.cos(theta) * v_hat + torch.sin(theta) * w_hat, dim=-1, eps=1e-4)
            v_list.append(u_hat)
            v_list.append(v_hat)
        u = torch.stack(v_list, dim=3)
    else:
        v = vec.float().view(B, hg, L, 2 * k_cift, m)
        if eksen is not None:
            r = F.normalize(eksen.float(), dim=-1, eps=1e-4).view(1, hg, 1, m)
            v_list = []
            for j in range(2 * k_cift):
                if j % 2 == 1:
                    dv = v[..., j, :]
                    dv_s = dv_max * dv / (dv.square().sum(-1, keepdim=True) + 1.0).sqrt()
                    v_list.append(F.normalize(r + dv_s, dim=-1, eps=1e-4))
                else:
                    v_list.append(F.normalize(v[..., j, :], dim=-1, eps=1e-4))
            u = torch.stack(v_list, dim=3)
        else:
            u = F.normalize(v, dim=-1, eps=1e-4)
    I_m = torch.eye(m, device=vec.device, dtype=torch.float32).view(1, 1, 1, m, m)
    Q = None
    for j in range(2 * k_cift):
        uj = u[..., j, :]
        H = I_m - 2.0 * uj.unsqueeze(-1) * uj.unsqueeze(-2)
        Q = H if Q is None else torch.matmul(H, Q)
    return Q


class LieTaramaGenel(nn.Module):
    """Genel Tam-Matris SO(m) Paralel Grup Taraması (Givens SO(5), HP SO(m), veya Öğrenilebilir Eksenli HP-SO(m))."""

    def __init__(self, d, m=6, hg=8, param_kipi="hp", k_cift=1, reset_kapisi=True, dv_max=0.5):
        super().__init__()
        self.m = int(m)
        self.hg = int(hg)
        self.param_kipi = param_kipi
        self.k_cift = int(k_cift)
        self.reset_kapisi = bool(reset_kapisi)
        self.dv_max = float(dv_max)
        if param_kipi == "givens":
            assert m == 5, "givens kipi m=5 (SO(5)) için tanımlıdır"
            self.n_geom = 10
        elif param_kipi in ("hp", "hp_eksen"):
            self.n_geom = 2 * self.k_cift * self.m
        elif param_kipi == "hp_polar":
            self.n_geom = self.k_cift * (2 * self.m + 1)
        elif param_kipi == "hp_polar_r":
            self.n_geom = self.k_cift * (self.m + 1)
        else:
            raise ValueError(f"Bilinmeyen param_kipi: {param_kipi}")
        self.blok_kanal = self.n_geom + (1 if reset_kapisi else 0)
        self.proj = nn.Linear(d, hg * self.blok_kanal, bias=True)
        if param_kipi in ("hp_eksen", "hp_polar", "hp_polar_r"):
            # Her kafa için rastgele başlatılmış öğrenilebilir birim eksen r_h in S^{m-1} (0 gömülü kural!)
            self.eksen = nn.Parameter(F.normalize(torch.randn(hg, m), dim=-1))
        else:
            self.eksen = None
        with torch.no_grad():
            self.proj.bias.zero_()
            if param_kipi == "hp_eksen":
                # v_t = norm(r_h + dv_t) -> dv_t sıfır başlasın ki her kafa başta ortak eksenle hizalansın
                # u_t yanlılığı +1.0*r_h: ||H(u)H(r)-I||^2 = 8(1-(u^T r)^2) eyer noktasını (u^T r=0) kırar (0 gömülü kural!)
                w_v = self.proj.weight.view(hg, self.blok_kanal, d)
                bi_u = self.proj.bias.view(hg, self.blok_kanal)
                for j in range(0, 2 * self.k_cift, 2):
                    bi_u[:, j * m : (j + 1) * m].copy_(1.0 * self.eksen)
                for j in range(1, 2 * self.k_cift, 2):
                    w_v[:, j * m : (j + 1) * m, :].mul_(0.05)
            elif param_kipi == "hp_polar":
                # dv_t sıfır başlasın (ortak eksen hizası); a_t=-0.3 -> theta~38° (45° hızı + I_m eğilimi!)
                w_v = self.proj.weight.view(hg, self.blok_kanal, d)
                bi_p = self.proj.bias.view(hg, self.blok_kanal)
                stride = 2 * m + 1
                for j in range(self.k_cift):
                    w_v[:, j * stride + m : j * stride + 2 * m, :].mul_(0.05)
                    bi_p[:, j * stride + 2 * m] = -0.3
            elif param_kipi == "hp_polar_r":
                # Paylaşılan eksen r_h (dv=0 -> eksen bölünmesi yok); a_t=-1.5 -> theta~16° (tüm kafalar id=I_m'ye kayar!)
                bi_p = self.proj.bias.view(hg, self.blok_kanal)
                stride = m + 1
                for j in range(self.k_cift):
                    bi_p[:, j * stride + m] = -1.5
            if reset_kapisi:
                bi = self.proj.bias.view(hg, self.blok_kanal)
                bi[:, -1] = torch.linspace(2.5, 5.5, hg)
        self.cik = nn.Linear(hg * m * m, d, bias=False)
        nn.init.normal_(self.cik.weight, std=0.01)

    def durum_boyutu(self):
        return self.hg * self.m * self.m

    def operator_kur(self, x):
        B, L, _ = x.shape
        p = self.proj(x).view(B, L, self.hg, self.blok_kanal).transpose(1, 2).float()
        if self.param_kipi == "givens":
            Q = givens_so5_kur(p[..., :10])
            self._son_dv_reg = None
        else:
            Q = householder_pair_so(
                p[..., :self.n_geom], self.m, self.k_cift, eksen=self.eksen,
                polar=(self.param_kipi in ("hp_polar", "hp_polar_r")),
                sabit_eksen=(self.param_kipi == "hp_polar_r"),
                dv_max=self.dv_max,
            )
            if self.param_kipi == "hp_polar":
                p_g = p[..., :self.n_geom].view(B, self.hg, L, self.k_cift, 2 * self.m + 1)
                dv = p_g[..., self.m : 2 * self.m]
                dv_s = self.dv_max * dv / (dv.square().sum(-1, keepdim=True) + 1.0).sqrt()
                self._son_dv_reg = dv_s.square().mean()
            else:
                self._son_dv_reg = None
        I_m = torch.eye(self.m, device=x.device, dtype=torch.float32).view(1, 1, 1, self.m, self.m)
        if self.reset_kapisi:
            lam = torch.sigmoid(p[..., -1:]).unsqueeze(-1)
            M = lam * Q
            C = (1.0 - lam) * I_m
        else:
            M = Q
            C = torch.zeros_like(Q)
        return M, C, Q

    def forward(self, x, durum_dondur=False):
        B, L, _ = x.shape
        M, C, _ = self.operator_kur(x)
        P = paralel_matris_tarama(M, C)                              # (B, hg, L, m, m) float32
        s_duz = P.transpose(1, 2).reshape(B, L, self.hg * self.m * self.m)
        cik = self.cik(s_duz.to(x.dtype))
        if durum_dondur:
            return cik, s_duz                                        # s_duz float32 hassasiyetinde!
        return cik


class GeomHafizaBlok(nn.Module):
    def __init__(self, d, m=6, hg=8, param_kipi="hp", k_cift=1, reset_kapisi=True, dv_max=0.5):
        super().__init__()
        self.n1 = Norm(d)
        self.lie = LieTaramaGenel(d, m=m, hg=hg, param_kipi=param_kipi, k_cift=k_cift, reset_kapisi=reset_kapisi, dv_max=dv_max)
        self.n2 = Norm(d)
        dh = int(d * 8 // 3)
        self.g = nn.Linear(d, dh, bias=False)
        self.u = nn.Linear(d, dh, bias=False)
        self.o = nn.Linear(dh, d, bias=False)

    def forward(self, x, durum_dondur=False):
        if durum_dondur:
            c, s = self.lie(self.n1(x), durum_dondur=True)
            x = x + c
            h = self.n2(x)
            return x + self.o(F.silu(self.g(h)) * self.u(h)), s
        x = x + self.lie(self.n1(x))
        h = self.n2(x)
        return x + self.o(F.silu(self.g(h)) * self.u(h))


class CinarGeomModel(nn.Module):
    def __init__(self, V=1024, d=256, n=4, h=4, T_max=2080, omurga="cinar", m=6, hg=8, param_kipi="hp", k_cift=1, reset_kapisi=True, dv_max=0.5):
        super().__init__()
        self.d, self.n, self.omurga, self.m, self.hg = d, n, omurga, m, hg
        self.gom = nn.Embedding(V, d)
        nn.init.normal_(self.gom.weight, std=0.02)
        bloks = []
        for idx in range(n):
            if omurga == "duz":
                bloks.append(KademeliDikkatBlok(d, h=h, tam=True))
            elif omurga == "dp":
                bloks.append(CiftHafizaBlok(d, tur="delta") if idx % 2 == 0 else KademeliDikkatBlok(d, h=h, tam=False, w_varsayilan=8))
            else:
                bloks.append(GeomHafizaBlok(d, m=m, hg=hg, param_kipi=param_kipi, k_cift=k_cift, reset_kapisi=reset_kapisi, dv_max=dv_max) if idx % 2 == 0 else KademeliDikkatBlok(d, h=h, tam=False, w_varsayilan=8))
        self.b = nn.ModuleList(bloks)
        self.s = Norm(d)
        self.cik = nn.Linear(d, V, bias=False)
        dh = d // h
        f = torch.outer(torch.arange(T_max).float(), 10000.0 ** (-torch.arange(0, dh, 2).float() / dh))
        self.register_buffer("co", f.cos(), persistent=False)
        self.register_buffer("si", f.sin(), persistent=False)

    def durum_sayisi(self):
        if self.omurga == "cinar":
            return sum(b.lie.durum_boyutu() for b in self.b if isinstance(b, GeomHafizaBlok))
        if self.omurga == "dp":
            return sum(b.durum_boyutu() for b in self.b if isinstance(b, CiftHafizaBlok))
        return self.n * 2 * 256 * self.d

    def forward_son(self, x, tum_s=False):
        L = x.shape[1]
        z = self.gom(x) * 8.0
        son_s = [] if tum_s else None
        for idx, b in enumerate(self.b):
            if isinstance(b, GeomHafizaBlok):
                if tum_s or idx == 0:
                    z, si = b(z, durum_dondur=True)
                    if tum_s:
                        son_s.append(si[:, -1])
                    else:
                        son_s = si[:, -1]
                else:
                    z = b(z)
            elif isinstance(b, CiftHafizaBlok):
                z = b(z)
            else:
                z = b(z, self.co[:L], self.si[:L], w_dinamik=(0 if self.omurga == "duz" else 8), tumu_ayni=True)
        return self.cik(self.s(z[:, -1])), son_s


def sn_kur(N):
    """Simetrik grup S_N (N=5 -> 120, N=6 -> 720) üreteç çarpım tablosu + parite."""
    perms = list(itertools.permutations(range(N)))
    K = len(perms)
    idx = {p: i for i, p in enumerate(perms)}
    # Yalnız üreteç tablosu (N eleman: id + N-1 komşu takas) -> S_6'da 720x6 anında kurulur!
    gens = [tuple(range(N))]
    for j in range(N - 1):
        g = list(range(N))
        g[j], g[j + 1] = g[j + 1], g[j]
        gens.append(tuple(g))
    gen_tab = torch.tensor(
        [[idx[tuple(p[g[k]] for k in range(N))] for g in gens] for p in perms],
        dtype=torch.long,
    )  # (K, N)
    def parite(p):
        inv = 0
        for i in range(N):
            for j in range(i + 1, N):
                if p[i] > p[j]:
                    inv += 1
        return inv & 1
    par = torch.tensor([parite(p) for p in perms], dtype=torch.long)
    return K, gen_tab, par


def proto_ce_oklid_loo(h, y, K, tau=0.04):
    """Tek uzay Öklidyen LOO ProtoCE: h (B, D), y (B,) in 0..K-1 (aktif sınıflar üzerinde tam eşdeğer & hızlı)."""
    B, D = h.shape
    uniq, y_loc = torch.unique(y, return_inverse=True)
    K_loc = uniq.numel()
    hot = F.one_hot(y_loc, K_loc).float()
    n = hot.sum(0)
    centers = (hot.T @ h) / n.clamp_min(1.0)[:, None]
    h2 = h.square().mean(-1, keepdim=True)
    c2 = centers.square().mean(-1).unsqueeze(0)
    d2 = (h2 + c2 - 2.0 * (h @ centers.T) / D).clamp_min(0.0)
    loo_scale = (n / (n - 1.0).clamp_min(1.0)).square().unsqueeze(0)
    d2_loo = d2 * (1.0 + hot * (loo_scale - 1.0))
    valid_cls = (n >= 2).float().unsqueeze(0)
    logits_p = (-d2_loo / tau) * valid_cls + (1.0 - valid_cls) * (-1e4)
    sample_ok = (hot * valid_cls).sum(-1)
    logp = F.log_softmax(logits_p, dim=-1)
    pce = (-(hot * logp).sum(-1) * sample_ok).sum() / sample_ok.sum().clamp_min(1.0)
    within = (d2 * hot).sum() / hot.sum().clamp_min(1.0)
    aktif = n > 0
    c_ort = (centers * aktif.float()[:, None]).sum(0, keepdim=True) / aktif.float().sum().clamp_min(1.0)
    between = ((centers - c_ort).square().mean(-1) * aktif.float()).sum() / aktif.float().sum().clamp_min(1.0)
    return pce, within, between


def proto_ce_kafa_basi(s_duz, y, K, hg, m, tau=0.04):
    """Kafa-Başına (Per-Head) LOO ProtoCE: her SO(m) kafası bağımsız sadık temsil öğrenmek zorunda!"""
    B = s_duz.shape[0]
    heads = s_duz.float().view(B, hg, m * m)
    pce_s, win_s, bet_s = 0.0, 0.0, 0.0
    for h_i in range(hg):
        p, w, b = proto_ce_oklid_loo(heads[:, h_i, :], y, K, tau=tau)
        pce_s = pce_s + p
        win_s = win_s + w
        bet_s = bet_s + b
    return pce_s / hg, win_s / hg, bet_s / hg


@torch.no_grad()
def coxeter_denetle(M, N, GIR_OFSET=16):
    """Kaydedilen ilk Lie katmanının öğrendiği Q matrislerinde Coxeter ilişkilerini ölçer (eğitimde KULLANILMAZ)."""
    if M.omurga != "cinar":
        return None
    dev = next(M.parameters()).device
    toks = torch.tensor([[1, 2] + [GIR_OFSET + j for j in range(N)]], device=dev)
    z = M.b[0].n1(M.gom(toks) * 8.0)
    _, _, Q = M.b[0].lie.operator_kur(z)                             # (1, hg, 2+N, m, m)
    Q = Q[0].cpu()
    m = M.m
    I_m = torch.eye(m)
    ozet = []
    for hi in range(M.hg):
        q_id = Q[hi, 2]
        qs = [Q[hi, 3 + j] for j in range(N - 1)]
        id_e = float((q_id - I_m).pow(2).mean().sqrt())
        inv_e = sum(float((q @ q - I_m).pow(2).mean().sqrt()) for q in qs) / len(qs)
        br_e = sum(float(((qs[j] @ qs[j+1]) @ (qs[j] @ qs[j+1]) @ (qs[j] @ qs[j+1]) - I_m).pow(2).mean().sqrt())
                   for j in range(len(qs) - 1)) / max(1, len(qs) - 1)
        cm_pairs = [(qs[a], qs[b]) for a in range(len(qs)) for b in range(a + 2, len(qs))]
        cm_e = sum(float((a @ b - b @ a).pow(2).mean().sqrt()) for a, b in cm_pairs) / max(1, len(cm_pairs))
        ozet.append({"h": hi, "id": round(id_e, 5), "inv": round(inv_e, 5), "braid": round(br_e, 5), "comm": round(cm_e, 5)})
    best = min(ozet, key=lambda r: r["id"] + r["inv"] + r["braid"] + r["comm"])
    return {"en_iyi_kafa": best, "tum_kafalar": ozet}


def kos_grup(ad, N=5, omurga="cinar", m=6, hg=8, param_kipi="hp", k_cift=1, kafa_basi=True,
             adim=6000, d=256, n=4, h=4, max_uz=16, lr=3e-3, proto_w=1.5, tau=0.04, kisa_oran=0.17,
             dv_max=0.5, dv_reg=0.0, tum_katman_proto=False, tohum=0, cihaz="xpu"):
    dev = torch.device(cihaz)
    if cihaz == "xpu":
        torch.xpu.set_per_process_memory_fraction(0.60)
    torch.manual_seed(tohum)
    random.seed(tohum)
    K, gen_tab, par = sn_kur(N)
    BAS, ESIT = 1, 2
    GIR_OFSET = 16
    CIK_OFSET = 64
    V = CIK_OFSET + K + 32                                           # S5: 216, S6: 816, S7: 5136

    M = CinarGeomModel(
        V=V, d=d, n=n, h=h, T_max=2080, omurga=omurga,
        m=m, hg=hg, param_kipi=param_kipi, k_cift=k_cift, reset_kapisi=True, dv_max=dv_max,
    ).to(dev)

    # DP için ham q^T S kancası:
    dp_durum = [None]
    hook = None
    if omurga == "dp":
        scale = math.sqrt(1.0 / m)
        def _cap(mod, inp):
            t = inp[0][:, -1].float()
            rms = t.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
            dp_durum[0] = (t / rms) * scale
        hook = M.b[0].o.register_forward_pre_hook(_cap)

    gv = [p for nm, p in M.named_parameters() if p.ndim == 2 and "gom" not in nm and ".lie." not in nm]
    gv_ids = {id(p) for p in gv}
    ad_p = [p for p in M.parameters() if id(p) not in gv_ids]
    opts = [Muon(gv, 0.015), torch.optim.AdamW(ad_p, lr=lr, betas=(0.9, 0.98), weight_decay=0.0)]
    opts[0].param_groups[0]["lr0"] = 0.015
    opts[1].param_groups[0]["lr0"] = lr

    def yigin_uret(L, g, sinif_basi=4, havuz=None):
        if havuz is None:
            havuz = 3072 if N == 5 else (8192 if N == 6 else 16384)
        e = torch.randint(N, (havuz, L), generator=g)
        s = torch.zeros(havuz, dtype=torch.long)
        for j in range(L):
            s = gen_tab[s, e[:, j]]
        secilen, sayac = [], {}
        max_b = 480 if N == 5 else 640
        for idx_r, cls_v in enumerate(s.tolist()):
            c = sayac.get(cls_v, 0)
            if c < sinif_basi:
                sayac[cls_v] = c + 1
                secilen.append((cls_v, idx_r))
        ok_idx = [r for cls_v, r in secilen if sayac[cls_v] >= 2]
        if len(ok_idx) > max_b:
            # S_6/S_7'de sınıf çeşitliliğini koruyarak en fazla max_b örnek al (en az 2/sınıf!)
            by_cls = {}
            for cls_v, r in secilen:
                if sayac[cls_v] >= 2:
                    by_cls.setdefault(cls_v, []).append(r)
            cls_keys = list(by_cls.keys())
            perm_c = torch.randperm(len(cls_keys), generator=g).tolist()
            ok_idx = []
            for ci in perm_c:
                ok_idx.extend(by_cls[cls_keys[ci]])
                if len(ok_idx) >= max_b:
                    break
        if len(ok_idx) < 32:
            ok_idx = list(range(min(512, havuz)))
        sel = torch.tensor(ok_idx, dtype=torch.long)
        e_s, s_s = e[sel], s[sel]
        perm_b = torch.randperm(len(sel), generator=g)
        e_s, s_s = e_s[perm_b], s_s[perm_b]
        xt = torch.cat([torch.full((len(sel), 1), BAS), e_s + GIR_OFSET, torch.full((len(sel), 1), ESIT)], dim=1)
        return xt.to(dev), s_s.to(dev)

    def yigin_olc_iid(L, g, adet=240):
        e = torch.randint(N, (adet, L), generator=g)
        s = torch.zeros(adet, dtype=torch.long)
        for j in range(L):
            s = gen_tab[s, e[:, j]]
        xt = torch.cat([torch.full((adet, 1), BAS), e + GIR_OFSET, torch.full((adet, 1), ESIT)], dim=1)
        return xt.to(dev), s.to(dev)

    @torch.no_grad()
    def olc(uzunluklar, parca=32):
        M.eval()
        sonuc = {}
        for L in uzunluklar:
            if cihaz == "xpu" and L >= 512:
                torch.xpu.empty_cache()
            p_cur = min(parca, 4 if L >= 1024 else (8 if L >= 512 else parca))
            g_eval = torch.Generator().manual_seed(91000 + N * 1000 + L)
            if N >= 7:
                xt, y = yigin_olc_iid(L, g_eval, adet=240)
            else:
                xt, y = yigin_uret(L, g_eval, sinif_basi=2, havuz=(2048 if N == 5 else 4096))
                if len(y) > 240:
                    xt, y = xt[:240], y[:240]
            tam_d, par_d, top = 0, 0, len(y)
            for xx, yy in zip(xt.split(p_cur), y.split(p_cur)):
                lg, _ = M.forward_son(xx)
                tah = lg.argmax(-1)
                tah_k = lg[:, CIK_OFSET : CIK_OFSET + K].argmax(-1)
                tam_d += int((tah == yy + CIK_OFSET).sum().item())
                par_d += int((par[tah_k.cpu()] == par[yy.cpu()]).sum().item())
            sonuc[str(L)] = {"tam": round(100.0 * tam_d / top, 2), "parite": round(100.0 * par_d / top, 2)}
        M.train()
        return sonuc

    os.makedirs(os.path.join(CINAR_DIR, "kos"), exist_ok=True)
    os.makedirs(CIKTI_DIR, exist_ok=True)
    pt_yol = os.path.join(CIKTI_DIR, f"s{N}_geom_{ad}_t{tohum}.pt")

    def _kaydet():
        torch.save(
            {"m": {k: v.cpu() for k, v in M.state_dict().items()},
             "ayar": {"ad": ad, "N": N, "omurga": omurga, "m": m, "hg": hg, "param_kipi": param_kipi,
                      "k_cift": k_cift, "kafa_basi": kafa_basi, "d": d, "n": n, "h": h, "max_uz": max_uz, "dv_max": dv_max, "tohum": tohum}},
            pt_yol,
        )

    t0 = time.time()
    rng = torch.Generator().manual_seed(tohum + 777)
    print(f"\n=== S{N} GEOMETRİ: {ad} | omurga={omurga} m={m} hg={hg} kipi={param_kipi} k={k_cift} "
          f"kafa_basi={kafa_basi} max_uz={max_uz} adim={adim} bellek={M.durum_sayisi()} ===", flush=True)
    iz = []
    try:
        for i in range(1, adim + 1):
            # Kosinüs LR (sona doğru ince hassasiyetle 1e-4'e kadar oturur -> 1024h sıfır sürüklenme!)
            if i <= 200:
                carpan = i / 200.0
            else:
                prog = (i - 200) / max(1, adim - 200)
                carpan = 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for o in opts:
                for pg in o.param_groups:
                    pg["lr"] = pg["lr0"] * carpan

            if i <= int(adim * kisa_oran):
                L = 1 + (i - 1) % min(6 if N >= 7 else 5, max_uz)
            else:
                L = 1 + (i - 1) % max_uz

            xt, y = yigin_uret(L, rng, sinif_basi=(4 if N == 5 else (3 if N == 6 else 2)))
            dp_durum[0] = None
            logits, s_son = M.forward_son(xt, tum_s=(tum_katman_proto and omurga == "cinar"))
            ce = F.cross_entropy(logits.float(), y + CIK_OFSET)
            if omurga == "cinar":
                s_list = s_son if isinstance(s_son, list) else [s_son]
                pce, win, bet = 0.0, 0.0, 0.0
                for s_k in s_list:
                    if kafa_basi:
                        pk, wk, bk = proto_ce_kafa_basi(s_k, y, K, hg, m, tau=tau)
                    else:
                        pk, wk, bk = proto_ce_oklid_loo(s_k.float(), y, K, tau=tau)
                    pce = pce + pk
                    win = win + wk
                    bet = bet + bk
                pce, win, bet = pce / len(s_list), win / len(s_list), bet / len(s_list)
            else:
                pce, win, bet = proto_ce_oklid_loo(dp_durum[0], y, K, tau=tau)
            # L=1'de grup bileşimi yok; yalnız sabit eksende (hp_polar_r) L=1 ProtoCE kapatılır
            eff_pw = 0.0 if (N >= 7 and L == 1 and param_kipi == "hp_polar_r") else proto_w
            loss = ce + eff_pw * pce
            if dv_reg > 0.0 and omurga == "cinar":
                regs = [b.lie._son_dv_reg for b in M.b if isinstance(b, GeomHafizaBlok) and getattr(b.lie, "_son_dv_reg", None) is not None]
                if regs:
                    loss = loss + dv_reg * (sum(regs) / len(regs))
            if not torch.isfinite(loss):
                for o in opts:
                    o.zero_grad(set_to_none=True)
                continue
            loss.backward()
            gn = nn.utils.clip_grad_norm_(M.parameters(), 0.5)
            if not torch.isfinite(gn):
                for o in opts:
                    o.zero_grad(set_to_none=True)
                continue
            for o in opts:
                o.step()
                o.zero_grad(set_to_none=True)

            if i % 500 == 0 or i == adim:
                if i == adim:
                    _kaydet()
                uzs = (1, 4, 16, 32, 64, 128, 256, 512, 1024, 2048) if i == adim else (1, 8, 16, 32, 64, 256)
                res = olc(uzs, parca=24 if i == adim else 32)
                cx = coxeter_denetle(M, N, GIR_OFSET)
                en_b = cx["en_iyi_kafa"] if cx else None
                iz.append({"adim": i, "ce": round(ce.item(), 4), "pce": round(pce.item(), 4),
                           "win": round(win.item(), 6), "bet": round(bet.item(), 5), "res": res, "coxeter_en_iyi": en_b})
                oz = {u: f"{v['tam']}%/P{v['parite']}%" for u, v in res.items()}
                cx_s = f" | bestH={en_b['h']} id={en_b['id']:.4f} inv={en_b['inv']:.4f} br={en_b['braid']:.4f} cm={en_b['comm']:.4f}" if en_b else ""
                print(f"  [{ad} st={i:4d}] CE={ce.item():.4f} pce={pce.item():.4f} win={win.item():.5f} | {oz}{cx_s} | {time.time()-t0:.0f}s", flush=True)
    finally:
        if hook is not None:
            hook.remove()

    _kaydet()
    rapor = {
        "ad": ad, "N": N, "K": K, "omurga": omurga, "m": m, "hg": hg, "param_kipi": param_kipi,
        "k_cift": k_cift, "kafa_basi": kafa_basi, "adim": adim, "max_uz": max_uz, "tohum": tohum,
        "bellek": M.durum_sayisi(), "son": iz[-1], "gecmis": iz,
        "coxeter_son": coxeter_denetle(M, N, GIR_OFSET), "pt_yol": pt_yol, "sure_sn": round(time.time() - t0, 1),
    }
    out_p = os.path.join(CINAR_DIR, "kos", f"s{N}_geom_{ad}_t{tohum}.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(rapor, f, ensure_ascii=False, indent=2)
    print(f">>> BİTTİ {ad}: {out_p} ({rapor['sure_sn']}s)", flush=True)
    return rapor


def kendi_test_cpu():
    torch.manual_seed(0)
    for m, k_cift, kipi in [(5, 2, "hp"), (6, 1, "hp"), (7, 1, "hp_eksen"), (8, 1, "hp_eksen"), (8, 1, "hp_polar"), (8, 1, "hp_polar_r")]:
        lt = LieTaramaGenel(d=64, m=m, hg=4, param_kipi=kipi, k_cift=k_cift, reset_kapisi=False)
        x = torch.randn(2, 65, 64, requires_grad=True)
        M, C, Q = lt.operator_kur(x)
        sv = torch.linalg.svdvals(Q.detach())
        det = torch.linalg.det(Q.detach())
        P_par = paralel_matris_tarama(M, C)
        P_sir = sirali_matris_tarama(M, C)
        fark = float((P_par - P_sir).detach().abs().max())
        assert abs(float(sv.min()) - 1.0) < 1e-5 and abs(float(sv.max()) - 1.0) < 1e-5
        assert float((det - 1.0).abs().max()) < 1e-5
        assert fark < 1e-4
        print(f"OK {kipi}-SO({m}) k={k_cift}: sv=[{sv.min():.6f},{sv.max():.6f}] max|det-1|={(det-1).abs().max():.2e} scan_diff={fark:.2e}")
    K5, t5, _ = sn_kur(5)
    K6, t6, _ = sn_kur(6)
    K7, t7, _ = sn_kur(7)
    print(f"OK Group tables: S5 K={K5} {tuple(t5.shape)}, S6 K={K6} {tuple(t6.shape)}, S7 K={K7} {tuple(t7.shape)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_cpu", action="store_true")
    ap.add_argument("--ad", default="cinar_so6_hp1")
    ap.add_argument("--N", type=int, default=5)
    ap.add_argument("--omurga", default="cinar", choices=["cinar", "dp", "duz"])
    ap.add_argument("--m", type=int, default=6)
    ap.add_argument("--hg", type=int, default=8)
    ap.add_argument("--param_kipi", default="hp", choices=["hp", "hp_eksen", "hp_polar", "hp_polar_r", "givens"])
    ap.add_argument("--k_cift", type=int, default=1)
    ap.add_argument("--global_proto", action="store_true")
    ap.add_argument("--adim", type=int, default=6000)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--h", type=int, default=4)
    ap.add_argument("--max_uz", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--proto_w", type=float, default=1.5)
    ap.add_argument("--tau", type=float, default=0.04)
    ap.add_argument("--kisa_oran", type=float, default=0.17)
    ap.add_argument("--dv_max", type=float, default=0.5)
    ap.add_argument("--dv_reg", type=float, default=0.0)
    ap.add_argument("--tum_katman_proto", action="store_true")
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--cihaz", default="xpu")
    a = ap.parse_args()
    if a.test_cpu:
        kendi_test_cpu()
    else:
        kos_grup(
            ad=a.ad, N=a.N, omurga=a.omurga, m=a.m, hg=a.hg, param_kipi=a.param_kipi,
            k_cift=a.k_cift, kafa_basi=(not a.global_proto), adim=a.adim, d=a.d, n=a.n, h=a.h,
            max_uz=a.max_uz, lr=a.lr, proto_w=a.proto_w, tau=a.tau, kisa_oran=a.kisa_oran,
            dv_max=a.dv_max, dv_reg=a.dv_reg, tum_katman_proto=a.tum_katman_proto, tohum=a.tohum, cihaz=a.cihaz,
        )
