"""ÇINAR — 120 Durumlu S_5 (NC^1-Tam, Barrington Teoremi) Kesin Sınavı + Parite Analizi.

Neden cinar_s5_20m.py ln(60)=4.0943 (yalnız parite) platosunda kaldı?
1) Kosinüs benzerliği [-1,1] / tau=0.04 -> ±25 logit doygunluğu ve B=2*K (tek komşu LOO) gürültüsü
   yüzünden Proto kaybı ln(120)=4.79'un bile üstünde (6.2-6.5) kilitlendi.
2) lr=3e-4 LieTarama için çok yavaştı (v2.7'de 2e-3).
3) Ağırlıklar (.pt) kaydedilmemişti ve parite doğruluğu ayrıca ölçülmüyordu.

Bu betik tüm eksikleri giderir:
- Kanıtlanmış Öklidyen Leave-One-Out ProtoCE (d^2/D, tau=0.04, başlangıçta tam ln(120)=4.7875, çöküşsüz).
- B=4*K (sınıf başı 4 örnek, kararlı LOO merkezi) ve v2.7 lr=2e-3 (Lie AdamW) + ısınma/sönümleme.
- İki protokol:
    --kume gen5   : 5 temel üreteç (4 komşu takas + birim) -> tüm 120 S_5 durumunu üretir (standart Barrington/Sarrof).
    --kume tam120 : 120 elemanın tamamı girdi (cinar_s5_20m.py ile birebir).
- Her değerlendirmede hem TAM 120-durum doğruluğu (%0.83 şans) hem PARİTE doğruluğu (%50 şans)
  1, 2, 4, 8, 16, 32, 64, 128, 256 (ve son testte 512, 1024) hamlede ölçülür!
- Ağırlıklar ZORUNLU olarak E:/cinar_cikti/s5_<ad>_t<tohum>.pt konumuna kaydedilir.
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
CIKTI_DIR = r"E:\cinar_cikti"
sys.path.insert(0, CINAR_DIR)

from katmanlar import Muon, CiftHafizaBlok  # noqa: E402
from sinav_v24_kesin import CinarV24Model, CinarV24HafizaBlok  # noqa: E402


def perm_parite(p):
    """Permütasyon paritesi: 0 = çift (A_5), 1 = tek (S_5 \\ A_5)."""
    inv = 0
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            if p[i] > p[j]:
                inv += 1
    return inv & 1


def s5_kur():
    perms = list(itertools.permutations(range(5)))
    K = len(perms)  # 120
    idx = {p: i for i, p in enumerate(perms)}
    tab = torch.tensor([[idx[tuple(a[b[k]] for k in range(5))] for b in perms] for a in perms], dtype=torch.long)
    inv = tab.argsort(dim=1)
    par = torch.tensor([perm_parite(p) for p in perms], dtype=torch.long)
    # 5 temel üreteç: birim + 4 komşu takas (0,1), (1,2), (2,3), (3,4)
    gen5_perms = [
        (0, 1, 2, 3, 4),
        (1, 0, 2, 3, 4),
        (0, 2, 1, 3, 4),
        (0, 1, 3, 2, 4),
        (0, 1, 2, 4, 3),
    ]
    gen5_idx = torch.tensor([idx[p] for p in gen5_perms], dtype=torch.long)
    return perms, K, tab, inv, par, gen5_idx


def proto_ce_oklid_loo(states, y, K=120, tau=0.04):
    """states: (B, D), y: (B,) in 0..K-1. Tam Öklidyen LOO ProtoCE."""
    h = states.float()
    B, D = h.shape
    hot = F.one_hot(y, K).float()                                    # (B, K)
    n = hot.sum(0)                                                   # (K,)
    centers = (hot.T @ h) / n.clamp_min(1.0)[:, None]                # (K, D)
    h2 = h.square().mean(-1, keepdim=True)                           # (B, 1)
    c2 = centers.square().mean(-1).unsqueeze(0)                      # (1, K)
    d2 = (h2 + c2 - 2.0 * (h @ centers.T) / D).clamp_min(0.0)        # (B, K)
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


def kos_s5(ad, kume="gen5", omurga="cinar", adim=4000, d=256, n=4, hg=16, V=1024, proto_w=1.0, tau=0.04, lr=2e-3, max_uz=16, tohum=0, cihaz="xpu", kaydet=True):
    dev = torch.device(cihaz)
    torch.manual_seed(tohum)
    random.seed(tohum)
    perms, K, tab, inv, par, gen5_idx = s5_kur()
    # Özel token yerleşimi (temiz aralık):
    BAS, ESIT = 1, 2
    GIR_OFSET = 16                                                   # 16..135 (max 120 üreteç)
    CIK_OFSET = 256                                                  # 256..375 (120 durum)

    # Uzunluk 1024 testi için T_max=1040:
    M = CinarV24Model(
        V=V, d=d, n=n, h=4, T_max=1040, hg=hg,
        omurga=omurga, kapi_kipi="yok", aci_olcek=1.0, durum_sifir=False,
    ).to(dev)

    # Lie + gom AdamW(lr), kalan 2B matrisler Muon(0.015):
    gv = [p for nm, p in M.named_parameters() if p.ndim == 2 and "gom" not in nm and ".lie." not in nm and "durum_ek" not in nm]
    gv_ids = {id(p) for p in gv}
    ad_p = [p for p in M.parameters() if id(p) not in gv_ids]
    opts = [Muon(gv, 0.015), torch.optim.AdamW(ad_p, lr=lr, betas=(0.9, 0.98), weight_decay=0.0)]
    opts[0].param_groups[0]["lr0"] = 0.015
    opts[1].param_groups[0]["lr0"] = lr

    son_durum = [None]
    if omurga == "cinar":
        hook = M.b[0].lie.register_forward_hook(lambda mod, inp, out: son_durum.__setitem__(0, out[1][:, -1]))
    else:
        scale = math.sqrt(0.20)
        def _cap(mod, inp):
            t = inp[0][:, -1].float()
            rms = t.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
            son_durum[0] = (t / rms) * scale
        hook = M.b[0].o.register_forward_pre_hook(_cap)

    def ileri_son(x):
        son_durum[0] = None
        L = x.shape[1]
        z = M.gom(x) * 8.0
        w_din = (4 if random.random() < 0.25 else random.choice([4, 8, 16])) if (omurga == "cinar" and M.training) else 8
        for b in M.b:
            if isinstance(b, (CinarV24HafizaBlok, CiftHafizaBlok)):
                z = b(z)
            else:
                z = b(z, M.co[:L], M.si[:L], w_dinamik=w_din, tumu_ayni=True)
        return M.cik(M.s(z[:, -1]))

    def yigin_uret(L, g, sinif_basi=4):
        if kume == "tam120":
            B = sinif_basi * K                                       # 480
            y = torch.arange(K).repeat(sinif_basi)
            y = y[torch.randperm(B, generator=g)]
            x = torch.randint(K, (B, L), generator=g)
            s = torch.zeros(B, dtype=torch.long)
            for j in range(L - 1):
                s = tab[s, x[:, j]]
            x[:, -1] = inv[s, y]
            xt = torch.cat([torch.full((B, 1), BAS), x + GIR_OFSET, torch.full((B, 1), ESIT)], dim=1)
            return xt.to(dev), y.to(dev)
        else:
            # gen5: 5 üreteç (birim + 4 komşu takas). S_5 Cayley çapı=10 olduğu için max_uz>=16 önerilir.
            # Çakışma garantili LOO ProtoCE örneklemesi: havuzdan her erişilen sınıf için en fazla sinif_basi
            # ve en az 2 örnek (n_y >= 2) seçilerek yığın dengelenir; böylece nadir uzak durumlar da
            # (örn. EDCBA) LOO kaybından tam sinyal alır!
            havuz = 3072
            e = torch.randint(len(gen5_idx), (havuz, L), generator=g)
            s = torch.zeros(havuz, dtype=torch.long)
            for j in range(L):
                s = tab[s, gen5_idx[e[:, j]]]
            # Her sınıftan en fazla sinif_basi örnek al, yalnız n >= 2 olanları tut (garantili LOO eşleşmesi):
            secilen = []
            sayac = {}
            for idx_r, cls_v in enumerate(s.tolist()):
                c = sayac.get(cls_v, 0)
                if c < sinif_basi:
                    sayac[cls_v] = c + 1
                    secilen.append((cls_v, idx_r))
            ok_idx = [r for cls_v, r in secilen if sayac[cls_v] >= 2]
            if len(ok_idx) < 32:
                ok_idx = list(range(min(512, havuz)))
            sel = torch.tensor(ok_idx, dtype=torch.long)
            e_s, s_s = e[sel], s[sel]
            perm_b = torch.randperm(len(sel), generator=g)
            e_s, s_s = e_s[perm_b], s_s[perm_b]
            xt = torch.cat([torch.full((len(sel), 1), BAS), e_s + GIR_OFSET, torch.full((len(sel), 1), ESIT)], dim=1)
            return xt.to(dev), s_s.to(dev)

    @torch.no_grad()
    def olc(uzunluklar, parca=64):
        M.eval()
        sonuc = {}
        for L in uzunluklar:
            xt, y = yigin_uret(L, torch.Generator().manual_seed(90000 + L), sinif_basi=2)
            tam_dogru, dar_dogru, par_dogru, top = 0, 0, 0, len(y)
            for xx, yy in zip(xt.split(parca), y.split(parca)):
                lg = ileri_son(xx)
                tah_tam = lg.argmax(-1)
                tah_dar = lg[:, CIK_OFSET : CIK_OFSET + K].argmax(-1)
                tam_dogru += int((tah_tam == yy + CIK_OFSET).sum().item())
                dar_dogru += int((tah_dar == yy).sum().item())
                par_dogru += int((par[tah_dar.cpu()] == par[yy.cpu()]).sum().item())
            sonuc[L] = {
                "tam": round(100.0 * tam_dogru / top, 2),
                "dar120": round(100.0 * dar_dogru / top, 2),
                "parite": round(100.0 * par_dogru / top, 2),
            }
        M.train()
        return sonuc

    t0 = time.time()
    rng = torch.Generator().manual_seed(tohum + 123)
    print(f"\n=== S5 BAŞLIYOR: {ad} | kume={kume} omurga={omurga} d={d} hg={hg} lr={lr} proto_w={proto_w} max_uz={max_uz} ===", flush=True)
    iz = []
    try:
        for i in range(1, adim + 1):
            carpan = min(i / 150.0, 1.0) * (1.0 if i < adim * 0.6 else max(0.05, (adim - i) / (adim * 0.4)))
            for o in opts:
                for pg in o.param_groups:
                    pg["lr"] = pg["lr0"] * carpan

            # Kısa müfredat desteği: ilk %20 adımda L=1..min(4, max_uz), sonra L=1..max_uz
            if i <= adim // 5:
                L = 1 + (i - 1) % min(4, max_uz)
            else:
                L = 1 + (i - 1) % max_uz
            xt, y = yigin_uret(L, rng, sinif_basi=4)
            logits = ileri_son(xt)
            ce = F.cross_entropy(logits.float(), y + CIK_OFSET)
            pce, win, bet = proto_ce_oklid_loo(son_durum[0], y, K=K, tau=tau)
            loss = ce + proto_w * pce
            loss.backward()
            nn.utils.clip_grad_norm_(M.parameters(), 1.0)
            for o in opts:
                o.step()
                o.zero_grad(set_to_none=True)

            if i % 500 == 0 or i == adim:
                uzs = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024) if i == adim else (1, 4, 8, 16, 32, 64)
                res = olc(uzs, parca=32 if i == adim else 64)
                iz.append({"adim": i, "ce": round(ce.item(), 4), "pce": round(pce.item(), 4),
                           "win": round(win.item(), 5), "bet": round(bet.item(), 5), "res": res})
                ozet = {u: f"{v['dar120']}%/P{v['parite']}%" for u, v in res.items()}
                print(
                    f"  [{ad} adım {i:4d}] L={L:2d} CE={ce.item():.4f} pce={pce.item():.4f} "
                    f"win={win.item():.4f} bet={bet.item():.4f} | {ozet} | {time.time()-t0:.0f}s",
                    flush=True,
                )
    finally:
        hook.remove()

    os.makedirs(os.path.join(CINAR_DIR, "kos"), exist_ok=True)
    os.makedirs(CIKTI_DIR, exist_ok=True)
    pt_yol = None
    if kaydet:
        pt_yol = os.path.join(CIKTI_DIR, f"s5_{ad}_t{tohum}.pt")
        torch.save(
            {"m": {k: v.cpu() for k, v in M.state_dict().items()},
             "ayar": {"ad": ad, "kume": kume, "omurga": omurga, "d": d, "n": n, "hg": hg, "V": V, "proto_w": proto_w, "tau": tau, "max_uz": max_uz, "tohum": tohum}},
            pt_yol,
        )
    rapor = {
        "ad": ad, "kume": kume, "omurga": omurga, "d": d, "n": n, "hg": hg, "adim": adim,
        "proto_w": proto_w, "tau": tau, "max_uz": max_uz, "tohum": tohum,
        "bellek": M.durum_sayisi(), "son": iz[-1], "gecmis": iz, "pt_yol": pt_yol, "sure_sn": round(time.time() - t0, 1),
    }
    out_p = os.path.join(CINAR_DIR, "kos", f"s5_{ad}_t{tohum}.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(rapor, f, ensure_ascii=False, indent=2)
    print(f">>> S5 BİTTİ {ad}: {out_p} | pt={pt_yol}", flush=True)
    return rapor


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ad", default="cinar_gen5")
    ap.add_argument("--kume", default="gen5", choices=["gen5", "tam120"])
    ap.add_argument("--omurga", default="cinar", choices=["cinar", "melez_dp", "duz"])
    ap.add_argument("--adim", type=int, default=4000)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--hg", type=int, default=16)
    ap.add_argument("--proto_w", type=float, default=1.0)
    ap.add_argument("--tau", type=float, default=0.04)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--max_uz", type=int, default=16)
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--cihaz", default="xpu")
    args = ap.parse_args()
    if args.cihaz == "xpu":
        torch.xpu.set_per_process_memory_fraction(0.55)
    kos_s5(
        ad=args.ad, kume=args.kume, omurga=args.omurga, adim=args.adim,
        d=args.d, n=args.n, hg=args.hg, proto_w=args.proto_w, tau=args.tau,
        lr=args.lr, max_uz=args.max_uz, tohum=args.tohum, cihaz=args.cihaz, kaydet=True,
    )
