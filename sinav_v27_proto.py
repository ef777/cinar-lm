"""ÇINAR-v2.7 Çöküşsüz Leave-One-Out Prototip Çapraz Entropi (ProtoCE) Deneyi.

Neden v2.6'daki saf `within` (spread) kaybı çöktü, v2.7 bunu nasıl sıfır ek parametreyle çözer?
- v2.6 CPU tanısı: Ana mimaride paralel W=8 dikkat katmanları 1..5 hamleyi çözüp `final_ce`'yi
  düşürürken, `b[0].lie` yalnız `within` cezası görünce `lam(=) = 0.0070` yaparak tüm 6 sınıfı
  birim matris `I_5`'e çökertti (`within=0.000002`, `between=0.000000`).
- v2.7 çözümü (`ProtoCELoss`, yalnızca eğitimde aktif, çıkarımda SIFIR ek parametre/adaptör!):
  1) Her `=` durum vektörü h_m in R^{200} için aynı yığındaki 6 sınıf merkezine uzaklık:
       d^2(h_m, c_k) = ||h_m - c_k||^2 / D
  2) Tam Leave-One-Out cebirsel özdeşliği (döngüsüz, XPU-güvenli yoğun tensör işlemi):
       h_m - c_{y_m}^{(-m)} = (n_{y_m} / (n_{y_m} - 1)) * (h_m - c_{y_m})
  3) Metrik Softmax (ProtoCE):
       logit_{m,k} = -d^2_loo(h_m, c_k) / tau   (tau = 0.04)
     - Tüm sınıflar I_5'e çökerse d^2 = 0 -> ProtoCE = ln(6) = 1.7918 (ÇÖKÜŞE SIFIR ÖDÜL!).
     - Rastgele dağılımda d^2 eşit -> ProtoCE = ln(6) = 1.7918 (DAĞILMAYA SIFIR ÖDÜL!).
     - Tek global minimum: `lam([BAS]) -> 0`, `lam(hamle) -> 1`, `lam(=) -> 1` ve SO(5) içinde
       sadık S_3 grup homomorfizması!

Özgün `sinav_v24_kesin.py` ve `sinav_v26_tutarli.py` dosyalarına dokunulmaz.
Tüm ağırlıklar `E:/cinar_cikti/v27_<kol>_t<tohum>.pt` ve raporlar `kos/v27_<kol>_t<tohum>.json`
olarak ayrı kaydedilir.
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

from katmanlar import Muon  # noqa: E402
from sinav_v24_kesin import (  # noqa: E402
    BAS,
    ESIT,
    SON,
    S3_CARP,
    S3_CIK_OFSET,
    S3_GIR_OFSET,
    V_TEMIZ,
    CinarV24Model,
    s3_dizi,
    s3_yigini,
)


def proto_ce_hesapla(states, tokens, equal=ESIT, first_label=S3_CIK_OFSET, num_classes=6, tau=0.04):
    """Leave-One-Out Prototip Çapraz Entropisi (tamamen yoğun, XPU-güvenli, çöküşsüz)."""
    y = tokens[:, 1:] - first_label
    mask = (tokens[:, :-1] == equal) & (y >= 0) & (y < num_classes)
    hot = ((y[..., None] == torch.arange(num_classes, device=y.device)) & mask[..., None]).float().reshape(-1, num_classes)
    h = states.float().flatten(0, 1)                                # (M, D)
    n = hot.sum(0)                                                  # (6,)
    centers = (hot.T @ h) / n.clamp_min(1.0)[:, None]               # (6, D)

    D = h.shape[-1]
    h2 = h.square().mean(-1, keepdim=True)                          # (M, 1)
    c2 = centers.square().mean(-1).unsqueeze(0)                     # (1, 6)
    d2 = (h2 + c2 - 2.0 * (h @ centers.T) / D).clamp_min(0.0)       # (M, 6)

    # Cebirsel Leave-One-Out düzeltmesi: ||h_m - c_y^{(-m)}||^2 = (n/(n-1))^2 * ||h_m - c_y||^2
    loo_scale = (n / (n - 1.0).clamp_min(1.0)).square().unsqueeze(0)
    d2_loo = d2 * (1.0 + hot * (loo_scale - 1.0))

    valid_cls = (n >= 2).float().unsqueeze(0)                       # (1, 6)
    logits_p = (-d2_loo / tau) * valid_cls + (1.0 - valid_cls) * (-1e4)
    sample_ok = (hot * valid_cls).sum(-1)                           # (M,) in {0, 1}
    logp = F.log_softmax(logits_p, dim=-1)
    pce = -(hot * logp).sum(-1)
    pce_mean = (pce * sample_ok).sum() / sample_ok.sum().clamp_min(1.0)

    within = (d2 * hot).sum() / hot.sum().clamp_min(1.0)
    aktif = n > 0
    if aktif.sum() >= 2:
        c_ort = (centers * aktif.float()[:, None]).sum(0, keepdim=True) / aktif.float().sum()
        between = ((centers - c_ort).square().mean(-1) * aktif.float()).sum() / aktif.float().sum()
    else:
        between = within.new_zeros(())
    return pce_mean, within, between, hot


class ProtoCELoss:
    """Eğitim-içi yardımcı kayıp. Değerlendirme ve çıkarımda tamamen kaldırılır (0 ek parametre)."""

    def __init__(self, model, tau=0.04):
        self.tau = float(tau)
        self.state = None

        def capture(layer, inputs, outputs):
            if torch.is_grad_enabled() and model.training:
                self.state = outputs[1]

        self.hook = model.b[0].lie.register_forward_hook(capture)

    def close(self):
        self.hook.remove()
        self.state = None

    def __call__(self, logits, tokens, answer_weight=0.15, proto_weight=0.5):
        state, self.state = self.state, None
        if state is None:
            raise RuntimeError("ProtoCELoss eğitim modunda forward öncesinde bağlanmalıdır.")
        nll = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten(), reduction="none")
        pce, within, between, hot = proto_ce_hesapla(state, tokens, tau=self.tau)
        final_ce = (nll * hot.sum(1)).sum() / hot.sum().clamp_min(1.0)
        loss = nll.mean() + answer_weight * final_ce + proto_weight * pce
        return loss, final_ce.detach(), pce.detach(), within.detach(), between.detach()


KOLLAR = {
    "v27_proto_015_05": (0.15, 0.5, 0.04),
    "v27_proto_000_05": (0.00, 0.5, 0.04),
    "v27_proto_050_05": (0.50, 0.5, 0.04),
}


def smoke_test(cihaz="xpu"):
    """ProtoCELoss sıfır-sızıntı ve cihaz (CPU/XPU) ileri+geri doğrulaması."""
    dev = torch.device(cihaz)
    torch.manual_seed(10)
    m = CinarV24Model(V=V_TEMIZ, d=64, n=2, h=4, T_max=128, hg=4, omurga="cinar", kapi_kipi="ikili", kapi_bias=-3.0).to(dev)
    aux = ProtoCELoss(m, tau=0.04)
    x_s3 = s3_yigini(2, random.Random(8), T=64, uz=8)
    x_dil = torch.randint(0, 64000, (1, 65))
    x = torch.cat([x_dil, x_s3], dim=0).to(dev)
    logits = m(x[:, :-1], adim_tohum=4)
    s = aux.state
    # 1) Gradyanın yalnızca '=' konumlarına aktığını doğrula:
    pce_s, _, _, _ = proto_ce_hesapla(s, x, tau=0.04)
    g_s = torch.autograd.grad(pce_s, s, retain_graph=True)[0]
    g_dis = float(g_s.cpu()[x[:, :-1].cpu() != ESIT].abs().max())
    assert g_dis == 0.0, f"'=' dışı gradyan sızıntısı: {g_dis}"
    # 2) Tam backward + finite kontrolü:
    loss, fce, pce, win, bet = aux(logits, x, answer_weight=0.15, proto_weight=0.5)
    loss.backward()
    g_lie = m.b[0].lie.proj.weight.grad
    assert g_lie is not None and torch.isfinite(g_lie).all() and float(g_lie.abs().max()) > 0.0
    aux.close()
    print(
        f"[Smoke {cihaz.upper()}] ProtoCELoss OK | '=' dışı grad={g_dis:.2e} | "
        f"loss={loss.item():.4f} fce={fce.item():.4f} pce={pce.item():.4f} "
        f"win={win.item():.5f} bet={bet.item():.5f} |max_g_lie|={float(g_lie.abs().max()):.4e}",
        flush=True,
    )


def s3_tam_dizi(hamleler):
    s = 0
    for el in hamleler:
        s = S3_CARP[s][el]
    x = [BAS] + [S3_GIR_OFSET + el for el in hamleler] + [ESIT]
    return x + [S3_CIK_OFSET + s, SON], (len(x) - 1, S3_CIK_OFSET + s)


def kos_v27(kol_ad, answer_weight, proto_weight, tau=0.04, adim=2000, tohum=0, cihaz="xpu", kaydet=True):
    dev = torch.device(cihaz)
    with np.load(r"E:\code\dusun\veri\dusun_veri.npz") as z:
        D, web, pb = z["egitim"], z["web"].astype(np.int64), z["bayt"].astype(np.int64)
    assert int(D.max()) < 64000 and int(web.max()) < 64000

    torch.manual_seed(tohum)
    rr = random.Random(tohum)
    T, B, GS = 256, 8, 2

    M = CinarV24Model(
        V=V_TEMIZ,
        d=256,
        n=4,
        h=4,
        T_max=512,
        hg=8,
        omurga="cinar",
        kapi_kipi="ikili",
        kapi_bias=-3.0,
        aci_olcek=1.0,
        durum_sifir=False,
    ).to(dev)

    # v24_adamw_ikilikapi ve v26 ile BİREBİR aynı optimizasyon kurulumu:
    gv = [
        p
        for n, p in M.named_parameters()
        if p.ndim == 2
        and "gom" not in n
        and not any(k in n for k in (".lie.", "durum_ek", "cik_kapi", "hipo_kapi"))
    ]
    gv_ids = {id(p) for p in gv}
    lie_p = [p for n, p in M.named_parameters() if id(p) not in gv_ids and ".lie.proj." in n]
    lie_ids = {id(p) for p in lie_p}
    ad_p = [p for p in M.parameters() if id(p) not in gv_ids and id(p) not in lie_ids]
    gruplar = [{"params": ad_p, "lr": 2e-3, "lr0": 2e-3}]
    if lie_p:
        gruplar.append({"params": lie_p, "lr": 2e-3, "lr0": 2e-3})
    opts = [Muon(gv, 0.015), torch.optim.AdamW(gruplar, betas=(0.9, 0.98), weight_decay=0.0)]
    opts[0].param_groups[0]["lr0"] = 0.015

    aux = ProtoCELoss(M, tau=tau)

    @torch.no_grad()
    def web_olc(n=160):
        X = torch.from_numpy(np.stack([web[i * T : i * T + T + 1] for i in range(n)]))
        nat, son_k = 0.0, None
        for x in X.split(16):
            x = x.to(dev)
            nat += F.cross_entropy(M(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten(), reduction="sum").item()
            if son_k is None:
                son_k = M.kapi_istatistik()
        return round(nat / math.log(2) / int(pb[X[:, 1:].numpy()].sum()), 4), son_k

    @torch.no_grad()
    def lam_tani():
        Xs = s3_yigini(8, random.Random(777), T=256, uz=8).to(dev)
        z = M.gom(Xs[:, :-1]) * 8.0
        nx0 = M.b[0].n_lie(z)
        lie0 = M.b[0].lie
        p = lie0.proj(nx0).view(Xs.shape[0], Xs.shape[1] - 1, lie0.hg, lie0.blok_kanal)
        lam0 = torch.sigmoid(p[..., 10]).mean(-1).cpu()
        inp = Xs[:, :-1].cpu()
        return {
            "bas": round(float(lam0[inp == BAS].mean()), 4),
            "hamle": round(float(lam0[(inp >= S3_GIR_OFSET) & (inp < S3_GIR_OFSET + 6)].mean()), 4),
            "esit": round(float(lam0[inp == ESIT].mean()), 4),
        }

    @torch.no_grad()
    def s3_olc(n, adet=120, seed_onek="v27_test_s3", kapi_rapor=False):
        r = random.Random(f"{seed_onek}_{n}")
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
        acc = round(100.0 * dogru / adet, 2)
        if not kapi_rapor:
            return acc
        return acc, {
            "s3_tum_cik_kapi": round(sum(k_tum_ck) / len(k_tum_ck), 4) if k_tum_ck else None,
            "s3_tum_hipo_kapi": round(sum(k_tum_hk) / len(k_tum_hk), 4) if k_tum_hk else None,
            "s3_esit_cik_kapi": round(sum(k_es_ck) / len(k_es_ck), 4) if k_es_ck else None,
            "s3_esit_hipo_kapi": round(sum(k_es_hk) / len(k_es_hk), 4) if k_es_hk else None,
        }

    @torch.no_grad()
    def s3_tam_olc(uz_liste=(1, 2, 3)):
        sonuc = {}
        for u in uz_liste:
            tumu = list(itertools.product(range(6), repeat=u))
            dogru = 0
            for b0 in range(0, len(tumu), 64):
                parca = tumu[b0 : b0 + 64]
                xs, hedefler = [], []
                for hm in parca:
                    x, (k, hid) = s3_tam_dizi(hm)
                    xs.append(x[:-1])
                    hedefler.append(hid)
                xt = torch.tensor(xs, dtype=torch.long, device=dev)
                tah = M(xt)[:, k].argmax(-1).cpu().tolist()
                dogru += sum(int(a == b) for a, b in zip(tah, hedefler))
            sonuc[u] = {"dogru": dogru, "toplam": len(tumu), "yuzde": round(100.0 * dogru / len(tumu), 2)}
        return sonuc

    @torch.no_grad()
    def s3_stres_olc():
        """1) Periyodik 256-hamle regresyon testi (6 tekli + 36 ikili + 216 üçlü periyot = 258 dizi),
        2) Önceki S3 sorusu + 48 Türkçe web dolgu tokenı + yeni 64-hamlelik S3 sorusu (120 dizi)."""
        # Periyodik 256:
        per_diziler = []
        for g in range(6):
            per_diziler.append([g] * 256)
        for a in range(6):
            for b in range(6):
                per_diziler.append(([a, b] * 128)[:256])
        for a in range(6):
            for b in range(6):
                for c in range(6):
                    per_diziler.append(([a, b, c] * 86)[:256])
        per_dogru = 0
        for b0 in range(0, len(per_diziler), 32):
            parca = per_diziler[b0 : b0 + 32]
            xs, hedefler = [], []
            for hm in parca:
                x, (k, hid) = s3_tam_dizi(hm)
                xs.append(x[:-1])
                hedefler.append(hid)
            xt = torch.tensor(xs, dtype=torch.long, device=dev)
            tah = M(xt)[:, k].argmax(-1).cpu().tolist()
            per_dogru += sum(int(a == b) for a, b in zip(tah, hedefler))

        # Önceki soru + Türkçe dolgu + 64 hamle:
        r_d = random.Random("v27_dolgu_64")
        dolgu_dogru = 0
        for i_d in range(120):
            x_once, _ = s3_dizi(r_d.randint(4, 16), r_d)
            tr_ofset = 5000 + i_d * 64
            dolgu = web[tr_ofset : tr_ofset + 48].tolist()
            x_yeni, (k_yeni, hid_yeni) = s3_dizi(64, r_d)
            tam = x_once + dolgu + x_yeni
            k_top = len(x_once) + len(dolgu) + k_yeni
            xt = torch.tensor([tam[:-1]], dtype=torch.long, device=dev)
            tah = int(M(xt)[0, k_top].argmax(-1).item())
            dolgu_dogru += int(tah == hid_yeni)

        return {
            "periyodik_256": {
                "dogru": per_dogru,
                "toplam": len(per_diziler),
                "yuzde": round(100.0 * per_dogru / len(per_diziler), 2),
            },
            "dolgu_turkce_64": {
                "dogru": dolgu_dogru,
                "toplam": 120,
                "yuzde": round(100.0 * dolgu_dogru / 120, 2),
            },
        }

    t0 = time.time()
    print(
        f"\n=== BAŞLIYOR: {kol_ad} (tohum={tohum}) | answer_w={answer_weight} proto_w={proto_weight} tau={tau} | bellek={M.durum_sayisi():,} ===",
        flush=True,
    )
    iz_ce, iz_pce, iz_win, iz_bet = [], [], [], []
    ara_kayit = []

    try:
        for i in range(adim):
            r = np.random.default_rng((tohum, i))
            X_dil = torch.from_numpy(
                np.stack([D[j : j + T + 1] for j in r.integers(0, len(D) - T - 1, B - GS)]).astype(np.int64)
            )
            X = torch.cat([X_dil, s3_yigini(GS, rr, T=T, uz=8)], dim=0).to(dev)
            carpan = min((i + 1) / 100.0, 1.0) * (1.0 if i < adim / 2 else max(0.02, 2.0 * (1.0 - i / adim)))
            for o in opts:
                for pg in o.param_groups:
                    pg["lr"] = pg["lr0"] * carpan

            logits = M(X[:, :-1], adim_tohum=(tohum * 99991 + i))
            loss, final_ce, pce, within, between = aux(
                logits, X, answer_weight=answer_weight, proto_weight=proto_weight
            )
            loss.backward()
            nn.utils.clip_grad_norm_(M.parameters(), 1.0)
            for o in opts:
                o.step()
                o.zero_grad(set_to_none=True)

            iz_ce.append(float(final_ce.item()))
            iz_pce.append(float(pce.item()))
            iz_win.append(float(within.item()))
            iz_bet.append(float(between.item()))

            if (i + 1) % 500 == 0:
                M.eval()
                b_ara, k_tr = web_olc(n=80)
                lm = lam_tani()
                s_ara = {u: s3_olc(u, adet=60, seed_onek="v27_dev_s3") for u in (1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64)}
                M.train()
                o_ce = round(sum(iz_ce[-100:]) / len(iz_ce[-100:]), 4)
                o_pce = round(sum(iz_pce[-100:]) / len(iz_pce[-100:]), 4)
                o_win = round(sum(iz_win[-100:]) / len(iz_win[-100:]), 5)
                o_bet = round(sum(iz_bet[-100:]) / len(iz_bet[-100:]), 5)
                ara_kayit.append(
                    {
                        "adim": i + 1,
                        "bpb_dev": b_ara,
                        "final_ce_100": o_ce,
                        "pce_100": o_pce,
                        "within_100": o_win,
                        "between_100": o_bet,
                        "lam": lm,
                        "s3_dev": s_ara,
                        "tr_kapi": (k_tr["cik_kapi_ort"], k_tr["hipo_kapi_ort"]),
                    }
                )
                kisa_s3 = {u: s_ara[u] for u in (4, 8, 16, 32, 64)}
                print(
                    f"  [{kol_ad} t{tohum} adım {i+1:4d}] BPB={b_ara} | ce={o_ce:.4f} pce={o_pce:.4f} "
                    f"win={o_win:.4f} bet={o_bet:.4f} | lam={lm} | S3_dev={kisa_s3} | "
                    f"TR_kapi=({k_tr['cik_kapi_ort']},{k_tr['hipo_kapi_ort']}) | {time.time()-t0:.0f}s",
                    flush=True,
                )
    finally:
        aux.close()

    M.eval()
    bpb_son, kapi_tr = web_olc(n=160)
    lm_son = lam_tani()
    s3_tam = s3_tam_olc((1, 2, 3))
    s3_test, kapi_s3 = {}, None
    for u in (1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64, 128, 256):
        if u == 16:
            s3_test[u], kapi_s3 = s3_olc(u, adet=120, seed_onek="v27_test_s3", kapi_rapor=True)
        else:
            s3_test[u] = s3_olc(u, adet=120, seed_onek="v27_test_s3")
    stres = s3_stres_olc()

    os.makedirs(os.path.join(CINAR_DIR, "kos"), exist_ok=True)
    os.makedirs(CIKTI_DIR, exist_ok=True)
    pt_yol = None
    if kaydet:
        pt_yol = os.path.join(CIKTI_DIR, f"{kol_ad}_t{tohum}.pt")
        torch.save(
            {
                "m": {k: v.cpu() for k, v in M.state_dict().items()},
                "ayar": {
                    "ad": kol_ad,
                    "omurga": "cinar",
                    "kapi_kipi": "ikili",
                    "muon_kipi": "yok",
                    "kapi_bias": -3.0,
                    "aci_olcek": 1.0,
                    "durum_sifir": False,
                    "answer_weight": answer_weight,
                    "proto_weight": proto_weight,
                    "tau": tau,
                    "tohum": tohum,
                    "V": V_TEMIZ,
                },
            },
            pt_yol,
        )

    rapor = {
        "ad": kol_ad,
        "answer_weight": answer_weight,
        "proto_weight": proto_weight,
        "tau": tau,
        "tohum": tohum,
        "V": V_TEMIZ,
        "bellek": M.durum_sayisi(),
        "bpb": bpb_son,
        "s3_test": s3_test,
        "s3_tam_1_3": s3_tam,
        "s3_stres": stres,
        "lam_son": lm_son,
        "kapi_turkce": kapi_tr,
        "kapi_s3_16": kapi_s3,
        "son_100_final_ce": round(sum(iz_ce[-100:]) / len(iz_ce[-100:]), 4),
        "son_100_pce": round(sum(iz_pce[-100:]) / len(iz_pce[-100:]), 4),
        "son_100_within": round(sum(iz_win[-100:]) / len(iz_win[-100:]), 5),
        "son_100_between": round(sum(iz_bet[-100:]) / len(iz_bet[-100:]), 5),
        "ara_kayit": ara_kayit,
        "pt_yol": pt_yol,
        "sure_sn": round(time.time() - t0, 1),
    }
    out_p = os.path.join(CINAR_DIR, "kos", f"{kol_ad}_t{tohum}.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(rapor, f, ensure_ascii=False, indent=2)
    print(
        f">>> BİTTİ {kol_ad} (t{tohum}): BPB={bpb_son} | ce={rapor['son_100_final_ce']} pce={rapor['son_100_pce']} "
        f"win={rapor['son_100_within']} bet={rapor['son_100_between']} | lam={lm_son}\n"
        f"    S3_tam(1..3)={ {k: v['yuzde'] for k, v in s3_tam.items()} }\n"
        f"    S3_test(1..8)={ {u: s3_test[u] for u in range(1, 9)} }\n"
        f"    S3_test(16..256)={ {u: s3_test[u] for u in (16, 32, 64, 128, 256)} }\n"
        f"    Stres={stres}\n"
        f"    Kapı TR={kapi_tr} | Kapı S3(16)={kapi_s3} | pt={pt_yol}",
        flush=True,
    )
    return rapor


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kollar", default="v27_proto_015_05,v27_proto_000_05")
    ap.add_argument("--tohumlar", default="0")
    ap.add_argument("--adim", type=int, default=2000)
    ap.add_argument("--cihaz", default="xpu")
    args = ap.parse_args()

    if args.cihaz == "xpu":
        torch.xpu.set_per_process_memory_fraction(0.55)

    smoke_test(args.cihaz)

    for kol in [k.strip() for k in args.kollar.split(",") if k.strip()]:
        aw, pw, tau = KOLLAR[kol]
        for th in [int(x) for x in args.tohumlar.split(",") if x.strip()]:
            kos_v27(kol, aw, pw, tau=tau, adim=args.adim, tohum=th, cihaz=args.cihaz, kaydet=True)
