"""ÇINAR-v2.6 Kontrollü Tutarlılık Kaybı Deneyi (Ek Modülsüz, Ana Mimari).

Codex'in `s3_destek/GEMINI_ICIN.md` ve `s3_destek/yardimci_kayip.py` önerisini
özgün `sinav_v24_kesin.py` dosyasını hiç değiştirmeden, birebir eşit koşullarda
(aynı V=64064 sözlük, aynı başlatma/RNG, aynı yığınlar, aynı ikili kapı -3.0,
açı çarpanı=1.0, tüm Lie AdamW) 3 eşli kol olarak sınar:

  1) v26_kontrol_0_0   : answer_weight=0.00, center_weight=0.0
  2) v26_cevap_015_0   : answer_weight=0.15, center_weight=0.0
  3) v26_tutarli_015_1 : answer_weight=0.15, center_weight=1.0

Değerlendirme kuralları:
  - Geliştirme (ara 500 adımlar) ve son test için ayrı dizi tohumları.
  - 1..8 hamlenin her biri tek tek + 16, 32, 64, 128, 256 dış-değerleme.
  - 1, 2, 3 hamlede tam tarama (6 + 36 + 216 = 258 olasılık) ayrı raporlanır.
  - Türkçe ve S3 (tüm dizi + '=' konumu) kapı açıklıkları ayrı raporlanır.
  - Ayrı JSON (`kos/v26_<kol>_t<tohum>.json`) ve ağırlık (`E:/cinar_cikti/v26_<kol>_t<tohum>.pt`).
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
from s3_destek.yardimci_kayip import FinalStateLoss  # noqa: E402


KOLLAR = {
    "v26_kontrol_0_0": (0.0, 0.0),
    "v26_cevap_015_0": (0.15, 0.0),
    "v26_tutarli_015_1": (0.15, 1.0),
}


def smoke_test_xpu(cihaz="xpu"):
    """FinalStateLoss ileri+geri geçişini seçili cihazda (CPU/XPU) hızlıca doğrular."""
    dev = torch.device(cihaz)
    torch.manual_seed(10)
    m = CinarV24Model(V=V_TEMIZ, d=64, n=2, h=4, T_max=128, hg=4, omurga="cinar", kapi_kipi="ikili", kapi_bias=-3.0).to(dev)
    aux = FinalStateLoss(m)
    x_s3 = s3_yigini(2, random.Random(8), T=64, uz=8)
    x_dil = torch.randint(0, 64000, (1, 65))
    x = torch.cat([x_dil, x_s3], dim=0).to(dev)
    logits = m(x[:, :-1], adim_tohum=4)
    loss, fce, spr = aux(logits, x, 0.6, answer_weight=0.15, center_weight=1.0)
    loss.backward()
    g_lie = m.b[0].lie.proj.weight.grad
    assert g_lie is not None and torch.isfinite(g_lie).all() and float(g_lie.abs().max()) > 0.0
    aux.close()
    print(
        f"[Smoke {cihaz.upper()}] FinalStateLoss OK | loss={loss.item():.4f} "
        f"final_ce={fce.item():.4f} spread={spr.item():.5f} |max_g_lie|={float(g_lie.abs().max()):.4e}",
        flush=True,
    )


def s3_tam_dizi(hamleler):
    s = 0
    for el in hamleler:
        s = S3_CARP[s][el]
    x = [BAS] + [S3_GIR_OFSET + el for el in hamleler] + [ESIT]
    return x + [S3_CIK_OFSET + s, SON], (len(x) - 1, S3_CIK_OFSET + s)


def kos_v26(kol_ad, answer_weight, center_weight, adim=2000, tohum=0, cihaz="xpu", kaydet=True):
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

    # v24_adamw_ikilikapi ile BİREBİR aynı optimizasyon ayrımı:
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

    aux = FinalStateLoss(M)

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
    def s3_olc(n, adet=120, seed_onek="v26_test_s3", kapi_rapor=False):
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
            # Toplu (batch) değerlendirme: tüm diziler aynı uzunlukta (u+3)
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

    t0 = time.time()
    print(
        f"\n=== BAŞLIYOR: {kol_ad} (tohum={tohum}) | answer_w={answer_weight} center_w={center_weight} | bellek={M.durum_sayisi():,} ===",
        flush=True,
    )
    iz_ce, iz_spr = [], []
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
            loss, final_ce, spread = aux(
                logits, X, i / adim, answer_weight=answer_weight, center_weight=center_weight
            )
            loss.backward()
            nn.utils.clip_grad_norm_(M.parameters(), 1.0)
            for o in opts:
                o.step()
                o.zero_grad(set_to_none=True)

            iz_ce.append(float(final_ce.item()))
            iz_spr.append(float(spread.item()))

            if (i + 1) % 500 == 0:
                M.eval()
                b_ara, k_tr = web_olc(n=80)
                s_ara = {u: s3_olc(u, adet=60, seed_onek="v26_dev_s3") for u in (1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64)}
                M.train()
                ort_ce = round(sum(iz_ce[-100:]) / len(iz_ce[-100:]), 4)
                ort_spr = round(sum(iz_spr[-100:]) / len(iz_spr[-100:]), 5)
                ara_kayit.append(
                    {
                        "adim": i + 1,
                        "bpb_dev": b_ara,
                        "final_ce_100": ort_ce,
                        "spread_100": ort_spr,
                        "s3_dev": s_ara,
                        "tr_kapi": (k_tr["cik_kapi_ort"], k_tr["hipo_kapi_ort"]),
                    }
                )
                kisa_s3 = {u: s_ara[u] for u in (3, 4, 5, 8, 16, 32, 64)}
                print(
                    f"  [{kol_ad} t{tohum} adım {i+1:4d}] BPB={b_ara} | ce={ort_ce:.4f} spr={ort_spr:.5f} "
                    f"| S3_dev={kisa_s3} | TR_kapi=({k_tr['cik_kapi_ort']},{k_tr['hipo_kapi_ort']}) | {time.time()-t0:.0f}s",
                    flush=True,
                )
    finally:
        aux.close()

    M.eval()
    bpb_son, kapi_tr = web_olc(n=160)
    s3_tam = s3_tam_olc((1, 2, 3))
    s3_test, kapi_s3 = {}, None
    for u in (1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64, 128, 256):
        if u == 16:
            s3_test[u], kapi_s3 = s3_olc(u, adet=120, seed_onek="v26_test_s3", kapi_rapor=True)
        else:
            s3_test[u] = s3_olc(u, adet=120, seed_onek="v26_test_s3")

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
                    "center_weight": center_weight,
                    "tohum": tohum,
                    "V": V_TEMIZ,
                },
            },
            pt_yol,
        )

    rapor = {
        "ad": kol_ad,
        "answer_weight": answer_weight,
        "center_weight": center_weight,
        "tohum": tohum,
        "V": V_TEMIZ,
        "bellek": M.durum_sayisi(),
        "bpb": bpb_son,
        "s3_test": s3_test,
        "s3_tam_1_3": s3_tam,
        "kapi_turkce": kapi_tr,
        "kapi_s3_16": kapi_s3,
        "son_100_final_ce": round(sum(iz_ce[-100:]) / len(iz_ce[-100:]), 4),
        "son_100_spread": round(sum(iz_spr[-100:]) / len(iz_spr[-100:]), 5),
        "ara_kayit": ara_kayit,
        "pt_yol": pt_yol,
        "sure_sn": round(time.time() - t0, 1),
    }
    out_p = os.path.join(CINAR_DIR, "kos", f"{kol_ad}_t{tohum}.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(rapor, f, ensure_ascii=False, indent=2)
    print(
        f">>> BİTTİ {kol_ad} (t{tohum}): BPB={bpb_son} | son_ce={rapor['son_100_final_ce']} son_spr={rapor['son_100_spread']}\n"
        f"    S3_tam(1..3)={ {k: v['yuzde'] for k, v in s3_tam.items()} }\n"
        f"    S3_test(1..8)={ {u: s3_test[u] for u in range(1, 9)} }\n"
        f"    S3_test(16..256)={ {u: s3_test[u] for u in (16, 32, 64, 128, 256)} }\n"
        f"    Kapı TR={kapi_tr} | Kapı S3(16)={kapi_s3} | pt={pt_yol}",
        flush=True,
    )
    return rapor


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kollar", default="v26_kontrol_0_0,v26_cevap_015_0,v26_tutarli_015_1")
    ap.add_argument("--tohumlar", default="0")
    ap.add_argument("--adim", type=int, default=2000)
    ap.add_argument("--cihaz", default="xpu")
    args = ap.parse_args()

    if args.cihaz == "xpu":
        torch.xpu.set_per_process_memory_fraction(0.55)

    smoke_test_xpu(args.cihaz)

    for kol in [k.strip() for k in args.kollar.split(",") if k.strip()]:
        aw, cw = KOLLAR[kol]
        for th in [int(x) for x in args.tohumlar.split(",") if x.strip()]:
            kos_v26(kol, aw, cw, adim=args.adim, tohum=th, cihaz=args.cihaz, kaydet=True)
