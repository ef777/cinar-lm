"""Historical gate ablations. The shared backbone lives in s3_model.py."""
import argparse
import json
import math
import os
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from katmanlar import Muon
from s3_model import (CinarS3Model as CinarV24Model, CinarS3HafizaBlok as CinarV24HafizaBlok,
                      BAS, ESIT, SON, S3_CARP, S3_CIK_OFSET, S3_GIR_OFSET, V_TEMIZ,
                      s3_dizi, s3_yigini, test_esit_baslatma_ve_sifir_sizinti)

CINAR_DIR = os.path.dirname(os.path.abspath(__file__))
CIKTI_DIR = os.environ.get("CINAR_OUTPUT", os.path.join(CINAR_DIR, "checkpoints"))


def kos_tek(kol_ad, omurga, kapi_kipi, muon_kipi, kapi_bias=-3.0, aci_olcek=1.0, durum_sifir=False, lie_lr=2e-3, adim=2000, tohum=0, cihaz="xpu", kaydet=True):
    dev = torch.device(cihaz)
    with np.load(os.environ.get("CINAR_DATA", os.path.join(CINAR_DIR, "data", "dusun_veri.npz"))) as z:
        D, web, pb = z["egitim"], z["web"].astype(np.int64), z["bayt"].astype(np.int64)
    assert int(D.max()) < 64000 and int(web.max()) < 64000, "Türkçe veride >=64000 token bulundu!"
    torch.manual_seed(tohum)
    rr = random.Random(tohum)
    T, B, GS = 256, 8, 2
    M = CinarV24Model(V=V_TEMIZ, d=256, n=4, h=4, T_max=512, hg=8, omurga=omurga, kapi_kipi=kapi_kipi, kapi_bias=kapi_bias, aci_olcek=aci_olcek, durum_sifir=durum_sifir).to(dev)

    if muon_kipi == "yok":
        gv = [p for n, p in M.named_parameters() if p.ndim == 2 and "gom" not in n
              and not any(k in n for k in (".lie.", "durum_ek", "cik_kapi", "hipo_kapi"))]
    elif muon_kipi == "proj":
        gv = [p for n, p in M.named_parameters() if p.ndim == 2 and "gom" not in n
              and not any(k in n for k in ("lie.cik", "durum_ek", "cik_kapi", "hipo_kapi"))]
    elif muon_kipi == "hepsi":
        gv = [p for n, p in M.named_parameters() if p.ndim == 2 and "gom" not in n]
    else:
        raise ValueError(muon_kipi)
    gv_ids = {id(p) for p in gv}
    lie_p = [p for n, p in M.named_parameters() if id(p) not in gv_ids and ".lie.proj." in n]
    lie_ids = {id(p) for p in lie_p}
    ad_p = [p for p in M.parameters() if id(p) not in gv_ids and id(p) not in lie_ids]
    gruplar = [{"params": ad_p, "lr": 2e-3, "lr0": 2e-3}]
    if lie_p:
        gruplar.append({"params": lie_p, "lr": lie_lr, "lr0": lie_lr})
    opts = [Muon(gv, 0.015), torch.optim.AdamW(gruplar, betas=(0.9, 0.98), weight_decay=0.0)]
    opts[0].param_groups[0]["lr0"] = 0.015

    @torch.no_grad()
    def web_olc(n=160):
        X = torch.from_numpy(np.stack([web[i * T:i * T + T + 1] for i in range(n)]))
        nat, son_k = 0.0, None
        for x in X.split(16):
            x = x.to(dev)
            nat += F.cross_entropy(M(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten(), reduction="sum").item()
            if son_k is None:
                son_k = M.kapi_istatistik()
        return round(nat / math.log(2) / int(pb[X[:, 1:].numpy()].sum()), 4), son_k

    @torch.no_grad()
    def s3_olc(n, adet=120, kapi_rapor=False):
        r = random.Random(f"v24_s3_{n}")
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
        acc = round(100.0 * dogru / adet, 1)
        if not kapi_rapor:
            return acc
        return acc, {
            "s3_tum_cik_kapi": round(sum(k_tum_ck) / len(k_tum_ck), 4) if k_tum_ck else None,
            "s3_tum_hipo_kapi": round(sum(k_tum_hk) / len(k_tum_hk), 4) if k_tum_hk else None,
            "s3_esit_cik_kapi": round(sum(k_es_ck) / len(k_es_ck), 4) if k_es_ck else None,
            "s3_esit_hipo_kapi": round(sum(k_es_hk) / len(k_es_hk), 4) if k_es_hk else None,
        }

    t0 = time.time()
    print(f"\n=== BAŞLIYOR: {kol_ad} (tohum={tohum}) | omurga={omurga} kapi={kapi_kipi} muon={muon_kipi} | bellek={M.durum_sayisi():,} ===", flush=True)
    for i in range(adim):
        r = np.random.default_rng((tohum, i))
        X_dil = torch.from_numpy(np.stack([D[j:j + T + 1] for j in r.integers(0, len(D) - T - 1, B - GS)]).astype(np.int64))
        X = torch.cat([X_dil, s3_yigini(GS, rr, T=T, uz=8)], dim=0).to(dev)
        carpan = min((i + 1) / 100.0, 1.0) * (1.0 if i < adim / 2 else max(0.02, 2.0 * (1.0 - i / adim)))
        for o in opts:
            for pg in o.param_groups:
                pg["lr"] = pg["lr0"] * carpan
        F.cross_entropy(M(X[:, :-1], adim_tohum=(tohum * 99991 + i)).flatten(0, 1), X[:, 1:].flatten()).backward()
        nn.utils.clip_grad_norm_(M.parameters(), 1.0)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        if (i + 1) % 500 == 0:
            M.eval()
            b_ara, k_tr = web_olc(n=80)
            s_ara = {u: s3_olc(u, adet=60) for u in (8, 16, 32, 64)}
            M.train()
            print(f"  [{kol_ad} t{tohum} adım {i+1:4d}] BPB={b_ara} | S3={s_ara} | TR_kapi=({k_tr['cik_kapi_ort']},{k_tr['hipo_kapi_ort']}) | {time.time()-t0:.0f}s", flush=True)

    M.eval()
    bpb_son, kapi_tr = web_olc(n=160)
    s3_son, kapi_s3 = {}, None
    for u in (8, 16, 32, 64, 128, 256):
        if u == 16:
            s3_son[u], kapi_s3 = s3_olc(u, adet=120, kapi_rapor=True)
        else:
            s3_son[u] = s3_olc(u, adet=120)

    os.makedirs(os.path.join(CINAR_DIR, "kos"), exist_ok=True)
    os.makedirs(CIKTI_DIR, exist_ok=True)
    pt_yol = None
    if kaydet:
        pt_yol = os.path.join(CIKTI_DIR, f"{kol_ad}_t{tohum}.pt")
        torch.save({
            "m": {k: v.cpu() for k, v in M.state_dict().items()},
            "ayar": {"ad": kol_ad, "omurga": omurga, "kapi_kipi": kapi_kipi, "muon_kipi": muon_kipi, "tohum": tohum, "V": V_TEMIZ}
        }, pt_yol)

    rapor = {
        "ad": kol_ad,
        "omurga": omurga,
        "kapi_kipi": kapi_kipi,
        "muon_kipi": muon_kipi,
        "tohum": tohum,
        "V": V_TEMIZ,
        "bellek": M.durum_sayisi(),
        "bpb": bpb_son,
        "s3": s3_son,
        "kapi_turkce": kapi_tr,
        "kapi_s3_16": kapi_s3,
        "pt_yol": pt_yol,
        "sure_sn": round(time.time() - t0, 1),
    }
    out_p = os.path.join(CINAR_DIR, "kos", f"{kol_ad}_t{tohum}.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(rapor, f, ensure_ascii=False, indent=2)
    print(f">>> BİTTİ {kol_ad} (t{tohum}): BPB={bpb_son} | S3={s3_son} | pt={pt_yol}", flush=True)
    print(f"    Kapı Türkçe: {kapi_tr} | Kapı S3(16): {kapi_s3}", flush=True)
    return rapor


KOLLAR = {
    "v24_adamw_ikilikapi": ("cinar", "ikili", "yok", -3.0, 1.0, False, 2e-3),
    "v24_adamw_ikilikapi_b15": ("cinar", "ikili", "yok", -1.5, 1.0, False, 2e-3),
    "v24_adamw_tekkapi": ("cinar", "tek", "yok", -3.0, 1.0, False, 2e-3),
    "v24_adamw_kapisiz": ("cinar", "yok", "yok", -3.0, 1.0, False, 2e-3),
    "v25_ikilikapi_pi": ("cinar", "ikili", "yok", -1.5, math.pi, True, 6e-3),
    "v25_tekkapi_pi": ("cinar", "tek", "yok", -3.0, math.pi, True, 6e-3),
    "v24_duz": ("duz", "yok", "hepsi", -3.0, 1.0, False, 2e-3),
    "v24_melez_dp": ("melez_dp", "yok", "hepsi", -3.0, 1.0, False, 2e-3),
}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kollar", required=True, help="Virgüllü kol listesi: " + ",".join(KOLLAR))
    ap.add_argument("--tohumlar", default="0", help="Virgüllü tohumlar, örn: 0,1,2")
    ap.add_argument("--cihaz", default="xpu")
    args = ap.parse_args()

    test_esit_baslatma_ve_sifir_sizinti()
    if args.cihaz == "xpu":
        torch.xpu.set_per_process_memory_fraction(0.55)

    for kol in [k.strip() for k in args.kollar.split(",") if k.strip()]:
        om, kk, mk, kb, ao, ds, llr = KOLLAR[kol]
        for th in [int(x) for x in args.tohumlar.split(",") if x.strip()]:
            kos_tek(kol, om, kk, mk, kapi_bias=kb, aci_olcek=ao, durum_sifir=ds, lie_lr=llr, tohum=th, cihaz=args.cihaz, kaydet=True)
