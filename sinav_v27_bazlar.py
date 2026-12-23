"""ÇINAR-v2.7 Hakem Kontrol Deneyi: Aynı V=64064 + ProtoCE Altında Transformer & DeltaProduct Bazları.

Hakem sorusunu kesin yanıtlar:
  "ProtoCE tek başına herhangi bir mimariye (Transformer veya DeltaProduct) verilse o da
   1..256 hamlede %100 dış-değerleme yapar mı, yoksa SO(5) LieTarama gerçekten şart mı?"

4 kontrollü kol (V=64064, d=256, n=4, adim=2000, birebir aynı yığınlar ve test tohumları):
  1) v27_duz_kontrol : Tam-Dikkat Transformer (524.288 bellek), proto_w=0.0
  2) v27_duz_proto   : Tam-Dikkat Transformer (524.288 bellek), proto_w=0.5 (b[0] çıkışı RMS-ölçekli)
  3) v27_dp_kontrol  : DeltaProduct NH=2 Melez (39.936 bellek), proto_w=0.0
  4) v27_dp_proto    : DeltaProduct NH=2 Melez (39.936 bellek), proto_w=0.5 (b[0] çıkışı RMS-ölçekli)

Adil ölçekleme: SO(5) matrislerinin koordinat başı karesi 5/25 = 0.20 olduğundan,
Transformer/DeltaProduct b[0] çıkışı h da RMS = sqrt(0.20) olacak şekilde ölçeklenir;
böylece tau=0.04 tüm mimariler için tam aynı mesafe ölçeğinde çalışır.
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
from sinav_v27_proto import proto_ce_hesapla, s3_tam_dizi  # noqa: E402


class Blok0ProtoCELoss:
    """Genel mimari (Transformer / DeltaProduct) b[0] çıkışına bağlanan RMS-ölçekli ProtoCE."""

    def __init__(self, model, tau=0.04, kanca="blok"):
        """kanca='blok': b[0] blok çıkışı | kanca='durum': DeltaProduct ham durum okuması
        (b[0].o projeksiyonundan ÖNCEKİ q^T S okuması, residual/SwiGLU karışmadan)."""
        self.tau = float(tau)
        self.state = None
        self.scale = math.sqrt(0.20)

        def _kaydet(t):
            rms = t.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
            self.state = (t.float() / rms) * self.scale

        if kanca == "durum":
            def capture(layer, inputs):
                if torch.is_grad_enabled() and model.training:
                    _kaydet(inputs[0])
            self.hook = model.b[0].o.register_forward_pre_hook(capture)
        else:
            def capture(layer, inputs, outputs):
                if torch.is_grad_enabled() and model.training:
                    _kaydet(outputs[0] if isinstance(outputs, tuple) else outputs)
            self.hook = model.b[0].register_forward_hook(capture)

    def close(self):
        self.hook.remove()
        self.state = None

    def __call__(self, logits, tokens, proto_weight=0.5):
        state, self.state = self.state, None
        if state is None:
            raise RuntimeError("Blok0ProtoCELoss forward öncesinde bağlanmalıdır.")
        nll = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten(), reduction="none")
        pce, within, between, hot = proto_ce_hesapla(state, tokens, tau=self.tau)
        final_ce = (nll * hot.sum(1)).sum() / hot.sum().clamp_min(1.0)
        loss = nll.mean() + proto_weight * pce
        return loss, final_ce.detach(), pce.detach(), within.detach(), between.detach()


KOLLAR = {
    "v27_dp_proto_durum": ("melez_dp", 0.5),
    "v27_duz_proto_durum": ("duz", 0.5),
    "v27_dp_proto": ("melez_dp", 0.5),
    "v27_dp_kontrol": ("melez_dp", 0.0),
    "v27_duz_proto": ("duz", 0.5),
    "v27_duz_kontrol": ("duz", 0.0),
}


def kos_baz(kol_ad, omurga, proto_weight, adim=2000, tohum=0, cihaz="xpu", kaydet=True):
    dev = torch.device(cihaz)
    with np.load(r"E:\code\dusun\veri\dusun_veri.npz") as z:
        D, web, pb = z["egitim"], z["web"].astype(np.int64), z["bayt"].astype(np.int64)
    assert int(D.max()) < 64000 and int(web.max()) < 64000

    torch.manual_seed(tohum)
    rr = random.Random(tohum)
    T, B, GS = 256, 8, 2

    M = CinarV24Model(V=V_TEMIZ, d=256, n=4, h=4, T_max=512, hg=8, omurga=omurga, kapi_kipi="yok").to(dev)
    gv = [p for n, p in M.named_parameters() if p.ndim == 2 and "gom" not in n]
    gv_ids = {id(p) for p in gv}
    ad_p = [p for p in M.parameters() if id(p) not in gv_ids]
    opts = [Muon(gv, 0.015), torch.optim.AdamW(ad_p, lr=2e-3, betas=(0.9, 0.98), weight_decay=0.0)]
    opts[0].param_groups[0]["lr0"] = 0.015
    opts[1].param_groups[0]["lr0"] = 2e-3

    aux = Blok0ProtoCELoss(M, tau=0.04, kanca=("durum" if kol_ad.endswith("_durum") else "blok"))

    @torch.no_grad()
    def web_olc(n=160):
        X = torch.from_numpy(np.stack([web[i * T : i * T + T + 1] for i in range(n)]))
        nat = 0.0
        for x in X.split(16):
            x = x.to(dev)
            nat += F.cross_entropy(M(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten(), reduction="sum").item()
        return round(nat / math.log(2) / int(pb[X[:, 1:].numpy()].sum()), 4)

    @torch.no_grad()
    def s3_olc(n, adet=120, seed_onek="v27_test_s3"):
        r = random.Random(f"{seed_onek}_{n}")
        dogru = 0
        for _ in range(adet):
            x, (k, hedef_id) = s3_dizi(n, r)
            xt = torch.tensor([x[:-1]], dtype=torch.long, device=dev)
            dogru += int(int(M(xt)[0, k].argmax(-1).item()) == hedef_id)
        return round(100.0 * dogru / adet, 2)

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

    t0 = time.time()
    print(f"\n=== BAŞLIYOR: {kol_ad} (tohum={tohum}) | omurga={omurga} proto_w={proto_weight} | bellek={M.durum_sayisi():,} ===", flush=True)
    iz_ce, iz_pce, iz_win, iz_bet = [], [], [], []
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
            loss, fce, pce, win, bet = aux(logits, X, proto_weight=proto_weight)
            loss.backward()
            nn.utils.clip_grad_norm_(M.parameters(), 1.0)
            for o in opts:
                o.step()
                o.zero_grad(set_to_none=True)
            iz_ce.append(float(fce.item()))
            iz_pce.append(float(pce.item()))
            iz_win.append(float(win.item()))
            iz_bet.append(float(bet.item()))

            if (i + 1) % 500 == 0:
                M.eval()
                b_ara = web_olc(n=80)
                s_ara = {u: s3_olc(u, adet=60, seed_onek="v27_dev_s3") for u in (4, 8, 16, 32, 64)}
                M.train()
                print(
                    f"  [{kol_ad} t{tohum} adım {i+1:4d}] BPB={b_ara} | ce={sum(iz_ce[-100:])/100:.4f} "
                    f"pce={sum(iz_pce[-100:])/100:.4f} | S3_dev={s_ara} | {time.time()-t0:.0f}s",
                    flush=True,
                )
    finally:
        aux.close()

    M.eval()
    bpb_son = web_olc(n=160)
    s3_tam = s3_tam_olc((1, 2, 3))
    s3_test = {u: s3_olc(u, adet=120, seed_onek="v27_test_s3") for u in (1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64, 128, 256)}

    os.makedirs(os.path.join(CINAR_DIR, "kos"), exist_ok=True)
    os.makedirs(CIKTI_DIR, exist_ok=True)
    pt_yol = None
    if kaydet:
        pt_yol = os.path.join(CIKTI_DIR, f"{kol_ad}_t{tohum}.pt")
        torch.save(
            {"m": {k: v.cpu() for k, v in M.state_dict().items()},
             "ayar": {"ad": kol_ad, "omurga": omurga, "proto_weight": proto_weight, "tohum": tohum, "V": V_TEMIZ}},
            pt_yol,
        )

    rapor = {
        "ad": kol_ad,
        "omurga": omurga,
        "proto_weight": proto_weight,
        "tohum": tohum,
        "V": V_TEMIZ,
        "bellek": M.durum_sayisi(),
        "bpb": bpb_son,
        "s3_test": s3_test,
        "s3_tam_1_3": s3_tam,
        "son_100_final_ce": round(sum(iz_ce[-100:]) / 100, 4),
        "son_100_pce": round(sum(iz_pce[-100:]) / 100, 4),
        "pt_yol": pt_yol,
        "sure_sn": round(time.time() - t0, 1),
    }
    out_p = os.path.join(CINAR_DIR, "kos", f"{kol_ad}_t{tohum}.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(rapor, f, ensure_ascii=False, indent=2)
    print(
        f">>> BİTTİ {kol_ad} (t{tohum}): BPB={bpb_son} | ce={rapor['son_100_final_ce']} pce={rapor['son_100_pce']}\n"
        f"    S3_test(1..8)={ {u: s3_test[u] for u in range(1, 9)} }\n"
        f"    S3_test(16..256)={ {u: s3_test[u] for u in (16, 32, 64, 128, 256)} }",
        flush=True,
    )
    return rapor


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kollar", default="v27_dp_proto,v27_duz_proto,v27_dp_kontrol,v27_duz_kontrol")
    ap.add_argument("--tohumlar", default="0")
    ap.add_argument("--adim", type=int, default=2000)
    ap.add_argument("--cihaz", default="xpu")
    args = ap.parse_args()

    if args.cihaz == "xpu":
        torch.xpu.set_per_process_memory_fraction(0.55)

    for kol in [k.strip() for k in args.kollar.split(",") if k.strip()]:
        om, pw = KOLLAR[kol]
        for th in [int(x) for x in args.tohumlar.split(",") if x.strip()]:
            kos_baz(kol, om, pw, adim=args.adim, tohum=th, cihaz=args.cihaz, kaydet=True)
