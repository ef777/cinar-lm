"""ÇINAR — Milestone D: Etiketsiz / Öz-Denetimli ProtoCE (SSL-ProtoCE).

Bilimsel soru:
v2.7'deki ProtoCE ara adım etiketi istemese ve çıkarımda 0 ek parametre/adaptör bıraksa da,
eğitimde `=` (64001) konumunu ve 6 sınıf etiketini (64010..64015) biliyordu.
Peki TÜM görev işaretçilerini (`equal=64001`), TÜM sınıf listesini (`first_label`, `num_classes`)
ve TÜM görev bilgisini TAMAMEN SİLERSEK ne olur?

İki tamamen kör, %100 görev-bağımsız öz-denetimli (SSL) mekanizma denenir:
  D1 · `ssl_nexttok` (Kör Sonraki-Token Eşdeğerlik LOO ProtoCE):
       Yığındaki TÜM (B*T = 2.048) konumlara (Türkçe metin + herhangi dizi, hiçbir ayrım olmadan!)
       yalnız standart sonraki-token kimliğine (tokens[b, t+1]) bakılır. Aynı yığında en az 2 kez
       geçen TÜM ham token kimlikleri aktif sınıf sayılır ve sınıf-dengeli (her benzersiz token türüne
       eşit ağırlıklı) Leave-One-Out Öklidyen ProtoCE uygulanır.
       -> Görev işareti YOK, '=' maskesi YOK, sınıf listesi YOK, çıkarım adaptörü YOK!

  D2 · `ssl_nexttok_saf_tr` (Saf Doğal Türkçe Dil Modelinde Kör SSL-ProtoCE):
       Hiç S3 verisi olmadan yalnız 64K doğal Türkçe metinde `ssl_nexttok` vs kontrol kıyaslaması
       (doğal Türkçe BPB ve b[0].lie temsili üzerine etkisi).

  D3 · `ssl_nexttok_tau08` (Yumuşak sıcaklık tau=0.08 + proto_w=0.5 ablasyonu):
       ~200 aktif Türkçe + sembolik token sınıfında sıcaklık duyarlılığı kontrolü.

Karşılaştırma referansları (aynı V=64.064, 2.000 adım, eğitim <=8 hamle):
  - Kontrol (ProtoCE yok, v26):   256h = %11.7, TR BPB = 1.7970
  - Gözetimli ProtoCE (v27):      256h = %100.0, TR BPB = 1.8028
"""
import argparse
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
    BAS, ESIT, SON, S3_CIK_OFSET, S3_GIR_OFSET, V_TEMIZ,
    CinarV24Model, s3_yigini,
)
from sinav_v27_proto import s3_tam_dizi  # noqa: E402


def ssl_nexttok_proto_ce(states, tokens, tau=0.04, max_k=256, min_cnt=2, max_cnt=48, pos_mask=None):
    """Tamamen KÖR sonraki-token eşdeğerlik Leave-One-Out ProtoCE.

    - Hiçbir özel token kimliği (`=`, `BAS`, `S3_CIK_OFSET` vb.) KULLANMAZ!
    - İsteğe bağlı öz-denetimli `pos_mask` (ör. modelin kendi kestirim entropisi H_t < 1.85)
      verilirse yalnız düşük-entropili (deterministik) konumlar üzerinde çalışır;
      yüksek entropili doğal metin gürültüsünü görev işareti olmadan kendiliğinden eler.
    """
    h = states.float().flatten(0, 1)                                 # (M, D)
    y_flat = tokens[:, 1:].reshape(-1)                               # (M,)
    M, D = h.shape

    if pos_mask is not None:
        pm = pos_mask.reshape(-1).float()                            # (M,) in {0, 1}
        y_cpu = y_flat.detach().cpu()
        pm_cpu = pm.detach().cpu() > 0.5
        y_sel = y_cpu[pm_cpu]
        if y_sel.numel() < 4:
            z0 = h.sum() * 0.0
            return z0, z0, z0, 0
        uniq, counts = torch.unique(y_sel, return_counts=True)
    else:
        pm = None
        y_cpu = y_flat.detach().cpu()
        uniq, counts = torch.unique(y_cpu, return_counts=True)

    ok_mask = (counts >= min_cnt) & (counts <= max_cnt)
    ok_ids = uniq[ok_mask]
    ok_cnts = counts[ok_mask]
    if ok_ids.numel() < 2:
        ok_mask = counts >= min_cnt
        ok_ids = uniq[ok_mask]
        ok_cnts = counts[ok_mask]
    if ok_ids.numel() < 2:
        z0 = h.sum() * 0.0
        return z0, z0, z0, 0

    if ok_ids.numel() > max_k:
        order = torch.argsort(ok_cnts, descending=True)[:max_k]
        ok_ids = ok_ids[order]

    ok_ids_dev = ok_ids.to(h.device)                                 # (K,)
    K = ok_ids_dev.numel()

    hot = (y_flat[:, None] == ok_ids_dev[None, :]).float()           # (M, K)
    if pm is not None:
        hot = hot * pm[:, None]
    n = hot.sum(0)                                                   # (K,)
    centers = (hot.T @ h) / n.clamp_min(1.0)[:, None]                # (K, D)

    h2 = h.square().mean(-1, keepdim=True)                           # (M, 1)
    c2 = centers.square().mean(-1).unsqueeze(0)                      # (1, K)
    d2 = (h2 + c2 - 2.0 * (h @ centers.T) / D).clamp_min(0.0)        # (M, K)

    loo_scale = (n / (n - 1.0).clamp_min(1.0)).square().unsqueeze(0)
    d2_loo = d2 * (1.0 + hot * (loo_scale - 1.0))

    valid_cls = (n >= 2).float().unsqueeze(0)                        # (1, K)
    logits_p = (-d2_loo / tau) * valid_cls + (1.0 - valid_cls) * (-1e4)
    logp = F.log_softmax(logits_p, dim=-1)                           # (M, K)
    pce_pos = -(hot * logp).sum(-1)                                  # (M,)

    cls_loss = (hot * pce_pos[:, None]).sum(0) / n.clamp_min(1.0)    # (K,)
    n_valid = valid_cls.sum().clamp_min(1.0)
    pce_mean = (cls_loss * valid_cls.squeeze(0)).sum() / n_valid

    cls_within = (hot * d2).sum(0) / n.clamp_min(1.0)
    within = (cls_within * valid_cls.squeeze(0)).sum() / n_valid

    c_ort = (centers * valid_cls.squeeze(0)[:, None]).sum(0, keepdim=True) / n_valid
    between = ((centers - c_ort).square().mean(-1) * valid_cls.squeeze(0)).sum() / n_valid
    return pce_mean, within, between, int(K)


def olc_v27_tarzi(M, web, pb, dev):
    M.eval()
    with torch.no_grad():
        # 1) Türkçe web BPB (40.960 hedef, v2.7 ile birebir)
        nt_sum, n_bayt = 0.0, 0
        B_ev, T_ev = 8, 256
        for i in range(0, min(len(web) - T_ev - 1, B_ev * T_ev * 20), B_ev * T_ev):
            xs = [web[i + j * T_ev:i + (j + 1) * T_ev + 1] for j in range(B_ev)]
            xb = torch.tensor(np.stack(xs), dtype=torch.long, device=dev)
            lg = M(xb[:, :-1])
            nll = F.cross_entropy(lg.flatten(0, 1), xb[:, 1:].flatten(), reduction="sum")
            nt_sum += float(nll.item())
            n_bayt += int(pb[xb[:, 1:].cpu().numpy()].sum())
        tr_bpb = (nt_sum / max(1, n_bayt)) / math.log(2.0)

        # 2) S3 1..256 hamle dış-değerleme (120 örnek/uzunluk, tüm 64.064 token argmax)
        s3_res = {}
        for uz in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
            rg = random.Random(9000 + uz)
            dogru = 0
            n_ornek = 120
            parca = 24
            diziler, konumlar, hedefler = [], [], []
            for _ in range(n_ornek):
                hamleler = [rg.randrange(6) for _ in range(uz)]
                seq, (k_pos, h_tok) = s3_tam_dizi(hamleler)
                diziler.append(seq[:-1])
                konumlar.append(k_pos)
                hedefler.append(h_tok)
            for p0 in range(0, n_ornek, parca):
                xb = torch.tensor(diziler[p0:p0 + parca], dtype=torch.long, device=dev)
                lg = M(xb).cpu()
                for j in range(len(xb)):
                    if int(lg[j, konumlar[p0 + j]].argmax()) == hedefler[p0 + j]:
                        dogru += 1
            s3_res[str(uz)] = round(dogru / n_ornek, 4)

        # 3) Türkçe dolgu + 64 hamle sıfırlama testi (120 örnek)
        rg = random.Random(77777)
        dolgu_dogru = 0
        for i in range(120):
            s0 = (i * 197) % (len(web) - 96)
            dolgu = web[s0:s0 + 96].tolist()
            hamleler = [rg.randrange(6) for _ in range(64)]
            seq, (k_pos, h_tok) = s3_tam_dizi(hamleler)
            tam = dolgu + seq[:-1]
            xb = torch.tensor([tam], dtype=torch.long, device=dev)
            lg = M(xb).cpu()
            if int(lg[0, len(dolgu) + k_pos].argmax()) == h_tok:
                dolgu_dogru += 1
    M.train()
    return round(tr_bpb, 4), s3_res, dolgu_dogru


def kos_ssl(kol_ad, proto_w=0.5, tau=0.04, max_cnt=48, saf_turkce=False, ent_esik=None, ent_alt=0.02, adim=2000, tohum=0, cihaz="xpu", kaydet=True):
    dev = torch.device(cihaz)
    with np.load(r"E:\code\dusun\veri\dusun_veri.npz") as z:
        D, web, pb = z["egitim"], z["web"].astype(np.int64), z["bayt"].astype(np.int64)

    torch.manual_seed(tohum)
    rr = random.Random(tohum)
    M = CinarV24Model(
        V=V_TEMIZ, d=256, n=4, h=4, T_max=280, hg=8,
        omurga="cinar", kapi_kipi="ikili", kapi_bias=-3.0, aci_olcek=1.0, durum_sifir=False,
    ).to(dev)

    # Lie + gom AdamW(2e-3), 2B gövde Muon(0.015) — v2.7 ile birebir!
    gv = [p for nm, p in M.named_parameters() if p.ndim == 2 and "gom" not in nm and ".lie." not in nm and "durum_ek" not in nm]
    gv_ids = {id(p) for p in gv}
    ad_p = [p for p in M.parameters() if id(p) not in gv_ids]
    opts = [Muon(gv, 0.015), torch.optim.AdamW(ad_p, lr=2e-3, betas=(0.9, 0.98), weight_decay=0.0)]
    opts[0].param_groups[0]["lr0"] = 0.015
    opts[1].param_groups[0]["lr0"] = 2e-3

    state_box = [None]
    def cap(mod, inp, out):
        if torch.is_grad_enabled() and M.training:
            state_box[0] = out[1]
    hook = M.b[0].lie.register_forward_hook(cap)

    t0 = time.time()
    gecmis = []
    B_dil = 8 if saf_turkce else 6
    T = 256
    print(f"\n=== SSL-ProtoCE ({kol_ad}) | proto_w={proto_w} tau={tau} max_cnt={max_cnt} saf_tr={saf_turkce} adim={adim} t={tohum} ===", flush=True)

    for st in range(1, adim + 1):
        lr_s = min(1.0, st / 150.0) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * st / adim)))
        for o in opts:
            o.param_groups[0]["lr"] = o.param_groups[0]["lr0"] * lr_s
            o.zero_grad(set_to_none=True)

        # Veri yığını: 6 Türkçe satır + 2 S3 satır (veya saf_turkce=True ise 8 Türkçe satır)
        starts = [rr.randrange(0, len(D) - T - 2) for _ in range(B_dil)]
        x_dil = torch.tensor(np.stack([D[s:s + T + 1].astype(np.int64) for s in starts]), dtype=torch.long)
        if saf_turkce:
            xb = x_dil.to(dev)
        else:
            x_s3 = s3_yigini(2, rr, T=T, uz=8)
            xb = torch.cat([x_dil, x_s3], dim=0).to(dev)

        state_box[0] = None
        lg = M(xb[:, :-1], adim_tohum=st + tohum * 100000)
        nll = F.cross_entropy(lg.flatten(0, 1), xb[:, 1:].flatten())

        if proto_w > 0.0:
            pm = None
            if ent_esik is not None:
                # 100% öz-denetimli entropi kapısı (görev işareti YOK, yalnız modelin kendi kestirim belirsizliği!):
                with torch.no_grad():
                    lp = F.log_softmax(lg.detach().float(), dim=-1)
                    ent = -(lp.exp() * lp).sum(-1)                   # (B, T)
                    pm = (ent < ent_esik) if ent_alt <= 0.0 else ((ent < ent_esik) & (ent > ent_alt))
            pce, win, bet, k_akt = ssl_nexttok_proto_ce(state_box[0], xb, tau=tau, max_cnt=max_cnt, pos_mask=pm)
            loss = nll + proto_w * pce
        else:
            with torch.no_grad():
                pce, win, bet, k_akt = ssl_nexttok_proto_ce(state_box[0], xb, tau=tau, max_cnt=max_cnt)
            loss = nll

        loss.backward()
        torch.nn.utils.clip_grad_norm_(M.parameters(), 1.0)
        for o in opts:
            o.step()

        if st % 500 == 0 or st == adim:
            tr_bpb, s3_res, dolgu = olc_v27_tarzi(M, web, pb, dev)
            rec = {
                "adim": st, "sn": round(time.time() - t0, 1),
                "nll": round(float(nll.item()), 4), "pce": round(float(pce.item()), 4),
                "within": round(float(win.item()), 5), "between": round(float(bet.item()), 5),
                "k_aktif": k_akt, "tr_bpb": tr_bpb, "s3": s3_res, "dolgu_64h": dolgu,
            }
            gecmis.append(rec)
            print(
                f"  st={st:4d} ({rec['sn']:5.1f}s) TR_BPB={tr_bpb:.4f} pce={rec['pce']:.3f}(K={k_akt}) "
                f"bet={rec['between']:.4f} | S3 8h={s3_res['8']*100:5.1f}% 16h={s3_res['16']*100:5.1f}% "
                f"64h={s3_res['64']*100:5.1f}% 256h={s3_res['256']*100:5.1f}% | dolgu={dolgu}/120",
                flush=True,
            )

    hook.remove()
    son = gecmis[-1]
    ozet = {
        "kol": kol_ad, "proto_w": proto_w, "tau": tau, "max_cnt": max_cnt,
        "saf_turkce": saf_turkce, "adim": adim, "tohum": tohum,
        "sure_sn": round(time.time() - t0, 1),
        "son": son, "gecmis": gecmis,
    }
    os.makedirs(os.path.join(CINAR_DIR, "kos"), exist_ok=True)
    jp = os.path.join(CINAR_DIR, "kos", f"ssl_{kol_ad}_t{tohum}.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(ozet, f, indent=2, ensure_ascii=False)
    print(f"  JSON kaydedildi: {jp}", flush=True)

    if kaydet:
        os.makedirs(CIKTI_DIR, exist_ok=True)
        pt_yol = os.path.join(CIKTI_DIR, f"ssl_{kol_ad}_t{tohum}.pt")
        torch.save({
            "kol": kol_ad, "proto_w": proto_w, "tau": tau, "max_cnt": max_cnt,
            "saf_turkce": saf_turkce, "tohum": tohum,
            "model": {k: v.cpu() for k, v in M.state_dict().items()},
            "son": son,
        }, pt_yol)
        print(f"  Ağırlık kaydedildi: {pt_yol}", flush=True)
    return ozet


def duman_testi():
    torch.manual_seed(0)
    m = CinarV24Model(V=V_TEMIZ, d=64, n=2, h=4, T_max=128, hg=4, omurga="cinar", kapi_kipi="ikili", kapi_bias=-3.0)
    sb = [None]
    hk = m.b[0].lie.register_forward_hook(lambda mod, inp, out: sb.__setitem__(0, out[1]))
    x = torch.cat([torch.randint(0, 200, (2, 65)), s3_yigini(2, random.Random(3), T=64, uz=8)], dim=0)
    lg = m(x[:, :-1])
    pce, win, bet, k_akt = ssl_nexttok_proto_ce(sb[0], x, tau=0.04)
    loss = F.cross_entropy(lg.flatten(0, 1), x[:, 1:].flatten()) + 0.5 * pce
    loss.backward()
    hk.remove()
    assert torch.isfinite(loss) and k_akt >= 10
    print(f"SSL-ProtoCE DUMAN TESTI GECTI! loss={loss.item():.4f} pce={pce.item():.4f} K={k_akt}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--kollar", default="nexttok_05,nexttok_tau08,saf_tr_ssl,saf_tr_kontrol")
    p.add_argument("--adim", type=int, default=2000)
    p.add_argument("--tohumlar", default="0")
    p.add_argument("--cihaz", default="xpu")
    p.add_argument("--duman", action="store_true")
    a = p.parse_args()

    if a.duman:
        duman_testi()
        sys.exit(0)

    if a.cihaz == "xpu" and torch.xpu.is_available():
        torch.xpu.set_per_process_memory_fraction(0.55)

    KOL = {
        "nexttok_05":     (0.5, 0.04, 48, False, None, 0.02),
        "nexttok_tau08":  (0.5, 0.08, 48, False, None, 0.02),
        "ent_kapi":       (0.5, 0.04, 48, False, 1.95, 0.02),
        "ent_kapi_tam":   (0.5, 0.04, 48, False, 1.95, 0.00),
        "saf_tr_ssl":     (0.5, 0.04, 48, True,  None, 0.02),
        "saf_tr_kontrol": (0.0, 0.04, 48, True,  None, 0.02),
    }
    for t in [int(x) for x in a.tohumlar.split(",") if x.strip()]:
        for k in [x.strip() for x in a.kollar.split(",") if x.strip()]:
            pw, tau, mc, str_f, ee, ea = KOL[k]
            kos_ssl(k, proto_w=pw, tau=tau, max_cnt=mc, saf_turkce=str_f, ent_esik=ee, ent_alt=ea, adim=a.adim, tohum=t, cihaz=a.cihaz, kaydet=True)
