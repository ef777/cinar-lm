"""ÇINAR — Nitelik 3b: Gradyansız Sürpriz-Ağırlıklı Delta Hızlı Önbellek (Zero-Backward TTA).

dinamik.py'nin 35 dakikalık SGD geri-yayılımı yerine, yalnız ileri geçişte (0 türev!):
  w_{t, i} ~ exp(theta * <z_t, z_i> - (t - i) / tau) * (1 - p_cinar(y_i))^gamma,   i < t
Böylece modelin zaten %98 bildiği rutin kelimeler ('ve', 'bir', '-dir') önbelleği sulandırmaz;
yalnız modelin şaşırdığı/yanıldığı nadir özel isimler, alan terimleri ve yazım hataları ('bozuk')
hızlı belleğe yüksek ağırlıkla yazılır.
Tam olasılık dağılımıdır (sum_y p_delta(y) == 1.0) ve %100 nedenseldir (ayar ilk 300 KB'ta seçilir,
sonuç kalan 1.7 MB tutulan test bölgesinde raporlanır — ornek.py ile birebir adil protokol).
"""
import json
import math
import os
import sys
import time
import argparse
import numpy as np
import torch

CINAR_DIR = os.path.dirname(os.path.abspath(__file__))
KOK_DIR = os.environ.get("CINAR_KOK", os.path.join(CINAR_DIR, "extras"))
VERI_DIR = os.path.join(KOK_DIR, "veri")
CIKTI_DIR = os.environ.get("CINAR_OUTPUT", os.path.join(CINAR_DIR, "checkpoints"))
sys.path[:0] = [CINAR_DIR, KOK_DIR]

from cinar import arg_kur, CinarSistem, CinarModel, tens_cevir  # noqa: E402


def yukle(model_ad, cihaz="xpu"):
    ck = torch.load(os.path.join(CIKTI_DIR, f"{model_ad}.pt"), map_location="cpu", weights_only=True)
    ayar_dict = ck["ayar"]
    A = arg_kur().parse_args([model_ad])
    for k, v in ayar_dict.items():
        setattr(A, k, v)
    A.cihaz = cihaz if (cihaz == "cpu" or torch.xpu.is_available()) else "cpu"
    if A.cihaz == "xpu":
        torch.xpu.set_per_process_memory_fraction(0.55)
    sis = CinarSistem(A)
    m = CinarModel(sis)
    m.load_state_dict(ck["m"])
    m.to(A.cihaz).eval()
    return A, sis, m


@torch.no_grad()
def akis_gecir(A, sis, m, ids):
    """Resmi yarı-örtüşen pencerelerle her hedef konum t için (nat[t], z_norm[t]) çıkarır."""
    dev = torch.device(A.cihaz)
    T, adm, G = A.T, A.T // 2, A.gecmis
    nat = np.zeros(len(ids), np.float64)
    Z = np.zeros((len(ids), A.d), np.float32)
    pencereler = [(s, min(s + T, len(ids) - 1)) for s in range(0, max(1, len(ids) - 1), adm)]
    for q0 in range(0, len(pencereler), 24):
        P_ = pencereler[q0:q0 + 24]
        Xh = np.full((len(P_), G + T + 1), -1, np.int64)
        for i, (a, b) in enumerate(P_):
            g0 = max(0, a - G)
            Xh[i, G - (a - g0):G] = ids[g0:a]
            Xh[i, G:G + b - a + 1] = ids[a:b + 1]
        X = np.where(Xh[:, G:] < 0, 0, Xh[:, G:])
        Xh[:, G:] = X
        ek = tens_cevir(sis.sayim_hesap(X, False, Xh), dev)
        l = m(torch.from_numpy(X[:, :-1]).to(dev), torch.from_numpy(X[:, 1:]).to(dev), *ek).float().cpu().numpy()
        zz = m.son_z.float()
        zz = (zz / zz.norm(dim=-1, keepdim=True).clamp_min(1e-6)).cpu().numpy()
        for i, (a, b) in enumerate(P_):
            s = 0 if a == 0 else T - adm
            nat[a + 1 + s:b + 1] = l[i, s:b - a]
            Z[a + 1 + s:b + 1] = zz[i, s:b - a]
    return nat, Z


def delta_hizli_olasilik(ids, Z, pk, theta=20.0, gamma=1.0, tau=1024.0, ayni_belge=False, M=2048):
    """Konum p (1..n-1) için sürpriz-ağırlıklı hızlı bellek olasılığı p_oc(ids[p]).
    Her adımda sum_{y=0..V-1} p_oc(y) == 1.0 (geçmiş ağırlıkları toplamı 1'e normalleşir).
    """
    n = len(ids)
    dk = np.cumsum(ids == 0)
    p_oc = np.zeros(n, np.float64)
    var = np.zeros(n, bool)

    Zt = torch.from_numpy(Z)
    yt = torch.from_numpy(ids)
    # Nedensel hata/sürpriz log-ağırlığı: gamma * log(1 - pk[i]) -> yalnız i < p için kullanılır!
    hata_log = torch.from_numpy(gamma * np.log(np.clip(1.0 - pk, 1e-6, 1.0)).astype(np.float32))

    for b0 in range(1, n, 256):
        b1 = min(b0 + 256, n)
        m0 = max(1, b0 - M)
        pos_q = torch.arange(b0, b1)[:, None]
        pos_m = torch.arange(m0, b1)[None, :]
        mesafe = (pos_q - pos_m).float()
        ok = (pos_m < pos_q) & (pos_m >= pos_q - M)
        if ayni_belge:
            ok = ok & (torch.from_numpy(dk[m0:b1])[None, :] == torch.from_numpy(dk[b0:b1])[:, None])

        skor = (Zt[b0:b1] @ Zt[m0:b1].T) * theta + hata_log[m0:b1][None, :] - (mesafe / tau)
        skor = skor.masked_fill(~ok, -1e9)
        aktif = ok.any(dim=-1, keepdim=True)
        w = torch.softmax(skor, dim=-1) * aktif
        es = (yt[m0:b1][None, :] == yt[b0:b1][:, None]).float()
        p_oc[b0:b1] = (w * es).sum(dim=-1).double().numpy()
        var[b0:b1] = aktif[:, 0].numpy()
    return p_oc, var


def degerlendir(model_ad, cihaz="xpu", sinir_bayt=2_000_000, ayar_bayt=300_000):
    t0 = time.time()
    A, sis, m = yukle(model_ad, cihaz=cihaz)
    sonuc = {"ad": model_ad, "setler": {}}

    for t_isim in ("web", "wiki", "haber", "bozuk"):
        ids = np.load(os.path.join(VERI_DIR, f"test_{t_isim}.npz"))["ids"].astype(np.int64)
        cs = np.cumsum(sis.bayt[ids])
        if t_isim == "web":
            kes = int(np.searchsorted(cs, cs[-1] - 300_000))
            ids, cs = ids[:kes], cs[:kes]
        ids = ids[:int(np.searchsorted(cs, sinir_bayt))]

        nat, Z = akis_gecir(A, sis, m, ids)
        cs = np.cumsum(sis.bayt[ids])
        ayar_son = int(np.searchsorted(cs, ayar_bayt))
        by = sis.bayt[ids].astype(np.float64)
        pk = np.exp(-np.clip(nat, 0.0, 50.0))

        def bpb_bolge(p_arr, a, b):
            return float(-np.log(np.maximum(p_arr[a:b], 1e-30)).sum() / math.log(2) / by[a:b].sum())

        temel_ayar = bpb_bolge(pk, 1, ayar_son)
        temel_test = bpb_bolge(pk, ayar_son, len(ids))
        en_iyi = (temel_ayar, None, pk)

        for theta in (15.0, 25.0, 40.0):
            for gamma in (0.0, 0.75, 1.5):
                for ayni_b in (True, False):
                    p_oc, var = delta_hizli_olasilik(ids, Z, pk, theta=theta, gamma=gamma, tau=1024.0, ayni_belge=ayni_b)
                    for lam in (0.02, 0.05, 0.08, 0.12):
                        p_kar = np.where(var, (1.0 - lam) * pk + lam * p_oc, pk)
                        v = bpb_bolge(p_kar, 1, ayar_son)
                        if v < en_iyi[0]:
                            en_iyi = (v, {"theta": theta, "gamma": gamma, "belge_ici": ayni_b, "lam": lam}, p_kar)

        hizli_test = bpb_bolge(en_iyi[2], ayar_son, len(ids))
        fark_yuzde = 100.0 * (hizli_test - temel_test) / temel_test
        r = {
            "duragan_bpb": round(temel_test, 4),
            "hizli_delta_bpb": round(hizli_test, 4),
            "kazanc_yuzde": round(fark_yuzde, 2),
            "secilen_ayar": en_iyi[1],
        }
        sonuc["setler"][t_isim] = r
        print(f"[{t_isim:5s}] Durağan: {temel_test:.4f} -> Gradyansız Delta-Hızlı: {hizli_test:.4f} ({fark_yuzde:+.2f}%) | ayar={en_iyi[1]}", flush=True)

    sonuc["sure_sn"] = round(time.time() - t0, 1)
    os.makedirs(os.path.join(CINAR_DIR, "kos"), exist_ok=True)
    out_p = os.path.join(CINAR_DIR, "kos", f"hizli_{model_ad}.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(sonuc, f, ensure_ascii=False, indent=2)
    print(f"Toplam süre: {sonuc['sure_sn']} sn (0 backward!) -> {out_p}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model_ad")
    ap.add_argument("--cihaz", default="xpu")
    args = ap.parse_args()
    degerlendir(args.model_ad, cihaz=args.cihaz)
