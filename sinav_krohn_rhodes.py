"""ÇINAR — Milestone B: Krohn-Rhodes Duvarı (Tersinir Grup + Tersinir Olmayan Üzerine Yazma + Koşullu Dallanma).

Matematiksel arka plan (Krohn-Rhodes Teoremi):
Her sonlu durumlu makine / program şu üç temel bileşenin kademeli (wreath product) birleşimidir:
  1) Tersinir permütasyon & döngü grupları: SWAP(a,b/b,c/a,c) (S_3) ve INC(a/b/c) (C_3, mod 3)
  2) Tersinir olmayan flip-flop (reset / üzerine yazma): SET(a/b/c, 0/1/2) — bir yazmacın eski değerini
     kalıcı silerken diğer iki yazmacı bozmadan korur!
  3) Duruma bağlı koşullu dallanma (IF/ELSE): IF(a==b: SWAP(b,c)) ve IF(a==0: INC(b)) — çıktı yalnız
     mevcut işleme değil önceki duruma da bağlıdır (tek katmanlı giriş-güdümlü yineleme yetmez,
     en az 2 katmanlı kademe gerekir).

Durum uzayı: (a, b, c) in {0, 1, 2}^3 -> K = 27 durum (rastgele şans %3.70).
Başlangıç durumu: (0, 1, 2) -> s_0 = 5. Ara adım etiketi SIFIR; çıkarımda ek adaptör/parametre SIFIR.
Eğitim: max_uz=12 (%50 tersinir, %30 SET üzerine yazma, %20 IF koşullu dallanma, tüm 27 sınıfta n_y>=2).

4 Kişilik Kafa Kafaya Sınav (eşit d=256, n=4, h=4, 2 yinelemeli katman derinliği b[0]->b[2]):
  - kr_cinar_proto   : ÇINAR (SO(5) + 4-kafa Seyrek Hipokamp) + Katman-2 birleşik [SO(5), Hipo] LOO ProtoCE
  - kr_dp_proto      : DeltaProduct NH=2 + Katman-2 ham q^T S LOO ProtoCE
  - kr_duz_proto     : Tam-Dikkat Transformer + Katman-2 dikkat çıkışı LOO ProtoCE
  - kr_cinar_kontrol : ÇINAR (ProtoCE yok, proto_w=0)

Ek Anti-Kestirme Stres Testleri:
  - mixed (1..256): karışık program dış-değerlemesi
  - carry (32..256): başta 3 rastgele SET, ardından 29..253 saf SWAP/INC/IF (kuyrukta 0 SET -> yerel pencere %3.7'ye düşer!)
  - overwrite_64: erken SET_A + 55 adım yalnız B/C üzerinde SET/INC (seçici yazmaç koruma testi)
  - branch_32: %50 koşullu IF ağırlıklı 32 adımlık dallanma testi
"""
import argparse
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
CIKTI_DIR = os.environ.get("CINAR_OUTPUT", os.path.join(CINAR_DIR, "checkpoints"))
sys.path.insert(0, CINAR_DIR)

from katmanlar import Muon, CiftHafizaBlok  # noqa: E402
from s3_model import CinarS3Model, CinarS3HafizaBlok  # noqa: E402

K_DURUM = 27
S_BAS = 0 * 9 + 1 * 3 + 2  # (a=0, b=1, c=2) -> 5
ISLEM_ADLARI = [
    "NOP",
    "SWAP_AB", "SWAP_BC", "SWAP_AC",
    "INC_A", "INC_B", "INC_C",
    "SET_A_0", "SET_A_1", "SET_A_2",
    "SET_B_0", "SET_B_1", "SET_B_2",
    "SET_C_0", "SET_C_1", "SET_C_2",
    "IF_AEQB_SWAPBC", "IF_A0_INCB",
]
N_ISLEM = len(ISLEM_ADLARI)  # 18
REV_OPS = [1, 2, 3, 4, 5, 6]
SET_OPS = [7, 8, 9, 10, 11, 12, 13, 14, 15]
IF_OPS = [16, 17]


def kr_tablo_kur():
    """tab[s, op] -> yeni durum in 0..26 (tam deterministik sonlu otomaton)."""
    tab = torch.zeros(K_DURUM, N_ISLEM, dtype=torch.long)
    for s in range(K_DURUM):
        a = s // 9
        b = (s // 3) % 3
        c = s % 3
        for op in range(N_ISLEM):
            na, nb, nc = a, b, c
            if op == 0:
                pass
            elif op == 1:
                na, nb = b, a
            elif op == 2:
                nb, nc = c, b
            elif op == 3:
                na, nc = c, a
            elif op == 4:
                na = (a + 1) % 3
            elif op == 5:
                nb = (b + 1) % 3
            elif op == 6:
                nc = (c + 1) % 3
            elif 7 <= op <= 9:
                na = op - 7
            elif 10 <= op <= 12:
                nb = op - 10
            elif 13 <= op <= 15:
                nc = op - 13
            elif op == 16:
                if a == b:
                    nb, nc = c, b
            elif op == 17:
                if a == 0:
                    nb = (b + 1) % 3
            tab[s, op] = na * 9 + nb * 3 + nc
    return tab


def kr_op_ornekle(B, L, g, kip="mixed"):
    """Program dizisi üretir -> ops: (B, L) in 0..17, final_state: (B,) in 0..26."""
    tab = kr_tablo_kur()
    if kip == "mixed":
        # %50 tersinir (SWAP/INC), %30 SET (üzerine yazma), %20 IF (koşullu dallanma)
        probs = torch.tensor([
            0.00,
            0.09, 0.09, 0.09, 0.08, 0.08, 0.07,
            0.034, 0.033, 0.033, 0.034, 0.033, 0.033, 0.034, 0.033, 0.033,
            0.10, 0.10,
        ], dtype=torch.float32)
        probs = probs / probs.sum()
        ops = torch.multinomial(probs, B * L, replacement=True, generator=g).view(B, L)
    elif kip == "carry":
        # İlk min(3, L) adımda rastgele SET_A, SET_B, SET_C; kalan tüm adımlar YALNIZ SWAP/INC/IF (0 SET!)
        ops = torch.zeros(B, L, dtype=torch.long)
        if L >= 1:
            ops[:, 0] = 7 + torch.randint(0, 3, (B,), generator=g)
        if L >= 2:
            ops[:, 1] = 10 + torch.randint(0, 3, (B,), generator=g)
        if L >= 3:
            ops[:, 2] = 13 + torch.randint(0, 3, (B,), generator=g)
        if L > 3:
            tail_pool = torch.tensor([1, 2, 3, 4, 5, 6, 16, 17], dtype=torch.long)
            ti = torch.randint(0, len(tail_pool), (B, L - 3), generator=g)
            ops[:, 3:] = tail_pool[ti]
    elif kip == "overwrite":
        # Adım 0: SET_A(v), sonra L-1 adım YALNIZ SET_B/C + INC_B/C + SWAP_BC (A hiç dokunulmadan korunmalı!)
        ops = torch.zeros(B, L, dtype=torch.long)
        ops[:, 0] = 7 + torch.randint(0, 3, (B,), generator=g)
        if L > 1:
            bc_pool = torch.tensor([2, 5, 6, 10, 11, 12, 13, 14, 15], dtype=torch.long)
            bi = torch.randint(0, len(bc_pool), (B, L - 1), generator=g)
            ops[:, 1:] = bc_pool[bi]
    elif kip == "branch":
        # %50 koşullu IF, %40 SWAP/INC, %10 SET
        probs = torch.tensor([
            0.00,
            0.07, 0.07, 0.06, 0.07, 0.07, 0.06,
            0.011, 0.011, 0.011, 0.011, 0.011, 0.011, 0.012, 0.011, 0.011,
            0.25, 0.25,
        ], dtype=torch.float32)
        probs = probs / probs.sum()
        ops = torch.multinomial(probs, B * L, replacement=True, generator=g).view(B, L)
    else:
        raise ValueError(f"Bilinmeyen kip: {kip}")

    s = torch.full((B,), S_BAS, dtype=torch.long)
    for j in range(L):
        s = tab[s, ops[:, j]]
    return ops, s


def proto_ce_oklid_loo(states, y, K=K_DURUM, tau=0.04):
    """Öklidyen Leave-One-Out ProtoCE (çöküşsüz, XPU-güvenli yoğun tensör işlemleri)."""
    h = states.float()
    B, D = h.shape
    hot = F.one_hot(y, K).float()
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


def _rms_olcek(t, scale=math.sqrt(0.20)):
    f = t.float()
    rms = f.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
    return (f / rms) * scale


def kos_kr(ad, omurga="cinar", proto_w=1.0, adim=3000, d=256, n=4, hg=16, max_uz=12, lr=2e-3, tau=0.04, tohum=0, cihaz="xpu", kaydet=True):
    dev = torch.device(cihaz)
    torch.manual_seed(tohum)
    random.seed(tohum)

    BAS, ESIT = 1, 2
    GIR_OFSET = 16     # 16..33 (18 işlem)
    CIK_OFSET = 64     # 64..90 (27 durum)
    V = 256

    M = CinarS3Model(
        V=V, d=d, n=n, h=4, T_max=300, hg=hg,
        omurga=omurga, kapi_kipi="yok", aci_olcek=1.0, durum_sifir=False,
    ).to(dev)

    # Lie + gom AdamW(lr), kalan 2B matrisler Muon(0.015):
    gv = [p for nm, p in M.named_parameters() if p.ndim == 2 and "gom" not in nm and ".lie." not in nm and "durum_ek" not in nm]
    gv_ids = {id(p) for p in gv}
    ad_p = [p for p in M.parameters() if id(p) not in gv_ids]
    opts = [Muon(gv, 0.015), torch.optim.AdamW(ad_p, lr=lr, betas=(0.9, 0.98), weight_decay=0.0)]
    opts[0].param_groups[0]["lr0"] = 0.015
    opts[1].param_groups[0]["lr0"] = lr

    # Katman-2 (b[2]) ham durum kancası — 2 aşamalı Krohn-Rhodes kademesi (b[0] -> b[2]) için tüm mimarilerde eşit derinlik!
    yakalanan = {"lie": None, "hipo": None, "baz": None}
    hooks = []
    if omurga == "cinar":
        hooks.append(M.b[2].lie.register_forward_hook(lambda mod, inp, out: yakalanan.__setitem__("lie", out[1][:, -1])))
        hooks.append(M.b[2].hipo.o.register_forward_pre_hook(lambda mod, inp: yakalanan.__setitem__("hipo", inp[0][:, -1])))
    else:
        hooks.append(M.b[2].o.register_forward_pre_hook(lambda mod, inp: yakalanan.__setitem__("baz", inp[0][:, -1])))

    def durum_al():
        if omurga == "cinar":
            # SO(5) (400B, doğal norm^2/D = 0.20) + Seyrek Hipokamp ham okuma (256B, aynı RMS ölçeği)
            return torch.cat([yakalanan["lie"].float(), _rms_olcek(yakalanan["hipo"])], dim=-1)
        return _rms_olcek(yakalanan["baz"])

    def ileri_son(x):
        yakalanan["lie"] = None
        yakalanan["hipo"] = None
        yakalanan["baz"] = None
        L = x.shape[1]
        z = M.gom(x) * 8.0
        w_din = (4 if random.random() < 0.25 else random.choice([4, 8, 16])) if (omurga == "cinar" and M.training) else 8
        for b in M.b:
            if isinstance(b, (CinarS3HafizaBlok, CiftHafizaBlok)):
                z = b(z)
            else:
                z = b(z, M.co[:L], M.si[:L], w_dinamik=w_din, tumu_ayni=True)
        return M.cik(M.s(z[:, -1]))

    def egitim_yigini(L, g, sinif_basi=6):
        # Çakışma garantili dengeli 27-sınıf örneklemesi (hedef B ~ 162, her aktif sınıfta n_y >= 2)
        havuz = 1024
        # %75 mixed + %25 carry (uzun taşıma + SET kombinasyonu)
        n_mix = int(havuz * 0.75)
        ops1, s1 = kr_op_ornekle(n_mix, L, g, kip="mixed")
        ops2, s2 = kr_op_ornekle(havuz - n_mix, L, g, kip="carry")
        ops = torch.cat([ops1, ops2], dim=0)
        s = torch.cat([s1, s2], dim=0)
        secilen = []
        sayac = {}
        for idx_r, cls_v in enumerate(s.tolist()):
            c = sayac.get(cls_v, 0)
            if c < sinif_basi:
                sayac[cls_v] = c + 1
                secilen.append((cls_v, idx_r))
        ok_idx = [r for cls_v, r in secilen if sayac[cls_v] >= 2]
        if len(ok_idx) < 32:
            ok_idx = list(range(min(162, havuz)))
        sel = torch.tensor(ok_idx, dtype=torch.long)
        ops_s, s_s = ops[sel], s[sel]
        perm_b = torch.randperm(len(sel), generator=g)
        ops_s, s_s = ops_s[perm_b], s_s[perm_b]
        xt = torch.cat([torch.full((len(sel), 1), BAS), ops_s + GIR_OFSET, torch.full((len(sel), 1), ESIT)], dim=1)
        return xt.to(dev), s_s.to(dev)

    @torch.no_grad()
    def olc_paket(kip, uzunluklar, n_ornek=270, parca=90):
        M.eval()
        out = {}
        for L in uzunluklar:
            # Explicit offsets keep the new test sample stable between Python processes.
            # The original published run used Python hash(kip), which varied by process.
            offset = {"mixed": 1, "carry": 2, "overwrite": 3, "branch": 4}[kip]
            g = torch.Generator().manual_seed(700000 + L * 97 + offset)
            ops, y = kr_op_ornekle(n_ornek, L, g, kip=kip)
            xt = torch.cat([torch.full((n_ornek, 1), BAS), ops + GIR_OFSET, torch.full((n_ornek, 1), ESIT)], dim=1)
            dogru = 0
            a_dogru = 0
            for i in range(0, n_ornek, parca):
                xb = xt[i:i + parca].to(dev)
                yb = y[i:i + parca]
                lg = ileri_son(xb).cpu()
                pred_tok = lg.argmax(dim=-1)
                pred_cls = pred_tok - CIK_OFSET
                dogru += int((pred_cls == yb).sum().item())
                # Yazmaç A doğruluğu (özellikle overwrite_64 için tanısal):
                valid_p = (pred_cls >= 0) & (pred_cls < K_DURUM)
                a_dogru += int((valid_p & ((pred_cls // 9) == (yb // 9))).sum().item())
            out[str(L)] = {
                "dogru": dogru,
                "toplam": n_ornek,
                "oran": round(dogru / n_ornek, 4),
                "reg_a_oran": round(a_dogru / n_ornek, 4),
            }
        M.train()
        return out

    eg_g = torch.Generator().manual_seed(5000 + tohum * 131)
    t0 = time.time()
    gecmis = []
    uz_secenek = list(range(1, max_uz + 1))

    print(f"\n=== KROHN-RHODES ({ad}) | omurga={omurga} proto_w={proto_w} max_uz={max_uz} adim={adim} tohum={tohum} ===", flush=True)
    for st in range(1, adim + 1):
        # İlk 300 adım kısa ısınma (1..4), ardından 1..max_uz
        if st <= 300:
            L = uz_secenek[(st - 1) % min(4, len(uz_secenek))]
        else:
            L = uz_secenek[int(torch.randint(len(uz_secenek), (1,), generator=eg_g).item())]

        xt, y = egitim_yigini(L, eg_g, sinif_basi=6)
        lr_s = min(1.0, st / 150.0) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * st / adim)))
        for o in opts:
            o.param_groups[0]["lr"] = o.param_groups[0]["lr0"] * lr_s
            o.zero_grad(set_to_none=True)

        lg = ileri_son(xt)
        ce = F.cross_entropy(lg, y + CIK_OFSET)
        if proto_w > 0.0:
            pce, within, between = proto_ce_oklid_loo(durum_al(), y, K=K_DURUM, tau=tau)
            loss = ce + proto_w * pce
        else:
            with torch.no_grad():
                pce, within, between = proto_ce_oklid_loo(durum_al(), y, K=K_DURUM, tau=tau)
            loss = ce
        loss.backward()
        torch.nn.utils.clip_grad_norm_(M.parameters(), 1.0)
        for o in opts:
            o.step()

        if st % 500 == 0 or st == adim:
            mix_ev = olc_paket("mixed", [1, 4, 8, 12, 16, 32, 64, 128, 256], n_ornek=270)
            car_ev = olc_paket("carry", [32, 64, 128, 256], n_ornek=270)
            ovr_ev = olc_paket("overwrite", [64], n_ornek=270)
            brn_ev = olc_paket("branch", [32], n_ornek=270)
            rec = {
                "adim": st, "sn": round(time.time() - t0, 1),
                "ce": round(float(ce.item()), 4), "pce": round(float(pce.item()), 4),
                "within": round(float(within.item()), 5), "between": round(float(between.item()), 5),
                "mixed": mix_ev, "carry": car_ev, "overwrite": ovr_ev, "branch": brn_ev,
            }
            gecmis.append(rec)
            print(
                f"  st={st:4d} ({rec['sn']:5.1f}s) ce={rec['ce']:.3f} pce={rec['pce']:.3f} | "
                f"MIX 12h={mix_ev['12']['oran']*100:5.1f}% 32h={mix_ev['32']['oran']*100:5.1f}% "
                f"64h={mix_ev['64']['oran']*100:5.1f}% 256h={mix_ev['256']['oran']*100:5.1f}% | "
                f"CARRY 64h={car_ev['64']['oran']*100:5.1f}% 256h={car_ev['256']['oran']*100:5.1f}% | "
                f"OVR64={ovr_ev['64']['oran']*100:5.1f}%(A:{ovr_ev['64']['reg_a_oran']*100:5.1f}%) | "
                f"BRN32={brn_ev['32']['oran']*100:5.1f}%",
                flush=True,
            )

    for h in hooks:
        h.remove()

    son = gecmis[-1]
    ozet = {
        "ad": ad, "omurga": omurga, "proto_w": proto_w, "max_uz": max_uz,
        "adim": adim, "d": d, "n": n, "hg": hg, "tohum": tohum,
        "param": sum(p.numel() for p in M.parameters()),
        "durum_T256": M.durum_sayisi(256),
        "sure_sn": round(time.time() - t0, 1),
        "son": son, "gecmis": gecmis,
    }
    os.makedirs(os.path.join(CINAR_DIR, "kos"), exist_ok=True)
    jp = os.path.join(CINAR_DIR, "kos", f"kr_{ad}_t{tohum}.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(ozet, f, indent=2, ensure_ascii=False)
    print(f"  JSON kaydedildi: {jp}", flush=True)

    if kaydet:
        os.makedirs(CIKTI_DIR, exist_ok=True)
        pt_yol = os.path.join(CIKTI_DIR, f"kr_{ad}_t{tohum}.pt")
        torch.save({
            "ad": ad, "omurga": omurga, "proto_w": proto_w, "max_uz": max_uz,
            "tohum": tohum, "d": d, "n": n, "hg": hg, "V": V, "K": K_DURUM,
            "model": {k: v.cpu() for k, v in M.state_dict().items()},
            "son": son,
        }, pt_yol)
        print(f"  Ağırlık kaydedildi: {pt_yol}", flush=True)
    return ozet


def duman_testi():
    tab = kr_tablo_kur()
    # (0,1,2)=5 -> SWAP_AB -> (1,0,2)=11 -> SET_A_0 -> (0,0,2)=2 -> IF_AEQB_SWAPBC -> (0,2,0)=6 -> IF_A0_INCB -> (0,0,0)=0
    s = S_BAS
    for op in [1, 7, 16, 17]:
        s = int(tab[s, op].item())
    assert s == 0, f"Beklenen 0, elde edilen {s}"
    oz = kos_kr("duman", omurga="cinar", proto_w=1.0, adim=4, d=64, n=4, hg=4, max_uz=4, cihaz="cpu", kaydet=False)
    assert oz["son"]["adim"] == 4
    print("KROHN-RHODES DUMAN TESTI GECTI!", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--kollar", default="cinar_proto,dp_proto,duz_proto,cinar_kontrol")
    p.add_argument("--adim", type=int, default=3000)
    p.add_argument("--max_uz", type=int, default=12)
    p.add_argument("--tohumlar", default="0")
    p.add_argument("--cihaz", default="xpu")
    p.add_argument("--duman", action="store_true")
    a = p.parse_args()

    if a.duman:
        duman_testi()
        sys.exit(0)

    if a.cihaz == "xpu" and torch.xpu.is_available():
        torch.xpu.set_per_process_memory_fraction(0.55)

    KOL_HARITA = {
        "cinar_proto":   ("cinar", 1.0),
        "dp_proto":      ("melez_dp", 1.0),
        "duz_proto":     ("duz", 1.0),
        "cinar_kontrol": ("cinar", 0.0),
    }
    kollar = [k.strip() for k in a.kollar.split(",") if k.strip()]
    tohumlar = [int(t.strip()) for t in a.tohumlar.split(",") if t.strip()]
    for t in tohumlar:
        for k in kollar:
            om, pw = KOL_HARITA[k]
            kos_kr(k, omurga=om, proto_w=pw, adim=a.adim, max_uz=a.max_uz, tohum=t, cihaz=a.cihaz, kaydet=True)
