"""ÇINAR-150M-Akıl: 151.85M + Entropi-Kapılı SSL-ProtoCE + Temiz Türkçe + Kod + Doğal Dil Muhakeme Eğitimi.

Mimari: CinarSohbetModel (d=832, n=12, h=13, hg=8 -> 151.85M param, sabit O(1) durum = 738.480 float).
Başlangıç: E:/cinar_cikti/cinar_150m_base.pt (14.75M temiz Türkçe Vikipedi tokenı + val_BPB=1.4403)
           üzerinden devam (veya --devam ile son ara kayıttan devam).

Dört çekirdek yenilik bir arada:
  1) %100 Görev-İşaretsiz Entropi-Kapılı SSL-ProtoCE (H_t < 1.95):
       b[0].lie (SO(5)) üzerine yalnızca modelin kendi kestirim entropisi düşük konumlarda
       uygulanır (sıfır görev etiketi, sıfır çıkarım adaptörü, doğal Türkçe gürültüsünü süzer).
  2) Çok Alanlı Orta-Eğitim (Mid-Training) Karışımı:
       - %45 Temiz Türkçe Vikipedi/metin (taze görülmemiş dilimler)
       - %15 Türkçe Q&A & Genel Bilgi (Turkish-Alpaca 47K)
       - %20 Python Kod & Adım Adım Çalışma İzleri (değişken atama, takas, if/else, döngü)
       - %20 Doğal Türkçe Durum Takibi & Muhakeme (3-nesne S3 1..12h, 5-nesne S5 1..8h,
         Krohn-Rhodes yazmaç, geçişli sıralama, kıyas/koşullu mantık, sözlü aritmetik —
         test setindeki isim, şablon ve tohumlardan TAMAMEN AYRIK!)
  3) Dengeli Muhakeme + Türkçe Sohbet SFT (her 6 muhakeme türü + temiz Türkçe Q&A).
  4) Her 1.000 adımda güvenli ara kayıt (kesintiye dayanıklı, 100M+ tokene kadar --devam ile uzatılabilir).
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
VERI_DIR = r"E:\cinar_veri"
TOK_YOL = r"E:\code\turkce_llm\tok\t4\a8b.ekt"
sys.path[:0] = [CINAR_DIR, r"E:\code\turkce_llm\tok"]

from ekintok import Tokenizer  # noqa: E402
from cinar_sohbet import (  # noqa: E402
    CinarSohbetModel, V_SOHBET, SORU_TOK, CEVAP_TOK, SON_TOK, PAD_TOK,
    opt_kur, sft_yukle, sft_duz_paket, val_bpb_olc, sft_val_olc,
)
from sinav_ssl_proto import ssl_nexttok_proto_ce  # noqa: E402


# Test setinden TAMAMEN AYRIK (0 sızıntı!) eğitim isim/nesne/kıyas havuzları:
EG_ISIMLER = [
    "Mert", "Selin", "Kaan", "Zeynep", "Ozan", "Elif", "Tarik", "Buse",
    "Arda", "Nisa", "Berk", "Irem", "Can", "Derya", "Umut", "Sude",
]
EG_OZELLIK = [
    ("büyüktür", "en büyük", "en küçük"),
    ("çalışkandır", "en çalışkan", "en tembel"),
    ("yüksektedir", "en yüksekte", "en alçakta"),
    ("yakındır", "en yakın", "en uzak"),
    ("pahalıdır", "en pahalı", "en ucuz"),
]
EG_NESNELER = ["kalem", "kitap", "ceviz", "portakal", "bilye", "fındık", "defter", "boncuk"]

# Test setindeki 16 kıyas sorusuyla 0 çakışmalı eğitim kıyas/koşul şablonları:
EG_KIYAS = [
    ("Tüm {A} {P}. {B} bir {A_tek}. Buna göre {B} {P_soru}?", "Evet"),
    ("Hiçbir {A} {P_olmsz}. {B} bir {A_tek}. Buna göre {B} {P_soru}?", "Hayır"),
    ("Eğer {X} olursa {Y} gerçekleşir. Bugün {X} oldu. {Y} gerçekleşir mi?", "Evet"),
    ("Eğer {X} olursa {Y} gerçekleşir. {Y} gerçekleşmedi. {X} oldu mu?", "Hayır"),
    ("{K} ya {M1} ya da {M2} şehrindedir. {K} {M1} şehrinde değildir. {K} {M2} şehrinde midir?", "Evet"),
    ("{K} ya {M1} ya da {M2} şehrindedir. {K} {M1} şehrindedir. {K} {M2} şehrinde midir?", "Hayır"),
    ("Bir torbada yalnız {R1} toplar vardır. Torbadan seçilen bir top {R2} olabilir mi?", "Hayır"),
    ("Bir torbada yalnız {R1} toplar vardır. Torbadan seçilen bir top {R1} olur mu?", "Evet"),
]
EG_KIYAS_VERI = [
    ("kediler", "kedi", "miyavlar", "miyavlar mı", "uçamaz"),
    ("çiçekler", "papatya", "fotosentez yapar", "fotosentez yapar mı", "yürüyemez"),
    ("gezegenler", "Mars", "yörüngede döner", "yörüngede döner mi", "konuşamaz"),
    ("metalller", "demir", "elektrik iletir", "elektrik iletir mi", "yüzemez"),
    ("ağaçlar", "çınar", "kök salar", "kök salar mı", "koşamaz"),
    ("yıldızlar", "Sirius", "ışık yayar", "ışık yayar mı", "donamaz"),
]
EG_KOSUL = [
    ("kar yağarsa", "yollar kapanır"),
    ("zil çalarsa", "ders başlar"),
    ("su kaynarsa", "buhar oluşur"),
    ("rüzgar eserse", "yapraklar sallanır"),
    ("alarm öterse", "kapı kilitlenir"),
    ("pil biterse", "ekran kapanır"),
]
EG_SEHIR = ["Bursa", "Antalya", "Konya", "Trabzon", "Samsun", "Eskişehir", "Gaziantep", "Kayseri"]
EG_RENK = ["mavi", "sarı", "mor", "turuncu", "beyaz", "siyah"]


def ornek_3nesne(rng):
    hamle = [
        ("sol ve orta bardak yer değiştirir", lambda s: (s[1], s[0], s[2])),
        ("orta ve sağ bardak yer değiştirir", lambda s: (s[0], s[2], s[1])),
        ("sol ve sağ bardak yer değiştirir", lambda s: (s[2], s[1], s[0])),
        ("bardaklar sola kaydırılır", lambda s: (s[1], s[2], s[0])),
        ("bardaklar sağa kaydırılır", lambda s: (s[2], s[0], s[1])),
    ]
    k = rng.choice([1, 1, 2, 2, 3, 4, 5, 6, 8, 10])
    st = ("A", "B", "C")
    adimlar = []
    iz = ["ABC"]
    for i in range(1, k + 1):
        ac, fn = rng.choice(hamle)
        st = fn(st)
        adimlar.append(f"{i}. adımda {ac}")
        iz.append("".join(st))
    son = "".join(st)
    soru = "Başlangıçta A, B, C sırasıyla dizilmiş üç bardak var. " + "; ".join(adimlar) + ". Son durumda bardakların sırası ne olur?"
    if rng.random() < 0.72:
        cevap = f"Verilen {k} adım sırasıyla uygulandığında bardakların son sırası {son} olur."
    else:
        cevap = "Adım adım iz: " + " -> ".join(iz) + f". Verilen {k} adım sırasıyla uygulandığında bardakların son sırası {son} olur."
    return soru, cevap


def ornek_5nesne(rng):
    hamle = [
        ("1. ve 2. bardak yer değiştirir", lambda s: (s[1], s[0], s[2], s[3], s[4])),
        ("2. ve 3. bardak yer değiştirir", lambda s: (s[0], s[2], s[1], s[3], s[4])),
        ("3. ve 4. bardak yer değiştirir", lambda s: (s[0], s[1], s[3], s[2], s[4])),
        ("4. ve 5. bardak yer değiştirir", lambda s: (s[0], s[1], s[2], s[4], s[3])),
    ]
    k = rng.choice([1, 1, 2, 2, 3, 4, 5, 6, 8, 10])
    st = ("A", "B", "C", "D", "E")
    adimlar = []
    iz = ["ABCDE"]
    for i in range(1, k + 1):
        ac, fn = rng.choice(hamle)
        st = fn(st)
        adimlar.append(f"{i}. adımda {ac}")
        iz.append("".join(st))
    son = "".join(st)
    soru = "Başlangıçta A, B, C, D, E sırasıyla dizilmiş beş bardak var. " + "; ".join(adimlar) + ". Son durumda beş bardağın sırası ne olur?"
    if rng.random() < 0.72:
        cevap = f"Verilen {k} adım sırasıyla uygulandığında bardakların son sırası {son} olur."
    else:
        cevap = "Adım adım iz: " + " -> ".join(iz) + f". Verilen {k} adım sırasıyla uygulandığında bardakların son sırası {son} olur."
    return soru, cevap


def ornek_yazmac_ve_kod(rng):
    a, b, c = rng.randint(0, 8), rng.randint(0, 8), rng.randint(0, 8)
    kod_mu = rng.random() < 0.35
    adim_say = rng.randint(2, 6)
    v1, v2, v3 = rng.choice([("X", "Y", "Z"), ("K", "L", "M"), ("U", "V", "W")])
    satirlar = [f"a = {a}; b = {b}; c = {c}"] if kod_mu else []
    tr_ops = []
    iz = [f"({a},{b},{c})"]
    for _ in range(adim_say):
        op = rng.randrange(7)
        if op == 0:
            a, b = b, a
            satirlar.append("a, b = b, a")
            tr_ops.append(f"{v1} ile {v2}'nin değeri yer değiştirir")
        elif op == 1:
            b, c = c, b
            satirlar.append("b, c = c, b")
            tr_ops.append(f"{v2} ile {v3}'nin değeri yer değiştirir")
        elif op == 2:
            v = rng.randint(0, 9)
            a = v
            satirlar.append(f"a = {v}")
            tr_ops.append(f"{v1}'in değeri {v} yapılır")
        elif op == 3:
            v = rng.randint(0, 9)
            b = v
            satirlar.append(f"b = {v}")
            tr_ops.append(f"{v2}'nin değeri {v} yapılır")
        elif op == 4:
            a += 1
            satirlar.append("a += 1")
            tr_ops.append(f"{v1}'in değerine 1 eklenir")
        elif op == 5:
            b += 1
            satirlar.append("b += 1")
            tr_ops.append(f"{v2}'nin değerine 1 eklenir")
        else:
            if a == b:
                b, c = c, b
            satirlar.append("if a == b: b, c = c, b")
            tr_ops.append(f"eğer {v1} ile {v2} eşitse {v2} ile {v3} yer değiştirir")
        iz.append(f"({a},{b},{c})")

    if kod_mu:
        soru = "Aşağıdaki Python kodu çalıştığında a, b, c değerleri ne olur?\n" + "\n".join(satirlar)
        cevap = f"Adım adım durum: {' -> '.join(iz)}. Son durumda a={a}, b={b}, c={c} olur."
    else:
        hedef_ad, hedef_v = rng.choice([(v1, a), (v2, b), (v3, c)])
        soru = f"Başlangıçta {v1}={iz[0][1]}, {v2}={iz[0][3]}, {v3}={iz[0][5]}. " + ", sonra ".join(tr_ops) + f". Son durumda {hedef_ad} kaç olur?"
        cevap = f"Son durumda {hedef_ad}'in değeri {hedef_v} olur."
    return soru, cevap


def ornek_siralama(rng):
    n_k = rng.choice([3, 3, 4])
    ps = rng.sample(EG_ISIMLER, n_k)
    kars, en_cok, en_az = rng.choice(EG_OZELLIK)
    en_buyuk = rng.random() < 0.5
    sira = [f"{ps[i]}, {ps[i+1]}'den daha {kars}." for i in range(n_k - 1)]
    rng.shuffle(sira)
    sayi_ad = "üç" if n_k == 3 else "dört"
    soru = " ".join(sira) + f" Bu {sayi_ad} kişi arasında {en_cok if en_buyuk else en_az} kimdir?"
    hedef = ps[0] if en_buyuk else ps[-1]
    cevap = f"Doğru cevap {hedef}. Sıralama: " + " > ".join(ps) + "."
    return soru, cevap


def ornek_kiyas(rng):
    t_idx = rng.randrange(len(EG_KIYAS))
    sab, ans = EG_KIYAS[t_idx]
    A, B, P, Ps, Po = rng.choice(EG_KIYAS_VERI)
    X, Y = rng.choice(EG_KOSUL)
    K = rng.choice(EG_ISIMLER)
    M1, M2 = rng.sample(EG_SEHIR, 2)
    R1, R2 = rng.sample(EG_RENK, 2)
    soru = sab.format(A=A, A_tek=A[:-3] if A.endswith("ler") or A.endswith("lar") else A, B=B, P=P, P_soru=Ps, P_olmsz=Po, X=X, Y=Y, K=K, M1=M1, M2=M2, R1=R1, R2=R2)
    cevap = f"{ans}. Verilen öncüllerden bu sonuç doğrudan çıkar."
    return soru, cevap


def ornek_aritmetik(rng):
    nesne = rng.choice(EG_NESNELER)
    if rng.random() < 0.55:
        a = rng.randint(3, 25)
        b = rng.randint(1, 15)
        c = rng.randint(1, min(a + b - 1, 12))
        ans = a + b - c
        soru = f"Bir kutuda {a} {nesne} vardı. Kutuya {b} {nesne} daha eklendi, sonra {c} {nesne} çıkarıldı. Kutuda kaç {nesne} kaldı?"
        cevap = f"Kutuda kalan {nesne} sayısı {ans}." if rng.random() < 0.6 else f"Önce {a} + {b} = {a + b} olur, sonra {a + b} - {c} = {ans} kalır. Kalan {nesne} sayısı {ans}."
    else:
        a = rng.randint(8, 25)
        b, c = rng.randint(2, 12), rng.randint(1, 9)
        d = rng.randint(1, 10)
        e = rng.randint(1, min(a + b - c + d - 1, 9))
        ans = a + b - c + d - e
        soru = f"Bir depoda {a} {nesne} vardı. İlk gün {b} {nesne} geldi ve {c} {nesne} gitti. İkinci gün {d} {nesne} geldi ve {e} {nesne} gitti. Depoda kaç {nesne} kaldı?"
        cevap = f"Depoda kalan {nesne} sayısı {ans}." if rng.random() < 0.6 else f"İlk gün {a+b-c}, ikinci gün {ans} kalır. Kalan {nesne} sayısı {ans}."
    return soru, cevap


def muhakeme_cifti_uret(rng):
    r = rng.random()
    if r < 0.25:
        return ornek_3nesne(rng)
    elif r < 0.50:
        return ornek_5nesne(rng)
    elif r < 0.70:
        return ornek_yazmac_ve_kod(rng)
    elif r < 0.80:
        return ornek_siralama(rng)
    elif r < 0.90:
        return ornek_kiyas(rng)
    else:
        return ornek_aritmetik(rng)


def muhakeme_satir_paket(tok, B, T, rng):
    """Çok alanlı muhakeme/kod Q&A akışını T+1 tokenlık yoğun satırlara paketler."""
    out = np.zeros((B, T + 1), dtype=np.int64)
    for b in range(B):
        satir = []
        while len(satir) < T + 1:
            s, c = muhakeme_cifti_uret(rng)
            satir.extend([SORU_TOK] + list(tok.kodla(s)) + [CEVAP_TOK] + list(tok.kodla(c)) + [SON_TOK])
        out[b] = satir[:T + 1]
    return torch.from_numpy(out)


def karma_sft_yigini(tok, eg_duz, eg_of, eg_cb, B, T, rng, muhakeme_oran=0.55):
    """Dengeli SFT yığını: %55 6-kategori muhakeme/kod + %45 temiz Türkçe-Alpaca Q&A (soru maskeli)."""
    N_qa = len(eg_cb)
    X = np.full((B, T), PAD_TOK, dtype=np.int64)
    Y = np.full((B, T), -100, dtype=np.int64)
    for b in range(B):
        if rng.random() < muhakeme_oran:
            s, c = muhakeme_cifti_uret(rng)
            s_ids = list(tok.kodla(s))
            c_ids = list(tok.kodla(c))
            seq = [SORU_TOK] + s_ids + [CEVAP_TOK] + c_ids + [SON_TOK]
            cb = len(s_ids) + 1
        else:
            idx = rng.randrange(N_qa)
            a, e = int(eg_of[idx]), int(eg_of[idx + 1])
            seq = eg_duz[a:e].tolist()
            cb = int(eg_cb[idx])
        L = min(len(seq) - 1, T)
        if L <= 1:
            continue
        X[b, :L] = seq[:L]
        if cb < L:
            Y[b, cb:L] = seq[cb + 1:L + 1]
    return torch.from_numpy(X), torch.from_numpy(Y)


def orta_egitim(ad="cinar_150m_akil", adim=4000, B=8, grad_accum=3, T=256, ssl_w=0.35, ent_esik=1.95, lr_adam=6e-4, lr_muon=0.006, devam=False, cihaz="xpu", tohum=7):
    dev = torch.device(cihaz)
    torch.manual_seed(tohum)
    rng = random.Random(900000 + tohum * 1009)
    tok = Tokenizer(TOK_YOL)

    eg_arr = np.memmap(os.path.join(VERI_DIR, "temiz_tr_egitim.u16"), dtype=np.uint16, mode="r")
    val_arr = np.memmap(os.path.join(VERI_DIR, "temiz_tr_val.u16"), dtype=np.uint16, mode="r")
    sft_duz, sft_of, _ = sft_yukle(os.path.join(VERI_DIR, "sohbet_sft_egitim.npz"))
    with np.load(r"E:\code\dusun\veri\dusun_veri.npz") as z:
        pb = z["bayt"].astype(np.int64)

    bas_yol = os.path.join(CIKTI_DIR, f"{ad}_base.pt") if devam else os.path.join(CIKTI_DIR, "cinar_150m_base.pt")
    ck = torch.load(bas_yol, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    M = CinarSohbetModel(**cfg).to(dev)
    M.load_state_dict(ck["model"])
    n_par = sum(p.numel() for p in M.parameters())

    opts = opt_kur(M, lr_adam=lr_adam, lr_muon=lr_muon, wd=0.01)
    bf16 = (dev.type == "xpu")

    # b[0].lie (SO(5)) kancası — %100 görev-işaretsiz Entropi-Kapılı SSL-ProtoCE!
    state_box = [None]
    def cap(mod, inp, out):
        if torch.is_grad_enabled() and M.training:
            state_box[0] = out[1]
    hook = M.b[0].lie.register_forward_hook(cap)

    print(f"\n=== {ad.upper()} ORTA-EĞİTİM (SSL-ProtoCE + TEMİZ TR + KOD + MUHAKEME) ===", flush=True)
    print(f"  başlangıç={bas_yol} | param={n_par/1e6:.2f}M | adim={adim} B={B}x{grad_accum} ({adim*B*grad_accum*T/1e6:.1f}M yeni token) | ssl_w={ssl_w} H<{ent_esik}", flush=True)
    v0 = val_bpb_olc(M, val_arr, pb, dev, B=8, T=256, n_batch=24, bf16=bf16)
    print(f"  Başlangıç temiz_val_BPB={v0:.4f}", flush=True)

    t0 = time.time()
    gecmis = [{"adim": 0, "sn": 0.0, "val_bpb": v0}]
    # Taze görülmemiş temiz Türkçe dilim aralığı (15M..55M):
    tr_bas = 15_000_000
    tr_son = len(eg_arr) - T - 2

    for st in range(1, adim + 1):
        lr_s = min(1.0, st / 150.0) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * st / adim)))
        for o in opts:
            o.param_groups[0]["lr"] = o.param_groups[0]["lr0"] * lr_s
            o.zero_grad(set_to_none=True)

        nll_acc, pce_acc, k_last = 0.0, 0.0, 0
        for ga in range(grad_accum):
            # Her mikro-yığında (B=8): 4 temiz Türkçe + 1 Q&A + 3 Muhakeme/Kod (toplam ~%50 TR, %12.5 QA, %37.5 Muhakeme/Kod)
            b_tr, b_qa, b_mu = 4, 1, 3
            starts = [rng.randrange(tr_bas, tr_son) for _ in range(b_tr)]
            x_tr = torch.tensor(np.stack([eg_arr[s:s + T + 1].astype(np.int64) for s in starts]), dtype=torch.long)
            x_qa = sft_duz_paket(sft_duz, sft_of, b_qa, T, rng)
            x_mu = muhakeme_satir_paket(tok, b_mu, T, rng)
            xb = torch.cat([x_tr, x_qa, x_mu], dim=0).to(dev)

            state_box[0] = None
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
                lg = M(xb[:, :-1])
                nll = F.cross_entropy(lg.float().flatten(0, 1), xb[:, 1:].flatten())

            if ssl_w > 0.0 and state_box[0] is not None:
                with torch.no_grad():
                    lp = F.log_softmax(lg.detach().float(), dim=-1)
                    ent = -(lp.exp() * lp).sum(-1)
                    pm = ent < ent_esik
                pce, _, _, k_akt = ssl_nexttok_proto_ce(state_box[0], xb, tau=0.04, max_k=96, max_cnt=48, pos_mask=pm)
                loss = (nll + ssl_w * pce) / grad_accum
                pce_acc += float(pce.item()) / grad_accum
                k_last = k_akt
            else:
                loss = nll / grad_accum

            loss.backward()
            nll_acc += float(nll.item()) / grad_accum

        torch.nn.utils.clip_grad_norm_(M.parameters(), 1.0)
        for o in opts:
            o.step()

        if st % 250 == 0 or st == adim:
            vbpb = val_bpb_olc(M, val_arr, pb, dev, B=8, T=256, n_batch=24, bf16=bf16)
            sn = round(time.time() - t0, 1)
            tok_s = round((st * B * grad_accum * T) / max(1.0, sn), 0)
            rec = {"adim": st, "sn": sn, "tok_sn": tok_s, "nll": round(nll_acc, 4), "pce": round(pce_acc, 4), "k_ssl": k_last, "val_bpb": vbpb}
            gecmis.append(rec)
            print(f"  st={st:4d}/{adim} ({sn:6.1f}s | {tok_s:5.0f} tok/s) nll={nll_acc:.3f} ssl_pce={pce_acc:.3f}(K={k_last}) | temiz_val_BPB={vbpb:.4f}", flush=True)

        if st % 1000 == 0 or st == adim:
            pt_yol = os.path.join(CIKTI_DIR, f"{ad}_base.pt")
            torch.save({
                "ad": ad, "cfg": cfg, "param": n_par, "durum_O1": M.durum_sayisi(),
                "model": {k: v.cpu() for k, v in M.state_dict().items()},
                "gecmis": gecmis,
            }, pt_yol)
            print(f"  Ara kayıt kaydedildi: {pt_yol}", flush=True)

    hook.remove()
    return os.path.join(CIKTI_DIR, f"{ad}_base.pt"), gecmis


def akil_sft(ad="cinar_150m_akil", adim=1600, B=8, grad_accum=2, T=256, ssl_w=0.25, ent_esik=1.95, cihaz="xpu", tohum=9):
    dev = torch.device(cihaz)
    torch.manual_seed(tohum)
    rng = random.Random(950000 + tohum * 733)
    tok = Tokenizer(TOK_YOL)

    base_yol = os.path.join(CIKTI_DIR, f"{ad}_base.pt")
    ck = torch.load(base_yol, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    M = CinarSohbetModel(**cfg).to(dev)
    M.load_state_dict(ck["model"])

    eg_duz, eg_of, eg_cb = sft_yukle(os.path.join(VERI_DIR, "sohbet_sft_egitim.npz"))
    va_duz, va_of, va_cb = sft_yukle(os.path.join(VERI_DIR, "sohbet_sft_val.npz"))
    opts = opt_kur(M, lr_adam=1.5e-4, lr_muon=0.0015, wd=0.0)
    bf16 = (dev.type == "xpu")

    state_box = [None]
    hook = M.b[0].lie.register_forward_hook(lambda mod, inp, out: state_box.__setitem__(0, out[1]) if (torch.is_grad_enabled() and M.training) else None)

    print(f"\n=== {ad.upper()} SFT: DENGELİ MUHAKEME + TÜRKÇE SOHBET ===", flush=True)
    v0 = sft_val_olc(M, va_duz, va_of, va_cb, dev, B=8, T=T, n_batch=20, bf16=bf16)
    print(f"  Başlangıç SFT val_loss={v0:.4f}", flush=True)

    t0 = time.time()
    gecmis = [{"adim": 0, "sn": 0.0, "val_loss": v0}]
    for st in range(1, adim + 1):
        lr_s = min(1.0, st / 80.0) * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * st / adim)))
        for o in opts:
            o.param_groups[0]["lr"] = o.param_groups[0]["lr0"] * lr_s
            o.zero_grad(set_to_none=True)

        loss_acc = 0.0
        for _ in range(grad_accum):
            X, Y = karma_sft_yigini(tok, eg_duz, eg_of, eg_cb, B, T, rng, muhakeme_oran=0.55)
            X, Y = X.to(dev), Y.to(dev)
            state_box[0] = None
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
                lg = M(X)
                ce = F.cross_entropy(lg.float().flatten(0, 1), Y.flatten(), ignore_index=-100)
            if ssl_w > 0.0 and state_box[0] is not None:
                with torch.no_grad():
                    lp = F.log_softmax(lg.detach().float(), dim=-1)
                    ent = -(lp.exp() * lp).sum(-1)
                    pm = (ent < ent_esik) & (Y != -100)
                # Yalnız cevap konumlarında (-100 olmayan) düşük-entropi SSL-ProtoCE:
                tok_pad = torch.cat([X[:, :1], torch.where(Y >= 0, Y, torch.zeros_like(Y))], dim=1)
                pce, _, _, _ = ssl_nexttok_proto_ce(state_box[0], tok_pad, tau=0.04, max_k=64, max_cnt=48, pos_mask=pm)
                loss = (ce + ssl_w * pce) / grad_accum
            else:
                loss = ce / grad_accum
            loss.backward()
            loss_acc += float(ce.item()) / grad_accum

        torch.nn.utils.clip_grad_norm_(M.parameters(), 1.0)
        for o in opts:
            o.step()

        if st % 400 == 0 or st == adim:
            vl = sft_val_olc(M, va_duz, va_of, va_cb, dev, B=8, T=T, n_batch=20, bf16=bf16)
            sn = round(time.time() - t0, 1)
            rec = {"adim": st, "sn": sn, "train_ce": round(loss_acc, 4), "val_loss": vl}
            gecmis.append(rec)
            print(f"  SFT st={st:4d}/{adim} ({sn:5.1f}s) train_ce={loss_acc:.4f} | val_loss={vl:.4f}", flush=True)

    hook.remove()
    pt_yol = os.path.join(CIKTI_DIR, f"{ad}_sft.pt")
    torch.save({
        "ad": ad, "cfg": cfg, "param": ck["param"], "durum_O1": ck["durum_O1"],
        "model": {k: v.cpu() for k, v in M.state_dict().items()},
        "base_gecmis": ck.get("gecmis", []),
        "sft_gecmis": gecmis,
    }, pt_yol)
    print(f"  SFT ağırlık kaydedildi: {pt_yol}", flush=True)
    return pt_yol, gecmis


def duman_testi():
    rng = random.Random(123)
    tok = Tokenizer(TOK_YOL)
    for fn in (ornek_3nesne, ornek_5nesne, ornek_yazmac_ve_kod, ornek_siralama, ornek_kiyas, ornek_aritmetik):
        s, c = fn(rng)
        assert len(s) > 10 and len(c) > 5
    xb = muhakeme_satir_paket(tok, 2, 64, rng)
    assert xb.shape == (2, 65)
    print("CINAR-150M-AKIL VERI VE DUMAN TESTI GECTI!", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ad", default="cinar_150m_akil")
    p.add_argument("--asama", choices=["orta", "sft", "hepsi"], default="hepsi")
    p.add_argument("--adim_orta", type=int, default=4000)
    p.add_argument("--adim_sft", type=int, default=1600)
    p.add_argument("--ssl_w", type=float, default=0.35)
    p.add_argument("--devam", action="store_true")
    p.add_argument("--vram", type=float, default=0.65)
    p.add_argument("--cihaz", default="xpu")
    p.add_argument("--duman", action="store_true")
    a = p.parse_args()

    if a.duman:
        duman_testi()
        sys.exit(0)

    if a.cihaz == "xpu" and torch.xpu.is_available():
        torch.xpu.set_per_process_memory_fraction(a.vram)

    if a.asama in ("orta", "hepsi"):
        orta_egitim(ad=a.ad, adim=a.adim_orta, ssl_w=a.ssl_w, devam=a.devam, cihaz=a.cihaz)
    if a.asama in ("sft", "hepsi"):
        akil_sft(ad=a.ad, adim=a.adim_sft, cihaz=a.cihaz)
