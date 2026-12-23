"""ÇINAR-150M-Akıl v2: Post-Attention SO(5) (b[2] + b[4]) Entropi-Kapılı SSL-ProtoCE + Sıfır-Sızıntılı v2 Müfredatı.

v1 Mekanistik Teşhisinden Gelen 4 Cerrahi İyileştirme:
  1) Post-Attention SO(5) SSL-ProtoCE (b[2].lie + b[4].lie):
       v1'de b[0].lie ham tokenlara baktığı için 10 tokenlık Türkçe hamle öbeklerini ("sol ve orta bardak")
       göremiyordu ve b[2..10] ikili kapıları 0.05'te kilitli kaldı. v2'de %100 görev-işaretsiz
       Entropi-Kapılı SSL-ProtoCE (H < 1.95) SWAX (b[1], b[3]) SONRASINDAKİ b[2].lie ve b[4].lie
       üzerine takılır (lr_lie=2e-3, kapi_b=-1.5 başlangıç dürtüsü -> doğal dil öbeği sonrası SO(5) açılır!).
  2) İsim/Varlık Ezberini Kırma:
       Sıralama testinde v1'deki 16 sabit isim ("Mert/Zeynep" ezberi) yerine 180+ çeşitli Türkçe/yapay
       isim + 3..5 kişilik zincirler (test Ali..Leyla ve OOD Tolga..Seda ile 0 çakışma!).
  3) Uzun Ufuk > W=64 Zorlaması:
       3-Nesne 1..16 hamle (>150 token > W=64!) ve 5-Nesne 1..12 hamle (>120 token > W=64!) eğitimiyle
       yerel SWAX penceresinin yetmediği yerde SO(5)'in devreye girmesi zorunlu kılınır.
  4) Zengin Mantık + Çok-Adımlı Aritmetik + Çeşitli Yazmaçlar:
       24 dengeli (50/50 Evet/Hayır) kıyas/koşul şablonu, 2..4 adımlı çeşitli aritmetik hikayeleri,
       2..8 adımlı 6 farklı değişken üçlüsü (OOD P,Q,R hariç!).

Bütçe: cinar_150m_base.pt (14.75M temiz TR) + 3.200 adım v2 orta-eğitim (19.66M token) = 34.41M toplam token
       + 1.600 adım dengeli SFT (eşit bütçe bazları Transformer-150M ve DeltaProduct-150M ile birebir!).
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
VERI_DIR = r"E:\cinar_veri"
TOK_YOL = r"E:\code\turkce_llm\tok\t4\a8b.ekt"
sys.path[:0] = [CINAR_DIR, r"E:\code\turkce_llm\tok"]

from ekintok import Tokenizer  # noqa: E402
from katmanlar import Muon  # noqa: E402
from cinar_sohbet import (  # noqa: E402
    CinarSohbetModel, V_SOHBET, SORU_TOK, CEVAP_TOK, SON_TOK, PAD_TOK,
    sft_yukle, sft_duz_paket, val_bpb_olc, sft_val_olc,
)
from sinav_ssl_proto import ssl_nexttok_proto_ce  # noqa: E402


# Test isimleri (Ali,Burak,Cem,Deniz,Emre,Furkan,Gizem,Hande,Kerem,Leyla) ve
# OOD isimleri (Tolga,Pınar,Serkan,Ece,Barış,Yeliz,Hakan,Melis,Onur,Seda) HARİÇ 160+ isim:
_TEST_YASAK = {
    "Ali", "Burak", "Cem", "Deniz", "Emre", "Furkan", "Gizem", "Hande", "Kerem", "Leyla",
    "Tolga", "Pınar", "Serkan", "Ece", "Barış", "Yeliz", "Hakan", "Melis", "Onur", "Seda",
}
_HECE1 = ["Al", "Ar", "Ay", "Ba", "Be", "Bo", "Ca", "Da", "De", "Di", "Do", "Ef", "El", "Er", "Es", "Fa", "Go", "Gu", "Ha", "Il", "Ka", "Ko", "Ku", "Ma", "Me", "Mi", "Mu", "Na", "Ne", "Ni", "Ok", "Or", "Oz", "Sa", "Se", "Si", "Su", "Ta", "Tu", "Um", "Ya", "Yi", "Za", "Ze"]
_HECE2 = ["an", "ar", "at", "ay", "da", "de", "di", "em", "en", "er", "es", "et", "in", "ir", "is", "it", "kan", "la", "le", "li", "ma", "me", "na", "ne", "nur", "ra", "re", "sa", "su", "ta", "un", "ur", "ya", "za"]
EG_ISIMLER_V2 = sorted(list({
    "Mert", "Selin", "Kaan", "Zeynep", "Ozan", "Elif", "Tarık", "Buse", "Arda", "Nisa",
    "Berk", "İrem", "Can", "Derya", "Umut", "Sude", "Yusuf", "Defne", "Kuzey", "Miray",
    "Eymen", "Azra", "Ömer", "Nehir", "Batu", "Eylül", "Alp", "Ceren", "Doruk", "Duru",
    "Tuna", "Ilgın", "Koray", "Naz", "Sinan", "Damla", "Uğur", "Gamze", "Volkan", "Cansu",
    "Erdem", "Betül", "Oğuz", "Kübra", "Taha", "Büşra", "Fırat", "Tuğba", "İlker", "Merve",
    "Levent", "Aslı", "Murat", "Bahar", "Kemal", "Şeyma", "Orhan", "Dilek", "Selim", "Nihan",
    "Cihan", "Özge", "Kadir", "Pelin", "Yasin", "Berna", "Bora", "Simge", "Rıza", "Sibel",
    "Tamer", "Funda", "Nejat", "Aylin", "Ercan", "Tülay", "Faruk", "Zuhal", "Nihat", "Gül",
    "Metin", "Nalan", "Haluk", "Serap", "Zafer", "Belgin", "Suat", "Canan", "Vedat", "Ebru",
    "Rıfat", "Filiz", "Çetin", "Sevil", "Akın", "Lale", "Oktay", "Mine", "Kaya", "Oya",
    *[h1 + h2 for h1 in _HECE1[:20] for h2 in _HECE2[:6]],
} - _TEST_YASAK))

EG_OZELLIK_V2 = [
    ("uzundur", "en uzun", "en kısa"),
    ("kısadır", "en kısa", "en uzun"),
    ("yaşlıdır", "en yaşlı", "en genç"),
    ("gençtir", "en genç", "en yaşlı"),
    ("hızlıdır", "en hızlı", "en yavaş"),
    ("ağırdır", "en ağır", "en hafif"),
    ("büyüktür", "en büyük", "en küçük"),
    ("çalışkandır", "en çalışkan", "en tembel"),
    ("yüksektedir", "en yüksekte", "en alçakta"),
    ("yakındır", "en yakın", "en uzak"),
    ("pahalıdır", "en pahalı", "en ucuz"),
    ("güçlüdür", "en güçlü", "en zayıf"),
]

# Test ("elma") ve OOD ("yolcu", "tren") HARİÇ 16 nesne & 8 mekan:
EG_NESNE_V2 = ["kalem", "kitap", "ceviz", "portakal", "bilye", "fındık", "defter", "boncuk", "silgi", "misket", "armut", "kiraz", "kart", "top", "pul", "taş"]
EG_MEKAN_V2 = [
    ("Bir kutuda", "Kutuya", "eklendi", "çıkarıldı", "Kutuda"),
    ("Bir depoda", "Depoya", "geldi", "gitti", "Depoda"),
    ("Bir sınıfta", "Sınıfa", "getirildi", "alındı", "Sınıfta"),
    ("Bir rafta", "Rafa", "konuldu", "kaldırıldı", "Rafta"),
    ("Bir çantada", "Çantaya", "atıldı", "çıkarıldı", "Çantada"),
    ("Bir masada", "Masaya", "bırakıldı", "toplanıldı", "Masada"),
]

# Zengin, %50 Evet / %50 Hayır dengeli mantık havuzu (testteki 16 soruyla 0 çakışma!):
EG_KATEGORI = [
    ("kediler", "kedi", "miyavlar", "miyavlar mı", "uçamaz", "uçabilir mi"),
    ("çiçekler", "papatya", "kök salar", "kök salar mı", "yürüyemez", "yürüyebilir mi"),
    ("gezegenler", "Mars", "yörüngede döner", "yörüngede döner mi", "konuşamaz", "konuşabilir mi"),
    ("metaller", "demir", "elektrik iletir", "elektrik iletir mi", "yüzemez", "yüzebilir mi"),
    ("ağaçlar", "meşe", "yaprak açar", "yaprak açar mı", "koşamaz", "koşabilir mi"),
    ("yıldızlar", "Vega", "ışık yayar", "ışık yayar mı", "uyuyamaz", "uyuyabilir mi"),
    ("araçlar", "otobüs", "hareket eder", "hareket eder mi", "nefes alamaz", "nefes alabilir mi"),
    ("böcekler", "karınca", "altı bacaklıdır", "altı bacaklı mıdır", "okuyamaz", "okuyabilir mi"),
    ("sürüngenler", "kertenkele", "soğukkanlıdır", "soğukkanlı mıdır", "süt veremez", "süt verebilir mi"),
    ("müzik aletleri", "keman", "ses çıkarır", "ses çıkarır mı", "büyüyemez", "büyüyebilir mi"),
]
EG_KOSUL_V2 = [
    ("kar yağarsa", "kar yağdı", "kar yağdı mı", "yollar kapanır", "yollar kapandı mı", "yollar açık (kapanmadı)"),
    ("zil çalarsa", "zil çaldı", "zil çaldı mı", "ders başlar", "ders başlar mı", "ders başlamadı"),
    ("su kaynarsa", "su kaynadı", "su kaynadı mı", "buhar oluşur", "buhar oluşur mu", "buhar oluşmadı"),
    ("rüzgar eserse", "rüzgar esti", "rüzgar esti mi", "yapraklar sallanır", "yapraklar sallanır mı", "yapraklar hareketsiz (sallanmadı)"),
    ("alarm öterse", "alarm öttü", "alarm öttü mü", "kapı kilitlenir", "kapı kilitlenir mi", "kapı açık (kilitlenmedi)"),
    ("pil biterse", "pil bitti", "pil bitti mi", "ekran kapanır", "ekran kapanır mı", "ekran hâlâ açık"),
    ("ateş yanarsa", "ateş yandı", "ateş yandı mı", "duman çıkar", "duman çıkar mı", "duman çıkmadı"),
    ("kapı açılırsa", "kapı açıldı", "kapı açıldı mı", "içeri soğur", "içeri soğur mu", "içeri hâlâ sıcak (soğumadı)"),
]
EG_SEHIR_V2 = ["Bursa", "Antalya", "Konya", "Trabzon", "Samsun", "Eskişehir", "Gaziantep", "Kayseri", "Adana", "Mersin"]
EG_RENK_V2 = ["mavi", "sarı", "mor", "turuncu", "beyaz", "siyah", "pembe", "gri"]
EG_SEKIL_V2 = [("karelerin", "kare", "dört", "beş"), ("beşgenlerin", "beşgen", "beş", "altı"), ("altıgenlerin", "altıgen", "altı", "yedi")]


def v2_3nesne(rng):
    hamle = [
        ("sol ve orta bardak yer değiştirir", lambda s: (s[1], s[0], s[2])),
        ("orta ve sağ bardak yer değiştirir", lambda s: (s[0], s[2], s[1])),
        ("sol ve sağ bardak yer değiştirir", lambda s: (s[2], s[1], s[0])),
        ("bardaklar sola kaydırılır", lambda s: (s[1], s[2], s[0])),
        ("bardaklar sağa kaydırılır", lambda s: (s[2], s[0], s[1])),
    ]
    # 1..16 hamle (10..16 hamle W=64'ü AŞAR -> b[2]/b[4] SO(5)'i zorunlu kılar!):
    k = rng.choice([1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16])
    st = ("A", "B", "C")
    adimlar = []
    for i in range(1, k + 1):
        ac, fn = rng.choice(hamle)
        st = fn(st)
        adimlar.append(f"{i}. adımda {ac}")
    son = "".join(st)
    soru = "Başlangıçta A, B, C sırasıyla dizilmiş üç bardak var. " + "; ".join(adimlar) + ". Son durumda bardakların sırası ne olur?"
    cevap = f"Verilen {k} adım sırasıyla uygulandığında bardakların son sırası {son} olur."
    return soru, cevap


def v2_5nesne(rng):
    hamle = [
        ("1. ve 2. bardak yer değiştirir", lambda s: (s[1], s[0], s[2], s[3], s[4])),
        ("2. ve 3. bardak yer değiştirir", lambda s: (s[0], s[2], s[1], s[3], s[4])),
        ("3. ve 4. bardak yer değiştirir", lambda s: (s[0], s[1], s[3], s[2], s[4])),
        ("4. ve 5. bardak yer değiştirir", lambda s: (s[0], s[1], s[2], s[4], s[3])),
    ]
    # 1..12 hamle (8..12 hamle W=64'ü AŞAR -> b[2]/b[4] SO(5)'i zorunlu kılar!):
    k = rng.choice([1, 2, 3, 4, 5, 6, 8, 10, 12])
    st = ("A", "B", "C", "D", "E")
    adimlar = []
    for i in range(1, k + 1):
        ac, fn = rng.choice(hamle)
        st = fn(st)
        adimlar.append(f"{i}. adımda {ac}")
    son = "".join(st)
    soru = "Başlangıçta A, B, C, D, E sırasıyla dizilmiş beş bardak var. " + "; ".join(adimlar) + ". Son durumda beş bardağın sırası ne olur?"
    cevap = f"Verilen {k} adım sırasıyla uygulandığında bardakların son sırası {son} olur."
    return soru, cevap


def v2_yazmac_kod(rng):
    a, b, c = rng.randint(1, 7), rng.randint(1, 7), rng.randint(1, 7)
    a0, b0, c0 = a, b, c
    kod_mu = rng.random() < 0.25
    adim_say = rng.choice([2, 3, 4, 5, 6, 7, 8])
    # OOD (P,Q,R) HARİÇ 6 farklı değişken üçlüsü:
    v1, v2, v3 = rng.choice([("X", "Y", "Z"), ("K", "L", "M"), ("A", "B", "C"), ("D", "E", "F"), ("S", "T", "U"), ("G", "H", "J")])
    satirlar = [f"a = {a}; b = {b}; c = {c}"] if kod_mu else []
    tr_ops = []
    for _ in range(adim_say):
        op = rng.randrange(7)
        if op == 0:
            a, b = b, a; satirlar.append("a, b = b, a"); tr_ops.append(f"{v1} ile {v2} yer değiştirir")
        elif op == 1:
            b, c = c, b; satirlar.append("b, c = c, b"); tr_ops.append(f"{v2} ile {v3} yer değiştirir")
        elif op == 2:
            v = rng.randint(1, 9); a = v; satirlar.append(f"a = {v}"); tr_ops.append(f"{v1} değeri {v} yapılır")
        elif op == 3:
            v = rng.randint(1, 9); b = v; satirlar.append(f"b = {v}"); tr_ops.append(f"{v2} değeri {v} yapılır")
        elif op == 4:
            a += 1; satirlar.append("a += 1"); tr_ops.append(f"{v1} değerine 1 eklenir")
        elif op == 5:
            b += 1; satirlar.append("b += 1"); tr_ops.append(f"{v2} değerine 1 eklenir")
        else:
            if a == b:
                b, c = c, b
            satirlar.append("if a == b: b, c = c, b")
            tr_ops.append(f"eğer {v1} ile {v2} eşitse {v2} ile {v3} yer değiştirir")

    if kod_mu:
        soru = "Aşağıdaki Python kodu çalıştığında a, b, c değerleri ne olur?\n" + "\n".join(satirlar)
        cevap = f"Son durumda a={a}, b={b}, c={c} olur."
    else:
        hedef_ad, hedef_v = rng.choice([(v1, a), (v2, b), (v3, c)])
        soru = f"Başlangıçta {v1}={a0}, {v2}={b0}, {v3}={c0}. " + ", sonra ".join(tr_ops) + f". Son durumda {hedef_ad} kaç olur?"
        cevap = f"Son durumda {hedef_ad}'in değeri {hedef_v} olur."
    return soru, cevap


def v2_siralama(rng):
    n_k = rng.choice([3, 3, 4, 5])
    ps = rng.sample(EG_ISIMLER_V2, n_k)
    kars, en_cok, en_az = rng.choice(EG_OZELLIK_V2)
    en_ilk = rng.random() < 0.5
    sira = [f"{ps[i]}, {ps[i+1]}'den daha {kars}." for i in range(n_k - 1)]
    rng.shuffle(sira)
    sayi_ad = {3: "üç", 4: "dört", 5: "beş"}[n_k]
    soru = " ".join(sira) + f" Bu {sayi_ad} kişi arasında {en_cok if en_ilk else en_az} kimdir?"
    hedef = ps[0] if en_ilk else ps[-1]
    cevap = f"Doğru cevap {hedef}."
    return soru, cevap


def v2_kiyas(rng):
    tur = rng.randrange(12)
    A, At, P, Ps, Po, Pos = rng.choice(EG_KATEGORI)
    k_sa, k_oldu, k_sor, s_olur, s_sor, s_olm = rng.choice(EG_KOSUL_V2)
    K = rng.choice(EG_ISIMLER_V2)
    M1, M2 = rng.sample(EG_SEHIR_V2, 2)
    R1, R2 = rng.sample(EG_RENK_V2, 2)
    sk_cog, sk_tek, sk_dog, sk_yan = rng.choice(EG_SEKIL_V2)
    if tur == 0:
        return f"Tüm {A} {P}. {At.capitalize()} bir {At} türüdür. Buna göre {At} {Ps}?", "Evet."
    elif tur == 1:
        return f"Hiçbir {At} {Po}. Bu canlı bir {At} olduğuna göre {Pos}?", "Hayır."
    elif tur == 2:
        return f"Eğer {k_sa} {s_olur}. Bugün {k_oldu}. {s_sor.capitalize()}?", "Evet."
    elif tur == 3:
        return f"Eğer {k_sa} {s_olur}. {s_olm.capitalize()}. {k_sor.capitalize()}?", "Hayır."
    elif tur == 4:
        return f"{K} ya {M1}'da ya {M2}'dadır. {K} {M1}'da değildir. {K} {M2}'da mıdır?", "Evet."
    elif tur == 5:
        return f"{K} ya {M1}'da ya {M2}'dadır. {K} {M1}'dadır. {K} {M2}'da mıdır?", "Hayır."
    elif tur == 6:
        return f"Sadece kartı olanlar salona girebilir. {K} kartını unuttu (kartı yok). {K} salona girebilir mi?", "Hayır."
    elif tur == 7:
        return f"Sadece kartı olanlar salona girebilir. {K}'nin kartı var. {K} salona girebilir mi?", "Evet."
    elif tur == 8:
        return f"Tüm {sk_cog} {sk_dog} kenarı vardır. Bu şekil bir {sk_tek}dir. Bu şeklin {sk_yan} kenarı var mıdır?", "Hayır."
    elif tur == 9:
        return f"Tüm {sk_cog} {sk_dog} kenarı vardır. Bu şekil bir {sk_tek}dir. Bu şeklin {sk_dog} kenarı var mıdır?", "Evet."
    elif tur == 10:
        return f"Bir torbada yalnızca {R1} toplar vardır. Torbadan rastgele bir top çekildi. Bu top {R2} olabilir mi?", "Hayır."
    else:
        n1 = rng.randint(2, 6)
        n2 = rng.randint(3, 9)
        if rng.random() < 0.5:
            return f"Her kutuda {n2} kalem vardır. {n1} kutuda toplam {n1 * n2} kalem mi vardır?", "Evet."
        else:
            return f"Her kutuda {n2} kalem vardır. {n1} kutuda toplam {n1 * n2 + rng.choice([1, 2, 3])} kalem mi vardır?", "Hayır."


def v2_aritmetik(rng):
    nesne = rng.choice(EG_NESNE_V2)
    m_bas, m_ek, v_ek, v_cik, m_son = rng.choice(EG_MEKAN_V2)
    if rng.random() < 0.45:
        a = rng.randint(4, 24)
        b = rng.randint(1, 14)
        c = rng.randint(1, min(a + b - 1, 12))
        ans = a + b - c
        soru = f"{m_bas} {a} {nesne} vardı. {m_ek} {b} {nesne} daha {v_ek}, sonra {c} {nesne} {v_cik}. {m_son} kaç {nesne} kaldı?"
        cevap = f"{m_son} kalan {nesne} sayısı {ans}."
    else:
        a = rng.randint(8, 25)
        b, c = rng.randint(2, 12), rng.randint(1, 9)
        d = rng.randint(1, 10)
        e = rng.randint(1, min(a + b - c + d - 1, 9))
        ans = a + b - c + d - e
        soru = f"{m_bas} {a} {nesne} vardı. İlk aşamada {b} {nesne} {v_ek} ve {c} {nesne} {v_cik}. İkinci aşamada {d} {nesne} {v_ek} ve {e} {nesne} {v_cik}. {m_son} kaç {nesne} kaldı?"
        cevap = f"{m_son} kalan {nesne} sayısı {ans}."
    return soru, cevap


def v2_muhakeme_cifti(rng):
    r = rng.random()
    if r < 0.24:
        return v2_3nesne(rng)
    elif r < 0.46:
        return v2_5nesne(rng)
    elif r < 0.64:
        return v2_yazmac_kod(rng)
    elif r < 0.78:
        return v2_siralama(rng)
    elif r < 0.89:
        return v2_kiyas(rng)
    else:
        return v2_aritmetik(rng)


def v2_satir_paket(tok, B, T, rng):
    out = np.zeros((B, T + 1), dtype=np.int64)
    for b in range(B):
        satir = []
        while len(satir) < T + 1:
            s, c = v2_muhakeme_cifti(rng)
            satir.extend([SORU_TOK] + list(tok.kodla(s)) + [CEVAP_TOK] + list(tok.kodla(c)) + [SON_TOK])
        out[b] = satir[:T + 1]
    return torch.from_numpy(out)


def v2_sft_yigini(tok, eg_duz, eg_of, eg_cb, B, T, rng, muhakeme_oran=0.65):
    N_qa = len(eg_cb)
    X = np.full((B, T), PAD_TOK, dtype=np.int64)
    Y = np.full((B, T), -100, dtype=np.int64)
    for b in range(B):
        if rng.random() < muhakeme_oran:
            s, c = v2_muhakeme_cifti(rng)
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


def opt_kur_v2(M, lr_adam=6e-4, lr_lie=2.0e-3, lr_muon=0.006, wd=0.01):
    """Lie + İkili Kapı parametrelerine v2.7'nin kanıtlanmış lr_lie=2e-3 hızını verir."""
    gv = [p for nm, p in M.named_parameters() if p.ndim == 2 and "gom" not in nm and ".lie." not in nm and "durum_ek" not in nm and "kapi" not in nm]
    gv_ids = {id(p) for p in gv}
    lie_p = [p for nm, p in M.named_parameters() if id(p) not in gv_ids and (".lie." in nm or "durum_ek" in nm or "kapi" in nm)]
    lie_ids = {id(p) for p in lie_p}
    ad_p = [p for p in M.parameters() if id(p) not in gv_ids and id(p) not in lie_ids]
    opts = [
        Muon(gv, lr_muon),
        torch.optim.AdamW([
            {"params": ad_p, "lr": lr_adam, "lr0": lr_adam, "weight_decay": wd},
            {"params": lie_p, "lr": lr_lie, "lr0": lr_lie, "weight_decay": 0.0},
        ], betas=(0.9, 0.98)),
    ]
    opts[0].param_groups[0]["lr0"] = lr_muon
    return opts


def orta_egitim_v2(ad="cinar_150m_akil_v2", adim=3200, B=8, grad_accum=3, T=256, ssl_w=0.30, ent_esik=1.95, cihaz="xpu", tohum=11):
    dev = torch.device(cihaz)
    torch.manual_seed(tohum)
    rng = random.Random(910000 + tohum * 1009)
    tok = Tokenizer(TOK_YOL)

    eg_arr = np.memmap(os.path.join(VERI_DIR, "temiz_tr_egitim.u16"), dtype=np.uint16, mode="r")
    val_arr = np.memmap(os.path.join(VERI_DIR, "temiz_tr_val.u16"), dtype=np.uint16, mode="r")
    sft_duz, sft_of, _ = sft_yukle(os.path.join(VERI_DIR, "sohbet_sft_egitim.npz"))
    with np.load(r"E:\code\dusun\veri\dusun_veri.npz") as z:
        pb = z["bayt"].astype(np.int64)

    bas_yol = os.path.join(CIKTI_DIR, "cinar_150m_base.pt")
    ck = torch.load(bas_yol, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    M = CinarSohbetModel(**cfg).to(dev)
    M.load_state_dict(ck["model"])
    n_par = sum(p.numel() for p in M.parameters())

    # Post-attention SO(5) katmanlarında (b[2], b[4]) kapi_b=-1.5 hafif dürtüsü (doğal metinde hâlâ %82 kapalı, ama 4x güçlü gradyan!):
    with torch.no_grad():
        for li in (2, 4):
            M.b[li].cik_kapi_b.fill_(-1.5)
            M.b[li].hipo_kapi_b.fill_(-1.5)

    opts = opt_kur_v2(M, lr_adam=6e-4, lr_lie=2.0e-3, lr_muon=0.006, wd=0.01)
    bf16 = (dev.type == "xpu")

    # POST-ATTENTION SO(5) kancaları: b[2].lie ve b[4].lie (b[1]/b[3] SWAX öbek dikkatinden SONRA!):
    s_boxes = {2: None, 4: None}
    hooks = [
        M.b[2].lie.register_forward_hook(lambda mod, inp, out: s_boxes.__setitem__(2, out[1]) if (torch.is_grad_enabled() and M.training) else None),
        M.b[4].lie.register_forward_hook(lambda mod, inp, out: s_boxes.__setitem__(4, out[1]) if (torch.is_grad_enabled() and M.training) else None),
    ]

    print(f"\n=== {ad.upper()} ORTA-EĞİTİM (POST-ATTENTION b[2]+b[4] SSL-ProtoCE + v2 MÜFREDAT) ===", flush=True)
    print(f"  başlangıç={bas_yol} | param={n_par/1e6:.2f}M | adim={adim} B={B}x{grad_accum} ({adim*B*grad_accum*T/1e6:.2f}M yeni -> {(14.75 + adim*B*grad_accum*T/1e6):.2f}M toplam)", flush=True)
    v0 = val_bpb_olc(M, val_arr, pb, dev, B=8, T=256, n_batch=24, bf16=bf16)
    print(f"  Başlangıç temiz_val_BPB={v0:.4f}", flush=True)

    t0 = time.time()
    gecmis = [{"adim": 0, "sn": 0.0, "val_bpb": v0}]
    tr_bas, tr_son = 15_000_000, len(eg_arr) - T - 2

    for st in range(1, adim + 1):
        lr_s = min(1.0, st / 150.0) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * st / adim)))
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["lr0"] * lr_s
            o.zero_grad(set_to_none=True)

        nll_acc, pce2_acc, pce4_acc = 0.0, 0.0, 0.0
        for ga in range(grad_accum):
            # 3 temiz TR + 1 Q&A + 4 v2 Muhakeme/Kod (%37.5 TR + %12.5 QA + %50 Muhakeme/Kod)
            starts = [rng.randrange(tr_bas, tr_son) for _ in range(3)]
            x_tr = torch.tensor(np.stack([eg_arr[s:s + T + 1].astype(np.int64) for s in starts]), dtype=torch.long)
            x_qa = sft_duz_paket(sft_duz, sft_of, 1, T, rng)
            x_mu = v2_satir_paket(tok, 4, T, rng)
            xb = torch.cat([x_tr, x_qa, x_mu], dim=0).to(dev)

            s_boxes[2] = None
            s_boxes[4] = None
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
                lg = M(xb[:, :-1])
                nll = F.cross_entropy(lg.float().flatten(0, 1), xb[:, 1:].flatten())

            if ssl_w > 0.0 and s_boxes[2] is not None and s_boxes[4] is not None:
                with torch.no_grad():
                    lp = F.log_softmax(lg.detach().float(), dim=-1)
                    ent = -(lp.exp() * lp).sum(-1)
                    pm = ent < ent_esik
                pce2, _, _, _ = ssl_nexttok_proto_ce(s_boxes[2], xb, tau=0.04, max_k=96, max_cnt=48, pos_mask=pm)
                pce4, _, _, _ = ssl_nexttok_proto_ce(s_boxes[4], xb, tau=0.04, max_k=96, max_cnt=48, pos_mask=pm)
                loss = (nll + (0.5 * ssl_w) * (pce2 + pce4)) / grad_accum
                pce2_acc += float(pce2.item()) / grad_accum
                pce4_acc += float(pce4.item()) / grad_accum
            else:
                loss = nll / grad_accum

            loss.backward()
            nll_acc += float(nll.item()) / grad_accum

        torch.nn.utils.clip_grad_norm_(M.parameters(), 1.0)
        for o in opts:
            o.step()

        if st % 400 == 0 or st == adim:
            vbpb = val_bpb_olc(M, val_arr, pb, dev, B=8, T=256, n_batch=24, bf16=bf16)
            sn = round(time.time() - t0, 1)
            tok_s = round((st * B * grad_accum * T) / max(1.0, sn), 0)
            c2 = float(torch.sigmoid(M.b[2].cik_kapi_b).mean().item())
            c4 = float(torch.sigmoid(M.b[4].cik_kapi_b).mean().item())
            rec = {"adim": st, "sn": sn, "tok_sn": tok_s, "nll": round(nll_acc, 4), "pce2": round(pce2_acc, 4), "pce4": round(pce4_acc, 4), "val_bpb": vbpb, "kapi2": round(c2, 4), "kapi4": round(c4, 4)}
            gecmis.append(rec)
            print(f"  st={st:4d}/{adim} ({sn:6.1f}s | {tok_s:5.0f} tok/s) nll={nll_acc:.3f} pce2={pce2_acc:.3f} pce4={pce4_acc:.3f} k2={c2:.3f} k4={c4:.3f} | val_BPB={vbpb:.4f}", flush=True)

        if st % 1600 == 0 or st == adim:
            pt_yol = os.path.join(CIKTI_DIR, f"{ad}_base.pt")
            torch.save({
                "ad": ad, "cfg": cfg, "param": n_par, "durum_O1": M.durum_sayisi(),
                "model": {k: v.cpu() for k, v in M.state_dict().items()},
                "gecmis": gecmis,
            }, pt_yol)
            print(f"  Ara kayıt kaydedildi: {pt_yol}", flush=True)

    for h in hooks:
        h.remove()
    return os.path.join(CIKTI_DIR, f"{ad}_base.pt"), gecmis


def akil_sft_v2(ad="cinar_150m_akil_v2", adim=1600, B=8, grad_accum=2, T=256, ssl_w=0.30, ent_esik=1.95, cihaz="xpu", tohum=13):
    dev = torch.device(cihaz)
    torch.manual_seed(tohum)
    rng = random.Random(960000 + tohum * 733)
    tok = Tokenizer(TOK_YOL)

    base_yol = os.path.join(CIKTI_DIR, f"{ad}_base.pt")
    ck = torch.load(base_yol, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    M = CinarSohbetModel(**cfg).to(dev)
    M.load_state_dict(ck["model"])

    eg_duz, eg_of, eg_cb = sft_yukle(os.path.join(VERI_DIR, "sohbet_sft_egitim.npz"))
    va_duz, va_of, va_cb = sft_yukle(os.path.join(VERI_DIR, "sohbet_sft_val.npz"))
    opts = opt_kur_v2(M, lr_adam=1.5e-4, lr_lie=8.0e-4, lr_muon=0.0015, wd=0.0)
    bf16 = (dev.type == "xpu")

    s_boxes = {2: None, 4: None}
    hooks = [
        M.b[2].lie.register_forward_hook(lambda mod, inp, out: s_boxes.__setitem__(2, out[1]) if (torch.is_grad_enabled() and M.training) else None),
        M.b[4].lie.register_forward_hook(lambda mod, inp, out: s_boxes.__setitem__(4, out[1]) if (torch.is_grad_enabled() and M.training) else None),
    ]

    print(f"\n=== {ad.upper()} SFT: DENGELİ v2 MUHAKEME + TÜRKÇE SOHBET ===", flush=True)
    v0 = sft_val_olc(M, va_duz, va_of, va_cb, dev, B=8, T=T, n_batch=20, bf16=bf16)
    print(f"  Başlangıç SFT val_loss={v0:.4f}", flush=True)

    t0 = time.time()
    gecmis = [{"adim": 0, "sn": 0.0, "val_loss": v0}]
    for st in range(1, adim + 1):
        lr_s = min(1.0, st / 80.0) * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * st / adim)))
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["lr0"] * lr_s
            o.zero_grad(set_to_none=True)

        ce_acc = 0.0
        for _ in range(grad_accum):
            X, Y = v2_sft_yigini(tok, eg_duz, eg_of, eg_cb, B, T, rng, muhakeme_oran=0.65)
            X, Y = X.to(dev), Y.to(dev)
            s_boxes[2] = None
            s_boxes[4] = None
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
                lg = M(X)
                ce = F.cross_entropy(lg.float().flatten(0, 1), Y.flatten(), ignore_index=-100)
            if ssl_w > 0.0 and s_boxes[2] is not None and s_boxes[4] is not None:
                with torch.no_grad():
                    lp = F.log_softmax(lg.detach().float(), dim=-1)
                    ent = -(lp.exp() * lp).sum(-1)
                    pm = (ent < ent_esik) & (Y != -100)
                tok_pad = torch.cat([X[:, :1], torch.where(Y >= 0, Y, torch.zeros_like(Y))], dim=1)
                pce2, _, _, _ = ssl_nexttok_proto_ce(s_boxes[2], tok_pad, tau=0.04, max_k=64, max_cnt=48, pos_mask=pm)
                pce4, _, _, _ = ssl_nexttok_proto_ce(s_boxes[4], tok_pad, tau=0.04, max_k=64, max_cnt=48, pos_mask=pm)
                loss = (ce + (0.5 * ssl_w) * (pce2 + pce4)) / grad_accum
            else:
                loss = ce / grad_accum
            loss.backward()
            ce_acc += float(ce.item()) / grad_accum
        torch.nn.utils.clip_grad_norm_(M.parameters(), 1.0)
        for o in opts:
            o.step()

        if st % 400 == 0 or st == adim:
            vl = sft_val_olc(M, va_duz, va_of, va_cb, dev, B=8, T=T, n_batch=20, bf16=bf16)
            sn = round(time.time() - t0, 1)
            gecmis.append({"adim": st, "sn": sn, "train_ce": round(ce_acc, 4), "val_loss": vl})
            print(f"  SFT st={st:4d}/{adim} ({sn:5.1f}s) train_ce={ce_acc:.4f} | val_loss={vl:.4f}", flush=True)

    for h in hooks:
        h.remove()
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
    rng = random.Random(42)
    tok = Tokenizer(TOK_YOL)
    assert len(EG_ISIMLER_V2) >= 180 and len(set(EG_ISIMLER_V2) & _TEST_YASAK) == 0
    for fn in (v2_3nesne, v2_5nesne, v2_yazmac_kod, v2_siralama, v2_kiyas, v2_aritmetik):
        s, c = fn(rng)
        assert len(s) > 10 and len(c) > 2
    xb = v2_satir_paket(tok, 2, 128, rng)
    assert xb.shape == (2, 129)
    print(f"CINAR-150M-AKIL v2 DUMAN TESTI GECTI! (isim={len(EG_ISIMLER_V2)}, 0 test çakışması)", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ad", default="cinar_150m_akil_v2")
    p.add_argument("--asama", choices=["orta", "sft", "hepsi"], default="hepsi")
    p.add_argument("--adim_orta", type=int, default=3200)
    p.add_argument("--adim_sft", type=int, default=1600)
    p.add_argument("--ssl_w", type=float, default=0.30)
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
        orta_egitim_v2(ad=a.ad, adim=a.adim_orta, ssl_w=a.ssl_w, cihaz=a.cihaz)
    if a.asama in ("sft", "hepsi"):
        akil_sft_v2(ad=a.ad, adim=a.adim_sft, ssl_w=a.ssl_w, cihaz=a.cihaz)
