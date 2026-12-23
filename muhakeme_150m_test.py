"""ÇINAR-150M Kapsamlı Muhakeme ve Mantık Sınavı (3 Nesne, 5 Nesne, Durum Güncelleme, Sıralama, Kıyas, Aritmetik).

Her kategoride İKİ ölçüm birlikte raporlanır (sıfır hile, dürüst ölçüm):
  1) Serbest Üretim (Greedy Generation): Modelin doğrudan ürettiği Türkçe metinde doğru cevabın çıkması.
  2) Zorunlu Seçim (Log-Olasılık Puanlaması): Geçerli aday cevapların (ör. 6 permütasyon, 120 permütasyon,
     Evet/Hayır, 3-4 kişi) koşullu log-olasılığıyla en yüksek puanlı adayın seçilmesi (MMLU/BIG-Bench standardı).

Ayrıca 5-nesne (S_5) testinde tam 120-durum doğruluğu yanında parite doğruluğu (%50 şans) da ölçülür.
Sonuçlar C:/Users/efe/cinar/kos/muhakeme_150m_rapor.json dosyasına kaydedilir.
"""
import itertools
import json
import os
import random
import re
import sys
import time
import torch
import torch.nn.functional as F

CINAR_DIR = os.path.dirname(os.path.abspath(__file__))
CIKTI_DIR = r"E:\cinar_cikti"
TOK_YOL = r"E:\code\turkce_llm\tok\t4\a8b.ekt"
sys.path[:0] = [CINAR_DIR, r"E:\code\turkce_llm\tok"]

from ekintok import Tokenizer  # noqa: E402
from cinar_sohbet import (  # noqa: E402
    CinarSohbetModel, SORU_TOK, CEVAP_TOK, SON_TOK, cevap_uret,
)


def perm_parite(p):
    inv = 0
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            if p[i] > p[j]:
                inv += 1
    return inv & 1


@torch.no_grad()
def aday_puanla(M, tok, soru, on_ek, adaylar, dev):
    """[SORU] + soru + [CEVAP] + on_ek bağlamı üzerine her adayın ortalama log-olasılığını hesaplar."""
    baz = [SORU_TOK] + list(tok.kodla(soru.strip())) + [CEVAP_TOK]
    if on_ek:
        baz = baz + list(tok.kodla(on_ek))
    baz_len = len(baz)

    aday_toks = [list(tok.kodla(a)) for a in adaylar]
    max_l = max(len(t) for t in aday_toks)
    # Tek ileri geçişte (batch) tüm adayları puanla (çok hızlı!):
    B = len(adaylar)
    L_tot = baz_len + max_l
    X = torch.full((B, L_tot), SON_TOK, dtype=torch.long)
    for i, t in enumerate(aday_toks):
        X[i, :baz_len] = torch.tensor(baz, dtype=torch.long)
        X[i, baz_len:baz_len + len(t)] = torch.tensor(t, dtype=torch.long)

    scores = []
    parca = 8
    for p0 in range(0, B, parca):
        xb = X[p0:p0 + parca].to(dev)
        with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "xpu")):
            lg = M(xb[:, :-1])[:, baz_len - 1:baz_len - 1 + max_l].float()
        lp = F.log_softmax(lg, dim=-1).cpu()
        for j in range(len(xb)):
            idx = p0 + j
            t = aday_toks[idx]
            s_val = 0.0
            for k, tid in enumerate(t):
                s_val += float(lp[j, k, tid].item())
            scores.append(s_val / max(1, len(t)))
    best_i = max(range(B), key=lambda i: scores[i])
    return best_i, scores


def test_3_nesne(M, tok, dev):
    rng = random.Random(3001)
    adaylar = ["".join(p) for p in itertools.permutations("ABC")]
    hamleler = [
        ("sol ve orta bardak yer değiştirir", lambda s: (s[1], s[0], s[2])),
        ("orta ve sağ bardak yer değiştirir", lambda s: (s[0], s[2], s[1])),
        ("sol ve sağ bardak yer değiştirir", lambda s: (s[2], s[1], s[0])),
        ("bardaklar sola kaydırılır", lambda s: (s[1], s[2], s[0])),
        ("bardaklar sağa kaydırılır", lambda s: (s[2], s[0], s[1])),
    ]
    uz_sonuc = {}
    ornekler = []
    for k in [1, 2, 3, 4, 8, 16]:
        n_q = 30
        d_gen, d_mc = 0, 0
        for qi in range(n_q):
            st = ("A", "B", "C")
            adimlar = []
            for idx_m in range(1, k + 1):
                ac, fn = rng.choice(hamleler)
                st = fn(st)
                adimlar.append(f"{idx_m}. adımda {ac}")
            hedef = "".join(st)
            soru = "Başlangıçta A, B, C sırasıyla dizilmiş üç bardak var. " + "; ".join(adimlar) + ". Son durumda bardakların sırası ne olur?"
            on_ek = f"Verilen {k} adım sırasıyla uygulandığında bardakların son sırası "
            best_i, _ = aday_puanla(M, tok, soru, on_ek, adaylar, dev)
            if adaylar[best_i] == hedef:
                d_mc += 1
            # Serbest üretim (ilk 10 soru / uzunluk — hızlı ve temsili):
            if qi < 10:
                gen = cevap_uret(M, tok, soru, dev, max_yeni=40, sicaklik=0.0, rep_pen=1.10)
                m = re.findall(r"\b[ABC]{3}\b", gen)
                gen_ok = (len(m) > 0 and m[-1] == hedef)
                if gen_ok:
                    d_gen += 1
                if qi == 0 and k in (1, 2, 4, 8):
                    ornekler.append({
                        "uzunluk": k, "soru": soru, "dogru": hedef,
                        "serbest_cevap": gen, "serbest_dogru": gen_ok,
                        "zorunlu_secim": adaylar[best_i], "zorunlu_dogru": adaylar[best_i] == hedef,
                    })
        uz_sonuc[str(k)] = {
            "zorunlu_dogru": d_mc, "zorunlu_toplam": n_q, "zorunlu_oran": round(d_mc / n_q, 4),
            "serbest_dogru": d_gen, "serbest_toplam": 10, "serbest_oran": round(d_gen / 10, 4),
        }
    return {"sans": round(1 / 6, 4), "uzunluklar": uz_sonuc, "ornekler": ornekler}


def test_5_nesne(M, tok, dev):
    rng = random.Random(5001)
    perms = list(itertools.permutations("ABCDE"))
    adaylar = ["".join(p) for p in perms]
    par_map = {a: perm_parite(p) for a, p in zip(adaylar, perms)}
    hamleler = [
        ("1. ve 2. bardak yer değiştirir", lambda s: (s[1], s[0], s[2], s[3], s[4])),
        ("2. ve 3. bardak yer değiştirir", lambda s: (s[0], s[2], s[1], s[3], s[4])),
        ("3. ve 4. bardak yer değiştirir", lambda s: (s[0], s[1], s[3], s[2], s[4])),
        ("4. ve 5. bardak yer değiştirir", lambda s: (s[0], s[1], s[2], s[4], s[3])),
    ]
    uz_sonuc = {}
    ornekler = []
    for k in [1, 2, 4, 8]:
        n_q = 24
        d_mc, d_par, d_gen = 0, 0, 0
        for qi in range(n_q):
            st = ("A", "B", "C", "D", "E")
            adimlar = []
            for idx_m in range(1, k + 1):
                ac, fn = rng.choice(hamleler)
                st = fn(st)
                adimlar.append(f"{idx_m}. adımda {ac}")
            hedef = "".join(st)
            soru = "Başlangıçta A, B, C, D, E sırasıyla dizilmiş beş bardak var. " + "; ".join(adimlar) + ". Son durumda beş bardağın sırası ne olur?"
            on_ek = f"Verilen {k} adım sırasıyla uygulandığında bardakların son sırası "
            best_i, _ = aday_puanla(M, tok, soru, on_ek, adaylar, dev)
            sec = adaylar[best_i]
            if sec == hedef:
                d_mc += 1
            if par_map[sec] == par_map[hedef]:
                d_par += 1
            if qi < 6:
                gen = cevap_uret(M, tok, soru, dev, max_yeni=45, sicaklik=0.0, rep_pen=1.10)
                m = re.findall(r"\b[ABCDE]{5}\b", gen)
                gen_ok = (len(m) > 0 and m[-1] == hedef)
                if gen_ok:
                    d_gen += 1
                if qi == 0 and k in (1, 2, 4):
                    ornekler.append({
                        "uzunluk": k, "soru": soru, "dogru": hedef,
                        "serbest_cevap": gen, "serbest_dogru": gen_ok,
                        "zorunlu_secim": sec, "zorunlu_dogru": sec == hedef,
                        "parite_dogru": par_map[sec] == par_map[hedef],
                    })
        uz_sonuc[str(k)] = {
            "zorunlu_dogru": d_mc, "zorunlu_toplam": n_q, "zorunlu_oran": round(d_mc / n_q, 4),
            "parite_dogru": d_par, "parite_oran": round(d_par / n_q, 4),
            "serbest_dogru": d_gen, "serbest_toplam": 6, "serbest_oran": round(d_gen / 6, 4),
        }
    return {"sans": round(1 / 120, 4), "parite_sans": 0.5, "uzunluklar": uz_sonuc, "ornekler": ornekler}


def test_yazmac_guncelleme(M, tok, dev):
    """Doğal Türkçe değişken/yazmaç izleme (tersinir takas + tersinir olmayan üzerine yazma)."""
    rng = random.Random(7001)
    n_q = 20
    d_mc, d_gen = 0, 0
    ornekler = []
    for qi in range(n_q):
        x, y, z = rng.randint(1, 5), rng.randint(1, 5), rng.randint(1, 5)
        soru = f"Başlangıçta X={x}, Y={y}, Z={z}. "
        # 3 adım: takas, üzerine yazma (SET), artırma
        ops = []
        x, y = y, x
        ops.append("Önce X ile Y'nin değeri yer değiştirir")
        v_new = rng.randint(6, 9)
        y = v_new
        ops.append(f"sonra Y'nin değeri {v_new} yapılır")
        x = x + 1
        ops.append("sonra X'in değerine 1 eklenir")
        soru += ", ".join(ops) + ". Son durumda X kaç olur?"
        hedef = str(x)
        adaylar = sorted(list({hedef, str(x + 1), str(max(0, x - 1)), str(y), str(z)}))[:4]
        if hedef not in adaylar:
            adaylar[0] = hedef
        rng.shuffle(adaylar)
        best_i, _ = aday_puanla(M, tok, soru, "Son durumda X'in değeri ", adaylar, dev)
        if adaylar[best_i] == hedef:
            d_mc += 1
        gen = cevap_uret(M, tok, soru, dev, max_yeni=35, sicaklik=0.0, rep_pen=1.10)
        nums = re.findall(r"\b\d+\b", gen)
        gen_ok = (hedef in nums[:2])
        if gen_ok:
            d_gen += 1
        if qi < 3:
            ornekler.append({
                "soru": soru, "dogru": hedef, "adaylar": adaylar,
                "zorunlu_secim": adaylar[best_i], "zorunlu_dogru": adaylar[best_i] == hedef,
                "serbest_cevap": gen, "serbest_dogru": gen_ok,
            })
    return {
        "sans": 0.25,
        "zorunlu_dogru": d_mc, "zorunlu_toplam": n_q, "zorunlu_oran": round(d_mc / n_q, 4),
        "serbest_dogru": d_gen, "serbest_toplam": n_q, "serbest_oran": round(d_gen / n_q, 4),
        "ornekler": ornekler,
    }


def test_gecisli_siralama(M, tok, dev):
    """Geçişli sıralama mantığı (A > B > C -> en uzun / en kısa kim?)."""
    rng = random.Random(8001)
    isimler = ["Ali", "Burak", "Cem", "Deniz", "Emre", "Furkan", "Gizem", "Hande", "Kerem", "Leyla"]
    ozellikler = [
        ("uzundur", "en uzun", "en kısa"),
        ("yaşlıdır", "en yaşlı", "en genç"),
        ("hızlıdır", "en hızlı", "en yavaş"),
        ("ağırdır", "en ağır", "en hafif"),
    ]
    n_q = 24
    d_mc, d_gen = 0, 0
    ornekler = []
    for qi in range(n_q):
        a, b, c = rng.sample(isimler, 3)
        kars, en_cok, en_az = rng.choice(ozellikler)
        en_buyuk_sor = (qi % 2 == 0)
        sira = [f"{a}, {b}'den daha {kars}.", f"{b}, {c}'den daha {kars}."]
        if qi % 3 == 0:
            sira.reverse()
        soru = " ".join(sira) + f" Bu üç kişi arasında {en_cok if en_buyuk_sor else en_az} kimdir?"
        hedef = a if en_buyuk_sor else c
        adaylar = [a, b, c]
        rng.shuffle(adaylar)
        best_i, _ = aday_puanla(M, tok, soru, "Doğru cevap ", adaylar, dev)
        if adaylar[best_i] == hedef:
            d_mc += 1
        gen = cevap_uret(M, tok, soru, dev, max_yeni=35, sicaklik=0.0, rep_pen=1.10)
        gen_ok = (hedef.lower() in gen.lower()) and not any(o.lower() in gen.lower() for o in adaylar if o != hedef)
        if gen_ok:
            d_gen += 1
        if qi < 3:
            ornekler.append({
                "soru": soru, "dogru": hedef,
                "zorunlu_secim": adaylar[best_i], "zorunlu_dogru": adaylar[best_i] == hedef,
                "serbest_cevap": gen, "serbest_dogru": gen_ok,
            })
    return {
        "sans": round(1 / 3, 4),
        "zorunlu_dogru": d_mc, "zorunlu_toplam": n_q, "zorunlu_oran": round(d_mc / n_q, 4),
        "serbest_dogru": d_gen, "serbest_toplam": n_q, "serbest_oran": round(d_gen / n_q, 4),
        "ornekler": ornekler,
    }


def test_kiyas_ve_mantik(M, tok, dev):
    """Klasik kıyas (syllogism), Modus Ponens/Tollens ve değilleme soruları (Evet / Hayır)."""
    sorular = [
        ("Tüm kuşlar uçar. Kartal bir kuştur. Buna göre kartal uçar mı?", "Evet"),
        ("Tüm memeliler sıcakkanlıdır. Balina bir memelidir. Balina sıcakkanlı mıdır?", "Evet"),
        ("Hiçbir balık uçamaz. Hamsi bir balıktır. Hamsi uçabilir mi?", "Hayır"),
        ("Hiçbir taş canlı değildir. Granit bir taştır. Granit canlı mıdır?", "Hayır"),
        ("Yağmur yağarsa sokak ıslanır. Bugün yağmur yağdı. Sokak ıslandı mı?", "Evet"),
        ("Yağmur yağarsa sokak ıslanır. Sokak kuru (ıslanmadı). Yağmur yağdı mı?", "Hayır"),
        ("Elektrik kesilirse lamba söner. Elektrik kesildi. Lamba söner mi?", "Evet"),
        ("Elektrik kesilirse lamba söner. Lamba hâlâ yanıyor. Elektrik kesildi mi?", "Hayır"),
        ("Tüm çift sayılar 2'ye bölünür. 14 bir çift sayıdır. 14 sayısı 2'ye bölünür mü?", "Evet"),
        ("Hiçbir asal sayı 1'den küçük değildir. 7 bir asal sayıdır. 7 sayısı 1'den küçük müdür?", "Hayır"),
        ("Eğer güneş açarsa pikniğe gideriz. Güneş açtı. Pikniğe gider miyiz?", "Evet"),
        ("Sadece bilet alanlar konsere girebilir. Ahmet bilet almadı. Ahmet konsere girebilir mi?", "Hayır"),
        ("Tüm üçgenlerin üç kenarı vardır. Bu şekil bir üçgendir. Bu şeklin dört kenarı var mıdır?", "Hayır"),
        ("Ali ya Ankara'da ya İzmir'dedir. Ali Ankara'da değildir. Ali İzmir'de midir?", "Evet"),
        ("Bir kutuda yalnızca kırmızı elmalar vardır. Kutudan rastgele bir meyve seçildi. Bu meyve yeşil elma olabilir mi?", "Hayır"),
        ("Her hafta yedi gündür. İki hafta on dört gün müdür?", "Evet"),
    ]
    d_mc, d_gen = 0, 0
    ornekler = []
    adaylar = ["Evet", "Hayır"]
    for qi, (soru, hedef) in enumerate(sorular):
        best_i, _ = aday_puanla(M, tok, soru, "", adaylar, dev)
        if adaylar[best_i] == hedef:
            d_mc += 1
        gen = cevap_uret(M, tok, soru, dev, max_yeni=35, sicaklik=0.0, rep_pen=1.10)
        low = gen.lower()
        gen_ok = (hedef.lower() in low[:20])
        if gen_ok:
            d_gen += 1
        if qi < 4:
            ornekler.append({
                "soru": soru, "dogru": hedef,
                "zorunlu_secim": adaylar[best_i], "zorunlu_dogru": adaylar[best_i] == hedef,
                "serbest_cevap": gen, "serbest_dogru": gen_ok,
            })
    return {
        "sans": 0.5,
        "zorunlu_dogru": d_mc, "zorunlu_toplam": len(sorular), "zorunlu_oran": round(d_mc / len(sorular), 4),
        "serbest_dogru": d_gen, "serbest_toplam": len(sorular), "serbest_oran": round(d_gen / len(sorular), 4),
        "ornekler": ornekler,
    }


def test_aritmetik(M, tok, dev):
    """Kısa Türkçe sözlü aritmetik problemleri (4 adaylı zorunlu seçim + serbest üretim)."""
    rng = random.Random(9001)
    n_q = 20
    d_mc, d_gen = 0, 0
    ornekler = []
    for qi in range(n_q):
        a = rng.randint(4, 15)
        b = rng.randint(2, 9)
        c = rng.randint(1, min(a + b - 1, 8))
        ans = a + b - c
        soru = f"Bir sepette {a} elma vardı. Sepete {b} elma daha eklendi, sonra {c} elma yenildi. Sepette kaç elma kaldı?"
        hedef = str(ans)
        adaylar = sorted(list({hedef, str(ans + 1), str(max(1, ans - 1)), str(ans + 2), str(a + b)}))[:4]
        if hedef not in adaylar:
            adaylar[0] = hedef
        rng.shuffle(adaylar)
        best_i, _ = aday_puanla(M, tok, soru, "Sepette kalan elma sayısı ", adaylar, dev)
        if adaylar[best_i] == hedef:
            d_mc += 1
        gen = cevap_uret(M, tok, soru, dev, max_yeni=35, sicaklik=0.0, rep_pen=1.10)
        nums = re.findall(r"\b\d+\b", gen)
        gen_ok = (hedef in nums[:2])
        if gen_ok:
            d_gen += 1
        if qi < 3:
            ornekler.append({
                "soru": soru, "dogru": hedef, "adaylar": adaylar,
                "zorunlu_secim": adaylar[best_i], "zorunlu_dogru": adaylar[best_i] == hedef,
                "serbest_cevap": gen, "serbest_dogru": gen_ok,
            })
    return {
        "sans": 0.25,
        "zorunlu_dogru": d_mc, "zorunlu_toplam": n_q, "zorunlu_oran": round(d_mc / n_q, 4),
        "serbest_dogru": d_gen, "serbest_toplam": n_q, "serbest_oran": round(d_gen / n_q, 4),
        "ornekler": ornekler,
    }


def main():
    cihaz = "xpu" if torch.xpu.is_available() else "cpu"
    if cihaz == "xpu":
        torch.xpu.set_per_process_memory_fraction(0.55)
    dev = torch.device(cihaz)
    tok = Tokenizer(TOK_YOL)

    pt = os.path.join(CIKTI_DIR, "cinar_150m_sft.pt")
    print(f"Yükleniyor: {pt} ({cihaz})...", flush=True)
    ck = torch.load(pt, map_location="cpu", weights_only=False)
    M = CinarSohbetModel(**ck["cfg"]).to(dev)
    M.load_state_dict(ck["model"])
    M.eval()

    t0 = time.time()
    rapor = {"model": "cinar_150m_sft", "param": ck["param"], "cihaz": cihaz}

    print("[1/6] 3 Nesne (S3 — 1,2,3,4,8,16 hamle) ölçülüyor...", flush=True)
    rapor["t1_3nesne"] = test_3_nesne(M, tok, dev)
    for k, v in rapor["t1_3nesne"]["uzunluklar"].items():
        print(f"  3-Nesne {k:2s}h: zorunlu={v['zorunlu_dogru']:2d}/{v['zorunlu_toplam']} (%{v['zorunlu_oran']*100:5.1f}) | serbest={v['serbest_dogru']}/10 (%{v['serbest_oran']*100:4.0f})", flush=True)

    print("[2/6] 5 Nesne (S5 — 1,2,4,8 hamle, 120 aday + parite) ölçülüyor...", flush=True)
    rapor["t2_5nesne"] = test_5_nesne(M, tok, dev)
    for k, v in rapor["t2_5nesne"]["uzunluklar"].items():
        print(f"  5-Nesne {k:2s}h: zorunlu={v['zorunlu_dogru']:2d}/{v['zorunlu_toplam']} (%{v['zorunlu_oran']*100:5.1f}) | parite=%{v['parite_oran']*100:5.1f} | serbest={v['serbest_dogru']}/6", flush=True)

    print("[3/6] Yazmaç Güncelleme (Krohn-Rhodes doğal Türkçe) ölçülüyor...", flush=True)
    rapor["t3_yazmac"] = test_yazmac_guncelleme(M, tok, dev)
    v = rapor["t3_yazmac"]
    print(f"  Yazmaç: zorunlu={v['zorunlu_dogru']}/{v['zorunlu_toplam']} (%{v['zorunlu_oran']*100:5.1f}, şans %25) | serbest={v['serbest_dogru']}/{v['serbest_toplam']} (%{v['serbest_oran']*100:5.1f})", flush=True)

    print("[4/6] Geçişli Sıralama Mantığı (3 kişi) ölçülüyor...", flush=True)
    rapor["t4_siralama"] = test_gecisli_siralama(M, tok, dev)
    v = rapor["t4_siralama"]
    print(f"  Sıralama: zorunlu={v['zorunlu_dogru']}/{v['zorunlu_toplam']} (%{v['zorunlu_oran']*100:5.1f}, şans %33.3) | serbest={v['serbest_dogru']}/{v['serbest_toplam']} (%{v['serbest_oran']*100:5.1f})", flush=True)

    print("[5/6] Kıyas & Koşullu Mantık (Evet/Hayır) ölçülüyor...", flush=True)
    rapor["t5_kiyas"] = test_kiyas_ve_mantik(M, tok, dev)
    v = rapor["t5_kiyas"]
    print(f"  Kıyas/Mantık: zorunlu={v['zorunlu_dogru']}/{v['zorunlu_toplam']} (%{v['zorunlu_oran']*100:5.1f}, şans %50) | serbest={v['serbest_dogru']}/{v['serbest_toplam']} (%{v['serbest_oran']*100:5.1f})", flush=True)

    print("[6/6] Sözlü Aritmetik Muhakeme ölçülüyor...", flush=True)
    rapor["t6_aritmetik"] = test_aritmetik(M, tok, dev)
    v = rapor["t6_aritmetik"]
    print(f"  Aritmetik: zorunlu={v['zorunlu_dogru']}/{v['zorunlu_toplam']} (%{v['zorunlu_oran']*100:5.1f}, şans %25) | serbest={v['serbest_dogru']}/{v['serbest_toplam']} (%{v['serbest_oran']*100:5.1f})", flush=True)

    rapor["sure_sn"] = round(time.time() - t0, 1)
    jp = os.path.join(CINAR_DIR, "kos", "muhakeme_150m_rapor.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(rapor, f, indent=2, ensure_ascii=False)
    print(f"\nTAMAMLANDI ({rapor['sure_sn']}s) -> {jp}", flush=True)


if __name__ == "__main__":
    main()
