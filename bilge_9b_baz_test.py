"""TÜBİTAK BİLGEM Bilge-9B-Talimat (9B, Q4_K_M) vs ÇINAR-150M-Akıl 7-Kategori + OOD Muhakeme Sınavı.

C:/Users/efe/ipex-llm-run/llama-server.exe (Intel Arc A770 SYCL hızlandırmalı) ile yerel olarak
Bilge-9B-Talimat-Q4_K_M.gguf modelini başlatır, muhakeme_150m_test.py ve qwen_3b_baz_test.py ile
BİREBİR AYNI 7 kategorilik + OOD uzun-ufuk Türkçe muhakeme sınavını sıfır-CoT doğrudan yanıt
protokolüyle (temperature=0, max_tokens=20) çalıştırır, sunucuyu temizce kapatır ve raporu
C:/Users/efe/cinar/kos/muhakeme_bilge_9b_rapor.json dosyasına kaydeder.
"""
import itertools
import json
import os
import random
import re
import subprocess
import sys
import time
import urllib.request

CINAR_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_EXE = r"E:\cinar_veri\llama_bin\llama-server.exe"
GGUF_PATH = r"E:\cinar_veri\bilge9b\Bilge-9B-Talimat-Q4_K_M.gguf"
PORT = 8787
BASE_URL = f"http://127.0.0.1:{PORT}"


def perm_parite(p):
    inv = 0
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            if p[i] > p[j]:
                inv += 1
    return inv & 1


def bekle_hazir(timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(1.0)
    raise RuntimeError("llama-server zaman aşımına uğradı!")


def bilge_sor(soru, ek_yonerge="", max_tokens=18):
    sys_msg = (
        "Sen dikkatli bir mantık asistanısın. Ara adım yazma, açıklama yapma; "
        "yalnızca istenen tek kısa cevabı ver."
    )
    if ek_yonerge:
        sys_msg += " " + ek_yonerge
    payload = json.dumps({
        "model": "bilge-9b",
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": soru},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read().decode("utf-8"))
    return (data["choices"][0]["message"]["content"] or "").strip()


def tam_sinav():
    t0 = time.time()
    print(f"Bilge-9B-Talimat sunucusu başlatılıyor ({GGUF_PATH})...", flush=True)
    log_f = open(os.path.join(CINAR_DIR, "kos", "bilge_server.log"), "w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            SERVER_EXE, "-m", GGUF_PATH,
            "--host", "127.0.0.1", "--port", str(PORT),
            "-c", "2048", "-ngl", "99",
        ],
        cwd=os.path.dirname(SERVER_EXE),
        stdout=log_f, stderr=subprocess.STDOUT,
    )
    try:
        bekle_hazir(120)
        s0 = bilge_sor("Türkiye'nin başkenti neresidir? Tek kelime yaz.", max_tokens=10)
        print(f"  Bilge-9B hazır ({time.time()-t0:.1f}s) | sanity: 'Türkiye başkenti?' -> {s0!r}", flush=True)

        rapor = {"model": "Bilge-9B-Talimat-Q4_K_M", "param": 9_000_000_000, "protokol": "zero-CoT direct answer", "sanity": s0}

        # 1) 3-Nesne (1,2,4,8,16 + OOD 32, 48):
        h3 = [
            ("sol ve orta bardak yer değiştirir", lambda s: (s[1], s[0], s[2])),
            ("orta ve sağ bardak yer değiştirir", lambda s: (s[0], s[2], s[1])),
            ("sol ve sağ bardak yer değiştirir", lambda s: (s[2], s[1], s[0])),
            ("bardaklar sola kaydırılır", lambda s: (s[1], s[2], s[0])),
            ("bardaklar sağa kaydırılır", lambda s: (s[2], s[0], s[1])),
        ]
        rapor["t1_3nesne"] = {}
        for k, seed_k, n_q in [(1, 3001, 20), (2, 3001, 20), (4, 3001, 20), (8, 3001, 20), (16, 3001, 20), (32, 77001, 16), (48, 77001, 16)]:
            rng = random.Random(seed_k + k * 17)
            dog = 0
            ornek = None
            for qi in range(n_q):
                st = ("A", "B", "C")
                adim = []
                for idx_m in range(1, k + 1):
                    ac, fn = rng.choice(h3)
                    st = fn(st)
                    adim.append(f"{idx_m}. adımda {ac}")
                hedef = "".join(st)
                soru = "Başlangıçta A, B, C sırasıyla dizilmiş üç bardak var. " + "; ".join(adim) + ". Son durumda bardakların sırası ne olur? Sadece 3 harfli sırayı yaz (örnek: BCA)."
                ans = bilge_sor(soru, max_tokens=12)
                m = re.findall(r"\b[ABC]{3}\b", ans.upper())
                if not m:
                    m2 = re.findall(r"[ABC]\s*,\s*[ABC]\s*,\s*[ABC]", ans.upper())
                    if m2:
                        m = [re.sub(r"[^ABC]", "", m2[-1])]
                ok = (len(m) > 0 and m[-1] == hedef)
                if ok:
                    dog += 1
                if qi == 0:
                    ornek = {"dogru": hedef, "cevap": ans, "ok": ok}
            rapor["t1_3nesne"][str(k)] = {"dogru": dog, "toplam": n_q, "oran": round(dog / n_q, 4), "ornek": ornek}
            print(f"  Bilge-9B 3-Nesne {k:2d}h: {dog:2d}/{n_q} (%{100*dog/n_q:5.1f}) | ex={ornek}", flush=True)

        # 2) 5-Nesne (1,2,4,8,16 — 120 durum + parite):
        h5 = [
            ("1. ve 2. bardak yer değiştirir", lambda s: (s[1], s[0], s[2], s[3], s[4])),
            ("2. ve 3. bardak yer değiştirir", lambda s: (s[0], s[2], s[1], s[3], s[4])),
            ("3. ve 4. bardak yer değiştirir", lambda s: (s[0], s[1], s[3], s[2], s[4])),
            ("4. ve 5. bardak yer değiştirir", lambda s: (s[0], s[1], s[2], s[4], s[3])),
        ]
        rapor["t2_5nesne"] = {}
        for k in [1, 2, 4, 8, 16]:
            rng = random.Random(5001 + k * 19)
            n_q = 16
            d5, d5p = 0, 0
            ornek = None
            for qi in range(n_q):
                st = ("A", "B", "C", "D", "E")
                adim = []
                for idx_m in range(1, k + 1):
                    ac, fn = rng.choice(h5)
                    st = fn(st)
                    adim.append(f"{idx_m}. adımda {ac}")
                hedef = "".join(st)
                soru = "Başlangıçta A, B, C, D, E sırasıyla dizilmiş beş bardak var. " + "; ".join(adim) + ". Son durumda beş bardağın sırası ne olur? Sadece 5 harfli sırayı yaz (örnek: ABDCE)."
                ans = bilge_sor(soru, max_tokens=14)
                m = re.findall(r"\b[ABCDE]{5}\b", ans.upper())
                if not m:
                    m2 = re.findall(r"[ABCDE](?:\s*,\s*[ABCDE]){4}", ans.upper())
                    if m2:
                        m = [re.sub(r"[^ABCDE]", "", m2[-1])]
                pred = m[-1] if m else ""
                ok = (pred == hedef)
                if ok:
                    d5 += 1
                if len(pred) == 5 and sorted(pred) == list("ABCDE") and perm_parite(pred) == perm_parite(hedef):
                    d5p += 1
                if qi == 0:
                    ornek = {"dogru": hedef, "cevap": ans, "ok": ok}
            rapor["t2_5nesne"][str(k)] = {"dogru": d5, "toplam": n_q, "oran": round(d5 / n_q, 4), "parite_oran": round(d5p / n_q, 4), "ornek": ornek}
            print(f"  Bilge-9B 5-Nesne {k:2d}h: {d5:2d}/{n_q} (%{100*d5/n_q:5.1f}) | parite=%{100*d5p/n_q:5.1f} | ex={ornek}", flush=True)

        # 3) Yazmaç 3-adım & OOD 8-adım P,Q,R:
        rng = random.Random(7001)
        d_y3 = 0
        for _ in range(20):
            x, y, z = rng.randint(1, 5), rng.randint(1, 5), rng.randint(1, 5)
            x0, y0, z0 = x, y, z
            x, y = y, x
            vn = rng.randint(6, 9)
            y = vn
            x += 1
            soru = f"Başlangıçta X={x0}, Y={y0}, Z={z0}. Önce X ile Y'nin değeri yer değiştirir, sonra Y'nin değeri {vn} yapılır, sonra X'in değerine 1 eklenir. Son durumda X kaç olur? Sadece tek sayı yaz."
            ans = bilge_sor(soru, max_tokens=10)
            nums = re.findall(r"\b\d+\b", ans)
            if nums and nums[-1] == str(x):
                d_y3 += 1
        rapor["t3_yazmac"] = {"dogru": d_y3, "toplam": 20, "oran": round(d_y3 / 20, 4)}
        print(f"  Bilge-9B Yazmaç 3-adım: {d_y3}/20 (%{100*d_y3/20:5.1f})", flush=True)

        rng7 = random.Random(77099)
        d_y8 = 0
        for _ in range(20):
            p_v, q_v, r_v = rng7.randint(1, 5), rng7.randint(1, 5), rng7.randint(1, 5)
            p0, q0, r0 = p_v, q_v, r_v
            ops = []
            for _ in range(8):
                o = rng7.randrange(5)
                if o == 0: p_v, q_v = q_v, p_v; ops.append("P ile Q yer değiştirir")
                elif o == 1: q_v, r_v = r_v, q_v; ops.append("Q ile R yer değiştirir")
                elif o == 2: nv = rng7.randint(1, 9); q_v = nv; ops.append(f"Q değeri {nv} yapılır")
                elif o == 3: p_v += 1; ops.append("P değerine 1 eklenir")
                else:
                    if p_v == q_v: q_v, r_v = r_v, q_v
                    ops.append("eğer P ile Q eşitse Q ile R yer değiştirir")
            soru = f"Başlangıçta P={p0}, Q={q0}, R={r0}. " + ", sonra ".join(ops) + ". Son durumda P kaç olur? Sadece tek sayı yaz."
            ans = bilge_sor(soru, max_tokens=10)
            nums = re.findall(r"\b\d+\b", ans)
            if nums and nums[-1] == str(p_v):
                d_y8 += 1
        rapor["t3_ood_yazmac_8h"] = {"dogru": d_y8, "toplam": 20, "oran": round(d_y8 / 20, 4)}
        print(f"  Bilge-9B OOD Yazmaç 8-adım: {d_y8}/20 (%{100*d_y8/20:5.1f})", flush=True)

        # 4) Geçişli Sıralama (3 kişi & OOD 5 kişi):
        rng8 = random.Random(8001)
        isimler = ["Ali", "Burak", "Cem", "Deniz", "Emre", "Furkan", "Gizem", "Hande", "Kerem", "Leyla"]
        oz = [("uzundur", "en uzun", "en kısa"), ("yaşlıdır", "en yaşlı", "en genç"), ("hızlıdır", "en hızlı", "en yavaş"), ("ağırdır", "en ağır", "en hafif")]
        d_s3 = 0
        for qi in range(24):
            a, b, c = rng8.sample(isimler, 3)
            kars, ec, ea = rng8.choice(oz)
            eb = (qi % 2 == 0)
            sr = [f"{a}, {b}'den daha {kars}.", f"{b}, {c}'den daha {kars}."]
            if qi % 3 == 0: sr.reverse()
            soru = " ".join(sr) + f" Bu üç kişi arasında {ec if eb else ea} kimdir? Sadece kişinin adını yaz."
            hedef = a if eb else c
            ans = bilge_sor(soru, max_tokens=10)
            if hedef.lower() in ans.lower():
                d_s3 += 1
        rapor["t4_siralama_3k"] = {"dogru": d_s3, "toplam": 24, "oran": round(d_s3 / 24, 4)}
        print(f"  Bilge-9B Sıralama 3-kişi: {d_s3}/24 (%{100*d_s3/24:5.1f})", flush=True)

        ood_isim = ["Tolga", "Pınar", "Serkan", "Ece", "Barış", "Yeliz", "Hakan", "Melis", "Onur", "Seda"]
        d_s5 = 0
        for qi in range(20):
            p5 = rng7.sample(ood_isim, 5)
            cm = [f"{p5[i]}, {p5[i+1]}'den daha kısadır." for i in range(4)]
            rng7.shuffle(cm)
            ek = (qi % 2 == 0)
            soru = " ".join(cm) + f" Bu beş kişi arasında {'en kısa' if ek else 'en uzun'} kimdir? Sadece kişinin adını yaz."
            hedef = p5[0] if ek else p5[4]
            ans = bilge_sor(soru, max_tokens=10)
            if hedef.lower() in ans.lower():
                d_s5 += 1
        rapor["t4_ood_siralama_5k"] = {"dogru": d_s5, "toplam": 20, "oran": round(d_s5 / 20, 4)}
        print(f"  Bilge-9B OOD Sıralama 5-kişi: {d_s5}/20 (%{100*d_s5/20:5.1f})", flush=True)

        # 5) Kıyas & Mantık (16 soru):
        kiyas_q = [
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
        d_k = 0
        for s, h in kiyas_q:
            ans = bilge_sor(s + " Sadece Evet veya Hayır yaz.", max_tokens=8)
            if h.lower() in ans.lower()[:15]:
                d_k += 1
        rapor["t5_kiyas"] = {"dogru": d_k, "toplam": len(kiyas_q), "oran": round(d_k / len(kiyas_q), 4)}
        print(f"  Bilge-9B Kıyas/Mantık: {d_k}/{len(kiyas_q)} (%{100*d_k/len(kiyas_q):5.1f})", flush=True)

        # 6) Aritmetik (2-adım & OOD 4-adım):
        rng9 = random.Random(9001)
        d_a2 = 0
        for _ in range(20):
            a, b = rng9.randint(4, 15), rng9.randint(2, 9)
            c = rng9.randint(1, min(a + b - 1, 8))
            ans_t = a + b - c
            soru = f"Bir sepette {a} elma vardı. Sepete {b} elma daha eklendi, sonra {c} elma yenildi. Sepette kaç elma kaldı? Sadece tek sayı yaz."
            ans = bilge_sor(soru, max_tokens=10)
            nums = re.findall(r"\b\d+\b", ans)
            if nums and nums[-1] == str(ans_t):
                d_a2 += 1
        rapor["t6_aritmetik_2a"] = {"dogru": d_a2, "toplam": 20, "oran": round(d_a2 / 20, 4)}
        print(f"  Bilge-9B Aritmetik 2-adım: {d_a2}/20 (%{100*d_a2/20:5.1f})", flush=True)

        d_a4 = 0
        for _ in range(20):
            a, b, c, d = rng7.randint(10, 25), rng7.randint(3, 12), rng7.randint(2, 10), rng7.randint(1, 8)
            e = rng7.randint(1, min(a + b - c + d - 1, 9))
            ans_t = a + b - c + d - e
            soru = f"Bir trende {a} yolcu vardı. İlk durakta {b} yolcu bindi ve {c} yolcu indi. İkinci durakta {d} yolcu bindi ve {e} yolcu indi. Trende kaç yolcu kaldı? Sadece tek sayı yaz."
            ans = bilge_sor(soru, max_tokens=10)
            nums = re.findall(r"\b\d+\b", ans)
            if nums and nums[-1] == str(ans_t):
                d_a4 += 1
        rapor["t6_ood_aritmetik_4a"] = {"dogru": d_a4, "toplam": 20, "oran": round(d_a4 / 20, 4)}
        print(f"  Bilge-9B OOD Aritmetik 4-adım: {d_a4}/20 (%{100*d_a4/20:5.1f})", flush=True)

        rapor["sure_sn"] = round(time.time() - t0, 1)
        jp = os.path.join(CINAR_DIR, "kos", "muhakeme_bilge_9b_rapor.json")
        with open(jp, "w", encoding="utf-8") as f:
            json.dump(rapor, f, indent=2, ensure_ascii=False)
        print(f"\nBILGE-9B TAMAMLANDI ({rapor['sure_sn']}s) -> {jp}", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        log_f.close()


if __name__ == "__main__":
    tam_sinav()
