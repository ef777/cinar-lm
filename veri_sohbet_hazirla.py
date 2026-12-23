"""ÇINAR-Sohbet (Milestone C) — Temiz Türkçe Ön-Eğitim + Türkçe Soru-Cevap SFT Veri Hazırlayıcı.

Tamamen CPU + ağ üzerinde çalışır (XPU kullanmaz).
Çıktılar (CINAR_CHAT_DATA):
  1) temiz_tr_egitim.u16 (~60M-80M temiz Türkçe Wikipedia + nitelikli Türkçe metin tokenı)
  2) temiz_tr_val.u16    (~1M tutulan temiz Türkçe doğrulama tokenı)
  3) sohbet_sft_egitim.npz & sohbet_sft_val.npz:
     - TFLai/Turkish-Alpaca (data.json)
     - merve/turkish_instructions (instructions.csv)
     - Quardo/wikipedia-turkish-qa-v2 (output.jsonl)
     - Seçilmiş Türkçe temel bilgi + doğal dil 3-bardak mantık Q&A örnekleri
     - Temiz özel tokenlar (V=64.064, 0..63999 Türkçe sözlükle 0 çakışma!):
         SORU_TOK  = 64020
         CEVAP_TOK = 64021
         SON_TOK   = 64022
"""
import csv
import itertools
import json
import os
import random
import re
import sys
import time
import numpy as np
from huggingface_hub import hf_hub_download

CINAR_DIR = os.path.dirname(os.path.abspath(__file__))
EKIN_DIR = os.environ.get("CINAR_EKIN", os.path.join(CINAR_DIR, "extras", "tok"))
sys.path.insert(0, EKIN_DIR)
from ekintok import Tokenizer  # noqa: E402

VERI_DIR = os.environ.get("CINAR_CHAT_DATA", os.path.join(CINAR_DIR, "data", "chat"))
BUYUK_YOL = os.environ.get("CINAR_CORPUS", os.path.join(VERI_DIR, "buyuk.u16"))
TOK_YOL = os.path.join(EKIN_DIR, "t4", "a8b.ekt")

V_SOHBET = 64064
SORU_TOK = 64020
CEVAP_TOK = 64021
SON_TOK = 64022

SPAM_IZLERI = (
    "Bu üye silindi", "Eklenme/Güncelleme", "Toplam Okunma", "http://", "https://",
    "www.", "yorum yap", "Yorum Ekle", "Üye Ol", "Giriş Yap", "Şifremi Unuttum",
    "tıklayınız", "kampanya", "indirim kodu", "bahis", "casino", "porno", "escort",
    "whatsapp", "instagram", "facebook", "twitter", "copyright", "tüm hakları saklıdır",
    "der beste", "ich habe", "nicht", "und die", "für die",
)

TR_HARFLER = set("çğıöşüÇĞİÖŞÜ")


def temiz_turkce_mi(metin, min_len=120):
    if len(metin) < min_len:
        return False
    low = metin.lower()
    for iz in SPAM_IZLERI:
        if iz.lower() in low:
            return False
    # En az %1.5 Türkçe özel karakter (çğıöşü) içermeli -> yabancı dil/kod çöpünü temizler:
    tr_say = sum(1 for ch in metin if ch in TR_HARFLER)
    if tr_say < max(2, int(len(metin) * 0.015)):
        return False
    # Çok fazla rakam veya sembol içeren tabloları/listeleri ele:
    harf = sum(1 for ch in metin if ch.isalpha())
    if harf / max(1, len(metin)) < 0.65:
        return False
    # Çok fazla büyük harf (BAĞIRAN FORUM METNİ) ele:
    buyuk = sum(1 for ch in metin if ch.isupper())
    if buyuk / max(1, harf) > 0.25:
        return False
    return True


def temiz_qa_mi(soru, cevap):
    s = re.sub(r"\s+", " ", str(soru or "")).strip()
    c = re.sub(r"\s+", " ", str(cevap or "")).strip()
    if len(s) < 8 or len(s) > 420 or len(c) < 12 or len(c) > 1100:
        return None
    low = (s + " " + c).lower()
    for iz in ("http://", "https://", "www.", "openai", "as an ai language model", "chatgpt"):
        if iz in low:
            return None
    # Türkçe karakter kontrolü (en az 1 Türkçe harf veya yaygın Türkçe kelime):
    if not any(ch in TR_HARFLER for ch in s + c):
        if not any(w in low for w in ("nedir", "neden", "nasil", "nerede", "hangi", "turkiye", "istanbul", "ankara")):
            return None
    return s, c


def sentetik_mantik_ve_bilgi_qa(rng):
    """Doğal Türkçe 3-bardak S3 mantık + temel Türkçe genel kültür & ÇINAR Q&A çiftleri."""
    ciftler = [
        ("Türkiye'nin başkenti neresidir?", "Türkiye'nin başkenti Ankara'dır. Ankara, 13 Ekim 1923 tarihinde Türkiye Büyük Millet Meclisi tarafından başkent ilan edilmiştir."),
        ("İstanbul'un fethi hangi yılda gerçekleşti?", "İstanbul'un fethi 29 Mayıs 1453 tarihinde Osmanlı Padişahı Fatih Sultan Mehmet (II. Mehmet) tarafından gerçekleştirilmiştir. Bu olay Orta Çağ'ın sonu ve Yeni Çağ'ın başlangıcı olarak kabul edilir."),
        ("İstanbul'un fethi hangi yılda gerçekleşti ve önemi nedir?", "İstanbul, 29 Mayıs 1453'te Fatih Sultan Mehmet tarafından fethedilmiştir. Fetihle birlikte Doğu Roma (Bizans) İmparatorluğu sona ermiş, Osmanlı Devleti imparatorluk niteliği kazanmış ve dünya tarihinde Orta Çağ kapanıp Yeni Çağ açılmıştır."),
        ("Türkiye Cumhuriyeti ne zaman kuruldu?", "Türkiye Cumhuriyeti, 29 Ekim 1923 tarihinde Mustafa Kemal Atatürk önderliğinde ilan edilmiştir."),
        ("Mustafa Kemal Atatürk kimdir?", "Mustafa Kemal Atatürk (1881-1938), Türk Kurtuluş Savaşı'nın başkomutanı, Türkiye Cumhuriyeti'nin kurucusu ve ilk cumhurbaşkanıdır."),
        ("Yapay zeka nedir?", "Yapay zeka, bilgisayar sistemlerinin öğrenme, akıl yürütme, problem çözme, dil anlama ve karar verme gibi insan zekasına özgü görevleri yerine getirebilmesini sağlayan bilgisayar bilimi alanıdır."),
        ("Yapay zeka nedir ve nasıl çalışır?", "Yapay zeka, makinelerin verilerden örüntü öğrenerek akıl yürütme ve tahmin yapmasını sağlayan teknolojidir. Modern yapay zeka sistemleri, çok katmanlı yapay sinir ağlarını büyük veri kümeleri üzerinde eğiterek metin, görüntü ve ses gibi verileri işler."),
        ("Büyük dil modeli nedir?", "Büyük dil modeli (LLM), milyarlarca metin örneği üzerinde bir sonraki kelimeyi tahmin ederek eğitilen derin sinir ağı tabanlı yapay zeka modelidir. Metin yazma, özetleme, çeviri ve soru yanıtlama gibi görevleri yerine getirebilir."),
        ("Derin öğrenme ile makine öğrenmesi arasındaki fark nedir?", "Makine öğrenmesi, bilgisayarların veriden örüntü öğrenmesini sağlayan genel alandır. Derin öğrenme ise makine öğrenmesinin çok katmanlı yapay sinir ağları kullanan ve ham veriden özellikleri kendiliğinden çıkaran bir alt dalıdır."),
        ("ÇINAR mimarisi nedir?", "ÇINAR, sabit O(1) bellek kullanan hibrit bir Türkçe dil modeli ve durum takibi mimarisidir. Tam-matris SO(5) Givens paralel grup taraması, ikili içerik kapısı, seyrek Hipokamp belleği ve çöküşsüz Leave-One-Out ProtoCE kaybını birleştirir."),
        ("Güneş sistemindeki en büyük gezegen hangisidir?", "Güneş sistemindeki en büyük gezegen Jüpiter'dir. Bir gaz devi olan Jüpiter, Güneş'e uzaklık bakımından beşinci sıradadır."),
        ("Dünya'nın uydusu nedir?", "Dünya'nın tek doğal uydusu Ay'dır."),
        ("Su hangi elementlerden oluşur?", "Su, iki hidrojen (H) ve bir oksijen (O) atomunun birleşmesiyle oluşan H2O bileşiğidir."),
        ("Fotosentez nedir?", "Fotosentez, bitkilerin, alglerin ve bazı bakterilerin güneş ışığı enerjisini kullanarak karbondioksit ve sudan besin (glikoz) ve oksijen ürettiği biyolojik süreçtir."),
        ("DNA nedir?", "DNA (Deoksiribonükleik asit), canlıların genetik bilgisini taşıyan ve nesilden nesile aktaran çift sarmal yapılı moleküldür."),
        ("Türkçe hangi dil ailesine aittir?", "Türkçe, Altay dilleri kuramıyla ilişkilendirilen Türk dilleri ailesinin Oğuz (Güneybatı) grubuna ait sondan eklemeli bir dildir."),
        ("Sondan eklemeli dil ne demektir?", "Sondan eklemeli dil, sözcük köklerinin sonuna yapım ve çekim ekleri getirilerek yeni anlamlar ve dilbilgisi ilişkileri oluşturulan dil türüdür. Türkçe bunun en belirgin örneklerindendir."),
        ("Türkiye'nin en büyük gölü hangisidir?", "Türkiye'nin yüzölçümü bakımından en büyük gölü Van Gölü'dür."),
        ("Türkiye'nin en yüksek dağı hangisidir?", "Türkiye'nin en yüksek dağı, 5.137 metre yüksekliğindeki Ağrı Dağı'dır."),
        ("Mevlana Celaleddin Rumi kimdir?", "Mevlana Celaleddin Rumi (1207-1273), 13. yüzyılda Konya'da yaşamış ünlü mutasavvıf, düşünür ve şairdir. En bilinen eseri Mesnevi'dir."),
        ("Yunus Emre kimdir?", "Yunus Emre, 13. yüzyılın sonu ile 14. yüzyılın başlarında Anadolu'da yaşamış, sade Türkçesi ve insan sevgisini işleyen şiirleriyle tanınan ünlü halk şairi ve mutasavvıftır."),
        ("Python programlama dili ne için kullanılır?", "Python; veri bilimi, yapay zeka, web geliştirme, otomasyon ve bilimsel hesaplama gibi pek çok alanda kullanılan yüksek seviyeli, okunabilirliği yüksek bir programlama dilidir."),
        ("Merhaba, nasılsın?", "Merhaba! İyiyim, teşekkür ederim. Sana nasıl yardımcı olabilirim?"),
        ("Kendini tanıtır mısın?", "Merhaba, ben ÇINAR. Sabit bellekli SO(5) geometrik durum takibi ve seyrek Hipokamp belleği üzerine kurulu Türkçe bir yapay zeka dil modeliyim."),
    ]
    # Bu temel çekirdek çiftleri hafifçe tekrarla (dengeli temsil için 4x):
    out = ciftler * 4

    # Doğal dilde 3 bardak (A, B, C) durum takibi soruları (1..4 hamle, ~1.200 örnek):
    hamle_metin = [
        ("sol ve orta bardak yer değiştirir", lambda s: (s[1], s[0], s[2])),
        ("orta ve sağ bardak yer değiştirir", lambda s: (s[0], s[2], s[1])),
        ("sol ve sağ bardak yer değiştirir", lambda s: (s[2], s[1], s[0])),
        ("bardaklar sola kaydırılır", lambda s: (s[1], s[2], s[0])),
        ("bardaklar sağa kaydırılır", lambda s: (s[2], s[0], s[1])),
    ]
    for _ in range(1200):
        durum = ("A", "B", "C")
        k = rng.randint(1, 4)
        sec = [rng.choice(hamle_metin) for _ in range(k)]
        adimlar = []
        for idx_m, (aciklama, fn) in enumerate(sec, 1):
            durum = fn(durum)
            adimlar.append(f"{idx_m}. adımda {aciklama}")
        sonuc = "".join(durum)
        soru = f"Başlangıçta A, B, C sırasıyla dizilmiş üç bardak var. " + "; ".join(adimlar) + ". Son durumda bardakların sırası ne olur?"
        cevap = f"Verilen {k} adım sırasıyla uygulandığında bardakların son sırası {sonuc} olur."
        out.append((soru, cevap))
    return out


def qa_verisini_hazirla(tok):
    os.makedirs(VERI_DIR, exist_ok=True)
    ham_ciftler = []

    # 1) TFLai/Turkish-Alpaca (data.json)
    print("[1/4] TFLai/Turkish-Alpaca indiriliyor...", flush=True)
    try:
        p1 = hf_hub_download("TFLai/Turkish-Alpaca", "data.json", repo_type="dataset")
        with open(p1, "r", encoding="utf-8") as f:
            d1 = json.load(f)
        ek = 0
        for row in d1:
            inst = str(row.get("instruction", "") or "").strip()
            inp = str(row.get("input", "") or "").strip()
            out = str(row.get("output", "") or "").strip()
            soru = f"{inst}\n{inp}" if inp else inst
            ok = temiz_qa_mi(soru, out)
            if ok:
                ham_ciftler.append(ok)
                ek += 1
        print(f"  Turkish-Alpaca: {ek} temiz çift", flush=True)
    except Exception as e:
        print(f"  UYARI Turkish-Alpaca: {e}", flush=True)

    # 2) Quardo/wikipedia-turkish-qa-v2 (output.jsonl)
    print("[2/4] Quardo/wikipedia-turkish-qa-v2 indiriliyor...", flush=True)
    try:
        p2 = hf_hub_download("Quardo/wikipedia-turkish-qa-v2", "output.jsonl", repo_type="dataset")
        ek = 0
        with open(p2, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                soru = row.get("question") or row.get("instruction") or row.get("soru") or ""
                cevap = row.get("answer") or row.get("output") or row.get("cevap") or ""
                ok = temiz_qa_mi(soru, cevap)
                if ok:
                    ham_ciftler.append(ok)
                    ek += 1
        print(f"  wikipedia-turkish-qa-v2: {ek} temiz çift", flush=True)
    except Exception as e:
        print(f"  UYARI wikipedia-turkish-qa-v2: {e}", flush=True)

    # 3) merve/turkish_instructions (instructions.csv)
    print("[3/4] merve/turkish_instructions indiriliyor...", flush=True)
    try:
        p3 = hf_hub_download("merve/turkish_instructions", "instructions.csv", repo_type="dataset")
        ek = 0
        with open(p3, "r", encoding="utf-8", errors="ignore") as f:
            rdr = csv.DictReader(f)
            for row in rdr:
                inst = str(row.get("talimat") or row.get("instruction") or "").strip()
                inp = str(row.get("giriş") or row.get("input") or "").strip()
                out = str(row.get("çıktı") or row.get("output") or "").strip()
                soru = f"{inst}\n{inp}" if inp else inst
                ok = temiz_qa_mi(soru, out)
                if ok:
                    ham_ciftler.append(ok)
                    ek += 1
        print(f"  merve/turkish_instructions: {ek} temiz çift", flush=True)
    except Exception as e:
        print(f"  UYARI merve/turkish_instructions: {e}", flush=True)

    # Tekilleştirme (soru normalize anahtarıyla):
    gorulen = set()
    tekil = []
    for s, c in ham_ciftler:
        k = s.lower()[:120]
        if k not in gorulen:
            gorulen.add(k)
            tekil.append((s, c))

    rng = random.Random(42)
    sent = sentetik_mantik_ve_bilgi_qa(rng)
    rng.shuffle(tekil)
    # 55.000 yüksek kaliteli tekil SFT çifti + sentetik bilgi & 3-bardak mantık:
    hepsi = tekil[:55000] + sent
    rng.shuffle(hepsi)
    print(f"  Toplam birleşik temiz SFT çifti: {len(hepsi)}", flush=True)

    # Tokenize & paketle (her örnek: [SORU_TOK] + soru_ids + [CEVAP_TOK] + cevap_ids + [SON_TOK], max 256 token):
    MAX_LEN = 256
    seqs = []
    cevap_baslar = []
    for s, c in hepsi:
        s_ids = list(tok.kodla(s))
        c_ids = list(tok.kodla(c))
        if len(s_ids) + len(c_ids) + 3 > MAX_LEN or len(c_ids) < 3:
            continue
        seq = [SORU_TOK] + s_ids + [CEVAP_TOK] + c_ids + [SON_TOK]
        seqs.append(seq)
        cevap_baslar.append(len(s_ids) + 1)  # CEVAP_TOK konumu (bunun çıktısından itibaren kayıp!)

    # Düzleştirilmiş indeksli CSR formatı (hızlı npz yükleme):
    n_val = max(400, int(len(seqs) * 0.03))
    val_seqs, val_cb = seqs[:n_val], cevap_baslar[:n_val]
    eg_seqs, eg_cb = seqs[n_val:], cevap_baslar[n_val:]

    def kaydet_csr(yol, slist, cblist):
        ofset = np.zeros(len(slist) + 1, dtype=np.int64)
        for i, q in enumerate(slist):
            ofset[i + 1] = ofset[i] + len(q)
        duz = np.empty(int(ofset[-1]), dtype=np.int32)
        for i, q in enumerate(slist):
            duz[ofset[i]:ofset[i + 1]] = q
        np.savez(yol, duz=duz, ofset=ofset, cevap_bas=np.array(cblist, dtype=np.int32))
        print(f"  Kaydedildi: {yol} ({len(slist)} örnek, {len(duz)/1e6:.2f}M token)", flush=True)

    kaydet_csr(os.path.join(VERI_DIR, "sohbet_sft_egitim.npz"), eg_seqs, eg_cb)
    kaydet_csr(os.path.join(VERI_DIR, "sohbet_sft_val.npz"), val_seqs, val_cb)
    return hepsi[:8]


def temiz_on_egitim_hazirla(tok, hedef_egitim_tok=55_000_000, hedef_val_tok=1_000_000):
    """D:/kok_veri/buyuk.u16 içinden spam/yabancı-dil/forum çöpünü eleyerek ~55M temiz Türkçe token çıkarır."""
    print(f"[4/4] {BUYUK_YOL} temizlenip süzülüyor (hedef {(hedef_egitim_tok+hedef_val_tok)/1e6:.1f}M token)...", flush=True)
    mm = np.memmap(BUYUK_YOL, dtype=np.uint16, mode="r")
    N = len(mm)
    t0 = time.time()

    eg_parcalar = []
    val_parcalar = []
    eg_top = 0
    val_top = 0
    kabul_belge = 0
    red_belge = 0

    # Belge sınırları (token == 0) üzerinden 4M tokenlık bloklarla tara (baştan + ortadan Wikipedia ağırlıklı!)
    BLOK = 4_000_000
    # Önce baştaki Wikipedia + temiz Türkçe kesitleri ve orta Wikipedia kesitini gez:
    baslangiclar = list(range(0, N - BLOK, BLOK))
    for b0 in baslangiclar:
        if eg_top >= hedef_egitim_tok and val_top >= hedef_val_tok:
            break
        parca = np.array(mm[b0:b0 + BLOK], dtype=np.uint16)
        sifirlar = np.flatnonzero(parca == 0)
        if len(sifirlar) < 2:
            continue
        for i in range(len(sifirlar) - 1):
            a, b = int(sifirlar[i]), int(sifirlar[i + 1])
            uz = b - a
            if uz < 60 or uz > 8192:
                continue
            # Hızlı örnek çözme: ilk 220 tokenla temizlik kontrolü (çok hızlı!)
            ornek = tok.coz(parca[a + 1:min(b, a + 221)].tolist())
            if not temiz_turkce_mi(ornek, min_len=140):
                red_belge += 1
                continue
            kabul_belge += 1
            belge = parca[a:b]
            if val_top < hedef_val_tok and (kabul_belge % 50 == 0):
                val_parcalar.append(belge)
                val_top += len(belge)
            elif eg_top < hedef_egitim_tok:
                eg_parcalar.append(belge)
                eg_top += len(belge)
            if eg_top >= hedef_egitim_tok and val_top >= hedef_val_tok:
                break
        if b0 % (BLOK * 5) == 0:
            print(f"  taranan={b0/1e6:5.1f}M | kabul={kabul_belge} red={red_belge} | eg={eg_top/1e6:.2f}M val={val_top/1e6:.2f}M ({time.time()-t0:.1f}s)", flush=True)

    eg_arr = np.concatenate(eg_parcalar)[:hedef_egitim_tok]
    val_arr = np.concatenate(val_parcalar)[:hedef_val_tok]
    eg_yol = os.path.join(VERI_DIR, "temiz_tr_egitim.u16")
    val_yol = os.path.join(VERI_DIR, "temiz_tr_val.u16")
    eg_arr.tofile(eg_yol)
    val_arr.tofile(val_yol)
    print(f"  TEMİZ ÖN-EĞİTİM HAZIR ({time.time()-t0:.1f}s): eg={len(eg_arr)/1e6:.2f}M ({eg_yol}), val={len(val_arr)/1e6:.2f}M ({val_yol})", flush=True)
    print(f"  Kabul/Red belge: {kabul_belge} / {red_belge} (%{100*kabul_belge/max(1,kabul_belge+red_belge):.1f} temiz)", flush=True)
    print("  Örnek temiz belge:", repr(tok.coz(eg_arr[:120].tolist())[:250]), flush=True)


if __name__ == "__main__":
    tok = Tokenizer(TOK_YOL)
    ornekler = qa_verisini_hazirla(tok)
    print("  Örnek SFT çifti:", ornekler[0] if ornekler else "yok", flush=True)
    temiz_on_egitim_hazirla(tok, hedef_egitim_tok=55_000_000, hedef_val_tok=1_000_000)
