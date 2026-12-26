# ÇINAR V5.2 — P8a: yanlış işlemci etkinliği ve "kanıt kapısı" — ÖN KAYIT

_Yazıldı: 2026-12-26 ~14:10, kapılı HİÇBİR değerlendirmeden ÖNCE. Bilinenler: tanı koşuları `diag_false_act_P0.json`, `_A0.json`
(köprü açık/kapalı, NL_OOD 6 alan × 50, CPU fp32) ve birim testleri; 8 örneklik CPU zamanlama koşusu (tohum 0, doğrulama; sayılar
kullanılmadı)._

## 1. Gözlem (tanı)
V5.2a (A0) ve V5.2a+ (P0) köprüleri açıkken `nl_vars` %28 → %14 (her iki model; 50 sorunun 50'sinde cevap değişiyor: 14 bozulma,
7 düzelme). Cevap konumunda kapı ort. 0,98–0,99 açık ve enjeksiyon ‖inj‖/‖z‖ ≈ 1,0–1,1, ama istem başına işlemciye giden olay sayısı
0,04 (A0) / 0,3 (P0). `nl_graph` A0'da 54 → 40. `nl_perm/bool/geom`'da kapı ≈ 0, cevaplar birebir aynı. Yorum: kapı "cevap konumu"
öğrenmiş (eğitimde her örnek bir programdı); işlemci HİÇ komut yürütmeden başlangıç durumunun okuması LM'ye enjekte ediliyor.

## 2. Hipotez H-P8a
**Kanıt kapısı:** inj_t ← inj_t · 1[n_t ≥ k], n_t = t konumuna kadar (dahil) işlemciye giden olay (komut) sayısı (çekirdeğin kullandığı
olay tanımıyla aynı: p_op[NOP] < 0,5). **k = 1 önceden sabitlendi** (ilke: hiç komut yürütülmediyse işlemcinin taşıdığı bilgi yok);
seçim yapılmaz. Eğitimsiz, nedensel, akışta durum = 1 tamsayı sayaç. Çıkarım bayrağı `min_events` (varsayılan 0 = önceki davranış).

## 3. Ölçümler (CPU fp32, eşleştirilmiş: aynı cihaz, aynı örnekler, kapılı vs kapısız)
* NL_OOD (regress ile aynı 300 soru): V5.2a+ P s0, s1, s2 (birincil) ve V5.2a A s0, s1, s2 (ikincil); köprü kapalı / açık / açık+kapı.
* Köprü yeteneği: V5.2a+ TEST alt kümesi n=64 / rejim / biçim (7 rejim × Python/Türkçe; tam testin ilk 64'ü), `gen` doğruluğu, k=0 ve k=1.
* Raporlanır: alan başına olaylı istem oranı, cevap değişimleri, Türkçe düzyazıda olay oranı.

## 4. Ön kayıtlı kapılar (V5.2a+ P, 3 tohum ortalaması)
* **G8a-1 (yanlış etkinlik giderilir):** köprü açık + kapı, her NL alanında köprü kapalının en fazla 2 puan altında (`nl_vars` dahil)
  **ve** 6 alan ortalaması köprü kapalının ≥ −1 puanı.
* **G8a-2 (yetenek korunur):** köprü testi (14 hücre ortalaması) kapılı − kapısız ≥ −1,0 puan.
* Karar: ikisi → PASS; yalnız biri → PARTIAL; hiçbiri → FAIL. V5.2a A modelleri aynı ölçütlerle ikincil olarak raporlanır.

## 5. Sınırlar
* Kural elle tasarlanmıştır (öğrenilmiş değil) ve açıkça belgelenir; işlemcinin kendi iç durumunu kullanır, dış araç/oracle yok.
* Kapı yalnız "hiç komut yok" durumunu engeller; istemde yanlışlıkla ≥1 olay tetiklenirse enjeksiyon sürer (bu oran raporlanır).
  Öğrenilmiş alternatif: Faz B'nin NL negatifleri (V5.2a kuyruğu, GPU).
* Gerçek işlemci yardımının NL'ye taşınması (ör. `nl_vars`'ı işlemciyle çözmek) bu fazın konusu DEĞİL (ayrı ön kayıt gerekir).
