# ÇINAR V5.2 — P6 RAPORU: uyarlamalı düşünme, tam en kısa yol ve kendi hesabını denetleme

**Ön kayıt:** `research/v5_2/p6_adaptive/DESIGN.md` (+ Ek 1) · **Ham sonuçlar:** `results/v5_2/p6_adaptive/p6_{reach,class}_s{0,1,2}.json`,
`p6_tau_s{0,1,2}.json`, iterasyon 3: `p6_reach_it3_s*.json`, `p6_tau_it3_s*.json`; tablo `SUMMARY.md` (`summarize_p6.py`, elle kopya yok) · **Ağırlıklar:** `E:\cinar_cikti\v5_2\p6\` ·
**Donanım:** CPU, 1 iş parçacığı, koşu başına ~21–30 dk · **Durum: PARTIAL** (G6-1 PASS, G6-2 FAIL; iterasyon 2 ve 3'te de FAIL → çizgi kapatıldı)

## 1. Ne ölçüldü
V5-C parite/erişilebilirlik görevinden AYRI olarak **tam en kısa yol mesafesi**. Model: V5-C'nin girdi-çapalı paylaşılan adım hücresi
(değiştirilmeden) + düğüm başına "ulaşıldı" başı; cevap = hedef bayrağının 0,5'i İLK geçtiği adım (yapısal önsel: çıktı = yineleme
sayacı). Kontrol `class`: aynı hücre + V5-C tarzı sınıf başı. Eğitim: N 6–10, mesafe 0–4 (+ erişilemez). Çıkarımda oracle yok.

## 2. Uyarlamalı hesap (TEST, n=512/rejim, 3 tohum; tüm hücrelerde std 0)
| rejim (eğitim mesafe ≤ 4) | k=4 | k=8 | k=16 | k=32 | **uyarlamalı** | ort. adım | eşit-bütçe sabit k̄ |
|---|---|---|---|---|---|---|---|
| iid | 100 | 100 | 100 | 100 | **100** | 4,47 | 100 (k̄=5) |
| ood_d6_10 | 0 | 58,8 | 100 | 100 | **100** | 10,32 | 100 (k̄=10) |
| ood_d12_16 | 0 | 0 | 100 | 100 | **100** | 16,14 | 100 (k̄=16) |
| **ood_d18_24** (eğitimin 4–6 katı) | 0 | 0 | 0 | 100 | **100** | 23,13 | 86,5 (k̄=23) |
| **mix_1_16** | 33,4 | 54,7 | 100 | 100 | **100** | 10,74 | **71,5** (k̄=11) |

* **G6-1** mix_1_16 uyarlamalı − eşit ortalama bütçeli sabit = **+28,5 puan → PASS** (k̄ doğrulamadan).
* Aşırı düşünme yok (k=64 − uyarlamalı = 0), yanlış erken durma 0, tohum başarısızlığı yok.
* `class` kontrolü: iid'de uyarlamalı %86,5, tüm OOD rejimlerinde **%0** (sınıf başı görülmemiş mesafeleri üretemiyor; argmax erken
  sabitlenip 3 adımda duruyor). Mesafenin sınıf başından değil yineleme sayısından okunması belirleyici (yapısal önsel).

## 3. Kendi hesabını denetleme + hata enjeksiyonu (TEST; ulaşılabilir ve mesafe ≥ 2 örnekler, t_inj = mesafe // 2, düğümlerin %30'u karıştırılır)
| rejim | yalnız devam | **iter. 1: doğrula+yeniden (τ=0,5)** | tespit | **iter. 2: τ doğrulamadan** (s0 / s1 / s2) | temiz-acc | bozma |
|---|---|---|---|---|---|---|
| iid | 77,5 | 86,1 | 9,2 | 93,8 / 92,1 / 91,7 | 100 | 0 |
| ood_d6_10 | 56,8 | 77,5 | 21,6 | 93,0 / 81,3 / 84,4 | 100 | 0 |
| ood_d12_16 | 55,6 | 74,6 | 20,7 | 94,7 / 78,3 / 78,3 | 100 | 0 |
| ood_d18_24 | 46,6 | 66,4 | 20,9 | 94,1 / 71,1 / 71,9 | 100 | 0 |
| mix_1_16 | 61,9 | 73,9 | 12,3 | 91,5 / 79,1 / 78,9 | 100 | 0 |

* **G6-2** (≥ 0,9 × temiz ve bozma ≤ %2; mix_1_16 ve ood_d6_10): iterasyon 1 **73,9 / 77,5 → FAIL**; iterasyon 2 (Ek 1; τ tohum 0:
  0,99, tohum 1–2: 0,97, temiz yanlış alarm ≤ %5 kuralıyla) **83,1 / 86,2 → FAIL**. Tohum 0 tek başına geçiyor (91,5 / 93,0;
  tespit %68–88); tohum 1–2'de doğrulayıcı ayırt etme gücü düşük (tespit %18–31).
* **İterasyon 3** (Ek 2: sınıf dengeli doğrulayıcı kaybı + enjeksiyon oranı 0,5; yeniden eğitim, 3 tohum, τ Ek 1 kuralıyla doğrulamadan —
  üç tohumda da 0,85): mix_1_16 τ=0,5 **76,4**, τ_val **85,8**; ood_d6_10 τ=0,5 **80,0**, τ_val **87,3** → **FAIL**. Tespit %39–57'ye
  çıktı (iter. 2: %35–48), temiz yanlış alarm %2–4,5 (ek adım ort. ≤ 0,85), bozma yine %0. Uyarlamalı doğruluk korunuyor
  (d18_24 99,93, diğerleri 100; G6-1 hâlâ geçer).
* **Bozma oranı her koşulda %0**, temiz yanlış alarm ≤ %1,6: doğrulayıcı doğru cevabı bozmuyor (ajan hedefi "≤ %2" sağlanıyor), ama
  hataların çoğunu kaçırıyor.
* Teşhis (doğrulama, tohum 0): enjeksiyon hatalarının %72–82'si "çok küçük" cevap. Hedef bayrağı erken yanıyor ve ilk-geçiş okuması
  geri alınamıyor; devam ederek düzelmiyor. Yanlışlarda hedef bayrağı > 1 kez değişme oranı %36–51 (doğrularda %3): güçlü ama
  doğrulayıcının yeterince kullanmadığı bir iz.

## 4. Yorum
* **Güçlü sonuç:** paylaşılan ağırlıklı yinelemeli hücre + yineleme-sayacı okuması + parametresiz sabit-nokta durması, eğitimde en çok
  4 olan mesafeyi 24'e kadar **%100** tam veriyor; hesap mesafeyle orantılı (4,5 → 23,1 adım). Eşit ortalama bütçeli sabit derinlik,
  değişken zorluklu karışımda 28,5 puan geride.
* **Zayıf sonuç:** öğrenilen öz-denetim geçici hataları güvenilir yakalamıyor; tek sabit eşikte tohumlar arası kararsız.

## 5. Sınırlar
Hata modeli geçici (yeniden hesap girdiden temiz koşar), kalıcı hata kapsam dışı. "Ulaşıldı" başı + ilk-geçiş sayacı ve sabit-nokta
durması yapısal önseldir. Bağımlı/bağımsız alt görev planlaması ve paralel yürütme süresi bu fazda **NOT RUN**. Sentetik çizgeler.
İterasyon 2 sonuçlar görüldükten sonra tanımlandı (yalnız doğrulamadan seçim; yeniden eğitim yok).

## 6. Kapanış (§15: üç anlamlı hipotez) ve alternatifler
Öğrenilen öz-denetim için üç iterasyon denendi (sabit eşik → doğrulamadan eşik → sınıf dengeli yeniden eğitim); en iyi ortalama
85,8 / 87,3, kapı 90. Çizgi kapatıldı. Önerilen alternatifler (koşulmadı): (a) **çift hesap + karşılaştırma** (geçici hatada ikinci
temiz koşu ile cevap karşılaştırması; tespit yapı gereği ~%100, maliyet ~2×) — öğrenilmiş değil, yapısal kontrol olarak açıkça
işaretlenmeli; (b) monotonluk ihlali (erişim bayrağının 1→0 düşüşü) üzerine sabit kural — iz istatistiği zaten doğrulayıcı girdisinde,
öğrenilen ağırlık bunu yeterince kullanmıyor; (c) kalıcı hata modeli ile yeniden tanım.

## 7. Kısa Türkçe özet (§15)
**Ölçülen:** tam mesafe genellemesi, eşit-bütçe kıyası, hata enjeksiyonunda öz-denetim. **Değişen:** iter. 2'de yalnız eşik
(doğrulamadan), iter. 3'te doğrulayıcı kaybı dengelendi + enjeksiyon 0,5. **Başarısız:** G6-2 (üç iterasyonda da), `class` OOD (%0).
**Sonraki:** öz-denetim çizgisi kapalı; alternatif (a) ayrı ön kayıtla. **Kaynak:** CPU 9 × ~21–30 dk (3'erli paralel) + eşik taramaları
~2 × 6 dk; GPU yok.
