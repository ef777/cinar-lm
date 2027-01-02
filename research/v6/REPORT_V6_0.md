# V6-0 RAPORU — 161M'den yerel devam eğitimi (A770 XPU) ve köprü uyarlaması

_2027-01-01. Ön kayıt: `research/v6/DESIGN_V6_0.md` (Ek 1–5). Bütün sayılar ham JSON'dan (`results/v6/v6_0/`);
otomatik özet `results/v6/v6_0/V6_0_SUMMARY.{md,json}` (`research/v6/summarize_v6_0.py`); iki dilli PDF özeti
`docs/v6_0/CINAR_V6-0_Rapor_TR.pdf`, `docs/v6_0/CINAR_V6-0_Report_EN.pdf` (`docs/v6_0/build_v6_0_report.py`)._

## 1. Hüküm

| Kapı | Ölçüm | 161M | V6-0 | Eşik | Sonuç |
|---|---|---|---|---|---|
| **G1** (ana) | v6_val1024 BPB | 1,6496 | **1,1350** | ≤ 1,600 | **PASS** |
| **G2** | temiz_kanonik / temiz_tam1024 BPB | 1,6034 / 1,5756 | **1,1775 / 1,1431** | ≤ taban | **PASS** (G2+ hedefi ≤ 1,585 de tuttu) |
| **G3** | NL_OOD ort. | 29,67 | 28,33 | ≥ 26,67 | PASS |
| | V3.2 5 nesne k4 mc | 79,17 | 70,83 | ≥ 70,83 | PASS (**tam eşikte**) |
| | V3.2 5 nesne k4 parite | 100 | 100 | ≥ 91,67 | PASS |
| | V3.2 yazmaç mc | 25,0 | 15,0 | ≥ 15,0 | PASS (**tam eşikte**) |
| | k_think: k2 − k0 | 29,33 | 25,33 | ≥ 20 | PASS |
| **G4** | P9 kesin akış, tepe VRAM 1.024 → 65.536 token | — | **0,0 MB fark** | ≤ 5 MB | **PASS** |
| **G5** | P8b nl_vars OOD, köprü, 3 tohum ort. (300 adım uyarlama) | 84,57 | **88,35** | ≥ 81,57 | **PASS** |

**Gövde: PASS. Köprü (G5): PASS.** Ek teşhisler (kapı değil):

| Teşhis | Sonuç | Yorum |
|---|---|---|
| D0: eski köprü, yeni gövde, uyarlamasız | 21,42 (dil modeli tabanı 21,09) | Köprü gövdeye bağlı; uyarlamasız kullanılamaz |
| D1 (Ek 3): eski gövde + aynı 300 adım | 90,62 | G5 − D1 = −2,28 → **yeni gövdenin köprüye katkısı gösterilemedi** |
| Ek 4: yeni gövde + 1.000 adım | 88,74 (< 90,62) | Ön kayıt kuralıyla **fark "yeni gövde bedeli"**; ama bkz. §5.4: fark tohum saçılımının içinde |
| **Ek 5: yeni gövde + 1.000 adım, hep tohum 0 köprüsünden sıcak başlangıç** | **98,89** (3/3 tohum ≥ 95) | Kural H tuttu: **iyi OOD durumu sıcak başlangıçtan miras**. Doğrulamayla seçilen köprü `_ws0_s4`: test **99,02** (§5.5) |
| Ek 7: serbest Türkçe, 5 sabit ifade ailesi | görülen aileler 97,20, görülmemiş aileler **18,29 / 9,11** | **FAIL**: ayrıştırıcı yüzey kalıbını ezberledi; tavan 100 (§5.6). İzleme: Ek 8, Ek 9 |
| Ek 8: serbest Türkçe, bileşimsel ifade havuzu | görülen 97,85, görülmemiş aileler **72,20 / 31,12** (Ek 7'ye göre +53,9 / +22,0) | **FAIL**: eşik 80; tutulan fiil kökleri ("büyüt" %0) okunmuyor (§5.7) |
| Ek 9: havuz + sözcük sonu çapası | görülen 97,07, görülmemiş aileler **64,52 / 25,98** (Ek 8'e göre −7,7 / −5,1) | **FAIL**: fiil tanındı, rol ataması (hedef yazmaç) yanlış (§5.8). Serbest Türkçe köprüsü: `_ek8_s8` |
| Ek 10: argüman çerçeveleri + 2–6 değişken, YENİ test aileleri T3–T4 | T3–T4 **58,85 / 40,76** (Ek 8 köprüsü 59,18 / 28,32); eski T1–T2 53,84 / 34,18 (Ek 8: 75,39 / 39,26) | **FAIL**: kopyada rol hatası büyük ölçüde düzeldi, ama görülmemiş fiil kökü ve bildirim/takas karışması kaldı; eski ailelerde gerileme (§5.9, §5.10) |
| Ek 11: aynı kökler, 12 çekim türü (eğitimde 6), Ek 10 reçetesi | görülmemiş çekim türleri T5–T7 **74,80 / 46,42** (Ek 10 köprüleri 61,52 / 29,62); görülen aileler 92,64 | **FAIL**: eşik 90 / 70; işlemcisiz kontrole fark 16,8 (< 30); görülen aileler 95'in altına düştü (§5.11) |
| Ek 12: geniş fiil sözlüğü (bütün çekimler, önceki tutulan kökler eğitimde) + el yazısı 40 soru H12 | yeni bağlaç / soru ailesi T8–T9 **91,67 / 91,99** (Ek 8 köprüsü 61,13 / 28,71); görülen aileler **85,94**; H12 **47,5** (Ek 8 köprüsü 40,0) | **FAIL**: görülen aileler < 95 ve H12 < 75; eğitimde olmayan kökler (T10) değişmedi (§5.12). Teşhis ve Ek 13 §5.13 |
| Ek 13: Ek 12'nin aynı verisi, olay sözcükten SONRAKİ tokende | görülen aileler **80,15** (Ek 12: 85,94); yeni aileler T8–T9 93,75 / 86,78 (Ek 12: 91,67 / 91,99); resmî biçim 93,42; H12 **57,5** (Ek 12: 47,5) | **FAIL**: G13-1/2/3 tutmadı, G13-4 tuttu. Artırma hatası düzeldi (F1 0 → 83–86), yerine bildirim hedef yazmacı ve çıkarma hataları geldi (§5.14) |

Kısa yorum: devam eğitimi Türkçe dil modellemesini çok büyük ölçüde iyileştirdi (BPB −%31, iki ayrı doğrulama kümesinde)
ve sabit belleği korudu. Durum takibi yetenekleri eşiklerin üstünde kaldı ama iki kalem tam eşikte; V3.2'nin kapı dışı
kalemleri de geriledi (§4.2). Köprü yeni gövdeye 300 adımda uyarlanabiliyor, fakat yeni gövde köprü doğruluğunu artırmıyor.
Ek 5 köprü tarafındaki asıl darboğazı çözdü: uyarlama her seferinde en iyi köprüden (tohum 0) başlatılınca 3 veri sırasının
üçünde de OOD %98,4–99,2 (tavanla aynı). **Önerilen V6-0 köprüsü `_ws0_s4`** (doğrulamayla seçildi, test 99,02);
resmî G5 hükmü (`_w300`, 88,35) değişmedi.

## 2. Ne yapıldı

- **Başlangıç:** `cinar_160m_v5.pt` (161,3M, SHA-256 `006c9d03…0938`), katı yükleme; mimari aynı (yalnız `T_max` 512 → 1024).
- **Veri (`E:\cinar_veri\v6_0\`, parça başına SHA-256 `manifest.json`):** 400M token yeni karışım (FineWeb2-HQ Türkçe + Vikipedi
  + FineWeb-Edu + FineMath + %2 sentetik durum takibi), 20,3M izin verici lisanslı GitHub Python (codeparrot/github-code-clean),
  55M token 161M'nin eski Türkçe verisi (unutmaya karşı). Örnekleme: yeni %84,2 · eski Türkçe %11,6 · Python %4,3.
  Her adıma ek olarak 161M'nin kendi görev karışımından bir **tekrar partisi** (ağırlık 0,3).
- **Reçete:** T=1024, 65.536 token/adım, Muon + AdamW (sıfırdan reçetenin 0,3 katı lr), 150 adım ısınma, WSD (son %20 düşüş),
  bf16 autocast, fp32 ağırlık. **Ara kayıt seçimi yok** — değerlendirilen model son adım.
- **Hız (matematiksel olarak aynı, `bench_xpu.jsonl`):** bloklu kayan pencereli dikkat (`fast_swa.py`, başvuruyla göreli fark
  4e-7) + mikro-parti 4 → ileri+geri **1,68×** (2.532 → 4.258 tok/s). Gerçek döngü ortalaması ~3.880 tok/s (kullanıcının
  paralel CPU işleri yüzünden hedefin altında; model başlatma-sınırlı).
- **Süre:** 02:20 → 12:12, **2.047 adım, 134,2M token, 9,60 sa**, kesinti yok. Son ağırlık
  `E:\cinar_cikti\v6\v6_0\cinar_v6_S161_final.pt`, SHA-256 `4eb8c184…bd4fd4a`.

## 3. Eğitim eğrisi (ara ölçümler 300K token alt kümede, yalnız izleme; son satır tam kümeler)

| Adım | Token | temiz_kanonik | temiz_tam1024 | v6_val1024 |
|---|---|---|---|---|
| 0 (161M) | 0 | 1,6034 | 1,5756 | 1,6496 |
| 406 | 26,6M | 1,313 | 1,2873 | 1,2981 |
| 861 | 56,4M | 1,2577 | 1,2275 | 1,2368 |
| 1.326 | 86,9M | 1,2265 | 1,1966 | 1,2078 |
| 1.789 | 117,2M | 1,1995 | 1,1684 | 1,1787 |
| **2.047 (son, tam küme)** | 134,2M | **1,1775** | **1,1431** | **1,1350** |

Eğitim kaybı (20 adım ortalaması) 6,68 → 4,40; tekrar partisi kaybı 1,80 → 1,30. Eğri son %20'lik düşüş fazında bile
iniyordu: **model doymadı**; daha fazla veri ve süre daha da iyileştirirdi.

İlk ara ölçümdeki beklenmedik büyük düşüş yorumlanmadan önce sızıntı denetimi yapıldı (§7): açıklamaz.
Bağlam: 161M'nin Türkçe eğitim verisi yalnız ~55M token'lık tek bir derlemdi (`temiz_tr_egitim.u16`, `V5.2_FINAL.md`); V6-0
bunun yanına çoğu yeni ve çok daha çeşitli 134M token ekledi. Düşüşün büyüklüğü, tabanın veri açısından ne kadar aç olduğunu gösteriyor.

## 4. Gövde ayrıntıları (köprü kapalı, `results/v6/v6_0/v52a/regress_base.json` ↔ `results/v5_2/v52a/regress_base.json`)

### 4.1 Doğal dil muhakeme (NL_OOD, n=25/alan) ve k_think eğrisi

| | perm | vars | arith | bool | geom | graph | ort. |
|---|---|---|---|---|---|---|---|
| 161M | 0 | 28 | 8 | 68 | 24 | 50 | 29,67 |
| V6-0 | 0 | 20 | 12 | 64 | 20 | 54 | 28,33 |

k_think ortalamaları: 161M k0/k1/k2/k4 = 2,67 / 30,67 / 32,0 / 31,33 → V6-0 4,0 / 28,67 / 29,33 / 27,33. Uyarlamalı
düşünme hâlâ çalışıyor (k0 → k2 +25 puan), düzey ~2–3 puan düşük. n=25 ile bir örnek 4 puan; farklar gürültü mertebesinde.

### 4.2 V3.2 durum takibi (kapı kalemleri §1'de)

| Kalem | 161M | V6-0 |
|---|---|---|
| 3 nesne k4 / k8 / k16 mc | 23,33 / 16,67 / 30,0 | 30,0 / 13,33 / 20,0 |
| 5 nesne k4 mc / parite | 79,17 / 100 | 70,83 / 100 |
| 5 nesne k8 mc / parite | 25,0 / 100 | 12,5 / 100 |
| yazmaç mc / serbest | 25,0 / 20,0 | 15,0 / 10,0 |

Dürüst okuma: parite tam korundu; çoktan seçmeli kalemlerin çoğu geriledi (örneklem küçük: n=20–30, bir örnek 3–5 puan).
Tekrar partisi bu yetenekleri **korudu ama tam korumadı**. V6'da durum takibi verisinin payı artırılmalı (§8).

### 4.3 Kod (kapı değil; n=4/alan IID, n=24/alan OOD; sentetik görevler)

| | exec | gen | algo | fix | ort. |
|---|---|---|---|---|---|
| IID 161M → V6-0 | 25 → 41,67 | 100 → 100 | 100 → 100 | 75 → 100 | 75 → **85,42** |
| OOD 161M → V6-0 | 4,17 → 4,17 | 25 → 79,17 | 16,67 → 100 | 29,17 → 100 | 18,75 → **70,83** |

Büyük kazanç büyük olasılıkla 20M GitHub Python token'ından. Uyarı: görevler sentetik ve yaygın algoritmalar GitHub'da bol;
bu HumanEval benzeri bir sonuç **değildir**. Kod yürütme (exec) değişmedi: işlemci olmadan kodu "akılda çalıştırmak" hâlâ yok.

### 4.4 Bellek ve hız
- Parametre, sabit çekirdek (400.896 bayt) ve durum bütçesi birebir aynı (aynı mimari).
- P9 kesin akış motoru (köprü açık, `p8b_bridge_w300_s0`): tepe VRAM 1.024 / 4.096 / 16.384 / 65.536 token'da **354,5 MB sabit**;
  köprü kapalı 353,7 MB sabit. Önceden doldurma ~570 tok/s (köprü açık), ~1.400 tok/s (kapalı).
- Soru başına gecikme 394 → 731 ms; bütün değerlendirme süreleri ~1,7× uzadı. Mimari aynı olduğu için bunu ölçüm sırasındaki
  CPU yüküne (kullanıcının paralel işleri) bağlıyorum; temiz makinede yeniden ölçülmedi.

## 5. Köprü (öğrenilmiş işlemci) uyarlaması

Görev: P8b nl_vars — doğal Türkçe değişken takibi ("x 5 olsun, y x'e 3 ekle…"), resmî OOD = yeni değişken adları (p–s)
**ve** daha uzun programlar (8–12 adım), n=512. Kontroller: rastgele işlemci (randproc), işlemcisiz uçtan uca (noproc_e2e),
yalnız dil modeli (lm_only). Tavan (bridge@oracle) = ayrıştırıcı yerine doğru komutlar verilince.

### 5.1 Tüm değişkeler (OOD, köprü / tavan)

| Değişke | s0 | s1 | s2 | Ort. köprü | Ort. tavan |
|---|---|---|---|---|---|
| V5.2 (eski gövde, ek eğitimsiz) | 88,67 | 83,79 | 81,25 | 84,57 | 98,70 |
| D0: yeni gövde, uyarlamasız | 21,09 | 21,48 | 21,68 | 21,42 | 22,59 |
| **G5: yeni gövde + 300 adım** | 95,51 | 85,35 | 84,18 | **88,35** | 96,36 |
| D1: eski gövde + 300 adım | 95,31 | 92,77 | 83,79 | 90,62 | 98,83 |
| Ek 4: yeni gövde + 1.000 adım | 98,44 | 82,03 | 85,74 | 88,74 | 97,92 |
| Ek 5: yeni gövde + 1.000 adım, sıcak başlangıç hep s0 (veri tohumu 3 / 4 / 5) | 99,22 | 99,02 | 98,44 | **98,89** | 98,96 |

Kontroller her yeni-gövde koşusunda taban düzeyinde: randproc 22,2–22,9, noproc_e2e 26,6–26,7, lm_only 21,09.
Yani kazanç gerçekten işlemciden geliyor; gövde tek başına bu görevi çözmüyor.

### 5.2 D0 — köprü gövdeye bağlı
Eski köprü yeni gövdede hiç eğitilmeden tamamen çöküyor (21,4; tavan bile 22,6). Okuyucu, gövdenin iç temsillerini okuyor
ve 134M token'lık devam eğitimi bu temsilleri değiştirdi. **Gövde her değiştiğinde köprü uyarlaması şart**; sıcak
başlangıçla 300 adım (~18 dk/tohum) yetiyor — sıfırdan zincire (~13–15 sa) gerek yok.

### 5.3 D1 — yeni gövde köprüyü iyileştirmedi
Aynı 300 adım eski gövdeye verilince 90,62 (G5'ten +2,28). G5'teki artış (84,57 → 88,35) yeni gövdeden değil, köprünün
fazladan eğitiminden. Ön kayıt kuralı (G5 − D1 ≥ 2 ve 3 tohumda aynı yön) tutmadı: **"yeni gövde köprüyü iyileştirdi"
denemez.**

### 5.4 Ek 4 — 1.000 adım ve farkın kaynağı
Ön kayıtlı kural: ortalama ≥ 90,62 → "fark uyarlama süresindendi". Sonuç **88,74 → kural tutmadı; fark "yeni gövde
bedeli" olarak raporlanır** ve `_w1000` köprüsü önerilen köprü **olmaz**. Resmî V6-0 köprüsü G5'in `_w300` köprüsü olarak
kalır (test sonucuna bakarak köprü seçilmedi).

Sonradan yapılan bölüm analizi (teşhis, kapı değil) farkın nerede olduğunu gösteriyor:

| OOD bölümü (köprü, yeni gövde + 1.000) | s0 | s1 | s2 |
|---|---|---|---|
| IID | 99,8 | 99,8 | 99,8 |
| yalnız uzun programlar (ood_len) | 99,22 | 98,63 | 99,41 |
| yalnız yeni adlar (ood_name) | 99,61 | 94,14 | 94,53 |
| **ikisi birden (resmî OOD)** | **98,44** | **82,03** | **85,74** |
| ikisi birden, olay satırı seçimi tam doğru (seg_ood) | 96,09 | 38,67 | 42,58 |
| ikisi birden, tavan | 98,83 | 96,48 | 98,44 |

- Tek kaymada (yalnız uzunluk ya da yalnız ad) köprü 3 tohumda da %94–99.
- Kayıp, **iki kaymanın birleştiği** yerde ve **ayrıştırıcının olay seçiminde** (seg_ood): tohum 0 birleşik kaymayı genellemeyi
  öğreniyor (96), tohum 1 ve 2 öğrenmiyor (39–43). Aynı iki kümelilik eski gövdede de var (V5.2 seg_ood 51 / 43 / 30).
- Tavan 96–99: okuyucu ve arka uç yeni gövdede de sağlam; sorun ayrıştırıcının genellemesi.

Bu yüzden 88,74 ile 90,62 arasındaki fark (−1,9) tohum saçılımının (82–98) çok içinde. Dürüst sonuç: **yeni gövde köprüyü
ne belirgin şekilde iyileştirdi ne de belirgin şekilde bozdu; asıl darboğaz, ayrıştırıcının birleşik kaymaya genellemesinin
tohuma bağlı olması.** Eşit adımlı eski-gövde kontrolü (D1-1000) koşulmadı; "yeni gövde bedeli" ifadesi bu sınırla okunmalı.

### 5.5 Ek 5 — sıcak başlangıç mirası ve doğrulamayla köprü seçimi
Soru: Ek 4'te tohum 0'ın birleşik kaymayı genellemesi eğitim sırasındaki şanstan mı, yoksa başladığı köprüden mi geliyor?
Her tohum kendi eski köprüsünden başlıyordu; tohum 0'ın eski köprüsü zaten en iyisiydi. Ek 5'te üç yeni veri sırası
(tohum 3, 4, 5) hep **eski gövdenin tohum 0 köprüsünden** (`p8b_*_st2_s0`) başlatıldı; adım sayısı ve her şey Ek 4 ile aynı.
Ön kayıt (18:07, koşu öncesi): 3 tohumdan en az 2'si test OOD ≥ 95 ise "miras".

| Ek 5 (test, n=512) | s3 | s4 | s5 |
|---|---|---|---|
| IID | 99,8 | 99,8 | 99,8 |
| yalnız uzun programlar (ood_len) | 99,61 | 99,41 | 99,22 |
| yalnız yeni adlar (ood_name) | 99,41 | 100,0 | 99,8 |
| **ikisi birden (resmî OOD)** | **99,22** | **99,02** | **98,44** |
| ikisi birden, olay seçimi tam doğru (seg_ood) | 97,27 | 99,22 | 99,41 |
| tavan | 99,22 | 99,02 | 98,63 |
| randproc / noproc_e2e | 22,27 / 26,17 | 22,85 / 26,56 | 20,70 / 25,98 |
| doğrulama OOD (son adım, n=128) | 99,22 | 100,0 | 99,22 |

- **Kural H: 3/3 tohum ≥ 95 → "iyi OOD durumu sıcak başlangıçtan miras".** Ek 4'te seg_ood 39–43'te kalan iki tohumun yerine
  gelen üç veri sırasının hepsi 97–99. Köprü, ayrıştırıcının tavanına oturuyor (köprü ≈ tavan).
- Kontroller taban düzeyinde (randproc 21–23, noproc_e2e 26); kazanç işlemciden.
- **Seçim (ön kayıtlı protokol):** 6 yeni-gövde 1.000 adım köprüsünden (`_w1000` s0–s2, `_ws0` s3–s5) son adım doğrulama
  OOD'u en yüksek olan: `_ws0_s4` (100,0). Testi **99,02** (tavan 99,02). **Önerilen V6-0 köprüsü bu.**
  Resmî G5 hükmü (`_w300`, 88,35) değişmedi; Ek 5 bir kapı değil, bir tarif ve seçim sonucu.

**Sınırlar ve açıklamalar:**
- Tohum 3–5 **bağımsız başlatma değil**: üçü de aynı başlangıç köprüsünden, yalnız veri sırası farklı. Sonuç "bu başlangıçtan
  başlayınca veri sırasına dayanıklı" demek; "her başlatmada çalışır" demek değil.
- Başlangıç olarak tohum 0'ı, Ek 4 **test** sonuçlarını gördükten sonra seçtim. Aynı seçim doğrulamayla da çıkıyor: eski
  gövde köprülerinin son adım doğrulama OOD'u s0 89,84 / s1 84,38 / s2 79,69. Yani tarif test kümesine başvurmadan da
  aynı köprüyü seçerdi; yine de seçim anında test sonucu görülmüştü.
- `_w1000` test sonuçları seçim kuralı yazılmadan önce görülmüştü (ön kayıtta yazılı). Kuralın kendisi doğrulama OOD'una
  bakıyor; `_w1000` adayları doğrulamada da geride (99,22 / 84,38 / 87,5).

**Sabit bellek önerilen köprüyle de korunuyor** (`results/v6/v6_0/ws0_s4_p9/p9_stream/p9_xpu.json`, 21:45 sonrası, kapı değil):
kesin akış, köprü açık, tepe VRAM 1.024 / 4.096 / 16.384 / 65.536 token'da **354,5 MB sabit** (köprü kapalı 353,7 MB); akış ile tam
geçiş aynı cevabı veriyor (uzunluk 64, Python ve Türkçe %100 / %100).

**Tarif (V6 için):** gövde değişince köprüyü, doğrulamada en iyi köprüden sıcak başlatıp 1.000 adım uyarlamak; birkaç veri
sırası koşup doğrulama OOD'una göre seçmek. Tek A770'te tohum başına ~45–55 dk.

**Deneme prototipi** (`research/v6/demo_v6_0.py`, sonuçlar `results/v6/v6_0/demo_ws0_s4.md`; kapı değil): V6-0 gövdesi + `_ws0_s4`,
etkileşimli ya da örnek kipinde. Yeni bir tohumla (SEED_DEMO, eğitim/doğrulama/test tohumlarından ayrı) üretilen 64 resmî-OOD biçimli
soruda serbest açgözlü üretimle **64/64** doğru (yalnız dil modeli 22/64; küçük örneklem ve farklı puanlama, test değil). Koşudan önce
sabitlenmiş 3 el yazısı sorudan kalıp içi ikisi doğru; **kalıp dışı serbest Türkçe soruda** ("x 5 olsun, y 2 olsun. x ile y'nin
yerini değiştir…") ayrıştırıcı **hiç komut bulmadı** ve cevap yanlış: köprü yalnız eğitimdeki soru biçimini okuyabiliyor. V6 için
açık sorun: ayrıştırıcıyı çeşitli doğal dil biçimleriyle eğitmek.

### 5.6 Ek 7 — serbest Türkçe ifade aileleri (FAIL; ön kayıt `DESIGN_V6_0.md` Ek 7, özet `results/v6/v6_0/EK7_SUMMARY.md`)
Deneme prototipinin açığı üzerine: köprüye resmî biçimin yanında **5 sabit serbest Türkçe ifade ailesi** (F1–F5; ör. "Önce a 5
olsun… a'yı 3 artır… Son olarak a kaç olur?") ve yeni ad önseli (tek harf, sözcük başı) öğretildi. Sıcak başlangıç `_ws0_s4`,
1.000 adım, eğitim partisinin yarısı serbest biçim, tohum 6–8. Test: görülmemiş iki aile (T1, T2), görülmemiş adlar ve uzunluklar.
Seçim için ayrı bir doğrulama ailesi (V1) kullanıldı; test aileleri hiçbir kararda kullanılmadı.

| Köprü (test, 3 tohum ort.) | Resmî biçim (OOD) | Görülen aileler (OOD) | Görülmemiş aile, kısa | Görülmemiş aile, uzun |
|---|---|---|---|---|
| Ek 7 öncesi köprü `_ws0_s4` | 99,02 | 4,30 | 1,56 | 0,00 |
| **Ek 7 köprüsü** | 97,85 | **97,20** | **18,29** | **9,11** |
| Ek 7, doğru komut verilince (tavan) | 98,44 | 100 | 100 | 100 |
| Rastgele işlemci / işlemcisiz (aynı eğitim) | 22,14 / 27,02 | 16,60 / 21,94 | 26,76 / 31,51 | 10,87 / 22,85 |
| Yalnız dil modeli | 21,09 | 11,52 | 27,15 | 13,09 |

Tohum başına görülmemiş-uzun: 10,35 / 8,20 / 8,79. **Kapılar:** G7-1 (≥ 80) TUTMADI, G7-2 (kontrolden ≥ 30 fazla) TUTMADI
(−13,7), G7-3 (≥ 90) TUTMADI, G7-4 (resmî ≥ 95) TUTTU, G7-5 (görülen ≥ 95) TUTTU. **Hüküm: FAIL** (PARTIAL için görülmemiş-uzun
≥ 50 gerekiyordu). Köprü gördüğü 5 aileyi %97 okuyor, görülmemiş ailelerde ise kontrollerin altında kalıyor (yanlış komutları
kendinden emin işletiyor). Tavanın her yerde 100 olması darboğazın yalnız ayrıştırıcı olduğunu gösteriyor; işlemci ve sembol
tablosu yeni biçimde de çalışıyor. Doğrulamayla seçilen Ek 7 köprüsü `_ek7_s6` (resmî biçimde 98,05, `_ws0_s4`'ün ~1 puan altında;
resmî biçim için öneri `_ws0_s4` olarak kalıyor).

**Teşhis (yalnız doğrulama ailesi V1; `research/v6/diag_ek7.py`, `p8_integrated/ek7_diag_val_ek7_s{6,7}.json`):** eğitim
ailelerinde tanım tespiti %100, işlem bulma %83–100. V1'de tanım kalıbı ("a 5 ile başlasın") **%0**, artırma fiili "büyüt" **%0**,
kopya ("alsın") %18–63 bulunup hedefi %5–13 doğru; eğitimdeki bir kalıba benzeyen takas ("yer değiştirsin") %100. Yorum:
ayrıştırıcı 5 ailenin yüzey kalıplarını ezberledi.

**Ad kuralı teşhisi (kapı değil; `_ek7r0`, tohum 6, eski ad kuralı 0):** görülmemiş aile kısa 16,02, uzun 15,04; görülen aileler 94,53, resmî biçim 97,66 (aynı tohumda yeni kuralla: 21,68 / 10,35 / 96,09 / 98,05). İki kural arasındaki fark birkaç puan ve yönü tutarsız; başarısızlığın nedeni ad önseli değil.

**Doğrusal yoklama (yalnız doğrulama; `research/v6/probe_ek8.py`, `p8_integrated/ek8_probe_val{,_wordend}.json`):** donmuş
gövde özniteliklerinden olay türünü okuyan doğrusal sınıflayıcı, olay fiilin ilk tokenındayken V1'in "büyüt" olaylarının
**171/171'ini azaltma** sanıyor (nedensel gövde " büyü" tokenında sözcüğün devamını görmemiş). Olay sözcüğün son tokenına
taşınıp geniş bir ifade havuzuyla eğitilince kopya %98'e, artırma ve azaltma (4. katmanda) %100'e çıkıyor; 5 aileyle eğitilince
ikisi de %0 kalıyor. Bu iki bulgu, sonuçlar görülmeden ön kayda alınan iki izleme deneyine dönüştü: **Ek 8** (bileşimsel ifade
havuzu, aynı çapa) ve **Ek 9** (havuz + sözcük sonu çapası). İkisi de Ek 7 ile aynı test sorularında ölçülüyor.

### 5.7 Ek 8 — bileşimsel ifade havuzu (FAIL; ön kayıt `DESIGN_V6_0.md` Ek 8, özet `results/v6/v6_0/EK8_SUMMARY.md`)
Ek 7 ile aynı reçete; tek fark, serbest biçimli eğitim sorularının 5 sabit aile yerine bileşimsel bir havuzdan kurulması (her
soruda giriş, tanım, işlem cümleleri, bağlaçlar ve soru bağımsız seçilir; tanım 12, atama 11, kopya 11, takas 10, artırma 10,
azaltma 10, soru 11 kalıp). Doğrulama ve test aileleri ile onların fiil kökleri havuzda yok (birim testi). Test soruları Ek 7 ile aynı.

| Köprü (test, 3 tohum ort.) | Resmî biçim (OOD) | Görülen aileler (OOD) | Doğrulama ailesi V1 | Görülmemiş aile, kısa | Görülmemiş aile, uzun |
|---|---|---|---|---|---|
| Ek 7 köprüsü | 97,85 | 97,20 | 11,52 | 18,29 | 9,11 |
| **Ek 8 köprüsü** | 97,85 | **97,85** | **38,02** | **72,20** | **31,12** |
| Ek 8, doğru komut verilince (tavan) | 98,18 | 100 | 100 | 100 | 100 |
| Rastgele işlemci / işlemcisiz (aynı eğitim) | 22,59 / 26,30 | 18,75 / 22,27 | 24,22 / 24,48 | 29,75 / 30,47 | 11,59 / 23,63 |

Tohum başına görülmemiş-kısa 68,55 / 72,66 / 75,39; görülmemiş-uzun 26,37 / 27,73 / 39,26. **Ek 8 − Ek 7:** görülmemiş-uzun
**+22,0**, görülmemiş-kısa **+53,9**, V1 +26,5; resmî biçim ±0. **Kapılar:** G8-1 (≥ 80) TUTMADI, G8-2 (kontrolden ≥ 30 fazla)
TUTMADI (+7,5), G8-3 (≥ 90) TUTMADI, G8-4 ve G8-5 TUTTU. **Hüküm: FAIL** (PARTIAL için görülmemiş-uzun ≥ 50 gerekiyordu). Ön kayıt
kuralı gereği "çeşitlilik genellemeyi açtı" denmez (G8-1 tutmadı); doğru ifade: çeşitlilik görülmemiş biçimlerde köprüyü kontrol
düzeyinden (Ek 7) kontrolün üstüne taşıdı, kısa sorularda büyük, uzun sorularda sınırlı bir kazançla. Doğrulamayla seçilen köprü
`_ek8_s8` (test: 96,68 / 95,90 / 40,82 / 75,39 / 39,26).

**Teşhis (yalnız V1; `p8_integrated/ek7_diag_val_ek8_s{6,7,8}.json`):** takas %96–99 ve soru yazmacı %95–99 bulunuyor; ama
tutulan köklerin olayları hâlâ zayıf: "büyüt" (artırma) üç tohumda da **%0**, "ile başlasın" (atama) %39–50, "alsın" (kopya)
%9–60 (hedef %6–35), "küçült" (azaltma) %7–68. Bu tablo, Ek 9'un ön kayıt gerekçesindeki yoklamayla uyumlu: olay fiilin ilk
tokenındayken nedensel gövde " büyü" ile " küçü…" arasını ayıramıyor. Ek 9 (havuz + sözcük sonu çapası) bu sınamayı yapıyor.

### 5.8 Ek 9 — havuz + sözcük sonu çapası (FAIL; ön kayıt `DESIGN_V6_0.md` Ek 9, özet `results/v6/v6_0/EK9_SUMMARY.md`)
Ek 8 ile aynı reçete; tek fark, eğitimde her olayın fiilin ilk tokenı yerine sözcüğün SON tokenına konması (gerekçe: §5.6'daki
doğrusal yoklama). Test soruları Ek 7/8 ile aynı.

| Köprü (test, 3 tohum ort.) | Resmî biçim (OOD) | Görülen aileler (OOD) | Doğrulama ailesi V1 | Görülmemiş aile, kısa | Görülmemiş aile, uzun |
|---|---|---|---|---|---|
| Ek 7 (5 aile) | 97,85 | 97,20 | 11,52 | 18,29 | 9,11 |
| Ek 8 (havuz, ilk token) | 97,85 | 97,85 | 38,02 | 72,20 | 31,12 |
| **Ek 9 (havuz, sözcük sonu)** | 98,05 | 97,07 | 34,96 | **64,52** | **25,98** |
| Ek 9, doğru komut verilince (tavan) | 98,11 | 100 | 99,74 | 100 | 100 |
| Rastgele işlemci / işlemcisiz (aynı eğitim) | 22,72 / 25,85 | 19,34 / 22,52 | 24,15 / 24,74 | 28,84 / 31,31 | 12,69 / 23,05 |

Tohum başına görülmemiş-uzun 24,41 / 24,22 / 29,30. **Ek 9 − Ek 8:** görülmemiş-uzun **−5,1**, kısa −7,7, V1 −3,1. **Kapılar:**
G9-1, G9-2 (+2,9), G9-3 TUTMADI; G9-4, G9-5 TUTTU. **Hüküm: FAIL**; ön kayıt kuralıyla "sözcük sonu çapası genellemeyi açtı"
denmez (G9-1 tutmadı, fark negatif). Serbest Türkçe için doğrulamayla seçilen köprü, Ek 8 ve Ek 9'un altı aday köprüsü arasında
**`_ek8_s8`** (V1 doğrulaması 42,19; Ek 9'un en iyisi `_ek9_s6` 39,06).

**Teşhis (yalnız V1; `p8_integrated/ek7_diag_val_ek9_s{6,7,8}_wordend.json`, ölçüm sözcük sonu konumlarında):** yoklamanın
öngördüğü gibi fiil tanıma düzeldi: "büyüt" %0 → %53–100, "alsın" %9–60 → %100. Ama cevap düzelmedi, çünkü hata bir sonraki
adıma kaydı: **rol ataması.** İşlem doğru tanındığı halde hedef yazmaç yanlış: artırmada hedef %2–13 doğru (tohum 6'da 46
olayın 42'sinde hedef, azaltmanın geçici yazmacı r6: "büyüt" "küçült" kalıbıyla işleniyor), kopyada %20–30 doğru ("p, q'nün
değerini alsın" cümlesinde 264 olayın 207'sinde hedef p yerine q). Aynı kopya hatası Ek 8'in seçilen köprüsünde de var (151 olayın
135'i; sayımlar 96 V1 sorusunda, `research/v6/diag_roles.py`, `p8_integrated/ek9_roles_val_ek9_s6_wordend.json`, `ek9_roles_val_ek8_s8.json`). Havuzdaki hiçbir kopya kalıbında hedef, cümle başındaki yalın özne değil; ayrıştırıcı bu kuruluşta kaynağı hedef sanıyor.
Yorum: yüzey çeşitliliği (Ek 8) fiil ve bağlaç genellemesinin bir kısmını açtı; görülmemiş **argüman yapılarına** (kim kime ne
yapıyor) genelleme ne çeşitlilikle ne çapa konumuyla geldi. Ek 7–9 aynı test sorularında üç kez ölçüldü; bundan sonraki bir
deneme yeni, bağımsız test aileleri gerektirir.

### 5.9 Ek 10 — argüman çerçevesi dilbilgisi (FAIL; ön kayıt `DESIGN_V6_0.md` Ek 10, commit 3be79d8; özet `results/v6/v6_0/EK10_SUMMARY.md`)
Ek 9'un rol hatasına yönelik: her işlem için hedef ve kaynağı farklı hal ekleri ve sözcük sıralarıyla veren çerçeveler (elle
yazılmış fiil sözlüğüyle; kopyada 58, artırmada 56 kalıp), eğitimde 2–6 değişken (önceki tüm veride 4), sözcük sonu çapası ve
**yeni, bağımsız** aileler: doğrulama V2, test T3–T4 (eğitimde geçmeyen fiiller: fazlalaştır, indir, devralsın, taşı, belirle).
Ek 7–9'un test soruları (T1–T2) yalnız ikincil karşılaştırma. Sıcak başlangıç `_ws0_s4`, 1.000 adım, tohumlar 6/7/8.

| Köprü (test, n=512/rejim) | Resmî biçim (OOD) | Görülen aileler (OOD) | Doğrulama V2 (OOD) | **Yeni T3–T4, kısa** | **Yeni T3–T4, uzun** | Eski T1–T2, kısa | Eski T1–T2, uzun |
|---|---|---|---|---|---|---|---|
| Ek 8'in seçilen köprüsü `_ek8_s8` (taban) | 96,68 | 95,90 | 24,80 | 59,18 | 28,32 | 75,39 | 39,26 |
| **Ek 10 (3 tohum ort.)** | 96,48 | 95,31 | 44,99 | **58,85** | **40,76** | 53,84 | 34,18 |
| Ek 10, doğru komut verilince (tavan) | 98,05 | 100 | 100 | 100 | 100 | 99,80 | 100 |
| Rastgele işlemci / işlemcisiz (aynı eğitim) | 21,61 / 26,69 | 17,90 / 22,33 | 20,77 / 29,43 | 27,41 / 30,60 | 20,64 / 28,45 | 28,58 / 31,32 | 12,89 / 23,76 |
| Yalnız dil modeli | 21,09 | 11,52 | 7,42 | 22,46 | 16,60 | 27,15 | 13,09 |

Tohum başına yeni-uzun 37,89 / 45,51 / 38,87 (ss 4,2), yeni-kısa 61,13 / 61,72 / 53,71. **Kapılar:** G10-1 (≥ 80), G10-2
(40,76 − 28,45 = 12,3 < 30), G10-3 (≥ 90) TUTMADI; G10-4 (96,48), G10-5 (95,31) TUTTU. **Hüküm: FAIL** (PARTIAL için
yeni-uzun ≥ 50 ve yeni-kısa ≥ 80 gerekirdi). Doğrulamayla seçilen Ek 10 köprüsü `_ek10_s6` (V2 doğrulaması 39,84).

Ek 8 tabanına göre: yeni ailelerde uzun sorular **+12,4**, kısa sorular −0,3; doğrulama V2 +20,2. Buna karşılık eski
T1–T2 ailelerinde kısa sorular **−21,6**, uzun −5,1: çerçeve verisi eski ailelerin bir kısmının kapsamasını bozdu. Bu yüzden
serbest Türkçe için genel köprü `_ek8_s8` olarak kaldı; Ek 10 köprüsü yalnız çerçeve tipi cümlelerde daha iyi.
**Rol teşhisi (V1, 96 soru, 264 kopya olayı; `p8_integrated/ek9_roles_val_ek10_s{6,7,8}_wordend.json`):** kopyada hedef doğru
212 / 255 / 236 (%80 / %97 / %89; Ek 8 s8'de 16/151, Ek 9'da %20–30). Yani Ek 10'un hedeflediği rol hatası büyük ölçüde
düzeldi, ama cevaba yeterince yansımadı; kalan hatanın kaynakları §5.10'daki teşhislerde: (1) eğitimde görülmemiş fiil
kökleri okunmuyor (V2'de sabitle artırma ADDI ve çıkarma SUB olayları hiç bulunmuyor, `ek10_seqdiag_val_*.json`), (2) "ile" takas ipucu bildirimleri takasa çeviriyor.
**Olay dizisi teşhisi, üç tohum (konumdan bağımsız hizalama; `research/v6/diag_seq.py`, `ek10_seqdiag_val_p8b_bridge_ek10_s{6,7,8}.json`,
128 soru/aile):** tablo tohumlar arasında tutarlı. V2'de (fiilleri eğitimde yok) bildirim ve kopya bulunuyor (SET %83–86, COPY
%95–97), ama fiili yeni olan takas, artırma ve çıkarma neredeyse hiç bulunmuyor (SWAP %1–6, ADDI %0, SUB %0–2). V1'de "büyüt"
(ADDI) üç tohumda da %0–4; bildirimlerin 243–290'ı takasa dönüşüyor (Ek 8 s8'de 1). Yani Ek 10'da kalan hatanın ana kaynağı
görülmemiş fiil kökleri; §5.10'daki kökü-dışarıda-bırak sondası da gövdenin bunu doğrusal olarak taşımadığını gösteriyor.

### 5.10 Sözlük ve çekim teşhisleri (kapı değil; yalnız doğrulama aileleri ve eğitim sözlüğü; ön kayıt `DESIGN_V6_0.md` Ek 10-S, 10-S2, 10-N, 10-Ç)
Ek 7–10'un ortak sorusu: köprü yeni ifadelere neden genellemiyor? Dört ucuz ölçüm (her biri işlemcide 1–2 dk; test aileleri
kullanılmadı):

- **Konumdan bağımsız olay hizalaması** (`research/v6/diag_seq.py`; tahmin edilen olay dizisi altın diziyle sırayla hizalanır,
  `p8_integrated/ek10_seqdiag_val_*.json`): görülmemiş kökle kurulan artırma hiç bulunmuyor (V1 "büyüt", V2 "fazlalaştır": Ek 8 s8
  ve Ek 10 s6'da %0). Ek 10'un çerçeveleri kopyada rol hatasını büyük ölçüde düzeltti (V1'de kopya bulunup argümanı doğru: Ek 8 s8
  %6,2 → Ek 10 s6 %58,3); ama V1 bildirimleri ("p 2 ile başlasın") Ek 10'da takasa dönüşüyor (273 SET→SWAP yer değiştirmesi; "ile",
  Ek 10 çerçevelerinde takas ipucu).
- **Kökü-dışarıda-bırak doğrusal sonda** (`research/v6/probe_loro.py`, `p8_integrated/ek10s2_probe_loro.json`): yalnız fiilin ayırt
  ettiği ortak çerçevelerde ("x'i 3 …"), 6 artırma / azaltma kökünün her biri dışarıda bırakılıp kalan köklerle eğitilen sonda,
  dışarıdaki kökü ne gövdenin hiçbir katmanında ne ayrıştırıcının gördüğü karışımda tanıyor: en iyi katman **39,6**, karışım 17,1,
  fiilden önceki sayı tokenı denetimi 40,6 (şans düzeyi). Önceden yazılan kurala göre **gövde fiil sınıfını doğrusal olarak
  genellemiyor.** Eski 161M gövdesi de aynı (42,4 / 20,3; keşif, ön kayıtsız): 10 saatlik ek Türkçe eğitim bu yeteneği açmadı.
  (Her doğrulama ailesinde tek fiil olan ilk sonda — Ek 10-S, en iyi katman 75,5 — bu gürültülü ölçümün katmanlar arası en iyisiydi.)
- **Değişken sayısı** (`research/v6/eval_nvars.py`): Ek 10'un 2–6 değişkenli eğitiminin gerekçesi yanlış çıktı. Eski 4 değişkenli
  eğitim 2–3 değişkenli sorularda kırılmıyor (eğitim aileleri, k = 2 / 3 / 4: Ek 8 s8 100 / 95,3 / 98,4; Ek 10 s6 96,1 / 94,5 /
  99,2). Demodaki üç el yazısı sorunun Ek 10'da çözülmesi çerçeve **kapsamasıydı** (o kalıplar Ek 10 eğitiminde var).
- **Bilinen kök, görülmemiş çekim** (`research/v6/eval_infl.py`; 20 çekimli biçimin hiçbiri eğitimde yok): Ek 10 s6 kısa / uzun
  **85,2 / 58,6**, Ek 8 s8 83,6 / 50,8, yalnız dil modeli 18,0 / 10,2, tavan 100. En zayıf çekim Türkçede en yaygın zincirleme biçimi
  olan ulaç -(y)Ip (kısa, Ek 10 s6 / Ek 8 s8: 46,9 / 59,4); şimdiki zaman 100 / 87,5.

**Sonuç:** Görülmemiş fiil köküne genelleme bu gövdelerden gelmiyor; pratik kapsama için kök sözlüğü veride olmalı. Bilinen kökün
çekimleri kısmen genelleşiyor; bu, çekim çeşitliliğiyle iyileşebilecek bir boşluk (Ek 11).

### 5.11 Ek 11 — çekim çeşitliliği (FAIL; ön kayıt `DESIGN_V6_0.md` Ek 11, commit a593de3; özet `results/v6/v6_0/EK11_SUMMARY.md`)
§5.10'un son teşhisine yönelik: eğitim kökleri aynı, ama işlem cümlelerinin yarısı çekimli havuzdan (`research/v6/nlvars_infl.py`,
çekim yardımcısı `research/v6/tr_inflect.py`). Çekim TÜRÜ bölmesi: eğitim 6 tür (şimdiki / gelecek / gereklilik / geniş zaman 1. çoğul,
edilgen şimdiki zaman, ulaç -(y)IncA); doğrulama V3a / V3c / V3d (ulaç -(y)Ip, geçmiş 1. çoğul, edilgen geniş zaman); test T5–T7
(ulaç -(y)ArAk, -DIktAn sonra, geçmiş 3. tekil). Doğrulama ve test biçimlerinin hiçbiri eğitimde yok (`tests/test_v6_ek11.py`, 5/5).
Ek 10 ile aynı reçete (sıcak başlangıç `_ws0_s4`, 1.000 adım, tohum 6/7/8, `--free_pool 4`); taban Ek 10'un üç köprüsü aynı sorularda.

| Köprü (test, n=512/rejim) | Resmî biçim (OOD) | Görülen aileler (OOD) | **Görülmemiş çekim T5–T7, kısa** | **T5–T7, uzun** | Ek 10 testi T3–T4, kısa | T3–T4, uzun |
|---|---|---|---|---|---|---|
| Ek 10 köprüleri (taban, 3 ort.) | 96,48 | 95,31 | 61,52 | 29,62 | 58,85 | 40,76 |
| **Ek 11 (3 tohum ort.)** | 97,01 | 92,64 | **74,80** | **46,42** | 64,58 | 42,77 |
| Ek 11, doğru komut verilince (tavan) | 98,24 | 100 | 100 | 99,54 | 100 | 100 |
| Rastgele işlemci / işlemcisiz (aynı eğitim) | 21,68 / 27,15 | 18,69 / 23,05 | 28,39 / 33,14 | 16,47 / 29,62 | 27,08 / 31,32 | 19,92 / 28,06 |
| Yalnız dil modeli | 21,09 | 11,52 | 21,48 | 8,98 | 22,46 | 16,60 |

Tohum başına T5–T7 kısa 78,32 / 67,97 / 78,12 (ss 5,9), uzun 50,78 / 38,67 / 49,80 (ss 6,7); görülen aileler 94,14 / 88,09 / 95,70.
**Kapılar:** G11-1 (74,80 < 90), G11-2 (46,42 < 70), G11-3 (46,42 − 29,62 = 16,8 < 30), G11-5 (92,64 < 95) TUTMADI; G11-4 (97,01)
ve G11-6 (74,80 − 61,52 = +13,3 ≥ 5) TUTTU. **Hüküm: FAIL** (PARTIAL için G11-5 ve kısa ≥ 80 gerekirdi). Doğrulamayla seçilen köprü
`_ek11_s7` (son adım doğrulama `ci_val_ood` 65,62; s8 59,38, s6 57,81). Bu köprü testte üç tohumun en zayıfı (uzun 38,67, görülen
aileler 88,09); seçim kuralı test sonucuna göre değiştirilmedi.

Aynı reçete ve aynı sıcak başlangıçla Ek 10'a göre fark: görülmemiş çekim türlerinde kısa +13,3, uzun +16,8 puan; doğrulamada uzun
41,08 → 67,51. Fark ölçülebilir, ama ön kayıtlı düzeyin çok altında ve uzun sorularda işlemcisiz kontrolün (29,62) yalnız 16,8 puan
üstünde. Bedeli: görülen aileler 95,31 → 92,64 (s7'de 88,09). Çekimli veri eski ailelerin bir kısmının kapsamasını bozdu; Ek 10'daki
T1–T2 gerilemesine benzer bir durum. Bu gerileme test bölmesinde görüldüğü için Ek 12'nin tasarımında kullanılmadı (Ek 12'nin ön kaydı
ec4f60d Ek 11'in hiçbir test sonucundan önce yazıldı). Doğrulama ailesi dökümü (yalnız s6, `p8_integrated/ek10c_infl_val_fam__ek11s6.json`;
kısa / uzun, parantez içinde Ek 10 s6): ulaç -(y)Ip 60,94 / 28,12 (46,88 / 17,19), geçmiş 1. çoğul 79,69 / 70,31 (67,19 / 53,12),
edilgen geniş zaman 89,06 / 92,19 (93,75 / 42,19). Türkçenin en yaygın zincirleme biçimi -(y)Ip hâlâ en zayıf çekim.

**Sonuç:** Bilinen kökün görülmemiş çekim türüne genellemesi bu reçeteyle ön kayıtlı düzeye çıkmadı. Pratik kapsama için çekim
türleri de veride olmalı: Ek 12 bu kapsama yolunu izliyor (12 çekim türünün hepsi eğitimde; iddia genelleme değil kapsama).

### 5.12 Ek 12 — geniş fiil sözlüğü ve el yazısı soru kümesi H12 (FAIL; ön kayıt `DESIGN_V6_0.md` Ek 12, commit ec4f60d; özet `results/v6/v6_0/EK12_SUMMARY.md`)
Kapsama deneyi (`research/v6/nlvars_lex.py`): Ek 10 / 11 havuzları, bütün 12 çekim türü, önceki ailelerin tutulan kökleri ve yeni kökler
eğitimde. Test T8–T9: eğitim kökleri, görülmemiş bağlaç / soru / giriş biçimleri. T10: eğitimde hiç olmayan yeni kökler (kontrol, kapı
değil). T1–T7'nin kökleri ve çekimleri artık eğitimde olduğundan bu aileler yalnız KAPSAMA ölçümü. H12: 40 el yazısı doğal Türkçe soru
(`research/v6/hand12.py`; açgözlü üretim, dizge eşitliği). Sıcak başlangıç `_ws0_s4`, 1.000 adım, tohum 6/7/8, `--free_pool 5`.

| Köprü (test, n=512/rejim; H12 n=40) | Resmî (OOD) | Görülen aileler (OOD) | **T8–T9 kısa / uzun** | T10 tutulan kökler kısa / uzun | T1–T2 kısa / uzun | T3–T4 kısa / uzun | T5–T7 kısa / uzun | **H12** |
|---|---|---|---|---|---|---|---|---|
| Ek 8'in seçilen köprüsü `_ek8_s8` (taban) | 96,68 | 95,90 | 61,13 / 28,71 | 56,25 / 38,87 | 75,39 / 39,26 | 59,18 / 28,32 | 56,45 / 34,18 | 40,0 |
| **Ek 12 (3 tohum ort.)** | 97,53 | **85,94** | **91,67 / 91,99** | 51,11 / 40,62 | 89,06 / 85,55 | 88,41 / 82,16 | 99,22 / 99,35 | **47,5** |
| Ek 12, doğru komut verilince (tavan) | 97,98 | 100 | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 | — |
| Rastgele işlemci / işlemcisiz (aynı eğitim), uzun | 21,75 / 26,76 | 17,51 / 23,05 | 16,66 / 30,79 | 15,69 / 25,91 | 14,84 / 23,11 | 19,21 / 28,58 | 16,93 / 31,64 | — |
| Yalnız dil modeli | 21,09 | 11,52 | 27,15 / 13,09 | 27,34 / 7,62 | 27,15 / 13,09 | 22,46 / 16,60 | 21,48 / 8,98 | 5,0 |

Tohum başına T8–T9 kısa 79,10 / 97,66 / 98,24 (ss 10,9), uzun 86,72 / 92,77 / 96,48; görülen aileler 86,52 / 88,48 / 82,81. H12'de her
tohum 19/40 soruyu çözüyor, ama aynı soruları değil (üçünde ortak 15, birleşim 24). Aynı H12'de Ek 10 köprüsü `_ek10_s6` 15,0,
resmî biçim köprüsü `_ws0_s4` 5,0. **Kapılar:** G12-1 (91,67 ≥ 90), G12-2 (91,99 ≥ 70), G12-3 (91,99 − 30,79 = 61,2 ≥ 30), G12-4 (97,53)
TUTTU; G12-5 (85,94 < 95) ve G12-6 (H12 47,5 < 75; köprü − dil modeli 42,5) TUTMADI. **Hüküm: FAIL** (PARTIAL için G12-5 ve H12 ≥ 60
gerekirdi). Doğrulamayla seçilen köprü `_ek12_s8` (son adım `lx_val_ood` 89,06). Ön kayıt gereği G12-6 tutmadığı için demonun serbest
Türkçe köprüsü `_ek8_s8` olarak kalır.

Kapsama işe yaradı: eğitim kökleriyle kurulan yeni bağlaç / soru biçimlerinde uzun sorular 28,71 → 91,99; T1–T7 de 82–99'a çıktı.
Eğitimde olmayan köklerde (T10) değişme yok (56,25 / 38,87 → 51,11 / 40,62); bu, §5.10'daki "görülmemiş kök genellemesi gövdede yok"
sonucuyla tutarlı. İki sorun var: (1) görülen ailelerde gerileme devam etti ve büyüdü (Ek 10 95,31 → Ek 11 92,64 → Ek 12 85,94);
nedeni §5.13'te. (2) El yazısı sorularda köprü sentetik testlerin çok altında (47,5). H12 son ölçüm kümesi olarak temiz tutulsun diye
soru bazında hata incelemesi yapılmadı; Ek 13 bu kümeye bakılmadan tasarlandı.

### 5.13 Görülen-aile gerilemesinin teşhisi ve Ek 13 (kapı değil; yalnız doğrulama bölmesi ve eğitim üreteçleri; ön kayıt `DESIGN_V6_0.md` Ek 13)
Tetikleyen gözlem test bölmesindeydi (Ek 10–12'de görülen ailelerin düşmesi); teşhis yalnız doğrulama tohumuyla üretilen görülen-aile
soruları ve eğitim üreteçleriyle yapıldı (`results/v6/v6_0/diag_seen/`):

| Köprü (doğrulama, görülen aileler, 256 soru) | Ek 8 s8 | Ek 9 s8 | Ek 10 s6 | Ek 11 s6 / s7 | Ek 12 s6 / s7 |
|---|---|---|---|---|---|
| F1 artırma ("r'yi 2 artır;") bulundu | 100 | 83,3 | 66,7 | 0 / 11,1 | **0 / 0** |
| F3 artırma ("s'ye 2 ekle") bulundu | 97,5 | 55,0 | 85,0 | 67,5 / 65,0 | 47,5 / 55,0 |
| F5 kopya ("s'yi p'ye yaz") doğru | 94,4 | 99,3 | 78,9 | 93,7 / 56,3 | 58,5 / 85,2 |
| **Eğitim verisinde " artır" tokenının yalın (sözcük sonu) oranı** | 60 (Ek 8 havuzu) | — | 38 | 12 | **0** |

(`research/v6/diag_seq.py --regimes free_seen_ood`; `research/v6/diag_wordend.py`, `diag_seen/wordend_ambiguity.json`.) Ek 9'dan beri
olay, çapa sözcüğünün son tokenına konuyor. ekintok'ta " artır", " yaz", " ekle", " kopyala" kök tokenları tek başına tam sözcük, ama
ardından ek tokenı da gelebiliyor (" artır" | "ıp"). Ayrıştırıcı nedensel (sağ bağlam yok), bu yüzden o tokende "sözcük bitti mi"
sorusunun cevabı ancak sonraki tokende görülür. Ekli kullanım arttıkça ayrıştırıcı çoğunluk etiketini öğreniyor ve yalın biçimi
atlıyor; Ek 12 verisinde " artır" hiç yalın geçmiyor. Ekli biçimleri ayrı tokenlanan " azalt" (her üreteçte %100 yalın) hiçbir köprüde
bozulmuyor. **Ek 13** bu hipotezi tek değişkenle sınıyor: Ek 12'nin aynı metinleri, olay çapa sözcüğünden SONRAKİ tokende
(`research/v6/nlvars_post.py`, `tests/test_v6_ek13.py`). Ön kayıtlı kapılar: görülen aileler ≥ 95, yeni aileler ve H12'de Ek 12'den
geri kalmama. Önceden yazılmış mekanizma tahmini: F1 artırma üç tohumda ≥ 90. Görev `CINAR_V6_0_EK13`, 16:49'da başladı.

### 5.14 Ek 13 — sözcük sonrası çapası (FAIL; ön kayıt `DESIGN_V6_0.md` Ek 13, commit bbb1f74; özet `results/v6/v6_0/EK13_SUMMARY.md`)
Veri Ek 12 ile aynı (aynı metinler, aynı sıra); tek fark olayın konumu: çapa sözcüğünün son tokenı yerine ondan sonraki token.
Test bölmesi, 256 soru/rejim; 3 tohum (6, 7, 8) ortalaması:

| | resmî (ood) | görülen aileler | yeni aileler T8–T9 | tutulan kökler T10 | serbest T1–T2 | çerçeve T3–T4 | çekim T5–T7 | H12 |
|---|---|---|---|---|---|---|---|---|
| Ek 12 köprüsü | 97,53 | 85,94 | 91,67 / 91,99 | 51,11 / 40,62 | 89,06 / 85,55 | 88,41 / 82,16 | 99,22 / 99,35 | 47,5 |
| **Ek 13 köprüsü** | **93,42** | **80,15** | 93,75 / **86,78** | 51,50 / **23,57** | 86,33 / 81,19 | **100 / 97,20** | 99,80 / **88,02** | **57,5** |
| Ek 13, doğru komut verilince (tavan) | 98,31 | 100 | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 | — |
| işlemcisiz (aynı eğitim) | 26,30 | 23,37 | 34,51 / 30,40 | 33,66 / 26,30 | 30,66 / 22,98 | 28,51 / 27,86 | 34,12 / 30,73 | — |

Tohum başına görülen aileler 78,52 / 83,40 / 78,52; resmî biçim 93,95 / 93,55 / 92,77 (üçü de 95'in altında). H12: 60,0 / 55,0 / 57,5
(24 / 22 / 23 soru; üç tohumun ortak çözdüğü 18, birleşimi 28). Kapılar: G13-1 (görülen ≥ 95) TUTMADI, G13-2 (yeni aileler Ek 12 − 5)
TUTMADI (uzun sorular 86,78 < 86,99), G13-3 (resmî ≥ 95) TUTMADI, G13-4 (H12 ≥ Ek 12 − 2,5) TUTTU. Ön kayıtlı mekanizma tahmini
(F1 artırma üç tohumda ≥ 90) de tutmadı: 83,3 / 86,1 / 83,3. Prototip köprüsü için aday yok; demo `_ek8_s8` ile kalıyor. H12
yükselişi (+10 puan) kayda geçti, ama H12 son sınav kümesi olduğu için köprü seçiminde kullanılmadı.

**Mekanizma (doğrulama bölmesi, görülen aileler, `diag_seq.py`; `results/v6/v6_0/diag_seen/p8_integrated/`)**, tohum 6 / 7 / 8:

| | Ek 12 | Ek 13 |
|---|---|---|
| F1 artırma ("r'yi 2 artır;") bulundu | 0 / 0 / 0 | **83,3 / 86,1 / 83,3** |
| F3 artırma ("s'ye 2 ekle") bulundu | 47,5 / 55,0 / 2,5 | **100 / 100 / 100** |
| F1 bildirim hedefi yanlış (sayı) | 12 / 24 / 31 | **65 / 71 / 76** |
| F4 bildirim hedefi yanlış (sayı) | 15 / 0 / 7 | **82 / 107 / 88** |
| F2 çıkarma bulundu | 100 / 100 / 100 | **65,9 / 72,7 / 65,9** |
| F3 kopya bağımsız değişkenleri doğru | 100 / 100 / 100 | **54,6 / 66,4 / 52,0** |

Yorum: §5.13'teki belirsizlik hipotezi doğrulandı. Olay sözcükten sonra gelince yalın " artır" ve " ekle" yeniden bulunuyor; bunu
hiçbir Ek 9–12 köprüsü yapamıyordu. Ama kayma yeni hatalar getirdi: bildirimlerde hedef hatası 5–15 katına çıktı, çıkarma olayı
kaçıyor. Eğitim üretecinde sayıldı (`research/v6/diag_nextname.py`, `diag_seen/event_on_name.json`; tohum 6, 30 adım × 32 soru): çıkarmanın ikinci olayı (çapadan bir token sonra) Ek 13'te
%74,8 oranında bir değişken adının tokenına düşüyor (Ek 12: %0,8); bildirim olaylarında bu oran %9,9 (Ek 12: %0). Olası açıklama:
olay, sonraki sözcüğün başına (çoğu kez bir ad) denk gelince işaretçi tablosu hedef olarak o adı seçiyor. Çıkarma için bu açıklama
verilerle güçlü; bildirimler için kısmi, çünkü oran yalnızca %9,9. Kısacası nedensel bir
ayrıştırıcıda olay konumu bir ödünleşim: sözcük sonu, ekli/yalın belirsizliği getiriyor; sözcük sonrası, sonraki sözcüğün karışmasını.
Sonraki sınama (Ek 14) olayı yalnızca belirsiz kök tokenlarında bir token geciktiriyor, gerisinde Ek 12'nin sözcük sonunu koruyor.

## 6. Nitel örnekler (`results/v6/v6_0/samples.md`; başlangıçlar eğitimden önce sabitlendi, seçme yok; köprü yok)

- V6-0 belirgin şekilde daha akıcı ve konuda kalıyor: "Osmanlı Devleti'nin kuruluş tarihi kesin olarak bilinmemektedir",
  depremlere karşı madde madde önlem listesi, `def faktoriyel(n):` için `if/elif/isinstance` yapılı Python.
- Ama hâlâ küçük bir dil modeli: bilgiler sık yanlış ("Türkiye'nin en uzun nehri … Nijer / Seyhan"; doğrusu Kızılırmak),
  açgözlü üretim tekrara düşüyor, üretilen Python çalışmıyor.
- 161M'nin açgözlü çıktıları çoğunlukla bozuk döngü ("bitkilerin ve bitkilerin…", "l(n): l(n):").

V6-0 bir sohbet asistanı değil, metni sürdüren bir dil modelidir.

## 7. Sızıntı denetimi (Ek 2, `results/v6/v6_0/leak_check.json`)
Doğrulama 13-gramlarının eğitimde görülme oranı: temiz_val %1,82 (%1,68'i 161M'nin de gördüğü eski veriden; yeni parçalardan
≤ %0,16), v6_val %0,79 (yeni parçalardan ≤ %0,21). Neredeyse-kopya belgeler token'ların %0,81 / %0,37'si. Tamamen ezberlense
bile BPB etkisi < 0,02 → gözlenen ~0,5'lik düşüşü açıklamaz.

## 8. Aksilikler (hiçbiri silinmedi)
- 13:02 D0 rc=1: `eval_p8b.py` `v52p_A_bridge_s*.pt` dosyalarını da bekliyordu; `E:\cinar_cikti\v5_2`'den kopyalandı, D0 14:24'te
  yeniden koşuldu (günlük `queue.txt`). Çalışan betik değiştirilmedi.
- Değerlendirme süreleri ~1,7× uzadı (CPU yükü); sonuçları etkilemez, gecikme ölçümünü etkiler (§4.4).
- Veri hazırlığı 438M token'da bellek hatasıyla durdu; tamamlanmış ilk 4 parça (400M) kullanıldı (ön kayıtta yazılı).

## 9. V6 için dersler
1. **Devam eğitimi çok verimli:** 134M token (~9,6 sa, tek A770) BPB'yi %31 düşürdü ve model doymadı. Colab V6'da
   sıfırdan başlamak yerine V6-0'dan devam etmek de bir seçenek; karar kullanıcının.
2. **Durum takibi verisi artırılmalı:** %2 sentetik + tekrar partisi V3.2 çoktan seçmeli kalemlerini tam korumadı.
3. **Köprü her gövde değişiminde sıcak uyarlanmalı** (300 adım yetiyor); sıfırdan köprü zinciri gereksiz.
4. **Köprünün asıl darboğazı ayrıştırıcının birleşik kaymaya genellemesiydi** ve bu tohuma bağlıydı. Daha iyi gövde bunu
   çözmedi; **Ek 5 çözdü:** iyi genelleme başlangıç köprüsünden miras geçiyor. Tarif: en iyi doğrulama köprüsünden sıcak
   başlat, 1.000 adım uyarla, birkaç veri sırasından doğrulamayla seç (3/3 tohum 98,4–99,2).
5. Kod yeteneği GitHub verisiyle hızla yükseldi; yürütme (exec) yükselmedi — hesap için işlemci köprüsü gerekli kalıyor.
6. **Görülmemiş fiil köküne genelleme 161M gövdelerde yok** (kökü-dışarıda-bırak sonda şans düzeyinde, §5.10). Yeni bir gövdede
   köprü eğitiminden ÖNCE bu ucuz sonda koşulmalı (`research/v6/probe_loro.py`, işlemcide ~2 dk); köprü verisinin kök sözlüğü
   geniş tutulmalı.
7. **Nedensel ayrıştırıcıda olay konumu bir ödünleşim** (§5.13–5.14): sözcük sonu ekli/yalın belirsizliği getiriyor, sözcük
   sonrası sonraki sözcüğün (çoğu kez bir değişken adı) hedef seçimine karışmasını. V6'nın ayrıştırıcısı için iki yol var:
   olay konumunu tokenlayıcıya göre seçmek ya da işlem türü ile hedefi farklı tokenlerden okumak. İkincisi mimari bir değişiklik
   ve henüz sınanmadı.

## 10. Dosyalar
- Ön kayıt: `research/v6/DESIGN_V6_0.md`; eğitim `research/v6/train_v6.py`, hız `fast_swa.py`, `fast_delta.py`, `bench_xpu.py`.
- Kuyruklar: `run_v6_0.bat`, `run_v6_0_after.sh`, `run_v6_0_ek.sh`, `run_v6_0_d1.sh`, `run_v6_0_w1000.sh`, `run_v6_0_ws0.sh`.
- Deneme prototipi: `research/v6/demo_v6_0.py` (örnekler `results/v6/v6_0/demo_ws0_s4.md`).
- Serbest Türkçe (Ek 7–9): veri `research/v6/nlvars_free.py`, `nlvars_pool.py`; değerlendirme `eval_ek7.py`, teşhis `diag_ek7.py`,
  `probe_ek8.py`, özet `summarize_ek7.py --tag`; kuyruklar `run_v6_0_ek7.sh`, `run_v6_0_ek8.sh`, `run_v6_0_ek9.sh`.
- Sonuçlar: `results/v6/v6_0/` (`logs/train_log.txt`, `v52a/regress_base.json`, `p8_integrated/`, `d1_eski_govde/`,
  `p9_stream/p9_xpu.json`, `leak_check.json`, `samples.{json,md}`, `V6_0_SUMMARY.{md,json}`).
- Ağırlıklar (depoda değil): gövde `E:\cinar_cikti\v6\v6_0\cinar_v6_S161_final.pt`; köprüler `E:\cinar_cikti\v6\v6_0\kopru\`
  (`_w300` resmî G5, **`_ws0_s4` önerilen**, `_ws0` s3–s5, `_w1000`, `_w0`), eski gövde kontrolü `E:\cinar_cikti\v6\v6_0\kopru_eski\`.
