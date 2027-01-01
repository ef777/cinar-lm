# ÇINAR V6-0 — 161M modelden yerel devam eğitimi ve köprü uyarlaması

_2027-01-01 · tek Intel Arc A770 (16 GB) · ön kayıt research/v6/DESIGN_V6_0.md (Ek 1–5) · tam rapor research/v6/REPORT_V6_0.md · bütün sayılar ham JSON'dan (results/v6/v6_0/)_

## 1. Özet

Aynı 161M mimari (ÇINAR V5: durum takibi yapan sabit bellekli dil modeli + öğrenilmiş işlemci köprüsü) 9,6 saat boyunca 134,2M yeni token'la eğitildi. Türkçe BPB **1,6496 → 1,1350** (yeni doğrulama) ve **1,6034 → 1,1775** (161M'nin kendi kanonik kümesi) düştü; bellek 65 bin token'da da sabit kaldı. Durum takibi ölçütleri eşiklerin üstünde ama iki kalem tam eşikte. İşlemci köprüsü yeni gövdede uyarlamasız çöküyor; en iyi köprüden sıcak başlatılan 1.000 adımlık uyarlama ile görülmemiş doğal Türkçe sorularda **%98,89** doğruluğa ulaştı (3 veri sırası, tavanla aynı).

| Kapı | Ölçüm | 161M | V6-0 | Eşik | Sonuç |
|---|---|---|---|---|---|
| G1 | v6_val1024 BPB | 1,6496 | 1,1350 | ≤ 1,600 | PASS |
| G2 | temiz_kanonik / tam1024 BPB | 1,6034 / 1,5756 | 1,1775 / 1,1431 | ≤ taban | PASS |
| G3 | NL_OOD ort. | 29,67 | 28,33 | ≥ 26,67 | PASS |
| G3 | V3.2 5 nesne k4 mc | 79,17 | 70,83 | ≥ 70,83 | PASS (tam eşikte) |
| G3 | V3.2 5 nesne k4 parite | 100,00 | 100,00 | ≥ 91,67 | PASS |
| G3 | V3.2 yazmaç mc | 25,00 | 15,00 | ≥ 15,0 | PASS (tam eşikte) |
| G4 | tepe VRAM farkı 1K → 65K token | — | 0,0 MB | ≤ 5 MB | PASS |
| G5 | köprü OOD, 3 tohum ort. (300 adım) | 84,57 | 88,35 | ≥ 81,57 | PASS |

_Ön kayıtlı kapılar. Gövde: PASS, köprü (G5): PASS. Kaynak: results/v6/v6_0/V6_0_SUMMARY.json._

## 2. Ne yapıldı

* **Başlangıç:** V5 161M ağırlıkları (161,3M parametre), katı yükleme; mimari aynı, yalnız bağlam 512 → 1.024.
* **Veri:** 400M token yeni karışım (FineWeb2-HQ Türkçe, Türkçe Vikipedi, FineWeb-Edu, FineMath, %2 sentetik durum takibi), 20,3M izin verici lisanslı GitHub Python, unutmaya karşı 161M'nin eski 55M token'lık Türkçe verisi; her adımda eski görev karışımından bir tekrar partisi.
* **Reçete:** T=1.024, adım başına 65.536 token, Muon + AdamW, WSD programı, bf16. Değerlendirilen model son adım; ara kayıt seçimi yok.
* **Hız:** matematiksel olarak aynı iki hızlandırma etkindi: hızlı delta ve bloklu kayan pencereli dikkat (eğitim başındaki öz-denetimde başvuruyla göreli fark 4.9e-07 ve 1.7e-07). Bloklu dikkat + mikro-parti 4 ileri+geri adımı 1,68× hızlandırdı (results/v6/v6_0/bench_xpu.jsonl).
* **Süre:** 2.047 adım, 134,2M token, 9,60 saat, kesintisiz.

## 3. Türkçe dil modellemesi

![](fig/bpb_curve_tr.png)

| Adım | Token | temiz_kanonik | temiz_tam1024 | v6_val1024 |
|---|---|---|---|---|
| 0 (161M) | 0,0M | 1,6034 | 1,5756 | 1,6496 |
| 406 | 26,6M | 1,3130 | 1,2873 | 1,2981 |
| 861 | 56,4M | 1,2577 | 1,2275 | 1,2368 |
| 1.326 | 86,9M | 1,2265 | 1,1966 | 1,2078 |
| 1.789 | 117,2M | 1,1995 | 1,1684 | 1,1787 |
| 2.047 (son, tam küme) | 134,2M | <b>1,1775</b> | <b>1,1431</b> | <b>1,1350</b> |

_BPB (düşük iyi). Ara ölçümler yalnız izleme içindir. Kaynak: results/v6/v6_0/logs/train_log.txt, V6_0_SUMMARY.json._

Eğri son %20'lik öğrenme hızı düşüşünde bile iniyordu: **model doymadı**. Bu kadar büyük düşüş yorumlanmadan önce sızıntı denetlendi: doğrulama 13-gramlarının eğitimde görülme oranı %1,82 (çoğu 161M'nin de gördüğü eski veriden) ve %0,79; tamamen ezberlense bile BPB etkisi 0,02'den küçük. Bağlam: 161M yalnız ~55M token'lık tek bir Türkçe derlemle eğitilmişti; düşüşün büyüklüğü tabanın ne kadar veri aç olduğunu gösteriyor.

## 4. Diğer yetenekler (köprü kapalı)

| Ölçüm | 161M | V6-0 |
|---|---|---|
| Doğal dil muhakeme NL_OOD ort. (n=25/alan) | 29,67 | 28,33 |
| Uyarlamalı düşünme k0 → k2 | 2,67 → 32,00 | 4,00 → 29,33 |
| V3.2 5 nesne k4 mc / parite | 79,17 / 100 | 70,83 / 100 |
| V3.2 5 nesne k8 mc / parite | 25,00 / 100 | 12,50 / 100 |
| V3.2 yazmaç mc / serbest | 25,0 / 20,0 | 15,0 / 10,0 |
| Sentetik kod görevleri IID ort. | 75,00 | 85,42 |
| Sentetik kod görevleri OOD ort. | 18,75 | <b>70,83</b> |
| Kod yürütme (exec) OOD | 4,17 | 4,17 |
| Tepe VRAM, kesin akış 1K / 65K token (köprü açık) | — | 354,5 / 354,5 MB |

_Kaynak: results/v5_2/v52a/regress_base.json ↔ results/v6/v6_0/v52a/regress_base.json, p9_stream/p9_xpu.json._

* Parite tam korundu; çoktan seçmeli durum takibi kalemlerinin çoğu geriledi (örneklem küçük, bir örnek 3–5 puan). Tekrar partisi bu yetenekleri korudu ama tam korumadı.
* Kod kazancı büyük olasılıkla 20M GitHub Python token'ından. Görevler sentetik; bu HumanEval benzeri bir sonuç değildir. Kod yürütme değişmedi: hesap için işlemci köprüsü gerekli kalıyor.

## 5. İşlemci köprüsü

Köprü, dil modelinin içindeki öğrenilmiş bir ayrıştırıcı ile donmuş bir cebirsel işlemciden oluşur; çıkarımda harici araç yoktur. Görev: doğal Türkçe değişken takibi ("x 5 olsun, y'ye x'i ekle…"). Resmî OOD, eğitimde görülmeyen değişken adlarını (p–s) ve daha uzun programları (8–12 adım) aynı anda içerir. Tavan: ayrıştırıcı yerine doğru komutlar verildiğinde.

![](fig/bridge_ladder_tr.png)

| Değişke | s0 / s3 | s1 / s4 | s2 / s5 | Ort. köprü | Ort. tavan |
|---|---|---|---|---|---|
| V5.2: eski gövde, ek eğitimsiz | 88,67 | 83,79 | 81,25 | 84,57 | 98,70 |
| D0: yeni gövde, uyarlamasız | 21,09 | 21,48 | 21,68 | 21,42 | 22,59 |
| G5: yeni gövde + 300 adım | 95,51 | 85,35 | 84,18 | <b>88,35</b> | 96,36 |
| D1: eski gövde + 300 adım | 95,31 | 92,77 | 83,79 | 90,62 | 98,83 |
| Ek 4: yeni gövde + 1.000 adım | 98,44 | 82,03 | 85,74 | 88,74 | 97,92 |
| Ek 5: yeni gövde + 1.000 adım, hep s0 köprüsünden | 99,22 | 99,02 | 98,44 | <b>98,89</b> | 98,96 |

_Test n=512. Ek 5'in sütunları tohum 3 / 4 / 5'tir. Kontroller (rastgele işlemci ~21–24, işlemcisiz ~25–28, yalnız dil modeli ~21) her koşuda taban düzeyinde. Kaynak: results/v6/v6_0/p8_integrated/, d1_eski_govde/, results/v5_2/p8_integrated/._

* **D0:** eski köprü yeni gövdede eğitilmeden çöküyor (tavan bile ~%22). Okuyucu gövdenin iç temsillerini okuyor; gövde her değiştiğinde uyarlama şart.
* **D1:** aynı 300 adım eski gövdeye verilince 90,62. G5'teki artış yeni gövdeden değil, fazladan eğitimden geliyor; ön kayıt kuralıyla "yeni gövde köprüyü iyileştirdi" denemez.
* **Ek 4:** 1.000 adım ortalamayı değiştirmedi; tohum 0 birleşik kaymayı çözüyor, tohum 1 ve 2 çözmüyor. Sorun ayrıştırıcının olay seçiminde (aşağıdaki tablo).

| OOD bölümü (köprü) | V5.2 eski gövde s0 / s1 / s2 | Ek 4 s0 / s1 / s2 | Ek 5 s3 / s4 / s5 |
|---|---|---|---|
| IID | 99,8 / 99,8 / 99,8 | 99,8 / 99,8 / 99,8 | 99,8 / 99,8 / 99,8 |
| yalnız uzun programlar | 99,6 / 98,6 / 99,2 | 99,2 / 98,6 / 99,4 | 99,6 / 99,4 / 99,2 |
| yalnız yeni adlar | 96,1 / 92,4 / 91,2 | 99,6 / 94,1 / 94,5 | 99,4 / 100,0 / 99,8 |
| ikisi birden (resmî OOD) | 88,7 / 83,8 / 81,2 | 98,4 / 82,0 / 85,7 | 99,2 / 99,0 / 98,4 |
| ikisi birden, olay seçimi tam doğru | 51,4 / 42,6 / 30,3 | 96,1 / 38,7 / 42,6 | 97,3 / 99,2 / 99,4 |

_Test n=512, ham p8b_test_nlvars_*.json dosyalarından._

**Ek 5 (ön kayıtlı, koşu öncesi):** üç yeni veri sırası hep eski gövdenin tohum 0 köprüsünden başlatıldı. Kural "3 tohumdan en az 2'si ≥ 95 ise miras" idi; sonuç 3/3 → **sıcak başlangıçtan miras**. İyi genelleme eğitim şansından değil, başlangıç köprüsünden geliyor. Ön kayıtlı seçim (6 yeni-gövde 1.000 adım köprüsü içinden son adım doğrulama OOD'u en yüksek): **_ws0_s4** (doğrulama 100,0) → test **99,02**. Bu, önerilen V6-0 köprüsüdür; resmî G5 hükmü değişmedi.

> Sınırlar: tohum 3–5 bağımsız başlatma değil, üçü aynı köprüden başlar; sonuç "veri sırasına dayanıklı" demektir, "her başlatmada çalışır" değil. Başlangıç olarak s0, Ek 4 test sonuçları görüldükten sonra seçildi; doğrulama da aynı seçimi verir (eski köprülerin doğrulama OOD'u 89,84 / 84,38 / 79,69).

## 6. Metin örnekleri

| Başlangıç | 161M | V6-0 |
|---|---|---|
| Türkiye'nin en uzun nehri | olan 5.8 m2 ve 5.8 m2'ye yakın parktır. Manzarada "En yüksek dağ"tır. Bu park, 3.8 m2'de bu ağaçtan başka bir ağaçt… | olan Seyhan Nehri'nde doğan, 3.5 milyon nüfuslu bir köy olan Seyhan Nehri'nde doğan ve 3 milyar nüfuslu bir ova ola… |
| Bugün hava çok güzel olduğu için | bu hava çok sıcak ve soğuk, kışları çok soğuk ve kışları çok sıcaktır. Dışarıda, yazlar çok sıcaktır, yazlar çok sı… | bu uçuştan sonra hava çok sert olduğu için bu uçuşa devam edemedim. Dünya'nın Çekirdeği Dünya'nın çekirdeği Dünya, … |
| Fotosentez, bitkilerin | , suyu ve besinlerini korumasını sağlayan bir ışıkla bir ışıkla enerji kazandırmasını sağlar. Bu ışıkla ışıkla elek… | büyüme hızını ve büyümesini ve gelişimini olumlu yönde etkiler. Dana, yaprak ve yapraklarda bulunan çeşitli maddele… |
| Osmanlı İmparatorluğu'nun kuruluşu | Hinduçka Hinduçka (d. 16 Şubat 1972), Japon futbolcudur. JC forma giymektedir. Dış bağlantılar 1982 doğumlular Yaşa… | ve bağımsızlık ilanı, 15. yüzyılın başlarına kadar varlığını sürdürmüştür. Osmanlı Devleti, 3. Dünya Savaşından son… |

_Dosyadaki ilk 4 başlangıç, sırasıyla (eğitimden önce sabitlendi, seçme yok); sıcaklık 0,8, top-k 40, köprü yok. Bütün örnekler: results/v6/v6_0/samples.md._

V6-0 belirgin şekilde daha akıcı ve konuda kalıyor; ama hâlâ küçük bir dil modeli: bilgiler sık yanlış (Türkiye'nin en uzun nehri Seyhan değil Kızılırmak'tır), açgözlü üretim tekrara düşüyor. Bir sohbet asistanı değil, metni sürdüren bir dil modelidir.

## 7. V6 için dersler

* Devam eğitimi çok verimli: tek A770'te ~9,6 saat Türkçe BPB'yi %31 düşürdü ve model doymadı.
* Durum takibi verisinin payı artırılmalı: %2 sentetik + tekrar partisi çoktan seçmeli kalemleri tam korumadı.
* Köprü tarifi: gövde değişince en iyi doğrulama köprüsünden sıcak başlat, 1.000 adım uyarla, birkaç veri sırasından doğrulamayla seç (tohum başına ~50 dk). Sıfırdan köprü zinciri (~13–15 saat) gereksiz.
* Kod yazma GitHub verisiyle hızla yükseldi; kod yürütme yükselmedi. Hesap için işlemci köprüsü gerekli kalıyor.

> Ağırlıklar depoda değil: gövde E:\cinar_cikti\v6\v6_0\cinar_v6_S161_final.pt, köprüler E:\cinar_cikti\v6\v6_0\kopru\. Ön kayıt research/v6/DESIGN_V6_0.md; özet üreteci research/v6/summarize_v6_0.py; bu belgenin üreteci docs/v6_0/build_v6_0_report.py.
