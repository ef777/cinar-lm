# ÇINAR V5.2 — P4 raporu: gözetim bağımlılığını azaltma

_Yazıldı: 2026-12-30 (TSİ). Ön kayıt: `DESIGN.md` (2026-12-26; Ek 1 2026-12-27, Ek 2 ve Ek 3 2026-12-28/29 — uygulama düzeltmeleri,
yöntem/veri/kapı değişmedi). Bütün rakamlar ham JSON'dan: `results/v5_2/p4_supervision/p4_*_s{0,1,2}.json`; özet
`results/v5_2/p4_supervision/SUMMARY_P4.{md,json}` (`summarize_p4.py`, otomatik). 29 koşu, A770 XPU._

## Durum
* **Ön kayıtlı P4 hükmü (§5): PASS** — G4-1 PASS, G4-2 PASS (doğrulamayla seçilen yöntem `lab f=0,1`).
* **G4-F0 (Ek 1, yalnız nihai cevap, f=0): FAIL** — hiç ara etiket olmadan cevap doğruluğu sabit-cevap tabanında kaldı.
* Ana bulgu: **ara etiket gerekli ama çok azı yetiyor; cevap sinyali ara etiketin yerini tutmuyor, eklendiğinde zarar veriyor.**

## 1. Soru ve kurulum (özet; ayrıntı `DESIGN.md`)
V5-G köprüsü (ham Python/Türkçe → 14,1M SWA gövde → komut paketleri → DONMUŞ V5-A çekirdeği) her programda token-düzeyi ayrıştırma
etiketiyle eğitiliyordu. P4: bu etiketlerin ne kadarı gerekli, ve etiketsiz programlar yalnız nihai cevaptan öğrenilebilir mi?
Her yığında (B=48) tam olarak round(f·48) program etiketli; diğerlerinin etiketleri modele, kayba ve olay seçimine hiç ulaşmaz.
4.000 adım. Etiketsiz kısım için: `lab` (yok sayılır), `self` (kendi argmax'ı sözde etiket), `evst` (argmax + 3 örnek donmuş
çekirdekte koşulur; cevabı doğru çıkan ilk aday sözde etiket), `final` (cevap CE'si yumuşak çekirdek üzerinden geri yayılır).
M = {iid, len32} × {Python, Türkçe} `hard` cevap doğruluğu; Z = aynı hücrelerde **doğru işlem zinciri** (her token'da op, kullanılan
alanlar ve sorgu etiketle aynı); spurious = cevap doğru, zincir yanlış.

**Mutlak etiket sayısı (akış sonsuz olduğundan önemli):** f=1,0 → 192.000 etiketli program; f=0,5 → 96.000; f=0,1 → 20.000
(5/yığın); **f=0,02 → 4.000 (1/yığın)**; f=0 → 0.

## 2. Sonuçlar (test, n=256 / rejim / biçim; 3 tohum ort. ± örneklem std; f=0,5 1 tohum)

| yöntem | f | etiketli program | test M | test Z | spurious | len64 | struct | num |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **lab** (referans) | 1,0 | 192.000 | 94,01 ± 0,09 | 100,00 | 0,00 | 79,7 | 72,0 | 96,4 |
| lab | 0,5 | 96.000 | 93,95 | 100,00 | 0,00 | 79,3 | 64,5 | 96,5 |
| **lab** | 0,1 | 20.000 | **94,08 ± 0,05** | **100,00** | 0,00 | 79,6 | 65,4 | 96,5 |
| **lab** | **0,02** | **4.000** | **94,08 ± 0,09** | **99,81** | 0,10 | 79,6 | 71,9 | 93,3 |
| evst | 0,5 | 96.000 | 61,13 | 0,00 | 61,13 | 41,6 | 43,9 | 71,1 |
| evst | 0,1 | 20.000 | 52,15 ± 12,71 | 0,00 | 52,15 | 38,0 | 34,5 | 59,6 |
| evst | 0,02 | 4.000 | 51,21 ± 14,04 | 0,00 | 51,21 | 35,4 | 30,1 | 50,9 |
| self | 0,1 | 20.000 | 38,05 ± 16,44 | 0,00 | 38,05 | 27,7 | 17,9 | 43,8 |
| final | 0,1 | 20.000 | 4,17 ± 0,67 | 0,00 | 4,17 | 3,6 | 1,4 | 1,7 |
| evst | 0 | 0 | 9,67 ± 0,00 | 0,00 | 9,67 | 12,3 | 7,6 | 4,1 |
| final (noalign) | 0 | 0 | 7,49 ± 1,57 | 0,00 | 7,49 | 7,7 | 5,3 | 2,1 |
| *sabit-cevap tabanı* | — | — | *9,67* | — | — | *12,3* | *7,6* | *4,1* |

Test∩eğitim program özeti: her koşulda 0 (sızıntı yok).

## 3. Kapılar
| kapı | ölçüt | değer | durum |
|---|---|---|---|
| Yöntem seçimi | f=0,1'de doğrulama M'si en yüksek | lab 96,42 · evst 53,71 · self 39,98 · final 4,75 → **lab** | — |
| **G4-1** | M ≥ 0,9 × M(lab f=1,0) = 84,61 | 94,08 | **PASS** |
| **G4-2** | Z ≥ 0,9 × Z(lab f=1,0) = 90,00 | 100,00 | **PASS** |
| **P4 hüküm** | G4-1 + G4-2 | | **PASS** |
| **G4-F0** (Ek 1) | f=0'da {evst, final}'den doğrulamayla seçilen (evst 13,28 > final 9,31): M ≥ 0,5×94,01 = 47,01 **ve** Z ≥ 50,00 | M 9,67, Z 0,00 | **FAIL** |

## 4. Raporlanan ölçütler (G4-D, G4-G, G4-3)
* **Etiket bağımlılık eğrisi:** `lab` M(f) = 94,01 / 93,95 / 94,08 / 94,08 (f = 1 / 0,5 / 0,1 / 0,02); Z ≥ 99,81 her yerde.
  **f\* = 0,02** (M ≥ 0,9 × referans olan en küçük f). Ölçülen aralıkta etiket sayısı darboğaz değil; 4.000 etiketli program
  tam gözetime eşit. f = 0,02 ile 0 arasında başka nokta koşulmadı; eşik bu aralıkta bir yerde.
* **ρ(f)** (cevap sinyalinin ara etiketin yerini tutma oranı) = (M_evst(f) − M_lab(f)) / (M_lab(1,0) − M_lab(f)): payda ≈ 0
  (lab zaten referansta; f=0,1'de −0,07, f=0,02'de −0,07) → **tanımsız**; pay **negatif** (f=0,1: −41,9; f=0,02: −42,9).
  Yani cevap sinyali eklemek, aynı etiketlerle yalnız etiketli eğitime göre ~42 puan **kaybettiriyor**.
* **Doğrulamanın değeri (G4-3):** evst − self (f=0,1) = +14,1 M; ama ikisinde de Z = 0 → doğrulama kısa yolu yalnız biraz
  daha "isabetli" kısa yol yapıyor, doğru zinciri getirmiyor.
* **Sözde etiket hassasiyeti:** her `evst`/`self` koşusunda, eğitim boyunca **%0** (son kayıtta doğrulanma `evst`'te %22–84, `self`'te tanım gereği %100;
  doğrulanan sözde etiketlerin hiçbiri doğru zincir değil).
* **Gradyan oranı (G4-G):** `final f=0,1`'de ‖∇cevap‖ / ‖∇ayrıştırma‖ medyanı **17,6**. Yumuşak çekirdekten gelen cevap gradyanı
  ayrıştırma sinyalini bastırıyor ve ayrıştırıcıyı sabit-cevap tabanının da altına (4,2 < 9,7) itiyor.
* **Yapısal/sayısal genelleme:** `lab f=0,02` struct 71,9 (referans 72,0), num 93,3 (96,4), len64 79,6 (79,7).

## 5. Yorum
1. **Ara etikete bağımlılık düşük.** Komut ayrıştırıcısı 4.000 etiketli programla (akıştaki programların %2'si) tam gözetimle aynı
   cevap doğruluğuna ve aynı işlem zincirine ulaşıyor. Bu ölçekte maliyet etiket **oranında** değil, etiketli program **sayısında**;
   sonlu gerçek veride karşılığı "birkaç bin etiketli örnek" (ör. Türkçe matematik problemlerinin küçük bir kısmı).
2. **Yalnız nihai cevaptan öğrenme bu mimaride çalışmıyor.** f=0'da iki yöntem de sabit-cevap tabanında (9,67 / 7,49). Ayrık
   donmuş çekirdekten kredi ataması ya gradyanla (`final`: cevap gradyanı ayrıştırmayı bozuyor) ya aramayla (`evst`: tesadüfi
   doğru programlar) başarısız.
3. **Cevap sinyali kısa yol üretiyor.** Cevaplar 64 değerli ve programların bir kısmında basit ayrıştırmalar (ör. her şey NOP)
   tesadüfen doğru cevabı veriyor; cevapla doğrulanan sözde etiketler bu kısa yolları ödüllendiriyor (spurious = M, Z = 0).
   Ön kayıttaki G4-2 (doğru zincir) bunu yakalamak için konmuştu; yalnız cevap doğruluğuna bakılsaydı `evst` %52 "öğrenmiş"
   görünürdü.
4. **V5-G ile tutarlı:** donmuş keskin çekirdekten uçtan uca gradyan zararlıdır (`research/v5/v5g_bridge/REPORT.md`, v3a bulgusu) — P4 bunu 3 tohumla ve
   ölçülmüş gradyan oranıyla doğruluyor.
5. **Hesap birimleri etiketsiz öğrenilebiliyor, köprü öğrenilemiyor.** Aynı ailede V5-A çekirdeği (`sup=final`, sıfır ara iz) ve
   P3a program sayacı (`final_only`, PC etiketi yok) yalnız son değerden öğrenildi. Kredi atama sorunu sabit bir ISA'nın
   içindeki hesapta değil, metinden ISA'ya eşlemede.

## 6. Önerilen (denenmedi; ayrı ön kayıt ister — V5.2'ye eklenmez)
* **Çok girdili doğrulama (metamorfik / birim testi):** aynı programı farklı sayılarla (veya aynı metnin sayı değişkenleriyle)
  birkaç kez koşup sözde etiketi ancak hepsi doğruysa kabul etmek. Tesadüfi kısa yollar çoğu girdide bozulur; doğru zincir
  her girdide tutar. `evst`'in yanlış-pozitif kaynağını doğrudan hedefler.
* **Müfredat:** f=0 öz-eğitime çok kısa programlarla başlamak (kısa yol oranı düşük olduğunda).
* V6 için uygulanacak olan: ayrıştırıcı **küçük etiketli bir kümeyle** (birkaç bin program) eğitilir; çekirdekten cevap gradyanı
  **verilmez** (yalnız-parse eğitimi, V5-G/V5.2 reçetesi).

## 7. Sapmalar, olaylar ve sınırlar (silinmedi)
* **Ek 2 (2026-12-28 ~23:40):** ilk kuyruk denemesi A770'te rc=139 (boolean/fancy indeksleme) ve adım-sonu `empty_cache`
  kancasıyla DEVICE_LOST. Float maske + `index_select` (eski sürümle 10 ondalık eşdeğer, `tests/test_p4.py`), P4'te kanca kapalı.
  Çöken günlükler `logs/*_xpufail2336.log`.
* **Ek 3 (2026-12-29 ~00:25):** `evst` doğrulaması tek toplu çekirdek çağrısı (aynı kural; eşdeğerlik testi). 2,18 → 0,93 sn/adım.
  Eski kodla başlayan `p4_evst_f010_s0` durduruldu (günlük saklı) ve yeni kodla baştan koştu; bütün `evst` koşuları aynı koddan.
  Not: eski kodun ilk 500 adımı (doğrulanma %62,0, iid 75,0, sözde zincir %0) yeni kodla (62,35 / 73,44 / %0) aynı eğilimde.
* **Kuyruk kesintileri:** 12-29 ~02:30 bellek baskısı (başka bir süreç, ~19 GB) ve ~03:00 Claude Code oturumunun kapanması;
  `p4_evst_f010_s1` iki kez yarıda kaldı (günlükler `*_reaped0230.log`, `*_sessionend.log`), aynı komutla baştan koştu.
* Koşu süreleri GPU paylaşımına göre değişti (`lab` 10–17 dk, `evst` 13 dk–2 sa, `final` 1–2 sa); sonuçları etkilemez.
* Sınırlar: sentetik ISA (V5-A), 14M köprü (161M değil); f ∈ (0; 0,02) aralığı ölçülmedi; f=0,5 tek tohum; yönlendirici yok
  (NOT RUN).
