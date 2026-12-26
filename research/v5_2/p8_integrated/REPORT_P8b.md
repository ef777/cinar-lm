# ÇINAR V5.2 — P8b RAPORU: doğal-dil `nl_vars` işlemciyle (161M içinde)

**Ön kayıt:** `research/v5_2/p8_integrated/DESIGN_P8b.md` (commit `0a1d537`) · **Ham:** `results/v5_2/p8_integrated/p8b_test_nlvars_s0.json`,
`p8b_train_s0.json`, teşhis `diag_fields_p8b_bridge_s0.json` · **Ağırlıklar:** `E:\cinar_cikti\v5_2\p8b_{bridge,randproc,noproc_e2e}_s0.pt`
· **Donanım:** A770 XPU (eğitim 2.927 s), teşhis CPU · **Durum: FAIL** (G8b-1; **erken durdurma** — tohum 1–2 koşulmadı)

## 1. Soru
V5.2a+ köprüsü (161M donmuş LM + ayrıştırıcı + donmuş öğrenilmiş çekirdek) program dilinde tavana eşitti. P8b: aynı köprü, V4'ün
**doğal-dil** değişken takibi sorularında (`nl_vars`: "Değişkenler: a=2, b=5 … İşlemler: a = c; takas(b, d); … Son durumda b kaçtır?";
resmî OOD = görülmemiş adlar p–s + 8–12 işlem) işlemciyi kullanabiliyor mu? Eğitim-zamanı derleyici: adlar tanım sırasıyla r0..r3'e.

## 2. Sonuç (TEST, tohum 0, n=512/rejim; gen = LM çıkış başından açgözlü tam cevap)

| varyant | iid | ood | ood_len | ood_name | yazmaç doğru (iid / ood / ood_len / ood_name) |
|---|---|---|---|---|---|
| `bridge` | 46.68 | 28.12 | 26.17 | 32.23 | 47.7 / 23.8 / 25.2 / 33.4 |
| `randproc` | 31.05 | 20.51 | 24.22 | 24.80 | 3.7 / 7.2 / 6.8 / 5.9 |
| `noproc_e2e` | 33.20 | 22.46 | 26.56 | 26.17 | — |
| `lm_only` | 30.66 | 20.51 | 21.09 | 24.41 | — |
| `v52p_zeroshot` | 14.26 | 7.62 | 11.52 | 8.79 | 2.7 / 5.9 / 8.0 / 4.3 |
| `bridge@oracle` | 96.88 | 96.09 | 94.53 | 98.83 | 100.0 / 100.0 / 100.0 / 100.0 |

**Kapılar:** G8b-1 (köprü ood ≥ 80, LM'den +30, noproc_e2e'den +20) **FAIL** — tohum 0 ood 28,12; üç tohum ortalamasının 80'e
ulaşması için tohum 0 ≥ 40 gerekirdi → karar tohum 0 ile **matematiksel olarak belirlendi**. G8b-2 (randproc ≤ köprü − 40) FAIL
(20,51 vs 28,12). G8b-3 (iid ≥ 95) FAIL (46,68). G8b-4/5 (program unutma, diğer NL alanları) **NOT RUN** (erken durdurma; GPU
kuyruğu tasarrufu). Karar: **FAIL**.

**Erken durdurma kaydı:** tohum 0 doğrulama ood 18,75 (1000. adım) görüldükten sonra tohum 1 eğitimi 1. dakikada öldürüldü
(`logs/p8b_train_s1_KILLED.log`, `logs/queue_p8b.txt`); tohum 0 TEST'i ön kayıtlı betikle aynen koşuldu. Tasarım/ kapı değişmedi.

## 3. Teşhis (DOĞRULAMA kümesi, n=128/rejim; seçim için kullanılmadı) — ayrıştırıcının olay token'larında alan doğruluğu

| rejim | op | dst | src1 | src2 (r6) | sabit | sorgu q | tanımdan > 64 token: dst / src1 (olay) | oracle paket gen |
|---|---|---|---|---|---|---|---|---|
| iid | 99.9 | 79.07 | 50.16 | 100.0 | 100.0 | 79.69 | 0.0 / 0.0 (0) | 97.66 |
| ood | 86.47 | 51.42 | 42.28 | 100.0 | 100.0 | 17.19 | 25.0 / 20.65 (136) | 98.44 |
| ood_len | 99.35 | 66.13 | 43.32 | 100.0 | 100.0 | 47.66 | 29.91 / 35.62 (117) | 96.09 |
| ood_name | 91.31 | 68.81 | 41.28 | 100.0 | 100.0 | 32.81 | 0.0 / 0.0 (0) | 99.22 |

**Okuma:**
1. **Çekirdek ve okuma katmanı sorun değil:** doğru paketlerle doğal-dil cevabı %94,5–98,8 (sıfır atışta bile %96,9).
2. **Op ve sabit kusursuz** (%99,9 / %100): ayrıştırıcı NE yapılacağını buluyor.
3. **Darboğaz bağlama (sembol tablosu):** hangi adın hangi yazmaç olduğu — dst %79, src1 **%50**, q %80 (iid); görülmemiş adlarda
   (ood_name) q %33; tanımlar 64 token'lık ayrıştırıcı penceresinin dışına düşünce dst/src1 %20–36. Program dilinde yazmaç adı metinde
   açıkça yazılıydı (`r2`); doğal dilde ad → yazmaç eşlemesi tanım sırasından çıkarılmalı ve uzun mesafede hatırlanmalı.
4. Yapısal neden: eğitimde (2–5 işlem) tüm olaylar tanımlardan ≤ 57 token uzakta; resmî OOD'de (8–12 işlem) örneklerin %47'sinde
   > 64 (`diag` betiği, `$TEMP` ölçümü: val ood 120/256).

## 4. Sonraki (ayrı ön kayıt — P8b Ek 1)
Öğrenilen, **sabit bellekli sembol tablosu**: tanım olayında (öğrenilen) ad anahtarı, öğrenilen önek-toplam sayacın gösterdiği yuvaya
yazılır; işlem/sorgu token'ında içerik eşleşmesiyle okunur → yuva indisi = yazmaç. Pencere sınırı yok (durum K × d_k), akışta kesin.

## 5. Kısa Türkçe özet (§15)
Köprü doğal-dil değişken sorularında işlemciyi kullanamadı (OOD %28; LM %21). Sebep işlemci değil: doğru komutlar verilince %96.
Ayrıştırıcı "ne yapılacağını" kusursuz buluyor ama "hangi değişkene" sorusunda (ad → yazmaç bağlama) zayıf; tanımlar 64 token'lık
pencereden çıkınca çöküyor. Düzeltme: öğrenilen sabit bellekli sembol tablosu (Ek 1).
