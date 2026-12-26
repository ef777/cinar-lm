# ÇINAR V5.2 — P8b RAPORU: doğal-dil `nl_vars` işlemciyle (161M içinde)

**Ön kayıt:** `research/v5_2/p8_integrated/DESIGN_P8b.md` (commit `0a1d537`) · **Ham:** `results/v5_2/p8_integrated/p8b_test_nlvars_s0.json`,
`p8b_train_s0.json`, teşhis `diag_fields_p8b_bridge_s0.json` · **Ağırlıklar:** `E:\cinar_cikti\v5_2\p8b_{bridge,randproc,noproc_e2e}_s0.pt`
· **Donanım:** A770 XPU (eğitim 2.927 s), teşhis CPU · **Durum: FAIL** (G8b-1; **erken durdurma** — tohum 1–2 koşulmadı) · **Ek 1: FAIL · Ek 2 (son hipotez): PARTIAL** (aşağıda)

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
_(Sonuç aşağıda: EK 1.)_ Öğrenilen, **sabit bellekli sembol tablosu**: tanım olayında (öğrenilen) ad anahtarı, öğrenilen önek-toplam sayacın gösterdiği yuvaya
yazılır; işlem/sorgu token'ında içerik eşleşmesiyle okunur → yuva indisi = yazmaç. Pencere sınırı yok (durum K × d_k), akışta kesin.

## 5. Kısa Türkçe özet (§15)
Köprü doğal-dil değişken sorularında işlemciyi kullanamadı (OOD %28; LM %21). Sebep işlemci değil: doğru komutlar verilince %96.
Ayrıştırıcı "ne yapılacağını" kusursuz buluyor ama "hangi değişkene" sorusunda (ad → yazmaç bağlama) zayıf; tanımlar 64 token'lık
pencereden çıkınca çöküyor. Düzeltme: öğrenilen sabit bellekli sembol tablosu (Ek 1).

---

# EK 1 — öğrenilen sabit bellekli SEMBOL TABLOSU (ayrı ön kayıt `DESIGN_P8b_Ek1.md`, commit `8b6f49b`)

**Ham:** `p8b_test_nlvars_st_s{0,1,2}.json`, `p8b_test_prog_*_st_s*.json`, `diag_false_act_PNp8b_bridge_st_s*.json`, eğitim
`p8b_train_st_s*.json`, teşhis `diag_fields_p8b_bridge_st_s{0,1}.json`; tablo `SUMMARY_P8b_st.md` (`summarize_p8b.py --tag _st`) ·
**Ağırlıklar:** `E:\cinar_cikti\v5_2\p8b_*_st_s{0,1,2}.pt` · **Kod:** `symtab.py` (ParserS, mode 1), testler `tests/test_p8b_symtab.py` ·
**Donanım:** A770, eğitim 3.020 / 4.372 / 2.738 s (s1 eşzamanlı iş kazası nedeniyle yavaş, aşağıda) · **Durum: FAIL** (G8b-1, -2, -5)

## E1.1 Mekanizma (özet)
Tek sabit önsel: **ad kimliği** (token'ın alfabetik içeriği 1–2 harf → sabit rastgele birim vektör; 869 ad). Öğrenilen: tanım kapısı,
önek-toplam (Poisson-binom) sayaç → yuva, yuvaya ad vektörü yazımı, alan başına (dst/src1/q) yerel işaretçi (son 16 token) → ad
sorgusu → yuva eşleşmesi, eski başlıkla karışım kapısı. +33.973 parametre; durum sabit (C 7, S 6×64, w 6, 15 token tampon);
akışta kesin (161M + ParserS, C=1 / 37: |Δlogit| ≤ 2,5e-5).

## E1.2 Sonuç (TEST, 3 tohum, n=512/rejim)
| varyant | iid | **ood** | ood_len | ood_name |
|---|---|---|---|---|
| **bridge (Ek 1)** | **99,8 ± 0,0** | **57,4 ± 0,2** | 83,3 ± 4,3 | 91,1 ± 1,8 |
| bridge@oracle | 99,8 | 97,5 ± 2,4 | 99,3 | 99,8 |
| randproc | 32,2 | 22,3 ± 1,1 | 24,5 | 25,5 |
| noproc_e2e (aynı ParserS, yürütücüsüz, cevap kaybı akar) | 34,0 | 26,2 ± 1,3 | 26,2 | 31,1 |
| v52p_zeroshot | 18,2 | 11,1 | 14,2 | 12,3 |
| lm_only | 30,7 | 20,5 | 21,1 | 24,4 |
| _(P8b, tohum 0)_ | _46,7_ | _28,1_ | _26,2_ | _32,2_ |

**Resmî NL_OOD `nl_vars` (V4/V5 regress soruları, n=50):** köprü kapalı **28** → açık **62 / 54 / 58** (ort. **58,0**).
Program unutma (V5.2a+ testi, 8 hücre): s0 +0,15, s1 +0,98, s2 +0,15 (ort. **+0,42**).
Diğer NL alanları (köprü kapalı → açık, kanıt kapısı KAPALI, 3 tohum ort.): perm 0 → 0, arith 8 → 18, bool 68 → 68, geom 24 → 26,
**graph 50 → 43,3**.

| kapı | değer | sonuç |
|---|---|---|
| G8b-1 bridge ood ≥ 80, ≥ lm_only + 30, ≥ noproc_e2e + 20 | 57,42 (lm +36,9; noproc +31,2) | **FAIL** (80 eşiği) |
| G8b-2 randproc ood ≤ bridge − 40 | 22,26 > 17,42 | **FAIL** |
| G8b-3 bridge iid ≥ 95 | 99,80 | **PASS** |
| G8b-4 program unutma ≥ −2 | +0,42 | **PASS** |
| G8b-5 diğer 5 NL alanı (her biri ≥ kapalı − 2, ort. ≥ kapalı − 1) | nl_graph 50 → 43,3 | **FAIL** |

**Ön kayıtlı karar: FAIL.** Ama ön kayıtlı karşılaştırmaların ikisi açıkça geçti (lm_only + 30 ve noproc_e2e + 20): eşit gözetimli,
aynı sembol tablolu yürütücüsüz model 26,2'de kalırken köprü 57,4 — **doğal Türkçe değişken sorularında işlemcinin nedensel katkısı
var**, ama yeni ad + uzun program birleşiminde ayrıştırma yetersiz. G8b-5 düşüşü (nl_graph) kanıt kapısı kapalıyken ölçüldü; P8a kanıt
kapısıyla (k=1) ikincil ölçüm (kapı dışı, sonradan; CPU fp32, `diag_false_act_PNp8b_bridge_st_s*_ev1.json`):

| k=1, 3 tohum (kapalı → açık) | nl_perm | **nl_vars** | nl_arith | nl_bool | nl_geom | nl_graph |
|---|---|---|---|---|---|---|
| doğruluk | 0 → 0 | **28 → 59,3** (64 / 54 / 60) | 10 → 10 | 68 → 68 | 26 → 26 | 54 → 54 |
| istem başına işlemci olayı | 0 | 14,2 | 0 | 0 | 0 | 0–0,04 |

Kanıt kapısıyla diğer beş alan **birebir** korunuyor (işlemci bu sorularda tek komut bulmuyor), `nl_vars` kazancı korunuyor. Yani
G8b-5 düşüşü tamamen "boştaki işlemcinin karışması"dır ve P8a kuralı onu giderir. Ön kayıtlı G8b-5 (k=0) FAIL olarak kalır.

## E1.3 Teşhis (DOĞRULAMA, tohum 0, n=128; seçim için kullanılmadı)
| | iid | ood | ood_len | ood_name |
|---|---|---|---|---|
| kaçan olay / gerçek | 0/1013 | **55/1863** (54'ü 9. olaydan sonra; **50'si COPY** = 374 COPY'nin %13'ü) | 4/1857 | 1/978 |
| src1 doğruluğu | 100 | 87,8 (**SWAP src1 83/307 hata**) | 97,7 | 91,3 |
| tanımdan > 64 token uzak olaylarda dst / src1 | — | 73,5 / 68,5 | 80,3 / 91,8 | — |
| oracle paketle cevap | 100 | 96,9 | 100 | 100 |

Örnekler: `takas(s, p` → işaretçi src1 için p yerine s'yi seçiyor; `q = r` COPY olayında p(NOP) 0,92–0,95. Neden: ekintok adı bağlama göre
farklı böler (`takas(a, b` → `'(a' ',' ' b'`; `takas(k, m` → `'(' 'k' ',' ' m'`; `takas(q, s` → `'(' 'q' ', s'`); işaretçinin göreli
TOKEN konumu + içerik anahtarı görülmemiş adların bölünmesinde kayıyor. Tohum 1 benzer (ood src1 90,9, q 91,4).

## E1.4 Operasyon kayıtları (silinmedi)
* İlk Ek 1 denemesi (15:55) XPU'da başlangıçta çöktü (`self.rel[:, diff]` fancy indexing → `UR_RESULT_ERROR_UNKNOWN`); kuyruk rc
  kontrol etmediği için yanlış "ERKEN DURDURMA" satırı yazdı — `queue_p8b_ek1.txt`'te düzeltme notu; `index_select`'e çevrildi.
* 17:13–17:18: Ek 2 kuyruğu eski bir "DONE" satırını görüp beklemeden başladı; Ek 1 tohum 1 eğitimiyle eşzamanlı GPU işi oldu, Ek 2
  segfault ile düştü. Ek 1 s1 süreci kesilmedi (sonuç geçerli; XPU zaten deterministik değil), yalnız yavaşladı.

## E1.5 Kısa Türkçe özet (§15)
Öğrenilen sembol tablosu köprüyü doğal-dil değişken sorularında çalışır hale getirdi: dağılım içi %99,8, resmî 50 soruda %28 → %58,
görülmemiş adlarda %91, uzun programlarda %83. Ama ikisi bir arada (resmî OOD) %57,4 — hedef %80'in altında, karar FAIL. Kalan hata
ayrıştırmada: tokenizer adı bağlama göre farklı böldüğü için işaretçi takaslarda yanlış ada bakıyor, uzun programlarda kopyalama
komutları kaçıyor. Son hipotez Ek 2 (ad-sırası işaretçisi, `DESIGN_P8b_Ek2.md`) GPU'da.

---

# EK 2 — AD-BAĞIMSIZ okuma (ad-sırası işaretçisi + ad göstergesi; ayrı ön kayıt `DESIGN_P8b_Ek2.md`, commit `d02b586`)

**Ham:** `results/v5_2/p8_integrated/p8b_test_nlvars_st2_s{0,1,2}.json`, `p8b_train_st2_s*.json`, `p8b_test_prog_*_st2_s*.json`,
`diag_false_act_PNp8b_bridge_st2_s*.json`, otomatik özet `SUMMARY_P8b_st2.md` · **Ağırlıklar:** `E:\cinar_cikti\v5_2\p8b_*_st2_s*.pt`
· **Donanım:** A770 XPU (eğitim ~3.000 s/tohum), 3 tohum · **Durum: PARTIAL** (G8b-1..4 PASS, G8b-5 FAIL) · P8b çizgisinin **son** hipotezi.

## E2.1 Mekanizma (özet)
Ek 1'den tek fark okuma tarafı: işaretçi "kaçıncı en yakın ad" üzerinden seçer (ad token'ının biçimine/kimliğine bakmaz; Ek 1'in
içerik anahtarı ve göreli-token yanlılığı yok), ayrıştırıcı gövdesine "bu token bir ad" göstergesi eklenir. Ayrıştırıcı 1.865.146
parametre (Ek 1: 1.872.650), okuma 567.361. 161M LM donmuş, çekirdek donmuş; çıkarımda harici Python / ayrıştırıcı / tablo yok.

## E2.2 Sonuç (TEST, 3 tohum, n=512/rejim; gen = LM çıkış başından açgözlü tam cevap)

| varyant | iid | **ood** (resmî) | ood_len | ood_name |
|---|---|---|---|---|
| `bridge` (Ek 2) | 99,8 ± 0,0 | **84,6 ± 3,1** (88,67 / 83,79 / 81,25) | 99,2 ± 0,4 | 93,2 ± 2,1 |
| `bridge` (Ek 1, kıyas) | 99,8 ± 0,0 | 57,4 ± 0,2 | 83,3 ± 4,3 | 91,1 ± 1,8 |
| `bridge@oracle` | 99,8 ± 0,0 | 98,7 ± 0,4 | 99,5 ± 0,2 | 99,9 ± 0,1 |
| `randproc` | 32,7 ± 0,8 | 22,0 ± 0,4 | 23,5 ± 0,8 | 26,0 ± 1,0 |
| `noproc_e2e` (aynı etiket + aynı sembol tablosu, yürütücü yok) | 34,0 ± 0,4 | 26,2 ± 0,6 | 26,7 ± 1,2 | 30,8 ± 1,7 |
| `lm_only` | 30,7 | 20,5 | 21,1 | 24,4 |
| `v52p_zeroshot` | 18,2 ± 6,8 | 11,1 ± 5,3 | 14,2 ± 4,9 | 12,3 ± 5,1 |

İşlemci durumu (bridge, yazmaç doğru): iid 100, ood 85,5 ± 2,9, ood_len 99,7, ood_name 93,4. Tam bölütleme eşleşmesi ood'da 41,4 ± 8,7
(cevap doğru olduğu hâlde bölütlemenin birebir tutmadığı örnekler var; E2.4 teşhisi bunu açacak).

Program unutma (V5.2a+ testi, 4 rejim × Py/TR, n=256): s0 +0,15, s1 +0,78, s2 +0,24 → ort. **+0,39**.
Resmî NL_OOD (regress soruları, n=50/alan; köprü kapalı → açık, kanıt kapısı KAPALI, 3 tohum ort.): **nl_vars 28 → 86,0** (92 / 84 / 82),
perm 0 → 0, arith 8 → 16,0, bool 68 → 68, geom 24 → 26,0, **graph 50 → 46** (üç tohumda da 46).

| kapı | değer | sonuç |
|---|---|---|
| G8b-1 bridge ood ≥ 80, ≥ lm_only + 30, ≥ noproc_e2e + 20 | 84,57 (lm +64,1; noproc +58,3) | **PASS** |
| G8b-2 randproc ood ≤ bridge − 40 | 22,00 ≤ 44,57 | **PASS** |
| G8b-3 bridge iid ≥ 95 | 99,80 | **PASS** |
| G8b-4 program unutma ≥ −2 | +0,39 | **PASS** |
| G8b-5 diğer 5 NL alanı (her biri ≥ kapalı − 2, ort. ≥ kapalı − 1) | nl_graph 50 → 46 (−4); ort. 30,0 → 31,2 | **FAIL** (alan şartı) |

**Ön kayıtlı karar: PARTIAL.** Ana kapı G8b-1 üç tohumda da geçti (en kötü tohum 81,25). G8b-5'i düşüren tek alan `nl_graph`
(50 soruda 2 soru); ortalama şartı geçiyor. Ek 1'deki gibi bu düşüş kanıt kapısı KAPALIYKEN ölçüldü — boştaki işlemcinin çıkış başına
karışması. P8a kanıt kapısıyla (k=1) aynı ölçüm ikincil olarak koşuluyor (E2.3; kapı dışı, sonradan; ön kayıtlı kararı değiştirmez).

**Ek 1 → Ek 2:** resmî ood 57,4 → 84,6 (+27,2), ood_len 83,3 → 99,2. Tek değişiklik okuma tarafı (ad-sırası işaretçisi + ad
göstergesi) olduğu için iyileşme bu değişikliğe atfedilebilir; iki ek de ayrı kayıttır, Ek 1 FAIL olarak kalır.

## E2.3 İkincil: kanıt kapısı k=1 ile yanlış etkinlik (kapı dışı, sonradan; CPU fp32)
`diag_false_act_PNp8b_bridge_st2_s*_ev1.json` (`run_ek2_ev1_cpu.sh`, Ek 1 ile birebir aynı ölçüm). CPU fp32 olduğu için "kapalı"
sütunu XPU bf16 ölçümünden birkaç soru farklı (arith 10 / geom 26 / graph 54; Ek 1'in CPU ölçümüyle aynı).

| k=1, 3 tohum (kapalı → açık) | nl_perm | **nl_vars** | nl_arith | nl_bool | nl_geom | nl_graph |
|---|---|---|---|---|---|---|
| doğruluk | 0 → 0 | **28 → 85,3** (92 / 82 / 82) | 10 → 10 | 68 → 68 | 26 → 26 | 54 → 54 |
| istem başına işlemci olayı | 0 | 13,7 | 0 | 0 | 0 | 0 |

Kanıt kapısıyla diğer beş alan üç tohumda da **birebir** korunuyor (işlemci bu sorularda tek komut bulmuyor; olay sayısı 0), `nl_vars`
kazancı korunuyor (28 → 85,3). G8b-5 düşüşü Ek 1'deki gibi tamamen "boştaki işlemcinin çıkış başına karışması"dır ve P8a kuralı onu
giderir. Ön kayıtlı G8b-5 (k=0) **FAIL olarak kalır**; karar PARTIAL değişmez.

## E2.4 Ön kayıtlı ikincil teşhis (DOĞRULAMA, n=128; seçim için kullanılmadı)
`diag_fields_p8b_bridge_st2_s{0,1}.json` (ön kayıtlı döküm) + op türüne göre kaçan olay ve örnekler `diag_fields_*_byop.json`
(betimsel ek; aynı CPU ölçümü, Ek 1 tohum 0 da aynı dökümle yeniden koşuldu).

| doğrulama, ood (yeni ad + uzun) | Ek 1 s0 | Ek 2 s0 | Ek 2 s1 |
|---|---|---|---|
| cevap (model / oracle paket) | 58,6 / 96,9 | 89,8 / 100 | 84,4 / 99,2 |
| dst / src1 doğruluğu (tüm olaylar) | 95,9 / 87,8 | **100 / 100** | **100 / 100** |
| dst / src1, tanımdan > 64 token uzak | 73,5 / 68,5 | **100 / 100** | **100 / 100** |
| kaçan olay / gerçek | 55 / 1863 | 66 / 1863 | 93 / 1863 |
| kaçan **COPY** / COPY | 50 / 374 | **66 / 374** | **91 / 374** |
| kaçan diğer op (SET, SWAP, ADDI, SUB) | 5 | 0 | 2 |
| ood_name: kaçan COPY / COPY | 1 / 129 | 12 / 129 | 29 / 129 |

**Bulgu:** ad-sırası işaretçisi **ad → yazmaç bağlamasını tamamen çözdü** (takas src1 dahil, uzak tanımlarda bile %100). Kalan hatanın
**tamamı** COPY olayının (`x = y`) hiç tespit edilmemesi: ayrıştırıcı kaynak adın token'ında NOP diyor (p(NOP) 0,52–0,99). Kaydedilen
kaçan örneklerin kaynağı hep `' r'` ya da noktayla birleşmiş `' s.'` (`q = r; …`, `p = s. Son durumda`). Ek 2 bu tespiti Ek 1'den
biraz daha sık kaçırıyor (ood 50 → 66 / 91), ama kaçmayan olayları kusursuz bağladığı için cevap doğruluğu çok daha yüksek.
Neden sınanmadı: p, q de görülmemiş adlar olduğu hâlde kaçanlar `r`/`s` kaynaklarında yoğunlaşıyor; `' s.'` gibi noktayla
birleşmiş token'lar ad göstergesinin "1–2 harfli alfabetik içerik" kuralıyla farklı davranıyor olabilir. P8b çizgisi kapandığı için bu, sonraki çalışmaya not olarak bırakılır (eğitimde ad
alfabesini genişletmek veya COPY'yi `=` token'ında tetiklemek).

## E2.5 Operasyon kayıtları (silinmedi)
* İlk Ek 2 denemesi (17:13) Ek 1 tohum 1 ile eşzamanlı GPU işi yüzünden segfault (rc=139, `logs/p8b_st2_train_s0_CRASH_concurrent.log`);
  koşulmamış sayıldı, bekleme koşulu düzeltilip yeniden kuyruğa alındı (E1.4). Geçerli koşular 17:24 sonrası.
* XPU deterministik değil; bu yüzden 3 tohum.

## E2.6 Kısa Türkçe özet (§15)
İşlemcinin değişken adlarını token biçimine göre değil "kaçıncı en yakın ad" olduğuna göre okuması, doğal Türkçe değişken sorularında
köprüyü hedefin üstüne taşıdı: görülmemiş adlar + 2–3 kat uzun sorularda (resmî OOD) üç tohum ortalaması **%84,6** (Ek 1: %57,4).
Aynı etiketlerle eğitilen işlemcisiz model %26,2'de, rastgele işlemci %22,0'da, yalnız dil modeli %20,5'te kalıyor; program dilindeki
eski yetenek bozulmadı. Tek kalan kusur, işlemci başka tür sorularda boştayken (graf sorularında) cevaba hafifçe karışıyor (50 soruda 2);
bu yüzden ön kayıtlı karar PARTIAL. P8b çizgisi burada kapanır.
