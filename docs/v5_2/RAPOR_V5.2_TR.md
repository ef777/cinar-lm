# ÇINAR V5.2 — Dil Modelinin İçinde Öğrenilmiş Bir Sinirsel İşlemci

_Araştırma raporu · dal research/v5.2 · üretildi 2026-12-30 03:16 · Intel Arc A770 16 GB · tüm ana sayılar ham JSON'dan_

## Özet

ÇINAR, tek bir tüketici ekran kartında sıfırdan eğitilen 161M parametrelik bir Türkçe dil modelinin içine küçük, öğrenilmiş bir **sinirsel işlemci** takar. Model metni okurken işlemciye kendi komutlarını gönderir (SET, COPY, SWAP, ADD, IF, …); işlemci sabit boyutlu bir yazmaç durumunda hesabı yürütür; cevap yine dil modelinin kendi çıkış başından üretilir. Çıkarımda harici Python, ayrıştırıcı, sembolik çözücü veya oracle **yoktur**.

* **Program dili (V5.2a+, test, 3 tohum):** köprü, doğru komutlarla elde edilen tavana eşit — IID Py/TR 97,8/97,4, sayısal 96,7/96,9; rastgele işlemci 5,5/7,0.
* **Doğal Türkçe değişken soruları (P8b → Ek 1 → Ek 2):** resmî OOD (görülmemiş adlar + 2–3 kat uzun) 28,1 → 57,4 → **84,6** (yalnız LM 20,5; eşit gözetimli işlemcisiz 26,2). 3/3 tohum; ön kayıtlı karar **PARTIAL** (G8b-1..4 geçti; G8b-5: işlemci boştayken graf sorularında 50 soruda 2 soru kaybı, kanıt kapısı kapalı ölçümde).
* **Dil modeli korunur:** köprü açıkken Türkçe BPB 1,6034 (taban 1,6034); kanıt kapısıyla program olmayan sorulara karışma sıfır.
* **Sabit bellek:** kesin akış motoruyla L=1.024 → 65.536 token tepe VRAM 353,0 → 353,0 MB; KV dışı durum 418.604 B (< 500 KB).

> Bu bir araştırma prototipidir; görevler sentetik/parametriktir, genel benchmark (HumanEval, GSM8K) iddiası yoktur. Başarısız ön kayıtlı deneyler silinmeden raporlanır.

## 1. Mimari

* **Gövde:** CinarV5LM 161,3M (d=832, 12 blok): çift bloklar Lie SO(5)/HP-SO(6) taramalı + Hipokamp delta bellekli S3 hafıza, tek bloklar W=64 kayan pencereli dikkat; monoid yuva ve SoftStack katmanları. Ağırlıklar V5.2 boyunca DONMUŞ (SHA-256 doğrulanır).
* **Ayrıştırıcı:** 14 katman özelliğinin karışımı + 2 bloklu SWA (d=256) + Horner sayı okuyucu; her token'da bir komut paketi (op, hedef, kaynak, sabit). Paket etiketleri yalnız eğitimde kullanılır.
* **İşlemci:** öğrenilmiş tensör otomatı (V5-A, 2.813 parametre; çekirdek v2), görevlerde 4 yazmaç × 6 bit (0–63), donmuş; yalnız modelin seçtiği olay token'larında adım atar. Okuma katmanı yazmaç değerini LM'nin gizli durumuna kapılı olarak enjekte eder.
* **Sembol tablosu (P8b Ek 1/2):** öğrenilen, sabit bellekli ad → yazmaç bağlaması; tek sabit önsel 'ad kimliği' (1–2 harfli alfabetik token → sabit rastgele vektör). Ek 2'de işaretçi adın token biçimine değil 'kaçıncı en yakın ad' olduğuna bakar.
* **Kanıt kapısı (P8a):** işlemci en az bir komut yürütmediyse enjeksiyon kapalı (elle tasarlanmış, belgeli kural).

## 2. Program dilinde hesap (V5.2a / V5.2a+)

![](fig/v52p_regimes_tr.png)

| Model (Py / TR) | iid | len32 | len64 | len128 | struct | num_arith | num_held |
|---|---|---|---|---|---|---|---|
| V5.2a+ köprü | 97,8/97,4 | 92,8/95,1 | 88,4/91,8 | 86,6/85,7 | 64,5/74,9 | 96,7/96,9 | 96,2/95,4 |
| doğru komut tavanı | 97,9/97,4 | 92,7/95,2 | 88,7/91,4 | 85,7/85,9 | 72,1/75,8 | 96,7/96,9 | 96,2/95,7 |
| rastgele işlemci | 5,5/7,0 | 7,2/8,3 | 3,6/7,3 | 4,6/3,6 | 3,0/4,0 | 1,6/0,4 | 1,0/0,4 |
| V5.2a köprü | 91,9/95,4 | 85,5/86,5 | 79,3/82,0 | 70,7/71,2 | 52,7/73,6 | 67,8/68,6 | 39,3/39,8 |
| işlemcisiz | 24,6/20,2 | 16,3/20,4 | 17,3/18,8 | 17,7/14,3 | 3,5/3,5 | 12,6/9,1 | 6,6/8,7 |

_Test n=256/rejim, 3 tohum ortalaması. Kaynak: results/v5_2/v52a_plus/v52p_A_s*_test.json, results/v5_2/v52a/v52a_A_s*_test.json._

V5.2a (ön kayıtlı) A1 (Python IID ≥ 95) ve A4 (sayılar ≥ 80) kapılarında FAIL oldu; teşhis iki darboğaz gösterdi: donmuş çekirdeğin uzun programdaki hata birikimi ve bağlama bağlı sayı okuma. Ayrı ön kayıtlı V5.2a+ (çekirdek v2 + Horner okuyucu + ondalık çıkış) köprüyü tavana taşıdı; ancak C1 (üç çekirdek tohumunun her biri kusursuz) FAIL kaldı: tohum 1 çekirdeği eşitlik karşılaştırmasında kusurlu — tablodaki büyük std'lerin kaynağı.

## 3. Doğal Türkçe değişken soruları (P8b)

Görev (V4 nl_vars): "Değişkenler: p=3, q=7, r=1, s=9. İşlemler: takas(p, s); r = q; q = (q + 2) mod 10; … Son durumda s kaçtır?" Resmî OOD: eğitimde hiç görülmemiş adlar (p, q, r, s) ve 8–12 işlem (eğitim 2–5).

![](fig/nlvars_ladder_tr.png)

| varyant | iid | ood | ood_len | ood_name | tohum |
|---|---|---|---|---|---|
| P8b köprü | 46,7 | 28,1 | 26,2 | 32,2 | 1 |
| Ek 1 köprü | 99,8 ± 0,0 | 57,4 ± 0,2 | 83,3 ± 4,3 | 91,1 ± 1,8 | 3 |
| Ek 2 köprü | 99,8 ± 0,0 | 84,6 ± 3,1 | 99,2 ± 0,4 | 93,2 ± 2,1 | 3 |
| Ek 2 doğru komut tavanı | 99,8 ± 0,0 | 98,7 ± 0,4 | 99,5 ± 0,2 | 99,9 ± 0,1 | 3 |
| Ek 2 rastgele işlemci | 32,7 ± 0,8 | 22,0 ± 0,4 | 23,5 ± 0,8 | 26,0 ± 1,0 | 3 |
| Ek 2 işlemcisiz (eşit gözetim) | 34,0 ± 0,4 | 26,2 ± 0,6 | 26,7 ± 1,2 | 30,8 ± 1,7 | 3 |
| yalnız LM | 30,7 ± 0,0 | 20,5 ± 0,0 | 21,1 ± 0,0 | 24,4 ± 0,0 | 3 |

_TEST n=512/rejim. Kaynak: results/v5_2/p8_integrated/p8b_test_nlvars{,_st,_st2}_s*.json._

* **Resmî 50 soruluk NL_OOD nl_vars** (161M'nin eski değerlendirmesi; köprü kapalı → açık, kanıt kapılı): Ek 1 28→64, 28→54, 28→60 (ort. 59,3); Ek 2 28→92, 28→82, 28→82.
* **P8b (ön kayıtlı):** FAIL — ayrıştırıcı ne yapılacağını kusursuz buluyor, ama ad → yazmaç bağlaması zayıf (dst %79, src1 %50).
* **Ek 1 (sembol tablosu):** FAIL (G8b-1/2/5), OOD 57,4 — kalan hata tokenizer'ın adı bağlama göre farklı bölmesinden: '(a' tek token, '(' 'k' iki token, ', s' birleşik. İşaretçi takaslarda yanlış ada bakıyor, uzun programlarda COPY kaçıyor.
* **Ek 2 (ad-sırası işaretçisi, P8b çizgisinin son hipotezi):** anahtar = 'kaçıncı en yakın ad'; OOD 84,6. 3/3 tohum; ön kayıtlı karar **PARTIAL** (G8b-1..4 geçti; G8b-5: işlemci boştayken graf sorularında 50 soruda 2 soru kaybı, kanıt kapısı kapalı ölçümde).

Demo (CPU, Ek 1 modeli): yukarıdaki 9 işlemli soruda LM tek başına '3' (yanlış), LM + işlemci '6' (doğru); işlemcinin metinden kendi çıkardığı 14 komutun hepsi doğru. Komut: python research/v5_2/demo/demo_cinar.py --model PN:p8b_bridge_st_s0 --soru "…"

## 4. Dil modeli korunur, işlemci boşta karışmaz (A6, P8a)

| alan | köprü kapalı | açık | açık + kanıt kapısı |
|---|---|---|---|
| nl_perm | 0,0 | 0,0 | 0,0 |
| nl_vars | 28,0 | 18,0 | 28,0 |
| nl_arith | 10,0 | 12,0 | 10,0 |
| nl_bool | 68,0 | 68,0 | 68,0 |
| nl_geom | 26,0 | 26,0 | 26,0 |
| nl_graph | 54,0 | 50,7 | 54,0 |

_V5.2a+ köprüsü, 6 NL alanı × 50 soru, 3 tohum, CPU fp32. Kaynak: results/v5_2/p8_integrated/diag_false_act_P{0,1,2}{,_ev1}.json._

A6 (köprü açık, 3 tohum): Türkçe BPB 1,6034 (taban 1,6034); NL_OOD ort. 27,4 (taban 29,7); kod IID 74,3 (taban 75,0); V3.2 dokuz metrik birebir — PASS. Kaynak: results/v5_2/v52a/regress_*.json.

## 5. Bellek ve akış (P9, A7)

**Düzeltme:** V5-F'deki 'sabit bellekli akış' bellekte doğruydu ama hafıza/monoid/yığın durumlarını parçalar arasında taşımıyordu: adım adım üretimde BPB 1,7553 vs tam geçiş 1,7145, max |Δlogit| 8,46. V5.2 kesin motoru: BPB 1,7145, max |Δlogit| 3.7e-05 (P9-1 PASS).

| L | tepe VRAM MB (köprü açık, kesin) | önek tok/s | üretim tok/s |
|---|---|---|---|
| 1.024 | 353,0 | 464 | 3,99 |
| 4.096 | 353,0 | 583 | 4,72 |
| 16.384 | 353,0 | 571 | 4,63 |
| 65.536 | 353,0 | 574 | 4,88 |

_XPU Intel(R) Arc(TM) A770 Graphics, torch 2.15.0+xpu, bf16 LM + fp32 köprü, C=256. Kaynak: results/v5_2/p9_stream/p9_xpu.json._

* KV dışı sabit durum 418.604 B (P9-3 PASS); bellek 65K'da sabit (P9-2 PASS); köprülü akış cevapları tam geçişle birebir ama bf16 logit farkı toleransı aştı (P9-4 FAIL).
* Sabit pencere/sabit durum sınırsız hatırlama demek değildir: eğitim uzunluğu 256 token; 16K–65K önekte BPB bozuluyor.
* XPU adım adım üretim (köprü açık ≈4–5 tok/s) CPU'dan yavaş (15,1 tok/s, 4 iş parçacığı, fp32): token başına 4.194 Python çağrısı — darboğaz çekirdek başlatma, matematik değil.

## 6. Diğer fazların karnesi

| faz | karar | öne çıkan | rapor |
|---|---|---|---|
| P1 sözdizimi | ön kayıtlı FAIL; it-2 PASS | öğrenilen girinti sayacı derinlik 3–8'e (eğitim ≤2) ≥ %96; düz SWA %0 | p1_syntax/REPORT.md |
| P2-W genişlik | PASS | donmuş 6-bit çekirdek 6→32 bit 0 hata + marj sertifikası | p2_core/REPORT_width.md |
| P2 / P2-R güvenilirlik | FAIL / PARTIAL | kusursuz çekirdek başlatma başına 4/15; doğrula-ve-dondur gerekli | p2_core/REPORT_reliability.md |
| P3a döngü | PASS | 104 parametrelik öğrenilmiş PC: ≤8 yineleme → 63, iç içe %100 | p3_program/REPORT.md |
| P3c-a ISA-8 | PASS | V4 code_exec doğru komutlarla IID+OOD %100 | p3c/REPORT_a.md |
| P5 bileşim | FAIL | C4 %27,8 (kontrol 32,6) — çizgi kapatıldı | p5_compose/REPORT.md |
| P6 uyarlamalı | PARTIAL | eşit bütçeli sabitten +28,5; öz-denetim FAIL | p6_adaptive/REPORT.md |
| P7a doğrusal denklem | ön kayıtlı PARTIAL; it-2 PASS | ood_coeff %3–8 → 99,0 | p7_math/REPORT.md |
| P7b polinom | FAIL; Ek 1 PASS | görülmemiş ağaç %100 (kontrol 52) | p7_math/REPORT_P7b.md |
| P7c fizik | FAIL; Ek 1 PASS | birim önseli: sarkaç hata 1,21 → 0,006 (önsel, keşif değil) | p7_math/REPORT_P7c.md |
| P8a | PASS | kanıt kapısı NL kaybını sıfırladı | p8_integrated/REPORT_P8a.md |
| P9 | 1/2/3 PASS, 4 FAIL | kesin akış motoru | p9_stream/REPORT_P9.md |
| V5.2a Faz B (ortak eğitim) | FAIL | Türkçe tekrarla BPB 1,5964 (taban 1,6034, tekrarsız 1,6116); tutmayan tek ölçüt Py IID 92,2 = çekirdek tavanı 92,2 | V5.2a_REPORT.md |
| P3c-b 161M + V4 code_exec | PARTIAL | ham metinden OOD %54,0 (işlemcisiz kontrol 21,0; LM tek başına 5,9); IID 77,4 < 90 (F1 ayrıştırma) | p3c/REPORT_b.md |
| V5.2b birleşik 161M | FAIL (R1 R2 PASS; R3 R4 R5 FAIL; R6 FAIL, R7 PASS) | Türkçe 13 rejimde %100; Python derin iç içe 58,6 (tohuma bağlı sayım kapısı kısa yolu) | v52b/REPORT.md |
| V5.2b it-2 (kapı gözetimi) | FAIL (R1 R2 I2 I3 PASS; R3 R4 R5 I1 FAIL; R6 PASS sınırda, R7 PASS) | kısa yol elendi ama Python derin 72,0 < 90; kapı gerçek derin kapanışlarda yarı açık | v52b/REPORT_it2.md |
| P3b 161M + döngülü metin | PASS (B1–B6, 3 tohum) | eğitim ≤ 8 yineleme → 63 yinelemede Py 99,9 / TR 100,0; programsız 10,6, işlemcisiz 17,8 (it32 Py); BPB 1,6035 | p3_program/REPORT_P3b.md |
| P4 gözetim azaltma | PASS; G4-F0 FAIL | 4.000 etiketli program (f=0,02) tam gözetime eşit: cevap 94,1, doğru zincir 99,8; yalnız cevap 9,7 = sabit taban; cevap sinyali kısa yol (zincir %0) | p4_supervision/REPORT.md |

_Kararlar fazların ön kayıtlı kapılarıdır (research/v5_2/**/DESIGN*.md); sayılar o raporlardan._

## 7. Dürüst sınırlar

* Ara etiket gerekli ama az: 4.000 etiketli program tam gözetime eşit (P4); yalnız nihai cevaptan öğrenme yok (G4-F0 FAIL) — cevapla sözde etiket ve cevap gradyanı kısa yola çöküyor.
* Python'da derin iç içe blok tohuma bağlı (V5.2b, it-2 FAIL); P3b köprüsüyle soru başına gecikme ~4,9× (394 → 1.921 ms; çekirdek döngüsü Python'da).
* Görev dilleri sentetik/parametrik; 161M'nin kendi doğal-dil yeteneği zayıf (NL_OOD ort. ≈ %30).
* Çekirdek eğitimi başlatmaya hassas; ürün protokolü: bir kez eğit, 0..63 kapsamlı + uzun program sertifikasıyla doğrula, dondur.
* Bileşim (C4) ve öz-denetim çözülemedi; ilgili çizgiler kapatıldı.
* Yapısal önseller açıkça belgelenir: 6-bit ikili yazmaç, ad kimliği vektörü, kanıt kapısı kuralı, rakam bölme, birim önseli (P7c).
* XPU eğitimi deterministik değil; kararlar 3 tohumla verilir. İki kuyruk aksaklığı (eşzamanlı GPU işi, yanlış bekleme yolu) loglarda kayıtlı.

## 8. V6 / 500M — durum

V6 (500M) eğitimi BAŞLATILMADI ve kullanıcı onayı olmadan başlatılmayacak. Asgari koşullar (ajan belgesi §14): gerçek doğal-dil görevinde işlemci katkısı (P8b Ek 2 ile kanıtlanmaya en yakın), tekrarlanabilir yürütme (doğrula-ve-dondur protokolü), eski yeteneklerin korunması (donmuş gövdeyle evet; ortak eğitimde Türkçe tekrarla evet, Faz B), 65K akış (kesin motorla evet). Bileşim modülü V6 dışında kalmalı. Asıl darboğaz veri: 161M yalnız ~55M Türkçe token gördü; 500M için ~5–10B temizlenmiş token gerekir. Ayrıntılı plan: research/v5_2/V5.2_FINAL.md; bileşen kararları: research/v5_2/V6_ARCHITECTURE.md.

## 9. Yeniden üretim

```
E:\code\turkce_llm\.venv\Scripts\python.exe -m unittest discover -s tests          # 121/121
python research/v5_2/p8_integrated/train_p8b.py --seed 0 --symtab 2 --tag _st2          # Ext. 2, A770 ~50 min
python research/v5_2/p8_integrated/eval_p8b.py --seed 0 --part nlvars --n 512 --tag _st2
python research/v5_2/p8_integrated/summarize_p8b.py --tag _st2                          # gates from raw JSON
python research/v5_2/demo/demo_cinar.py --model PN:p8b_bridge_st_s0 --soru "..."
C:\Python314\python.exe docs/v5_2/build_v52_report.py                                  # this report
```

> Canlı durum: research/v5_2/CURRENT_STATE.md · faz raporları: research/v5_2/**/REPORT*.md · ham sonuçlar: results/v5_2/**. Ağırlıklar (E:\cinar_cikti\v5_2\) bu sürümde GitHub'a yüklenmedi.
