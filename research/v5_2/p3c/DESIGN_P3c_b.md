# ÇINAR V5.2 — P3c-b: 161M LM içinde V4 `code_exec` (ham metin → sinirsel bilgisayar) — ÖN KAYIT

_Yazıldı: 2026-12-26 (dosya oluşturma zamanı geçerlidir), herhangi bir P3c-b EĞİTİMİNDEN ÖNCE. Yalnız CPU duman koşusu yapıldı
(`--steps 2`, test değerlendirmesi YOK, `logs/smoke_cpu*.log`). P3c-a (ISA-8 W_pc) sonuçları henüz yok; W_pc seçimi §3'teki doğrulama
kuralıyla yapılır. Değişiklikler tarihli "Ek" olur._

## 1. Soru (ajan belgesi P3 hedefi)
Donmuş V5-F 161M Türkçe LM + öğrenilen ayrıştırıcı + donmuş sinirsel bilgisayar (ISA-8; P3c-a), V4 `code_exec` görevinde — V4'ün kendi
üreticisi, kendi istem metni, OOD ayarları (daha uzun döngüler, daha çok deyim, daha uzun listeler, GÖRÜLMEMİŞ değişken adları t/res/k/p/q/r)
— cevabı LM'nin kendi çıkış başından üretebilir mi? Hedef: OOD ≥ %50 ve eşit bütçeli kontrolden ≥ 15 puan üstünlük.

## 2. Mimari ve arayüz (çıkarımda Python/derleyici/oracle YOK)
* Tokenizer kuralı (deterministik, modelin parçası): DigitTokenizer (rakamlar ayrı) + satır başı girinti birimleri (V5.2b) + tanımlayıcı
  sınırında bölme (aynı ad her yerde aynı token). `research/v5_2/p3c/p3c_text.py`.
* `ParserC` (2 SWA katmanı, d=256, W=256 — program boyu ≤ 174 token; akış durumu sabit): token başına E=4 yuva
  {op(15), dst/src1/src2(16), döngü biti(2), imm kaynağı(3: okunan sayı / negatifi / sabit tablo), imm sabiti(256)} + sorgu yazmacı q.
  Horner-256 afin-monoid sayı okuyucu (V5.2a+ yapısı, Z_256).
* `BackEndC`: op≠NOP yuvaları (token, sonra yuva sırası) → program belleği (64 yuva) → `ProgramCore8` DUR'a kadar (≤1.024 iç adım,
  uyarlamalı durma) → q yazmacı → işaretli ondalık özellik (24) → okuma MLP'si → kapılı enjeksiyon → LM `cik`.
* Donmuş: LM (SHA denetimli), çekirdek `core_v2_p2h4_s0`, REM v3, W_pc (P3c-a, doğrulamayla seçilen tohum).

## 3. Eğitim (parse-only; çekirdekten gradyan yok)
* Etiketler (YALNIZ eğitim): eğitim-zamanı derleyici (`isa8.compile_code`) çıktısı, token başına yuvalara çapa karakterleriyle eşlenir.
* Veri: V4 `gen_code_exec` IID yapısı ve aralıkları birebir (`p3c_data.gen_train_code`); adlar V4 OOD adlarını (t, res, k, p, q, r)
  İÇERMEYEN havuzdan rastgele. %25 sayı okuryazarlığı (`v = N; print(v)`, N ∈ [−128,127]) — aritmetik genelleme verisinden ayrı.
  Negatifler: Türkçe düzyazı + NL soru-cevap (kapı kapalı, tüm yuvalar NOP).
* Okuma MLP'si eğitimde altın değerle (tek-sıcak) beslenir; değerlendirmede çekirdek çıktısıyla.
* 2.000 adım, B=24, lr 1e-3 (ısınma 100 + kosinüs), AdamW; tohum 0/1/2; A770 tek iş.
* W_pc/REM seçimi: `pc8_s{0,1,2}.json` `val` (P3a val rejimleri + V4 val IID/OOD) ortalaması en yüksek tohum; eşitlikte küçük tohum.

## 4. Varyantlar
`bridge`; `noproc` (aynı mimari ve veri, çekirdeksiz; cevap kaybı ayrıştırıcıya akar) = **eşit bütçeli kontrol**; `bridge@oracle`
(değerlendirmede derleyici paketleri; tavan); `lm_only` (enjeksiyon yok; V5-F LM'nin kendisi).

## 5. Test
V4 `gen_code_exec`, kilitli tohum 9_700_000 (P3c-a ile aynı örnekler), aile başına n=256, IID ve OOD (= 2.048 program). Doğrulama
tohumu 9_200_000 (yalnız günlük; seçim yok). Test ∩ eğitim (örneklenmiş) kod metni sayısı raporlanır ve çakışanlar çıkarılmış
ikincil sonuç verilir (V4'ün IID/OOD aralıkları kısmen örtüşür, ör. F3 x ∈ 12..15).

## 6. Ön kayıtlı kapılar (3 tohum ortalaması; `gen` = LM `cik` başından açgözlü tam cevap + [SON])
* **K1** OOD 4-aile ortalaması `bridge` ≥ %50 VE `bridge` − `noproc` ≥ 15 puan.
* **K2** IID 4-aile ortalaması `bridge` ≥ %90.
* **K3** (raporlanır) her aile OOD ≥ %50.
* **K4** LM korunur: Türkçe val eşleştirilmiş BPB (köprü açık − kapalı) ≤ 0,005 ve kapı açık token oranı ≤ %1.
* **K5** `bridge` durma ≥ %99 ve program belleği taşması 0.
* Karar: K1, K2, K4, K5 → PASS (P3 code_exec hedefi); K1 → PARTIAL; aksi FAIL.
* Karşılaştırma (kapı değil; farklı n): V4-Code code_exec OOD %10, V5-F %4,17 (n=24).

## 7. Sınırlar (önceden)
V4 `code_exec` 4 sabit şablon ailesi; "genel Python" iddiası YOK. Token düzeyi mikro-işlem etiketleri ağır gözetimdir (yalnız eğitim).
Yapısal önseller: tokenizer kuralları, Horner afin monoidi, işaretli karşılaştırma MSB takası, ikili adres çözücü, program belleği + PC
çerçeve adresleri (P3a), kalan otomatının ara gözetimi (P3c-a Ek 1).
