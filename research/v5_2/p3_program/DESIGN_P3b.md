# ÇINAR V5.2 — P3b: 161M LM içinde döngü yürütme — ÖN KAYIT

_Yazıldı: 2026-12-26 08:01 TSİ (dosya oluşturma zamanı), herhangi bir P3b eğitiminden ÖNCE (P3a ana koşuları sürerken). Başlatma koşulu: V5.2b kuyruğu
bitmiş olmalı (başlangıç ağırlıkları `v52b_bridge_s{seed}`) ve P3a kapıları değerlendirilmiş olmalı. Değişiklikler tarihli "Ek" olur._

## 1. Soru
P3a'nın program belleği + simpleks PC mekanizması, donmuş 161M Türkçe LM'nin gizli durumlarından **ham metinle** (girintili Python `while`,
Türkçe `… OLDUĞU SÜRECE: … BİTİR`) sürüldüğünde, cevap LM'nin kendi token çıkışında doğru üretilir mi? Eğitimde ≤8 yineleme ve derinlik-1
döngü; testte 16/32/63 yineleme, iç içe döngüler, dal içindeki döngüler.

## 2. Mimari (çıkarım; etiketsiz)
* `ParserL` = V5.2b `ParserB` (SWA + Horner + IndentScan sayım) + **döngü biti başı** (IF olaylarında `loop` ∈ {0,1}).
* `BackEndL`: V5.2b olay listesi (token olayları + sayımdan ENDIF mikro-olayları) → **program belleği** (N=64 yuva + DUR) →
  `ProgramCore` (çekirdek `core_v2_p2h4_s0` ve P3a `W_pc` DONMUŞ) DUR'a kadar, en çok 2.048 iç adım (32 adımda bir durma denetimi;
  uyarlamalı hesap). Son olaydan sonraki konumlar (soru sonu, cevap) programın son durumunu, önceki konumlar token-senkron izi okur.
* `W_pc` seçimi: P3a `pc` koşularından DOĞRULAMA `val_full` ortalaması en yüksek olan (eşitlikte tohum sırası). Test kullanılmaz.
* Okuma/kapı/ondalık kodlayıcı V5.2b'den.

## 3. Eğitim (parse-only; çekirdek ve W_pc no_grad)
Başlangıç `v52b_bridge_s{seed}`; yeni: `loop_head`. Veri: %50 P3a eğitim programları (döngülü, n ≤ 8, derinlik 1, Ek 1 gövde kuralları),
%50 V5.2b eğitim karışımı (döngüsüz; iç içe IF, lit, sayılar). Kayıp: V5.2b parse kaybı + döngü biti CE + okuma/kapı. 800 adım, B=32,
lr yeni 1e-3 / taban 2e-4; tohum 0/1/2; A770 tek iş.
Varyantlar (aynı parser'ı paylaşanlar aynı batch'i görür): `bridge` (program çekirdeği), `noprog` (aynı parser + V5.2b token-senkron
arka uç: döngü gövdesi bir kez), `noproc` (ayrı parser, çekirdeksiz), `bridge@oracle` (değerlendirmede etiket paketleri + etiket sayımları).

## 4. Test (P3a kilitli test tohumu 8_700_000; n=256 / rejim / biçim; Python ve Türkçe)
`iid, it16, it32, it63, zero, nested, nested_long, loop_in_if, seq2, noloop` (noloop = V5.2a `iid` test programları).

## 5. Ön kayıtlı kapılar (3 tohum ortalaması; `gen` = cevap LM'nin kendi `cik` başından; Py ve TR ayrı ayrı)
* **B1** `noloop` ≥ %97 ve `iid` ≥ %95.
* **B2** `it16`, `it32`, `it63` her biri ≥ %90.
* **B3** `zero`, `nested`, `nested_long`, `loop_in_if`, `seq2` her biri ≥ %90.
* **B4** `it32`: bridge − noprog ≥ 50 ve bridge − noproc ≥ 50.
* **B5** Durma: bridge'de her rejimde programların ≥ %99'u durur.
* **B6** (1 tohum) LM korunur: V5.2a A6 toleransları (BPB_kanonik ≤ taban + 0,005; NL_OOD, V3.2, kod, k-eğrisi ≥ taban − 3).
* Karar: B1–B5 → PASS; B1, B2 PASS ve B3/B4'ten biri → PARTIAL; aksi FAIL. B6 ayrıca raporlanır.

## 6. Sınırlar (önceden)
ISA sentetik (V5-A ISA + while); gerçek `code_exec` (for-range, `%`, işaretli sayılar, listeler) bu fazın kapsamı DIŞINDA (P3c).
Program belleği sınırlı (64 komut); iç adım sınırı 2.048.
