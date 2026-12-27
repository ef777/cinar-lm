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

## Ek 2 — V5.2b iterasyon 2 mekanizmasının aktarımı (2026-12-27 ~21:05, commit `0296da8`; herhangi bir P3b ana eğitiminden ÖNCE)
**Neden:** V5.2b testi (`research/v5_2/v52b/REPORT.md`) Python sayım kapısında tohuma bağlı bir kısa yol buldu. P3b'nin başlangıç
ağırlıkları (`v52b_bridge_s{1,2}`) bu kısa yolu taşıyor: P3b doğrulama rejimlerinde girinti token'larında kapı kapalı %0 (tohum 0: %100),
sıfırı kaydırma üretiyor (`results/v5_2/v52b/diag_count_p3b_val_python.json`). P3b rejimlerinde iç içe derinlik ≤ 2 olduğu için kusur
**tetiklenmiyor** (sayım %100, yanlış kapanış %0), ama ağırlıklarda gizli kalıyor. Kullanıcı talimatı (2026-12-27): devralınıyorsa
iterasyon 2'yi P3b'den önce koş; başarılıysa doğrulanmış mekanizmayı P3b'ye aktar; ön kayıtlı sonuçları ayrı koru.

**Kural (sonuçlar görülmeden önce sabitlendi):**
* P3b, V5.2b iterasyon 2 kuyruğu bittikten sonra başlar (`queue_v52b_it2_done.txt`).
* İterasyon 2 hipotezi **desteklenirse** (`results/v5_2/v52b/SUMMARY_it2_test2.json`'da I1 **ve** I2 PASS): P3b başlangıcı
  `v52b_bridge_it2_s{seed}` ve P3b eğitiminde aynı sayım kapısı ara gözetimi (`--cnt_gate_w 1.0`); etiket `_it2`
  (çıktılar `p3b_*_it2_s{seed}`, `p3b_train_it2_s{seed}.json`, `regress_L_it2_s0.json`).
* Desteklenmezse: P3b ön kayıtlı haliyle koşar (`v52b_bridge_s{seed}`, `--cnt_gate_w 0`, etiket yok).
* Diğer her şey (veri, adım, W_pc seçimi, test, kapılar B1–B6, karar kuralı) değişmez. Hangi kolun koştuğu kuyruk günlüğüne yazılır.
* Sınır: aktarılan mekanizmanın etkisi P3b rejimlerinde (derinlik ≤ 2) gözlenemez; bu ek P3b kapılarını değiştirmez, yalnız P3b
  ağırlıklarının V6'ya taşınacak doğrulanmış mekanizmayı içermesini sağlar.
