# ÇINAR V5.2 — P9: bellek ve performans sözleşmesi + KESİN akış motoru — ÖN KAYIT

_Yazıldı: 2026-12-26 ~14:45. Bilinenler (bu belgeden ÖNCE ölçüldü, aşağıda "§1 bulgu" olarak raporlanır): `p9_equiv_probe.json`,
`p9_exact_161m.json` (L=512, CPU fp32, 3–4 dizi). Uzun bağlam (L > 512) ve XPU ölçümleri bu belgeden SONRA koşulur._

## 1. Bulgu (ön kayıttan önce): V5-F akış motoru anlamca kesin değil

`CinarV5LM.stream_forward` (Bölüm 8, "gerçek O(1) akış") bellekte sabittir, ancak 161M modelin 6 S3/V24 hafıza bloğu
(4× Givens SO(5) `LieTarama`, 2× HP-SO(6) `LieTaramaGenel`, her birinde seyrek Hipokamp delta belleği + nedensel evrişim),
`MonoidSlotCore` (monoid önek çarpımı + yuva afin taraması) ve `NeuralSoftStackLayer` (iki geçişli yığın taraması) her parçayı
SIFIR durumdan başlatır. Ölçüm (Türkçe val, L=512, konum 256–511, 3 dizi): eski motor C=1 (adım adım üretim) BPB **1,7553** vs
tam ileri geçiş **1,7145** (+0,041), en büyük |Δlogit| 8,46; C=256: +0,004; C=64: +0,008. V5-F'deki "~6,2 tok/s decode" ve
65K akış ölçümleri bu bozulmuş anlamla yapıldı (bellek iddiası geçerli; eşdeğerlik iddiası yoktu ve doğrulanmamıştı).

**Düzeltme** (`exact_stream.py`): aynı parametrelerle, her taramanın son durumu parçalar arası taşınır (ilişkisel taramalarda
başlangıç durumlu tarama = tam dizi taraması). Paylaşılan kök modüller değiştirilmedi. Ölçüm (aynı kurulum): C ∈ {1, 64, 256}
için en büyük |Δlogit| ≤ **3,7e-5**, BPB **1,7145 = 1,7145**. Taşınan durum (B=1, fp32): SWA KV 2.555.904 B (10 katman × W=64;
bf16'da yarısı), S3 hafıza 429.440 B, monoid+yuva 1.664 B, yığın 2.304 B, V5 yürütme 104 B.

## 2. Ölçümler (bu belgeden sonra)

* **P9-A uzun bağlam BPB** (CPU fp32 L ∈ {1.024, 4.096, 16.384}; XPU bf16 L = 65.536): Türkçe val (sabit tohumlu başlangıçlar),
  konum kovaları [0,256), [256,512), [512,1K), [1K,4K), [4K,16K), [16K,64K); **eski** vs **kesin** motor, C=256 önek + son 64 token
  C=1. T_max=512 ötesinde tam ileri geçiş tanımlı değil → yer gerçeği yok; betimsel.
* **P9-B bellek (XPU)**: kesin motor L ∈ {1.024, 4.096, 16.384, 65.536}: tepe VRAM (allocator), ağırlık MB, durum baytı bileşen başına.
* **P9-C hız (XPU, B=1)**: önek tok/s (C=256) ve üretim tok/s (C=1), ısınma 2 parça, `torch.xpu.synchronize()`, bf16 ağırlık /
  fp32 tarama, sürücü/torch sürümü kaydedilir; eski vs kesin.
* **P9-D köprü dahil eşdeğerlik**: V5.2a+ P modeli (+ kanıt kapısı k=1) — kesin motor + ParserP akışı (Horner durumu) vs tam
  geçiş, program test örneklerinde |Δlogit| ve doğruluk eşitliği.

## 3. Kapılar

* **P9-1 (kesinlik):** kesin motor, L ≤ 512, C ∈ {1, 64, 256}: |Δlogit| ≤ 1e-3 (fp32) ve |ΔBPB| ≤ 0,001. _(§1'de ölçüldü: PASS.)_
* **P9-2 (sabit bellek):** kesin motor XPU tepe VRAM'i L=1.024 → 65.536 arasında ≤ 5 MB artar; durum baytları L'den bağımsız.
* **P9-3 (sabit çekirdek):** KV dışı tüm durumlar (S3 hafıza + monoid/yuva + yığın + V5 yürütme + köprü: çekirdek, Horner, kanıt
  sayacı) fp32 bayt olarak ≤ 500 KB (512.000 B).
* **P9-4 (köprü eşdeğerliği):** P9-D'de doğruluk farkı 0 ve |Δlogit| ≤ 1e-2 (bf16 XPU) / 1e-3 (fp32 CPU).
* Betimsel (kapı yok): uzun bağlam BPB eğrileri, hız. Öngörü yazılı: kesin motor T_max ötesinde (eğitim uzunluğu 256) hafıza
  modüllerinin durumu çok uzun süre birikir; BPB eski motordan **kötü de olabilir** (sıfırlamalar eğitim koşuluna benzer).
  Hangisi çıkarsa çıksın raporlanır; "sabit pencere sınırsız hatırlama değildir".

## 4. Kurallar
Sonuçlar ham JSON'dan; eski motor sonuçları ve V5-F Bölüm 8 sayıları silinmez/değiştirilmez, düzeltme notu eklenir.
