# ÇINAR V5.2 — P9 RAPORU: bellek/performans sözleşmesi ve KESİN akış motoru

**Ön kayıt:** `research/v5_2/p9_stream/DESIGN_P9.md` (§1 bulgusu ön kayıttan önce ölçüldü, diğerleri sonra) · **Ham:** `results/v5_2/p9_stream/`
(`p9_equiv_probe.json`, `p9_exact_161m.json`, `p9_long_cpu.json`, `p9_cpu_decode_profile.json`, `p9_xpu.json`, `p9_long_xpu65k.json`,
`p9_bridge_equiv_cpu_fp32.json`); tablolar `SUMMARY_P9.md` (`summarize_p9.py`, elle kopya yok) · **Kod:** `exact_stream.py`,
testler `tests/test_p9_stream.py` · **Donanım:** A770 (torch 2.15.0+xpu, sürücü 1.17.39894), CPU fp32 · **Durum:** P9-1/2/3 **PASS**, P9-4 **FAIL**

## 1. Ana bulgu: V5-F akış motoru anlamca kesin değildi → düzeltildi
V5-F `stream_forward` bellekte sabitti ama hafıza blokları (Lie SO(5)/HP-SO(6) taramaları + Hipokamp delta belleği + nedensel evrişim),
`MonoidSlotCore` ve `NeuralSoftStackLayer` durumlarını parçalar arasında taşımıyordu. L=512 (konum 256–511, 3 dizi, CPU fp32):

| motor | C=256 | C=64 | C=1 (adım adım üretim) |
|---|---|---|---|
| eski (V5-F) BPB / max abs Δlogit | 1,7184 / 2,43 | 1,7224 / 4,79 | **1,7553 / 8,46** |
| **kesin** BPB / max abs Δlogit | 1,7145 / 2,6e-5 | 1,7145 / 2,4e-5 | **1,7145 / 3,7e-5** |
| tam ileri geçiş | 1,7145 | | |

Kesin motor aynı ağırlıklarla, her taramanın son durumunu taşır (ilişkisel tarama → başlangıç durumlu tarama = tam tarama).
Paylaşılan kök modüller değiştirilmedi. V5-F belgelerine düzeltme notu eklendi (sayılar değiştirilmedi).

## 2. Kapılar
| kapı | ölçüm | sonuç |
|---|---|---|
| P9-1 kesinlik (fp32, L ≤ 512, C ∈ {1,64,256}: abs Δlogit ≤ 1e-3, ΔBPB ≤ 0,001) | ≤ 3,7e-5; ΔBPB 0 | **PASS** |
| P9-2 sabit bellek (XPU tepe VRAM L=1K→65K artışı ≤ 5 MB) | kesin/köprüsüz 352,9 → 352,9; kesin/köprülü 353,0 → 353,0 MB | **PASS** |
| P9-3 KV dışı durum ≤ 500 KB | 418.604 B (S3 hafıza 414.080 bf16 + monoid 1.088 + yığın 2.304 + V5 104 + Horner 512 + çekirdek/kanıt 516) | **PASS** |
| P9-4 köprülü eşdeğerlik (doğruluk farkı 0 ve abs Δlogit ≤ 1e-2 bf16) | doğruluk 98,44 = 98,44 (Py), 100 = 100 (TR); cevap satırı abs Δlogit **0,92 / 1,5** | **FAIL** |

**P9-4 okuması (ek ölçüm, kapı dışı, sonradan):** aynı ölçüm CPU fp32'de (n=32/biçim) doğruluk yine eşit (96,88 / 100), cevap satırı
abs Δlogit 5,6e-4 / 2,7e-3, tüm satırlarda en çok 0,094. LM tek başına 3,7e-5 iken köprü açıkken fark büyüyor: keskin (inv_t=12) ve
yinelenen çekirdek parça sınırındaki kayan nokta işlem sırası farklarını büyütüyor; bf16'da bu 1,5'e çıkıyor. Cevaplar etkilenmedi.

## 3. Uzun bağlam (betimsel; T_max=512 ötesinde yer gerçeği yok)
| | 1K üretim kuyruğu | 4K üretim | 16K üretim | 65K üretim (XPU bf16) | 16K–65K önek kovası (XPU) |
|---|---|---|---|---|---|
| eski | 1,425 | 1,978 | 1,541 | 1,474 | **1,593** |
| kesin | **1,328** | **1,864** | **1,456** | **1,444** | 1,633 |

Kesin motor adım adım üretimde her uzunlukta daha iyi; ama çok uzun önekte (4K–16K, 16K–65K) biraz kötü: model 256 token'la eğitildi,
hafıza durumu 65K token boyunca birikip eğitim dağılımının dışına kayıyor. Eski motorun parça başı sıfırlaması tesadüfen "unutma"
işlevi görüyordu. Ön kayıtta öngörüldü (§3). **Sabit pencere/sabit durum sınırsız hatırlama demek değildir.**

## 4. Hız (B=1)
| | önek tok/s | üretim tok/s |
|---|---|---|
| XPU bf16, köprüsüz (eski / kesin, 65K) | 942 / 959 | 6,57 / 6,18 |
| XPU bf16, köprülü (eski / kesin, 65K) | 544 / 574 | 4,40 / 4,88 |
| CPU fp32, 4 iş parçacığı, köprüsüz (eski / kesin) | 411 / 423 (C=128) | **15,1 / 15,6** |

Kesin motorun hız maliyeti yok. **XPU adım adım üretimi CPU'dan 2,5× yavaş:** token başına ~4.000 Python çağrısı / küçük çekirdek;
XPU'da başlatma maliyeti baskın (CPU'da linear payı %55). Pratik sonuç: önek XPU'da, üretim CPU'da; ya da çekirdek birleştirme
(torch.compile / graf yakalama) gelecekteki iş.

## 5. Kısa Türkçe özet (§15)
Eski "sabit bellekli akış" bellekte doğruydu ama çıktısı tam hesapla aynı değildi; durumları taşıyan kesin motor yazıldı (fark 3,7e-5,
hız maliyeti yok). 65K'da bellek sabit (353 MB), sabit çekirdek 419 KB. Köprü açıkken cevaplar akışta ve tam hesapta birebir aynı ama
logit toleransı bf16'da aşıldı (P9-4 FAIL). Çok uzun bağlamda model eğitim uzunluğunun ötesine tam genellemiyor.
