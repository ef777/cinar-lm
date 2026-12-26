# ÇINAR V5-F — Tek Dil Modeline Cerrahi Entegrasyon & Gerçek O(1) Akış Raporu (REPORT.md)

**Tarih:** 2026-12-24  
**Dal:** `research/v5`  
**Ön Kayıtlı Tasarım:** `research/v5/v5f_lm/DESIGN.md`  
**Ham JSON Kayıtları:** `results/v5/memory/v5_true_streaming_profile.json`, `results/v5/v5f_lm/v5f_small_*_s0.json`, `results/v5/v5f_lm/cinar_160m_v5_eval.json`  
**Birim Testleri:** `tests/test_v5f_lm.py` (`2/2` PASS)  
**Donanım:** Intel Arc A770 16 GB XPU (`bf16`)  
**Ağırlık (Yeni, Ayrı Dizin):** `E:\cinar_cikti\v5\cinar_160m_v5.pt` (`sha256: 006c9d0384b45fcb4e1a44bf00ff61359883496f6499f22983348df55e690938`)

---

## 1. Bölüm 8 — Gerçek $O(1)$ Halka-Tamponlu Akış Ölçümü (`L = 256 .. 65,536`, A770 XPU)

> **Düzeltme notu (2026-12-26, V5.2 P9 — sayılar DEĞİŞTİRİLMEDİ):** Bu bölümdeki bellek iddiası (sabit VRAM, sabit durum) geçerlidir; ancak `stream_forward` 161M modelin hafıza bloklarının (Lie SO(5)/HP-SO(6) taramaları + Hipokamp delta belleği + nedensel evrişim), `MonoidSlotCore` ve `NeuralSoftStackLayer` durumlarını parçalar arasında TAŞIMIYORDU (her parça sıfır durumdan). Sonuç: akış çıktısı tam ileri geçişe eşit değil — adım adım üretimde (C=1) Türkçe val BPB 1,7553 vs tam geçiş 1,7145 (+0,041), |Δlogit| ≤ 8,46 (L=512, konum 256–511, 3 dizi). Durum taşıyan **kesin motor** `research/v5_2/p9_stream/exact_stream.py` aynı ağırlıklarla |Δlogit| ≤ 3,7e-5 ve BPB birebir verir; KV dışı durum 433 KB (fp32). Ayrıntı: `research/v5_2/p9_stream/DESIGN_P9.md`, ham `results/v5_2/p9_stream/p9_exact_161m.json`.

`CinarV5LM.stream_forward` (`bf16`, `batch = 1`, `C = 256` parçalı prefill + `W = 64` SWA halka-tamponu, SIFIR `(L, L)` yoğun dikkat maskesi!):

| Bağlam ($L$) | Toplam Durum | Sabit Çekirdek | Yığın | Exec | SWA KV | Prefill Hızı | Decode Hızı | **Gerçek Peak VRAM (A770)** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `L = 256` | `2,961.2 KB` (`1.00×` V4) | `404.0 KB` (`≤500 KB` PASS) | `1.15 KB` | `224 B` | `2,555.9 KB` | `83.8 tok/s` (ısınma) | `5.07 tok/s` | **`338.2 MB`** |
| `L = 1,024` | `2,961.2 KB` | `404.0 KB` | `1.15 KB` | `224 B` | `2,555.9 KB` | `853.5 tok/s` | `6.22 tok/s` | **`340.5 MB`** |
| `L = 4,096` | `2,961.2 KB` | `404.0 KB` | `1.15 KB` | `224 B` | `2,555.9 KB` | `877.0 tok/s` | `6.19 tok/s` | **`340.5 MB`** |
| `L = 16,384` | `2,961.2 KB` | `404.0 KB` | `1.15 KB` | `224 B` | `2,555.9 KB` | `947.9 tok/s` | `6.35 tok/s` | **`340.5 MB`** |
| **`L = 65,536`** | **`2,961.2 KB`** | **`404.0 KB`** | **`1.15 KB`** | **`224 B`** | **`2,555.9 KB`** | **`941.3 tok/s`** | **`6.24 tok/s`** | **`340.5 MB` (+0.0 MB artış!)** |

- **Bellek Kapısı (`PASS`):** `cinar_160m_v5` (`use_v5_router=False`) `L=256` toplam durumu **`2,957.7 KB`** (`0.999×` V4 — `≤ 1.25×` kapısından geçti!), sabit çekirdek **`400.4 KB`** (`≤ 500 KB` kapısından geçti!). Eşit boyutlu `transformer_160m`, `L=65,536`'da tek başına `5.23 GB` KV + `872 MB` dikkat skoru gerektirip A770 Level Zero sürücüsünde bellek hatasıyla kesildi.

---

## 2. Adım 1 — 22M Kontrollü Küçük Dil Modeli Ablasyonları (`1000` adım, A770 XPU)

| 22M Varyantı (`ekintok V=64,064`) | Params | Durum (`L=256`) | Hız | **Türkçe `val_BPB`** | **6-Alan `NL_OOD`** | **`code_exec` IID** | **`code_exec` OOD** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `transformer` | 21.22M | 3,072.0 KB (`5.3×`) | 22,010 tok/s | 2.0578 | 18.67% | 35.0% | **17.5%** |
| `cinar_v4` | 22.90M | **581.4 KB** | 8,154 tok/s | 2.0527 | 26.00% | 35.0% | 10.0% |
| **`cinar_v5_exec` (`+V5NeuralExecLayer`)** | **22.98M** | **581.7 KB** | **8,003 tok/s** | **2.0513 (EN İYİ)** | **26.67% (EN İYİ)** | **37.5% (EN İYİ)** | **12.5%** (`+2.5` vs V4) |
| `cinar_v5_full` (`+exec+router+ACT`) | 23.12M | **581.8 KB** | 7,168 tok/s | 2.0544 | 25.33% | **37.5%** | 7.5% |

- **Kanıta Dayalı Seçim:** `cinar_v5_exec` V4'ü **4 eksenin tamamında** geçti ve `NL_OOD`'de Transformer'a **`+8.00` puan** fark attı (`5.28×` az durum belleğiyle). Ön-hizalamasız `v5_router` + çevrimiçi ACT cezası hafif gerileme verdiği için 160M entegrasyonunda yalnızca kanıtlanmış `V5NeuralExecLayer` + rastgele-$k$ büzüşmeli `AdaptiveLatentRefiner` kullanıldı.

---

## 3. Adım 2 — 161.30M `CinarV5LM` Cerrahi Entegrasyon Sonuçları (`A770 XPU`)

Salt okunur `E:\cinar_cikti\cinar_150m_v4_code.pt` üzerinden 150 ısınma + 650 ortak adım (`3680.6s`, peak VRAM `6,455 MB`):

| Metrik | V3.2-152M | V4-SFT-160.5M | V4-Code-160.5M | **V5-161.3M (`cinar_160m_v5.pt`)** | Durum |
|---|---:|---:|---:|---:|---|
| **Türkçe `val_BPB`** | 1.5476 | 1.5934 | 1.6033 | **1.6034** (Adım-0: `1.6033`, `+0.006%`!) | **PASS** (`≤ +2%`) |
| **6-Alan `NL_OOD` Ort.** | — | 30.00% | 23.33% | **32.00%** (`bool 72%, graph 48%, geom 32%, vars 28%`) | **PASS (YENİ REKOR!)** |
| **`k_think` Ölçekleme (`NL_OOD`)** | — | `k0 4.7 / k1 30.7 / k4 30.7` (PLATO!) | — | **`k0 1.11 → k1 28.89 → k2 32.22 → k4 34.44%`** | **PASS (`+5.55` puan! PLATO KIRILDI!)** |
| **V3.2 `5-Nesne k4`** | 95.83% | 58.33% | 66.67% | **79.17%** (`+20.8` vs V4-SFT, `+12.5` vs V4-Code; **parite `%100`**) | **PASS (`≥ 75%`)** |
| **V3.2 `3-Nesne k16`** | 10.00% | 26.67% | 26.67% | **30.00%** (`3×` V3.2!) | **PASS** |
| **V3.2 `Yazmaç` (MC)** | 40.00% | 20.00% | 20.00% | **25.00%** (`+5.0` puan kısmi toparlanma) | **PARTIAL** |
| **Kod IID (`gen/algo/fix`)** | 0% | — | 100 / 100 / 100 | **100.0 / 100.0 / 75.0%** | **PARTIAL** |
| **Kod Yürütme (`code_exec`)** | 0% | — | IID `30.0%` / OOD `10.0%` | **IID `25.0%`** (st600 zirvesi `37.5%`) / **OOD `4.17%`** | **FAIL (dürüst rapor!)** |
| **`L=256` Durum Belleği** | 2.91 MB | 2.96 MB | 2.96 MB | **2.96 MB (`0.999×` V4; `L=65K` düz `340.5 MB`!)** | **PASS** |

---

## 4. Dürüst Teşhis: 160M LM İçinde `code_exec` OOD Neden Hâlâ Düşük (`4.17%`)?

Bağımsız V5-A `CinarNeuralExecLM` A770 XPU'da ham Python/Türkçe üzerinde **`%98.05 / %98.83` IID** ve **`%88.67 / %87.89` L32 OOD** alırken, 161.3M dil modeli içindeki `V5NeuralExecLayer` `code_exec` OOD'de `%4.17`'de kaldı. Nedeni doğrudan V5-A bulgularımızla birebir örtüşür:
1. `V5NeuralExecLayer` 160M LM içinde yalnız **köşegen skaler tarama + sıfır ayrıştırma hizalaması (`parse_w = 0`)** ile eğitildi — V5-A'da `parse_w = 0` durumunun çift-doğrusal simetri kilidi nedeniyle `%9.4–15.2` tavanına çarptığını zaten deneysel olarak kanıtlamıştık!
2. Gelecek V5.2/V6 hamlesi son derece nettir: **`CinarTensorAutomatonCPU` çekirdeğini (`2,813` param, `320 B` durum!) doğrudan 160M LM içine gömüp eğitim sırasında kısa bir satır-hizalama kaybıyla (`parse_w > 0`, çıkarımda sıfır ayrıştırıcı!) birleştirmek** hem V5-A'nın `%88–98` yürütme gücünü hem de V5-F'nin `1.60` Türkçe BPB + `k_think` ölçekleme + `L=65K` düz bellek gücünü tek 160M gövdede buluşturacaktır.
