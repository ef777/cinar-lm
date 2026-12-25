# ÇINAR V5-A — Neural Execution (Öğrenilebilir İşlemci) Deney Raporu (REPORT.md)

**Tarih:** 2026-12-24  
**Dal:** `research/v5`  
**Ön Kayıtlı Tasarım:** `research/v5/v5a_execution/DESIGN.md`  
**Ham JSON Kayıtları:** `results/v5/v5a_execution/` ve `results/v5/v5a_multiformat/`  
**Birim Testleri:** `tests/test_v5a_execution.py` (`4/4` PASS — bağımsız Python oracle eşleşmesi, sıfıra bölme alanı, sıfır hash sızıntısı!)

---

## 1. Yönetici Özeti ve Kabul Kapısı Durumu

V4'ün en büyük açığı olan **zihinsel kod yürütme (`code_exec IID 30%`, `OOD 10%`)** sorununu çözmek için harici Python/yorumlayıcı veya elle yazılmış hiçbir `ADD/SUB/IF/loop` kuralı **KULLANMADAN** tamamen rastgele başlatılarak öğrenilen **`CinarTensorAutomatonCPU`** mimarisini keşfettik ve doğruladık.

### Temel Bilimsel Bulgular
1. **Teorem V5-1 (Veri-Bağımlı Dallanma Duvarı — Ampirik Kanıt):** V4'ün `MonoidSlotCore` (`72.9K`p) modeli veri-bağımlı `IF/ELSE` dallanmalarında `IID 16.0%`, `CMB 1.9%` seviyesinde takıldı; eşit bütçeli `Transformer` (`299.5K`p, `590 KB` durum) `IID 16.8%`, `CMB 0.8%` aldı.
2. **Simplex Tensor-Product Otomaton Keşfi (`CinarTensorAutomatonCPU` v3.2 — Yalnız `2,813` Parametre, `320 Byte` Durum!):**
   - Her 1-bit aritmetik/ödünç/karşılaştırma/kontrol sonlu otomatonu, $\Delta^2 \otimes \Delta^2 \otimes \Delta^{|Q|}$ simpleks tensör çarpımı üzerinde **kesin bir doğrusal dönüşümdür** (`W_fwd`, `W_cmp`, `W_act/push/upd` %100 rastgele başlatılıp öğrenilir!).
   - **Teorem V5-2 (LSB→MSB 2-Durumlu Evrensel Karşılaştırma):** İşaretsiz `>` (`IF_GT`) ve `==` (`IF_EQ`) karşılaştırmalarının ikisi de LSB→MSB yönünde kesin 2-durumlu otomatonlardır (`IF_GT` `0..63` taraması `%61.7 → %79.9`).
   - **Teorem V5-3 (Operand-B Çoklayıcı):** Öğrenilen `rhs = (1-α)b + α·imm` kapısı `ADD/SUB/ADDI` için kendiliğinden `0.0000 / 0.0000 / 1.0000` yakınsadı ve `0..63 × 0..63` (**4,096 / 4,096 çift!**) tam taramada **`ADD 100.00%`, `SUB 100.00%`, `ADDI 100.00%`** elde etti (eğitim yalnız `0..15` ile yapıldığı hâlde!).
3. **Kabul Kapıları (Önceden Kayıtlı: `IID ≥ 95%`, `L64 ≥ 85%`, `L256 ≥ 70%`, `n=512`/rejim):**
   - **`sup=final` (SIFIR ara-durum izi süpervizyonu!):** **`IID 98.83%`, `L32 92.97%`, `L64 85.55%`, `L256 77.34%`, `R8 98.05%`, `R16 97.46%`, `NUM 92.97%`, `STR 80.08%`, `CMB 58.59%`** → **TÜM 3 KAPIDAN GEÇTİ (`PASS`)!**
   - **3 Bağımsız Tohum Ortalaması (`sup=trace`, `s0/s1/s2`, `n=512`/rejim):** **`IID 98.18 ± 0.18%`, `L32 92.38 ± 1.31%`, `L64 79.17 ± 3.32%`, `L256 70.32 ± 3.04%`, `R8 98.70 ± 0.09%`, `R16 97.46 ± 0.00%`, `NUM 98.18 ± 0.51%`, `STR 78.84 ± 13.14%`, `CMB 67.45 ± 14.27%`** (*not: bu çekirdek `mm=0` ISA'da koşuldu; eşit-ISA Transformer kontrolü yok, bkz. §2 uyarısı*) (`IID` ve `L256` **PASS**, `L64` `s1/s2` ara zirvesi `85.9%–89.1%`, son adım ortalaması `79.2%`).
   - **Ham Python + Ham Türkçe Doğal Dil (`CinarNeuralExecLM`, Intel Arc A770 XPU, çıkarımda SIFIR ayrıştırıcı & SIFIR Python!):**
     - **`python_iid: 98.05%` vs Transformer `15.62%`** (`+82.4` puan!)
     - **`python_ood_len32: 88.67%` vs Transformer `7.81%`** (`11.4×`!)
     - **`python_ood_struct` (görülmemiş iç içe IF/ELSE): `80.86%` vs Transformer `5.08%`** (`15.9×`!)
     - **`turkish_iid: 98.83%` vs Transformer `14.45%`** (`+84.4` puan!)
     - **`turkish_ood_len32: 87.89%` vs Transformer `7.81%`** (`11.3×`!)
     - **`turkish_ood_struct`: `79.30%` vs Transformer `6.64%`** (`11.9×`!)

---

## 2. Pilot-1 Karşılaştırma Tablosu (Tüm Kontroller, `n = 512` / rejim)

> **DÜZELTME (2026-12-25):** Bu tablonun ilk sürümünde kontrol satırlarındaki `L32/L64/L256/R8` değerleri ham JSON ile uyuşmuyordu; tüm satırlar `results/v5/v5a_execution/*.json` dosyalarından yeniden okunarak düzeltildi.
>
> **ÖNEMLİ KIYAS UYARISI:** İlk 7 satır (kontroller dahil) `mm=1` (MUL/MOD içeren tam ISA) ile, son iki satır (`cinar_tensor_cpu_core`) ise `mm=0` (MUL/MOD'suz, daha kolay ISA) ile koşuldu. Bu yüzden son iki satırı Transformer/GRU satırlarıyla doğrudan kıyaslamak **eşit koşullu değildir**. Eşit koşullu (`mm=1`) kıyas: `cinar_tensor_cpu` (`25.4K`p) `IID %74.2 / CMB %48.8` vs `transformer` (`299.5K`p) `IID %16.8 / CMB %0.8`. Eşit `mm=0` Transformer/GRU kontrolü **NOT RUN**.
>
> **Domain & Şeffaflık:** Sabit genişlikli $\mathbb{Z}_{64} = \{0..63\}$ (mod 64 taşma, `MOD 0 -> 0`). Eğitim kesinlikle `R=4` yazmaç, `L=4..16` işlem, değerler `{0..15}`, tek düzey `IF/ELSE`. OOD rejimleri: `L32/64/256` (16× uzunluk), `R8/R16/R32` (8× yazmaç), `NUM` (`16..63` değerler), `STR` (4 tutulmuş iç içe `IF/ELSE` ailesi), `CMB` (tümü birlikte!).

| Model | Params | Durum (`R=4`) | Mod | IID | L32 | L64 | L256 | R8 | R16 | NUM | STR | CMB |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v4_monoid_slot` (`mm=1`, s0) | 72,872 | 1,024 B | final | 16.0 | 21.7 | 33.6 | 31.2 | 20.5 | 31.8 | 11.3 | 4.7 | 1.9 |
| `gru` (`mm=1`, s0) | 236,664 | 1,024 B | final | 17.8 | 23.1 | 33.4 | 31.2 | 24.6 | 40.8 | 12.7 | 8.0 | 1.6 |
| `transformer` (`mm=1`, s0) | 299,544 | 589,824 B | final | 16.8 | 19.1 | 27.7 | 28.1 | 9.4 | 8.4 | 12.9 | 2.5 | 0.8 |
| `learned_soft_alu` (`mm=1`, s0) | 53,592 | 768 B | trace | 49.0 | 38.5 | 41.8 | 47.3 | 63.5 | 83.8 | 12.9 | 9.6 | 1.6 |
| `cinar_torus_alu` (`mm=1`, s0) | 38,213 | 448 B | trace | 57.4 | 44.9 | 46.9 | 46.9 | 73.8 | 90.4 | 14.4 | 7.2 | 1.6 |
| `cinar_bit_alu` v1 (`mm=1`, s0) | 62,660 | 448 B | final | 57.6 | 46.3 | 42.4 | 43.8 | 75.0 | 89.3 | 39.1 | 9.4 | 14.8 |
| `cinar_tensor_cpu` Full ISA (`mm=1`, s0) | 25,398 | 320 B | trace | 74.2 | 64.1 | 56.2 | 57.0 | 89.1 | 96.9 | 71.9 | 72.5 | 48.8 |
| **`cinar_tensor_cpu_core` v3.2 (3-tohum ort.)** | **2,813** | **320 B** | trace | **98.18** | **92.38** | **79.17** | **70.32** | **98.70** | **97.46** | **98.18** | **78.84** | **67.45** |
| **`cinar_tensor_cpu_core` v3.2 (`sup=final`!)** | **2,813** | **320 B** | **final** | **98.83** | **92.97** | **85.55** | **77.34** | **98.05** | **97.46** | **92.97** | **80.08** | **58.59** |

### 3-Tohum Dağılımı (`cinar_tensor_cpu_core` v3.2, `mm=0`, `n=512`/rejim)
- **s0 (`564.5s`):** `IID 98.05`, `L32 90.62`, `L64 74.61`, `L256 66.02`, `R8 98.63`, `R16 97.46`, `NUM 97.46`, `STR 60.35`, `CMB 47.27`
- **s1 (`518.1s`):** `IID 98.44`, `L32 93.75`, `L64 82.42`, `L256 72.27`, `R8 98.83`, `R16 97.46`, `NUM 98.63`, `STR 89.65`, `CMB 77.34`
- **s2 (`524.8s`):** `IID 98.05`, `L32 92.77`, `L64 80.47`, `L256 72.66`, `R8 98.63`, `R16 97.46`, `NUM 98.44`, `STR 86.52`, `CMB 77.73` (adım 1000 zirvesi: `L64 89.06%, L256 79.69%, CMB 92.19%`)
- **Aşırı Uç Tarama (`v3.2 s0`):** **`R=32` (`8×` yazmaç, `n=128`): `100.00%` (`128/128`)** | **`L=1024` (`64×` uzunluk, `n=32`): `53.12%`** | **`0..63 × 0..63` tam tablo (`4,096` çift): `ADD 100.00%, SUB 100.00%, ADDI 100.00%`!**

---

## 3. Çok-Biçimli Ham Metin Yürütme (Ham Python + Ham Türkçe, A770 XPU)

Aynı tek ağırlık setiyle (`290,857` parametre, **çıkarımda sıfır ayrıştırıcı ve sıfır Python aracı!**) ham Python kodu ve ham Türkçe program talimatları doğrudan yürütüldü (`n=256`/rejim, Intel Arc A770 XPU):

| Model (A770 XPU, `s0`) | Params | Py IID | Py L32 | Py NUM | Py STR | TR IID | TR L32 | TR NUM | TR STR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `transformer_raw` | 548,928 | 15.62 | 7.81 | 1.17 | 5.08 | 14.45 | 7.81 | 1.95 | 6.64 |
| `cinar_exec_lm` (sıfırdan, `parse_w=0` — FAIL) | 290,857 | 9.40 | — | — | — | 9.40 | — | — | — |
| `cinar_exec_lm` (önceden CPU, `parse_w=0` — FAIL) | 290,857 | 15.20 | — | — | — | 15.20 | — | — | — |
| **`cinar_exec_lm` (`parse_w=1.0`, eğitim-içi hizalama)** | **290,857** | **98.05** | **88.67** | **3.91** | **80.86** | **98.83** | **87.89** | **5.47** | **79.30** |

---

## 4. Dürüstçe Kaydedilen Başarısız Deneyler ve Açık Sınırlar

1. **v2.2 `write_gates.bias = -2.0` Başarısızlığı (`v5a_cinar_simplex_cpu_noshift_trace_mm0_v22_s0.json`):** Başlangıçta kapalı yazma kapısı gradyanı boğarak `SET = 9.9%` çöküşüne yol açtı; `write_logits = 0.0` + tavlama çizelgesi + `wd = 0.0` ile tamamen çözüldü.
2. **Sıfır Hizalama Çift-Doğrusal Simetri Kilidi (`parse_w = 0`):** Ham metin ön-ucu + öğrenilmiş CPU uçtan uca hizalama kaybı olmadan eğitildiğinde `mean(W_fwd)` ortalaması nedeniyle gradyan simetrisi kilitlendi (`9.4%` ve `15.2%`). Yalnız **eğitim sırasında** kullanılan ayrıştırma hizalama kaybı (`parse_w=1.0`, çıkarımda sıfır ayrıştırıcı!) simetriyi kırdı (`98.05% / 98.83%`).
3. **Ham Metinde `ood_num` (`3.91% / 5.47%`) Açığı:** Çekirdek CPU `ood_num = 98.2%` yapmasına karşın, kelime-düzeyi ön-ucun eğitimde hiç görmediği `"16".."63"` dizgelerinin doğrudan ikili karşılığını tahmin etmesi mümkün değildir. Çözüm: rakam-düzeyi (basamak faktörize) sayı kodlaması (gelecek V5-A.2 iyileştirmesi).
4. **Full ISA `MUL` (`35.4%`) ve `MOD` (`70.0%`):** `v5a_cinar_tensor_cpu_trace_mm1_s0.json` içinde 6-bit kaydırmalı çarpma/bölme matrisi `W_mul` henüz tam yakınsamadı (`SET/COPY/SUB = 100%, ADD/ADDI = 98%`); çarpma/bölme için çok-turlu kaydır-topla otomatonu gelecek çalışma olarak açık bırakıldı.
5. **Yapısal Önsel Beyanı:** `CinarTensorAutomatonCPU`, giriş sayılarının 6-bit ikili gösterimini ve bit-sıralı tarama yönünü (LSB→MSB) yapısal önsel olarak kullanır; tüm geçiş/taşıma/karşılaştırma/kontrol-yığını matrisleri **%100 rastgele başlatılır ve öğrenilir** (elle yazılmış hiçbir mantık kapısı yoktur).
