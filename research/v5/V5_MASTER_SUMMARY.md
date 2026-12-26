# ÇINAR V5 — Ana Araştırma Özeti ve Bilimsel Karne (`V5_MASTER_SUMMARY.md`)

**Tarih:** 2026-12-24  
**Dal:** `research/v5` (`research/v4 @ 27fc736` üzerinden dallandırıldı; `main` ve `research/v4` dokunulmadı!)  
**Donanım:** Intel Arc A770 16 GB XPU (`xpu`, `bf16` / `fp32`) + küçük V5-A çekirdek pilotları (CPU, açıkça işaretli)  
**Birim Testleri:** `tests/test_v5*.py` — **`14/14` PASS** (`2.76s`)  
**Salt Okunur Koruma:** `E:\cinar_cikti\` içindeki tüm V2.7/V3.0/V3.1/V3.2/V4 ağırlıkları dokunulmadan korundu; tüm V5 ağırlıkları yalnızca `E:\cinar_cikti\v5\` dizinine kaydedildi.

---

## 1. Aşama Bazlı Dürüst Karne (`PASS / PARTIAL / FAIL / NOT RUN`)

| Aşama | Hedef | Durum | Temel Ampirik Kanıt (Ham JSON + Doğrulama) | Rapor |
|---|---|---|---|---|
| **Bölüm 1 — V4 Kapanışı** | V4 OOD, regresyonlar, `nl_graph` kısayol denetimi, `S7 4096` uzlaştırması | **`PASS`** | Tüm V4 ağırlık hash'leri doğrulandı; `S7 4096h = %8.59` uzlaştırıldı; 22M `nl_graph` düzeltildi (`%53` şans düzeyi). | [V4_FINAL.md](V4_FINAL.md) |
| **Bölüm 8 — Gerçek $O(1)$ Akış & Bellek** | `L = 256..65,536` `batch=1, bf16` akış, `≤ 1.25×` V4 durum, sabit `≤ 500 KB` | **`PASS`** | `cinar_v5_160m` (`bf16`, A770): `L=1K→65,536` **düz `340.5 MB` VRAM (+0.0 MB!)**, `941 tok/s` prefill, `6.24 tok/s` decode; `L=256` durum `2,957.7 KB` (`0.999×` V4), sabit çekirdek `400.4 KB` (`≤ 500 KB`). | [MEMORY_BUDGET.md](MEMORY_BUDGET.md), [v5f_lm/REPORT.md](v5f_lm/REPORT.md) |
| **V5-A — Neural Execution** | Harici Python/kural olmadan öğrenilebilir işlemci (`IID≥95, L64≥85, L256≥70`) + Ham Python/Türkçe | **`PASS`** | `CinarTensorAutomatonCPU` (`2,813`p, `320 B`!): `sup=final` (SIFIR ara-iz) **`IID %98.83, L64 %85.55, L256 %77.34, R16 %97.46, R32 %100.0`**; 3-tohum ort. `IID %98.18, NUM %98.18, CMB %67.45` (`mm=0` ISA; eşit-ISA Transformer kontrolü NOT RUN — eşit `mm=1` kıyası: `cinar_tensor_cpu` `CMB %48.8` vs Transformer `%0.8`); `0..63×0..63` `ADD/SUB/ADDI %100.00` (`4,096/4,096`); **A770 XPU Ham Python/Türkçe `CinarNeuralExecLM` (`291K`p): `%98.05 / %98.83` IID, `%88.67 / %87.89` L32, `%80.86 / %79.30` iç içe OOD** vs `transformer_raw` (`549K`p) `%15.6 / %14.5`! *(Açık sınırlar: ham metin `ood_num %4-5`, `MUL %35.4`.)* | [v5a_execution/REPORT.md](v5a_execution/REPORT.md) |
| **V5-B — Bileşimsel Yönlendirme** | Görev-ID'siz 3–16 operatör bileşimi, gerçek top-1 seyrek dağıtım, `C4 ≥ 80%` | **`PARTIAL`** | Görev-ID'siz `%100` `XFLOW` keşfi + nedensel uzman ablasyonu (`-12.5` puan) + gerçek seyrek duvar saati hızlanması (`1.21×`, `716 vs 870 ms`) + Transformer üstünlüğü (`C4 %32.42 vs %29.88`, `Sing32 %59.4 vs %17.4`, `384×` az bellek). **Ancak `C4 ≥ 80%` kapısı 3 yinelemede de aşılamadı** (denetimsiz simetri kilidi). | [v5b_routing/REPORT.md](v5b_routing/REPORT.md) |
| **V5-C — Adaptif Gizli Düşünme & Durma** | `k > 1` ile `≥ +10` puan zor OOD kazanımı + oracle'sız adaptif erken durma + `k=64` aşırı düşünme kontrolü | **`PASS`** | **`shortest_path` (3 bağımsız tohum, A770 XPU, `95K`p vs `326K`p kontrol):** `ood_d12_16` `k=1 %0.0` → **`k=16 %99.61 ± 0.55` (`+99.61` puan!)**, `fp_halt %96.09 @ 16.66`; `s1` & `s2` `ACT` **tam bilgi-kuramsal optimal durma (`%100.0 @ 1.51 / 7.97 / 13.54` vs gerçek ort. `1.50 / 8.00 / 13.50`!)**; `s0` `overthinking = 0.00` (`k=64: %100.0`). `constraint_prop`: `ACT %70.7 @ 6.07` (`+27.2` vs `k1`, `+16.6` vs `3.4×` büyük kontrol!). | [v5c_adaptive/REPORT.md](v5c_adaptive/REPORT.md) |
| **V5-D — Matematik & Semantic ProtoCE** | Doğrusal denklem + polinom eşdeğerliği OOD | **`PARTIAL`** | Semantic ProtoCE `linear_eq` `ood_sym`'de `+7.03` puan kazandırdı (`%41.6 vs %34.6`); `poly_equiv`'de `768 B` sabit-durumlu ÇINAR tüm rejimlerde `106×` büyük bellekli Transformer'ı geçti (`%63.5/%66.0/%54.9/%54.1` vs `%58.4/%60.4/%51.4/%50.0`). Ancak tüm sürekli karakter kodlayıcılar `ood_coeff`'te (`%3–8`) tıkandı. | [v5d_math/REPORT.md](v5d_math/REPORT.md) |
| **V5-E — Fizik & Korunumlu Dinamikler** | $S^1$-sarkaç, iki-cisim Kepler, 3B katı cisim $SO(3)$ (500-adım float64 oracle) | **`PASS`** | Her 3 sistemde ezici korunum: $S^1$-sarkaç OOD MSE `2.0×` iyi (`5.96 vs 11.89`); Kepler IID $\Delta E$ `5,800×` iyi, $\Delta L_z = 0.000000$ (OOD `1e-6`, MLP'den `82M×` iyi!); 3B $SO(3)$ Lie-Poisson IID MSE `5.7×` iyi, OOD $\Delta T$ `10.9×` iyi, $\Delta\|\mathbf{L}\| = 0.000000$! *(LM içine henüz entegre edilmedi — bağımsız çekirdek pilotu.)* | [v5e_physics/REPORT.md](v5e_physics/REPORT.md) |
| **V5-F — 22M → 160M Tek Dil Modeli** | 22M ablasyon, 160M cerrahi aşılama, BPB `≤+2%`, V3.2 geri kazanımı, `k_think`, `code_exec` | **`PARTIAL`** | **22M (`A770`):** `cinar_v5_exec` V4'ü 4/4 metrikte geçti (`BPB 2.0513`, `NL_OOD 26.67%` [+8.0 vs Transformer!], `exec IID 37.5%`). **161.3M (`cinar_160m_v5.pt`):** BPB **`1.6034`** (`+0.006%`, **PASS**), `NL_OOD` **`32.00%`** (**yeni rekor!**, V4-Code `23.3%`'ten `+8.7` puan), **V4 `k=1` platosu KIRILDI (`k0 1.11 → k1 28.89 → k2 32.22 → k4 34.44%`!)**, V3.2 `5N-4h` **`79.17%`** (`+20.8` vs V4-SFT, **PASS**), bellek `0.999×` V4 (**PASS**). **Açık kalan hedef:** 160M LM içinde `code_exec` OOD `%4.17` (`parse_w=0` simetri kilidi nedeniyle — V5-A `CinarTensorAutomatonCPU` + eğitim-içi hizalama birleşimi V5.2 için net yol haritası!). | [v5f_lm/REPORT.md](v5f_lm/REPORT.md) |
| **Bölüm 10 — 300M/500M/1B Ölçekleme** | 160M tüm kapılar geçildikten sonra büyük ölçekleme | **`NOT RUN`** | Sözleşme gereği 160M `code_exec` OOD kapısı geçilmeden 300M+ ölçeklemeye kasıtlı olarak geçilmedi! | — |

> **Düzeltme notu (2026-12-26, V5.2 P9):** Bölüm 8 bellek iddiası geçerli; ancak V5-F akış motoru hafıza/monoid/yığın durumlarını parçalar arasında taşımadığı için tam geçişe eşdeğer DEĞİLDİ (C=1 üretim BPB +0,041). Kesin motor: `research/v5_2/p9_stream/exact_stream.py` (|Δlogit| ≤ 3,7e-5). Ayrıntı `research/v5/v5f_lm/REPORT.md` §1 notu.


---

## 2. Özgün Katkılar ve Literatür Konumlandırması (Sınırlandırılmış İddialar)

- **Sinirsel Yürütme (NPI / NTM / DNC / Neural GPU / Tracr ile İlişki):** Klasik Neural Turing Machines ve DNC büyük yumuşak dikkat belleği ($O(N \cdot d)$) kullanıp uzun dizilerde bulanıklaşırken, V5-A'daki `CinarTensorAutomatonCPU` her 1-bit aritmetik/karşılaştırma/kontrol geçişini $\Delta^2 \otimes \Delta^2 \otimes \Delta^{|Q|}$ simpleks tensör çarpımı olarak öğrenir (`2,813` parametre, `320 B` durum) ve **sıfır ara-izle dahi** $16\times$ uzunluğa (`L256`) ve $8\times$ yazmaç sayısına (`R32 %100`) geneller. Yapısal önsel (6-bit ikili girdi + LSB→MSB tarama yönü) açıkça belgelenmiştir; sınırsız tam sayı iddia edilmez ($\mathbb{Z}_{64}$ taşma tanımı açıktır).
- **Adaptif Tekrarlı Muhakeme (Graves ACT / Universal Transformers / Deep Equilibrium Models ile İlişki):** V5-C, girdi-çapalı büzüşmeli operatör + ayrıştırılmış yakınsama doğrulayıcısı ile hem öğrenilmiş ACT'de tam çap-oransal durma (`1.51 / 7.97 / 13.54`) hem de sıfır-parametreli Sabit-Nokta durmada dağıtım kaymasına karşı bağışıklık (`%96.1` 3-tohum) gösterdi; ayrıca 160M dil modelinde rastgele-$k$ eğitimi V4'ün `k=1` platosunu kırdı (`28.89% → 34.44%`).
- **Simplektik & Lie-Poisson Fizik (SympNet / HNN ile İlişki):** V5-E, V4'ün düz sarkaç pilotunu $S^1$-periyodik Fourier tabanı, $SO(2)$-merkezi Kepler ve $SO(3)$ Cayley Lie-Poisson entegratörlerine genişleterek 500 adımda makine hassasiyetinde Casimir/açısal momentum korunumu sağladı.
- **Düşük Bellekli Hibrit Dil Modelleri (Mamba / RWKV / Griffin / DeltaNet ile İlişki):** ÇINAR V5-161.3M, Anchored HP-SO(6) + Hippocampus + SWA halka-tamponu (`W=64`) + MonoidSlot + SoftStack + V5NeuralExec + AdaptiveLatentRefiner bileşenlerini **tek `2.96 MB` sabit/sınırlı durumda** birleştirir ve tüketici Intel Arc A770 16 GB kartında **`L = 65,536` tokena kadar düz `340.5 MB` VRAM** ile gerçek otoregresif akış yapar.

---

## 3. Ağırlıklar, Hash ve Yeniden Üretim Komutları

- **Yeni V5 160M Ağırlığı:** `E:\cinar_cikti\v5\cinar_160m_v5.pt`
  - `SHA-256`: `006c9d0384b45fcb4e1a44bf00ff61359883496f6499f22983348df55e690938`
- **V5-A Öğrenilmiş CPU Çekirdekleri:** `E:\cinar_cikti\v5\v5a_execution\v5a_cinar_tensor_cpu_core_*.pt`
- **Tüm Birim Testlerini Çalıştırma (`14/14` PASS):**
  ```powershell
  python -m unittest discover -s tests -p "test_v5*.py" -v
  ```
- **Ana Yeniden Üretim Komutları (Intel Arc A770 XPU):**
  ```powershell
  # Bölüm 8 Gerçek O(1) Akış (L=256..65536)
  python research/v5/v5f_lm/streaming_bench.py
  # V5-A Neural Execution (3-tohum + Ham Python/Türkçe)
  python research/v5/v5a_execution/train_pilot.py --model cinar_tensor_cpu_core --sup_mode final --include_mul_mod 0 --steps 2400 --lr 1.5e-2 --wd 0.0 --seed 0 --device cpu
  python research/v5/v5a_execution/multiformat_exec.py --model cinar_exec_lm --init_cpu E:\cinar_cikti\v5\v5a_execution\v5a_cinar_tensor_cpu_core_final_mm0_s0.pt --parse_w 1.0 --steps 1200 --device xpu
  # V5-C Adaptif Gizli Düşünme & Durma (3-tohum)
  python research/v5/v5c_adaptive/train_v5c.py --task shortest_path --model cinar_adaptive --steps 1500 --seed 1 --device xpu
  # V5-E Fizik (500-adım korunum)
  python research/v5/v5e_physics/physics_pilot.py --system rigid_so3 --model cinar_geo_sympnet --steps 1200 --device xpu
  # V5-F 160M Cerrahi Entegrasyon
  python research/v5/v5f_lm/train_v5f_160m.py --warmup_steps 150 --joint_steps 650 --device xpu
  ```

---

## 4. Bir Sonraki En Güçlü Hamle (V5.2 Yol Haritası)
Tek bir net, yüksek etkili hedef kalmıştır: **V5-A'nın `2,813` parametrelik `CinarTensorAutomatonCPU` + eğitim-içi `parse_w` satır hizalamasını doğrudan `161M CinarV5LM` içine bağlamak** (ve V5-B için kısa bir kontrastif uzman ısınması eklemek). Böylece V5-A'daki `%98` ham Python/Türkçe yürütme gücü, V5-C'deki `k`-ölçekleme ve Bölüm 8'deki `L=65K` düz `340.5 MB` bellek verimliliği tek 160M dil modelinde tam uçtan uca birleşecektir.
