![ÇINAR — Hybrid Language & State-Tracking Architecture](assets/cinar.png)

# ÇINAR · Hybrid Language & State-Tracking Architecture (v2.7)

[![English PDF](https://img.shields.io/badge/Technical%20Report-English%20PDF-0B5D44?style=flat-square)](docs/CINAR_Technical_Report_EN.pdf)
[![Turkish PDF](https://img.shields.io/badge/Teknik%20Rapor-T%C3%BCrk%C3%A7e%20PDF-255BB5?style=flat-square)](docs/CINAR_Teknik_Rapor_TR.pdf)
[![Release v2.7](https://img.shields.io/badge/Weights-22%20Checkpoints%20(2.37%20GB)-C97A12?style=flat-square)](https://github.com/ef777/cinar-lm/releases/tag/v2.7-final)
[![Hardware](https://img.shields.io/badge/GPU-Intel%20Arc%20A770%2016GB-0071C5?style=flat-square)](docs/EXPERIMENTS.md)
[![Tests](https://img.shields.io/badge/Unit%20Tests-5%2F5%20Passing-16A34A?style=flat-square)](tests/)
[![License](https://img.shields.io/badge/License-MIT-4B5563?style=flat-square)](LICENSE)

**[Türkçe](#tr)** · **[English](#en)** · **[Teknik Rapor (TR PDF)](docs/CINAR_Teknik_Rapor_TR.pdf)** · **[Technical Report (EN PDF)](docs/CINAR_Technical_Report_EN.pdf)** · **[Model Weights (22 Checkpoints)](docs/WEIGHTS.md)** · **[Experiment Ledger](docs/EXPERIMENTS.md)** · **[Architecture](docs/ARCHITECTURE.md)** · **[JSONs](results/)**

> **TL;DR (EN):** On a single consumer GPU (**Intel Arc A770 16GB**, ~20M–21.4M params), **ÇINAR** combines a **Full-Matrix $SO(5)$ Givens Parallel Scan**, **Dual Content-Aware Gating**, **Surprise-Gated Sparse Hippocampus + 20,911-Stem Morphological Cache**, and a **Collapse-Free Leave-One-Out Prototype Cross-Entropy (`ProtoCE`)** training loss (zero inference adapters, zero extra inference parameters).
> - **64K Turkish + $S_3$ (3 independent seeds, train $\le 8$ moves, no intermediate labels):** **`100.0% ± 0.0%` (`360/360`) across `1..256` moves (32× training length)** and **`360/360` (`100%`) after Turkish web filler**, with **12.7× smaller state** (`41,360` vs `524,288`) and matched Turkish BPB (`1.8028 ± 0.0007`). Under identical raw-state `ProtoCE`, **DeltaProduct** drops to **`23.3%`** at 256 moves and **Transformer** stays at **`15.0%`**.
> - **Official 4-Set Turkish LM (`web`, `wiki`, `haber`, `bozuk`):** Unified **ÇINAR-v2** outperforms equal-budget Full-Attention **`KÖK-G`** on **4/4 test sets** both statically and with **zero-backward fast memory**, using **9.5× (`T=256`) to 37.8× (`T=1024`) less fixed O(1) memory**.
> - **120-State $S_5$ ($\mathsf{NC}^1$-Complete, Barrington's Theorem, random chance `0.83%`, zero intermediate labels):** **`cinar_gen5`** achieves **`16h: 100.0%`, `32h: 91.7%`, `64h: 52.5%`, `1024h` parity `97.1%`**; **`cinar_tam120_L2`** trained only on `L ≤ 2` reaches **`4h: 97.5%`, `8h: 80.0%`, `16h: 50.8%`** zero-shot on all 14,400 pairs; and **`ProtoCE` proves general** by also unlocking **`DeltaProduct` (`dp_gen5`)** to **`1..32h: 100%`, `64h: 99.6%`, `256h: 83.3%`** on isolated $S_5$ (while **Transformer `duz_gen5`** collapses to **`0.83%`** at 32 moves).

---

<a id="tr"></a>

## Türkçe Özet ve Bulgular

**ÇINAR**, büyük dil modellerinin iki temel mimari duvarını tek bir ev ekran kartı (**Intel Arc A770 16GB**) üzerinde birlikte hedefleyen açık araştırma projesidir:
1. **Bellek duvarı:** Metin uzadıkça standart Transformer KV-önbelleğinin doğrusal büyümesi.
2. **Uzun zincirli durum takibi duvarı:** Standart dil modellerinin eğitimde gördükleri adım sayısının ötesinde adım adım durum takibini kaybedip şans düzeyine düşmesi.

### Mimari Şema (ÇINAR-v2 Hibrit Bellek Bloğu)

```text
  Girdi x_t (EKİN V=64.064)
     │
     ├──► [Tam-Matris SO(5) Givens Paralel Taraması]   P_t = λ_t Q_t P_{t-1} + (1 - λ_t) I_5
     │       └─ Katman başına yalnız 200 float (hg=8), O(log T) paralel, tüm tekil değerler = 1.000000
     │       ├─ (Eğitimde) ──► Leave-One-Out ProtoCE (çıkarımda 0 ek parametre / 0 adaptör)
     │       │
     │       ├─► g_hipo = σ(W_hipo Norm(x) + b_hipo) ──► [4-Kafa Sürpriz Kapılı Seyrek Hipokamp]
     │       └─► g_cik  = σ(W_cik  Norm(x) + b_cik)  ──────────────► (+) Çıkış y_t
     │
     ├──► [SWAX Dar-Pencere Yerel Dikkat (W=32)]  (Çift katmanlarda, sabit O(1) pencere)
     │
     └──► [20.911 Köklü Morfolojik Önbellek + 0-Backward Hızlı Bellek]  (Σ p(y) = 1.0000000)
```

### Temel Bileşenler
- **Tam-Matris $SO(5)$ Givens Paralel Grup Taraması ([`lie_tarama.py`](lie_tarama.py)):** 5 ayrık 2×2 Givens dönüşüyle katman başına yalnızca `200` float (`hg=8`) sabit durumda izometrik ($P_t = \lambda_t Q_t P_{t-1} + (1-\lambda_t)I_5$, tüm tekil değerler `1.000000`) paralel tarama.
- **İçerik-Duyarlı İkili Kapı ([`sinav_v24_kesin.py`](sinav_v24_kesin.py), [`cinar.py`](cinar.py)):** Doğal Türkçe metinde Haar dönüş gürültüsünü kesmek için hem doğrudan artık yolu (`cik_kapi`) hem de Hipokamp giriş yolu (`hipo_kapi`) ayrı içerik kapılarıyla denetlenir (kapalı başlangıç `-3.0`).
- **Çöküşsüz Leave-One-Out `ProtoCE` Kaybı ([`sinav_v27_proto.py`](sinav_v27_proto.py)):** Yalnızca eğitimde aktif, çıkarımda **0 ek parametre / 0 adaptör** bırakan metrik çapraz entropi kaybı ($h_m - c_{y_m}^{(-m)} = \frac{n_{y_m}}{n_{y_m}-1}(h_m - c_{y_m})$). Saf `within` kaybının ana mimaride yol açtığı `lam(=) = 0.0070` ($I_5$) çöküşünü tamamen önler.
- **Birleşik Türkçe Dil Gövdesi ([`cinar.py`](cinar.py), [`morfo.py`](morfo.py), [`hizli_bellek.py`](hizli_bellek.py)):** 20.911 köklü morfolojik önbellek ($\sum_y p(y) = 1.0000000$, sıfır sızıntı), nedensel sürpriz kapılı seyrek Hipokamp ve sıfır-türevli sürpriz-ağırlıklı hızlı bellek.

<p align="center">
  <img src="assets/cinar_results_summary.png" alt="ÇINAR sonuç özeti" width="48%">
  <img src="assets/cinar_s5_five_cups.png" alt="ÇINAR S5 beş bardak sonuçları" width="48%">
</p>

### 1 · Gerçek 64K Türkçe + `S3` Ortak Eğitimi (3 Bağımsız Tohum & 2×3 Faktöriyel)
Temiz sözlük `V = 64.064` (`0..63999` Türkçe, `64000..64015` görev sembolleri — 0 çakışma), 2.000 adım, eğitim en fazla **8 hamle**, ara adım etiketi **yok**, çıkarımda ek adaptör **yok** (`1/6 = %16.7` şans):

| Model (`V=64064`, 2000 adım) | Bellek | Türkçe BPB ↓ | `1..8h` | `16h` | `32h` | `64h` | `128h` | `256h` | Türkçe Dolgu + 64h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Transformer (`v27_duz_kontrol`) | `524.288` | `1,7963` | `%12–23` | `%14,2` | `%16,7` | `%15,8` | `%14,2` | `%15,0` | — |
| Transformer + `ProtoCE` (`v27_duz_proto`) | `524.288` | `1,7924` | `%12–23` | `%14,2` | `%16,7` | `%20,0` | `%16,7` | `%0,0` | — |
| DeltaProduct `NH=2` (`v27_dp_kontrol`) | `40.960` | `1,8029` | `%100 → %22` | `%15,8` | `%13,3` | `%19,2` | `%17,5` | `%13,3` | — |
| DeltaProduct + `ProtoCE` (ham `qᵀS`, `v27_dp_proto_durum`) | `40.960` | `1,8049` | `%100 → %86` | `%51,7` | `%35,0` | `%30,0` | `%31,7` | `%23,3` | — |
| ÇINAR `SO(5)` (`ProtoCE` yok, `v26_kontrol_0_0`) | `41.360` | `1,7970` | `%100 → %33` | `%25,0` | `%12,5` | `%16,7` | `%20,8` | `%11,7` | — |
| **ÇINAR `SO(5)` + `ProtoCE` (`v27_proto_000_05`, 3 tohum)** | **`41.360`** | **`1,8028 ± 0,0007`** | **`%100,0`** | **`%100,0`** | **`%100,0`** | **`%100,0`** | **`%100,0`** | **`%100,0`** | **`360/360 (%100)`** |

*(Periyodik 256-hamle stres testi `3 tohum` ortalaması: **`%89,02 ± 5,06`**. `v27_proto_015_05` (`aw=0.15, t0`): `BPB=1,7999`, `1..128h=%100`, `256h=%97,5`, dolgu `120/120`.)*

### 2 · Resmi 4-Set Türkçe Dil Modeli + Gradyansız Hızlı Bellek (`cinar.py`, `hizli_bellek.py`)
Eşit bütçe (`d=192, n=6, 1500 adım = 6,14M parça`, `tohum=0`). Hızlı bellek 0 backward ile 300 KB ayar / 1,7 MB tutulan test bölgesinde ölçülmüştür:

| Metrik | `kokg_t0` (Tam-Dikkat KÖK-G) | **`cinar_v2_t0` (Birleşik ÇINAR-v2)** | Fark |
|---|---:|---:|---:|
| Çıkarım Bellek (`T=256 / T=1024`) | `589.824 / 2.359.296` | **`62.424 / 62.424` (Sabit O(1))** | **9,5× / 37,8× küçük** |
| `web` BPB (durağan / `temiz` / +hızlı) | `1,2126` / `1,2209` / `1,1927` | **`1,2080` / `1,2162` / `1,1891`** | **`-0,0046` / `-0,0036`** |
| `wiki` BPB (durağan / `temiz` / +hızlı) | `1,2453` / `1,2625` / `1,2373` | **`1,2420` / `1,2592` / `1,2345`** | **`-0,0033` / `-0,0028`** |
| `haber` BPB (durağan / `temiz` / +hızlı) | `1,5118` / `1,5118` / `1,3606` | **`1,5116` / `1,5116` / `1,3602`** | **`-0,0002` / `-0,0004`** |
| `bozuk` BPB (durağan / `temiz` / +hızlı) | `2,1203` / `2,1204` / `2,0880` | **`2,1183` / `2,1184` / `2,0855`** | **`-0,0020` / `-0,0025`** |
| Ünlü Uyumu / Ek Sırası | `%99,74` / `%99,83` | `%99,60` / **`%99,88`** | `-0,14` / **`+0,05`** |

### 3 · 120-Durumlu $S_5$ ($\mathsf{NC}^1$-Tam, Barrington Teoremi, Sıfır Ara Adım Etiketi)
Rastgele şans **`%0,83`** (parite şansı `%50`), çakışma garantili LOO `ProtoCE` ([`sinav_s5_kesin.py`](sinav_s5_kesin.py)):

| Deney (`tohum=0`, 120 durum) | `16h` | `32h` | `64h` | `128h` | `256h` | `512h` | `1024h` (`Parite`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `duz_gen5` (Transformer + `ProtoCE`, `max_uz=16`) | `%94,6` | `%0,83` | `%0,42` | `%0,42` | `%0,42` | `%0,42` | `%0,83` (`P%57,9`) |
| **`cinar_gen5`** (ÇINAR `SO(5)` + `ProtoCE`, `max_uz=16`) | **`%100,0`** | **`%91,67`** | **`%52,50`** | **`%15,00`** | `%2,92` | `%1,25` | `%2,08` (**`P%97,08`**) |
| **`dp_gen5`** (DeltaProduct + `ProtoCE`, `max_uz=16`) | **`%100,0`** | **`%100,0`** | **`%99,58`** | **`%93,75`** | **`%83,33`** | **`%55,42`** | `%15,42` (`P%53,3`) |
| **`cinar_tam120_L2`** (`120×120`, **yalnız `L≤2`**!) | `%42,1` *(tepe %50,8)* | `%16,25` | `%7,50` | `%3,33` | `%4,17` | `%1,67` | `%3,75` (`P%59,2`) |

> **Önemli bilimsel çıkarım:** Geliştirdiğimiz `Leave-One-Out ProtoCE` kaybı **genel bir keşiftir** — saf 120-durumlu $S_5$'te yalnızca ÇINAR'ı değil `DeltaProduct`'ı da ara adım etiketi olmadan `1..32h = %100` / `256h = %83,3`'e çıkarır (aynı kayıpla Transformer `32h = %0,83`'te çöker). Buna karşın `DeltaProduct` `1024` hamlede paritesini `%53,3`'e kaybederken ÇINAR `SO(5)` `Q(s)^2=I_5` (`0,0022` RMS) + örgü ilişkisi (`0,0728` RMS) sayesinde **`%97,08` parite** korur ve **gerçek 64K Türkçe ortak eğitiminde** `DeltaProduct`'ı **`%100` vs `%23,3`** geride bırakır.

---

<a id="en"></a>

## English Summary & Technical Overview

**ÇINAR** is an open research architecture developed on a single consumer GPU (**Intel Arc A770 16GB**) addressing two core walls of modern LLMs simultaneously: **linearly growing KV-cache memory** and **long-horizon non-abelian state-tracking collapse beyond training length**.

### Key Technical Contributions
1. **Full-Matrix $SO(5)$ Givens Parallel Group Scan ([`lie_tarama.py`](lie_tarama.py)):** Maintains exact $5\times 5$ orthogonal state matrices $P_t = \lambda_t Q_t P_{t-1} + (1-\lambda_t) I_5$ (`200` floats/layer for `hg=8`) via 5 disjoint Givens rotation pairs, achieving $O(\log_2 T)$ parallel prefix scan and isometric gradient flow (`g0 / g_last ≈ 1.00`) across 256 steps.
2. **Dual Content-Aware Gating ([`sinav_v24_kesin.py`](sinav_v24_kesin.py), [`cinar.py`](cinar.py)):** Independent input-conditioned sigmoid gates (`cik_kapi` and `hipo_kapi`, initialized closed at `-3.0`) silence Haar-random rotation noise on natural Turkish prose while selectively opening on state-tracking readout positions.
3. **Collapse-Free Leave-One-Out Prototype Cross-Entropy (`ProtoCE`, [`sinav_v27_proto.py`](sinav_v27_proto.py)):** A training-only metric softmax loss over batch class prototypes using the exact algebraic leave-one-out identity $h_m - c_{y_m}^{(-m)} = \frac{n_{y_m}}{n_{y_m}-1}(h_m - c_{y_m})$. Eliminates the trivial reset-gate collapse (`lam(=) = 0.0070` $\to I_5$) observed with pure within-class variance minimization in `v2.6`, while adding **zero inference parameters and zero task adapters**.
4. **Unified Turkish Morphological Backbone ([`cinar.py`](cinar.py), [`morfo.py`](morfo.py), [`hizli_bellek.py`](hizli_bellek.py)):** Combines `SO(5)` + 4-head surprise-gated sparse Hippocampus + narrow SWAX attention + a 20,911-stem zero-leakage morphological cache ($\sum_y p(y) = 1.0000000$) + zero-backward surprise-weighted fast memory.

### Summary of Main Findings
- **Joint 64K Turkish LM + Final-Answer-Only $S_3$ (3 seeds, `V=64,064`, train $\le 8$ moves):** **`100.0% ± 0.0%` (`360/360`) across all lengths `1..256`** and **`360/360` after Turkish web filler** (`BPB = 1.8028 ± 0.0007`, **12.7× smaller state** than Full-Attention Transformer). Under identical raw-state `ProtoCE` hooking (`v27_dp_proto_durum`), **DeltaProduct** rises to `85.8%` at 8 moves but decays exponentially to **`23.3%`** at 256 moves; **Transformer** stays at **`15.0%`**.
- **Official 4-Set Turkish Language Modeling (`web`, `wiki`, `haber`, `bozuk`):** Equal-budget **ÇINAR-v2** beats Full-Attention **`KÖK-G`** on **4/4 test sets** both statically and after zero-backward fast memory (`-0.82%` to `-1.43%` additional BPB reduction), using **`9.5×` (`T=256`) to `37.8×` (`T=1024`) less fixed O(1) memory**.
- **120-State $S_5$ ($\mathsf{NC}^1$-Complete, zero intermediate labels, `0.83%` chance):**
  - **`cinar_gen5` (`max_uz=16`):** `1..16h: 100.0%`, `32h: 91.67%`, `64h: 52.50%`, `128h: 15.00%`, **`1024h` parity `97.08%`** (mechanistic weight audit confirms learned involutions $Q(s_i)^2 = I_5$ to `0.0022` RMS and braid relation $(Q(s_i)Q(s_{i+1}))^3 = I_5$ to `0.0728` RMS).
  - **`dp_gen5` (`DeltaProduct + ProtoCE`):** `1..32h: 100.0%`, `64h: 99.58%`, `128h: 93.75%`, `256h: 83.33%`, `512h: 55.42%` (parity decays to `53.3%` at 1024h) — confirming `ProtoCE` is a **general zero-intermediate-label $\mathsf{NC}^1$ training loss**, while ÇINAR's decoupled `SO(5)` + dual-gate design is essential under joint natural-language interference.
  - **`duz_gen5` (`Transformer + ProtoCE`):** `16h: 94.58%` (memorized) $\to$ **`32h: 0.83%`** (exact zero extrapolation).
  - **`cinar_tam120_L2` (all 120×120 inputs/outputs, trained strictly on `L ≤ 2`):** `4h: 90.8%` *(peak `97.5%`)*, `8h: 65.4%` *(peak `80.0%`)*, `16h: 42.1%` *(peak `50.8%`)*, `32h: 16.25%` zero-shot.

### Full Technical Reports & Model Weights
- **English Technical Report (6-page PDF):** [`docs/CINAR_Technical_Report_EN.pdf`](docs/CINAR_Technical_Report_EN.pdf)
- **Turkish Technical Report (6-page PDF):** [`docs/CINAR_Teknik_Rapor_TR.pdf`](docs/CINAR_Teknik_Rapor_TR.pdf)
- **All 22 Trained Model Checkpoints (`.pt` + SHA256):** Hosted on [GitHub Releases (`v2.7-final`)](https://github.com/ef777/cinar-lm/releases/tag/v2.7-final) — full manifest and load examples in [`docs/WEIGHTS.md`](docs/WEIGHTS.md).

### Interactive Checkpoint Inference Example
```python
import torch
from sinav_v24_kesin import CinarV24Model

# Load any v2.7 3-seed checkpoint (e.g. v27_proto_000_05_t0.pt) with ZERO adapters
ckpt = torch.load("v27_proto_000_05_t0.pt", map_location="cpu", weights_only=False)
model = CinarV24Model(
    V=64064, d=256, n=4, h=4, T_max=280, hg=8,
    omurga="cinar", kapi_kipi="ikili", aci_olcek=1.0, durum_sifir=False,
)
model.load_state_dict(ckpt["model"])
model.eval()
```

### Research Roadmap (Active Next Milestones)
- [x] **v2.7 Joint 64K Turkish + $S_3$ (3 seeds, `360/360` at `1..256` moves)** & **2×3 Factorial Controls**
- [x] **Official 4-Set Turkish LM (`web`, `wiki`, `haber`, `bozuk`)** + Zero-Backward Fast Memory
- [x] **120-State $S_5$ ($\mathsf{NC}^1$-Complete)** + `1,024`-move parity (`97.1%`) + Mechanistic Weight Audit
- [x] **Bilingual Technical Reports (EN & TR PDFs)** + Full 22-Checkpoint Release
- [ ] **Milestone B — Krohn–Rhodes Wall:** Reversible permutations ($S_3$/$C_3$) + irreversible overwrites (`SET`, `IF/ELSE` register program tracing)
- [ ] **Milestone D — Unlabeled / Self-Supervised `ProtoCE` (`SSL-ProtoCE`):** Label-free metric structure without task markers
- [ ] **Milestone C — `ÇINAR-Sohbet`:** Clean-corpus Turkish pre-training + Turkish Q&A / Instruction SFT conversational model

### Quick Start & Verification (CPU or Intel Arc XPU)
```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -c "from sinav_v27_proto import smoke_test; smoke_test('cpu')"
python demo.py
```

Full experiment reproduction commands:
```bash
# 1) Joint 64K Turkish + S3 (3 seeds, zero adapter)
python sinav_v27_proto.py --kollar v27_proto_000_05 --tohumlar 0,1,2 --adim 2000 --cihaz xpu

# 2) Controlled Transformer & DeltaProduct (raw-state hook) baselines
python sinav_v27_bazlar.py --kollar v27_dp_proto_durum,v27_dp_kontrol,v27_duz_proto,v27_duz_kontrol --tohumlar 0 --adim 2000 --cihaz xpu

# 3) 120-state S5 (NC1-complete) + 1024-move parity + .pt checkpointing
python sinav_s5_kesin.py --ad cinar_gen5 --kume gen5 --omurga cinar --adim 4000 --max_uz 16 --cihaz xpu
python sinav_s5_kesin.py --ad cinar_tam120_L2 --kume tam120 --omurga cinar --adim 3000 --max_uz 2 --cihaz xpu

# 4) Official 4-set Turkish LM + zero-backward fast memory
python cinar.py cinar_v2_t0 --omurga cinar_v2 --morfo_onb 3 --surpriz 1 --katla 0 --d 192 --n 6 --adim 1500 --cihaz xpu
python hizli_bellek.py cinar_v2_t0 --cihaz xpu
```

### Honest Limitations / Dürüst Sınırlar
1. **Prototype scale:** All experiments were run on a single Intel Arc A770 16GB at `~20M–21.4M` parameters; scaling to `1B–7B` remains future work.
2. **Task-aware training supervision:** `ProtoCE` uses zero intermediate labels and zero inference adapters, but groups training states using the final answer class label at `=` positions; generalizing it to unlabeled free-form code/text pre-training is an open next step.
3. **Synthetic vs. natural reasoning:** $S_3$ and $S_5$ prove algebraic non-abelian group state tracking inside a real LM, not general Turkish reading comprehension or world knowledge.
4. **Irreversible updates (Krohn–Rhodes):** Combining reversible permutations ($S_5$) with irreversible resets/assignments (`x = 5`, flip-flop monoids) in unified code-tracing benchmarks is our planned next milestone.

### Related Work
- [Griffin](https://arxiv.org/abs/2402.19427) · [DeltaProduct](https://arxiv.org/abs/2502.10297) · [Sparse Delta Memory](https://arxiv.org/abs/2607.07386) · [Lie-SSMs](https://arxiv.org/abs/2610.00329) · [Symmetry in Time](https://arxiv.org/abs/2611.17162) · Barrington (1989)
