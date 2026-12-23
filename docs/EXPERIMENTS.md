# Experiment Ledger / Deney Günlüğü (Complete v1 → v2.7 + $S_5$ + 4-Set Turkish LM)

[README](../README.md) · [English Technical Report (PDF)](CINAR_Technical_Report_EN.pdf) · [Weights Manifest](WEIGHTS.md) · [Full Turkish Log](DENEY_GUNLUGU_TR.md) · [JSON Records](../results/)

All experiments were run on a single **Intel Arc A770 16GB (XPU)** with strict causality checks (`0.00e+00` future leakage) and zero task-specific inference adapters.

---

## 1 · v1 Single-Task Algorithmic Benchmarks (`algoritmik_hepsi_t0.json`)

| Model | State ($S_3$ / MQAR) | $S_3$ ×16 | ×32 | ×64 | ×128 | MQAR kv16 | kv32 | kv64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Sparse Hippocampus (`hipo`) | 32,768 / 65,536 | 25.0% | 18.8% | 18.8% | 18.4% | 99.4% | 99.2% | **97.8%** |
| Dense DeltaProduct (`delta`, NH=2) | 32,768 / 65,536 | 99.6% | 84.0% | 35.9% | 18.4% | 99.6% | 97.2% | 73.4% |
| **ÇINAR v1 (`Korteks→Hipokamp`)** | **24,576 / 49,152 (−25%)** | **100.0%** | **100.0%** | **80.1%** | **32.0%** | **99.6%** | **99.0%** | **96.8%** |

---

## 2 · Mixed 64K Turkish LM + Final-Answer-Only $S_3$ Progression (v2.0 → v2.7)

### Historical 64,000-Vocab Runs (`v2.0–v2.2`)
| Run | Turkish BPB ↓ | 8h | 16h | 32h | 64h | 128h | 256h | JSON |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Full Attention (`duz`) | 1.7980 | 14.2 | 10.0 | 22.5 | 15.8 | 17.5 | 15.8 | [`lie_s5_lm_s3_t0.json`](../results/lie_s5_lm_s3_t0.json) |
| DeltaProduct Hybrid (`melez_dp`) | 1.8025 | 15.8 | 18.3 | 14.2 | 18.3 | 17.5 | 16.7 | [`lie_s5_lm_s3_t0.json`](../results/lie_s5_lm_s3_t0.json) |
| ÇINAR v2 (1-col $SO(5)$) | 1.9164 | 100.0 | 99.2 | 89.2 | 50.8 | 26.7 | 11.7 | [`lie_s5_lm_s3_t0.json`](../results/lie_s5_lm_s3_t0.json) |
| ÇINAR v2.1 (Full-Matrix $SO(5)$) | 1.9808 | 100.0 | 100.0 | 93.3 | 72.5 | 39.2 | 16.7 | [`lie_s5_v21_hizli_t0.json`](../results/lie_s5_v21_hizli_t0.json) |
| ÇINAR v2.2 (Single Gate + AdamW) | 1.8139 | 100.0 | 100.0 | 97.5 | 75.8 | 40.8 | 20.8 | [`v22_tekkapi_adamw_t0.json`](../results/v22_tekkapi_adamw_t0.json) |

### Clean `V = 64,064` Zero-Collision Dual-Gate & Collapse Diagnosis (`v2.4–v2.6`)
- **v2.4 Gating Sweep:** Dual gating reduced BPB monotonically (`1.8195 → 1.8130 → 1.7988 → 1.7962`, beating Full Attention `1.7980` with `12.7×` less state), but `S3` stayed at chance (`15.0%`) because `lam([BAS]) = 0.9673` never reset across problems.
- **v2.5 $\pi$-Angle Falsification:** [`acilar_v24.json`](../results/acilar_v24.json) showed 233/480 raw Givens angles already exceeded $|\pi|$ in failed `v2.4`, and `v25_ikilikapi_pi` degraded BPB (`2.0708` at step 1000) with chance `S3`.
- **v2.6 Pure Within-Class `FinalStateLoss` Collapse:** [`v26_tutarli_015_1_t0.json`](../results/v26_tutarli_015_1_t0.json) (`BPB 1.7993`, `1..5h 100%`, `16..256h 13–18%`) vs [`v26_cevap_015_0_t0.json`](../results/v26_cevap_015_0_t0.json) (`BPB 1.7998`, `6h 92.5%` vs `79.2%`). CPU diagnostic proved `b[0].lie` cheated pure `within` by driving `lam(=) = 0.0070` (`dist(h, I_5) = 0.0042`, `between = 0.000000`) while parallel `W=8` attention layers solved `1..5` moves.

### v2.7 Leave-One-Out `ProtoCE` — 3-Seed Verification & 2×3 Factorial Control (`V = 64,064`)

| Run | State | BPB ↓ | `1..8h` | `16h` | `32h` | `64h` | `128h` | `256h` | Periodic 256 | TR Filler + 64h | JSON |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v27_duz_kontrol` | 524,288 | 1.7963 | 12–23 | 14.2 | 16.7 | 15.8 | 14.2 | 15.0 | — | — | [`v27_duz_kontrol_t0.json`](../results/v27_duz_kontrol_t0.json) |
| `v27_duz_proto` | 524,288 | 1.7924 | 12–23 | 14.2 | 16.7 | 20.0 | 16.7 | 0.0 | — | — | [`v27_duz_proto_t0.json`](../results/v27_duz_proto_t0.json) |
| `v27_dp_kontrol` | 40,960 | 1.8029 | 100→22 | 15.8 | 13.3 | 19.2 | 17.5 | 13.3 | — | — | [`v27_dp_kontrol_t0.json`](../results/v27_dp_kontrol_t0.json) |
| `v27_dp_proto` (block) | 40,960 | 1.8040 | 100→16 | 16.7 | 19.2 | 17.5 | 15.0 | 10.8 | — | — | [`v27_dp_proto_t0.json`](../results/v27_dp_proto_t0.json) |
| `v27_dp_proto_durum` (`qᵀS`) | 40,960 | 1.8049 | 100→86 | 51.7 | 35.0 | 30.0 | 31.7 | 23.3 | — | — | [`v27_dp_proto_durum_t0.json`](../results/v27_dp_proto_durum_t0.json) |
| `v26_kontrol_0_0` (ÇINAR no ProtoCE) | 41,360 | 1.7970 | 100→33 | 25.0 | 12.5 | 16.7 | 20.8 | 11.7 | — | — | [`v26_kontrol_0_0_t0.json`](../results/v26_kontrol_0_0_t0.json) |
| `v27_proto_015_05` (`aw=0.15`, s0) | 41,360 | 1.7999 | **100** | **100** | **100** | **100** | **100** | 97.5 | 80.23 | **100** (120/120) | [`v27_proto_015_05_t0.json`](../results/v27_proto_015_05_t0.json) |
| **`v27_proto_000_05` (Seed 0)** | **41,360** | **1.8038** | **100** | **100** | **100** | **100** | **100** | **100** | **95.35** | **100** (120/120) | [`v27_proto_000_05_t0.json`](../results/v27_proto_000_05_t0.json) |
| **`v27_proto_000_05` (Seed 1)** | **41,360** | **1.8022** | **100** | **100** | **100** | **100** | **100** | **100** | **82.95** | **100** (120/120) | [`v27_proto_000_05_t1.json`](../results/v27_proto_000_05_t1.json) |
| **`v27_proto_000_05` (Seed 2)** | **41,360** | **1.8025** | **100** | **100** | **100** | **100** | **100** | **100** | **88.76** | **100** (120/120) | [`v27_proto_000_05_t2.json`](../results/v27_proto_000_05_t2.json) |

---

## 3 · Official 4-Set Turkish Language Model + Zero-Backward Fast Memory (`cinar_v2_t0` vs `kokg_t0`)

| Test Split (2 MB / 1.7 MB held-out) | `kokg_t0` Static | **`cinar_v2_t0` Static** | `kokg_t0` + Fast Mem | **`cinar_v2_t0` + Fast Mem** | JSON |
|---|---:|---:|---:|---:|---|
| `web` (`bpb` / `bpb_temiz`) | 1.2126 / 1.2209 | **1.2080 / 1.2162** | 1.1927 (−0.87%) | **1.1891** (−0.82%, `γ=0.75`) | [`cinar_v2_t0.json`](../results/cinar_v2_t0.json) |
| `wiki` (`bpb` / `bpb_temiz`) | 1.2453 / 1.2625 | **1.2420 / 1.2592** | 1.2373 (−0.92%) | **1.2345** (−0.88%) | [`hizli_cinar_v2_t0.json`](../results/hizli_cinar_v2_t0.json) |
| `haber` (`bpb` / `bpb_temiz`) | 1.5118 / 1.5118 | **1.5116 / 1.5116** | 1.3606 (−1.42%) | **1.3602** (−1.43%) | [`kokg_t0.json`](../results/kokg_t0.json) |
| `bozuk` (`bpb` / `bpb_temiz`) | 2.1203 / 2.1204 | **2.1183 / 2.1184** | 2.0880 (−1.29%) | **2.0855** (−1.30%) | [`hizli_kokg_t0.json`](../results/hizli_kokg_t0.json) |
| Inference Memory (`T=256 / 1024`) | 589,824 / 2,359,296 | **62,424 / 62,424 (O(1))** | 9.5×–37.8× smaller | Vowel harmony `99.60%` · Suffix order **`99.88%`** | |

---

## 4 · 120-State $S_5$ ($\mathsf{NC}^1$-Complete, Zero Intermediate Labels, Chance = `0.83%`)

| Run | Protocol | `16h` | `32h` | `64h` | `128h` | `256h` | `512h` | `1024h` | `1024h` Parity | JSON |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `duz_gen5` | Transformer + `ProtoCE` (`gen5`, `L≤16`) | 94.58 | 0.83 | 0.42 | 0.42 | 0.42 | 0.42 | 0.83 | 57.92 | [`s5_duz_gen5_t0.json`](../results/s5_duz_gen5_t0.json) |
| **`cinar_gen5`** | ÇINAR `SO(5)` + `ProtoCE` (`gen5`, `L≤16`) | **100.0** | **91.67** | **52.50** | **15.00** | 2.92 | 1.25 | 2.08 | **97.08** | [`s5_cinar_gen5_t0.json`](../results/s5_cinar_gen5_t0.json) |
| **`dp_gen5`** | DeltaProduct + `ProtoCE` (`gen5`, `L≤16`) | **100.0** | **100.0** | **99.58** | **93.75** | **83.33** | **55.42** | 15.42 | 53.33 | [`s5_dp_gen5_t0.json`](../results/s5_dp_gen5_t0.json) |
| **`cinar_tam120_L2`** | ÇINAR `SO(5)` (`120×120`, **`L≤2` only!**) | 42.08 *(pk 50.8)* | 16.25 | 7.50 | 3.33 | 4.17 | 1.67 | 3.75 | 59.17 | [`s5_cinar_tam120_L2_t0.json`](../results/s5_cinar_tam120_L2_t0.json) |
