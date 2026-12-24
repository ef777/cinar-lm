# ÇINAR v4 · CURRENT_STATE (Verified Audit Baseline)

**Audit Timestamp:** 2026-12-24 14:06 (+03:00)  
**Repository:** `https://github.com/ef777/cinar-lm`  
**Base Commit SHA (`main`):** `87851e6` (`chore(v3.2): publish cinar_150m_akil_v32_sft.pt (SHA-256 verified) to v3.2-geometri release`)  
**Active Research Branch:** `research/v4` (branched cleanly from `87851e6`; `main` and all published checkpoints untouched)  
**Verified Runtime Environment:**
- OS: Windows · Python `3.12.0` · PyTorch `2.15.0+xpu`
- GPU: Single `Intel(R) Arc(TM) A770 Graphics` (16 GB VRAM, `torch.xpu.is_available() == True`)
- Core Unit Tests (`python -m unittest discover -s tests -v`): **8/8 OK** (plus 7/7 new P1 unit tests = 15/15)

---

## 1. Live Non-Destructive Regression Verification (`S5 / S6 / S7`)

Re-evaluated directly from disk on CPU (`n = 64` fresh unseen sequences/length, seeds `420000 + 10000*N + L`, stored in [`results/v4/s5_s6_s7_regression_baseline.json`](../../results/v4/s5_s6_s7_regression_baseline.json)):

| Benchmark | Checkpoint | SHA-256 (prefix) | Params | Recurrent State (FP32) | Train `L_max` | `L=16` | `L=64` | `L=256` | `L=512` | `L=1024` (Exact / Parity) | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **`S5` (`120` states)** | `s5_geom_cinar_so6_hp1_t0.pt` | `61e6aab1...` | `2,967,248` | `576` f (`2,304 B`) | `16` | `100.0%` | `100.0%` | `100.0%` | — | **`100.0% / 100.0%`** | **VERIFIED** |
| **`S6` (`720` states)** | `s6_geom_cinar_s6_eksen_so7_t1.pt` | `a4592da6...` | `3,336,032` | `784` f (`3,136 B`) | `20` | `100.0%` | `100.0%` | `100.0%` | — | **`96.88% / 100.0%`** | **VERIFIED** |
| **`S7` (`5,040` states)** | `s7_geom_cinar_s7_polar_spring_t0.pt` | `4210e62a...` | `10,350,624` | `1,024` f (`4,096 B`) | `28` | `100.0%` | `98.44%` | `92.19%` | `87.50%` | **`92.19% / 95.31%`** | **VERIFIED (`t0`)** |
| **`S7` Baseline (`DP`)** | `s7_geom_dp_s7_t0.pt` | `b0a99c70...` | `11,042,448` | `32,768` f (`131,072 B`, `32×`) | `28` | `100.0%` | `96.88%` | `90.62%` | `87.50%` | `82.81% / 84.38%` | **VERIFIED (`t0`)** |

### Explicit S7 Research Status
- **Best Verified Checkpoint (`t0`):** `E:\cinar_cikti\s7_geom_cinar_s7_polar_spring_t0.pt` (`Polar Anchored HP-SO(8)` with soft anchor spring `dv_max=0.5, dv_reg=0.5`, `1,024` floats = `4 KB`, `32×` smaller state than equal-budget `DeltaProduct S7`).
  - Full-eval JSON (`kos/s7_geom_cinar_s7_polar_spring_t0.json`, `n=240/len`): `512h = 91.25% (P: 95.42%)`, `1,024h = 76.25% (P: 89.17%)`, `2,048h = 47.50% (P: 75.00%)` vs equal-budget `DeltaProduct S7`: `512h = 89.58%`, `1,024h = 77.08% (P: 83.75%)`, `2,048h = 35.00% (P: 59.58%)`.
  - Unseen CPU `4,096h` replay (`results/s7_cpu_4096_replay.json`, `n=128/len`): `2,048h = 41.41% vs 27.34%`, **`4,096h = 8.59% (P: 66.41%) vs 1.56% (P: 50.78% — random)`** (`5.5×` higher exact match!).
  - Single faithful head diagnostic (`H2`/`H4`, `64` floats = `256 B`, `512×` smaller than `DP`): `256h = 100.0%`, `512h = 100.0%`, `1,024h = 98.33%`, `2,048h = 71.25%` (`P: 100.0%`).
- **Second Seed (`t1` — `cinar_s7_polar_spring_t1`):** **VERIFIED (`kos/s7_geom_cinar_s7_polar_spring_t1.json`, `n=240/len`)**: `1..16h = 100.0%`, `32h = 99.17%`, `64h = 92.08%`, `256h = 89.58% (P: 92.50%)`, `512h = 86.25% (P: 90.00%)`, `1,024h = 72.50% (P: 82.92%)`, `2,048h = 39.58% (P: 72.50%)` (`id=0.0000, inv=0.0000, br=0.0108`).
- **`S7` 2-Seed Mean (`t0, t1`, `1,024` floats = `32×` smaller than `DP`):** `1..16h = 100.0%`, `32h = 98.96%`, `64h = 92.50%`, `256h = 89.17% (P: 91.67%)`, `512h = 88.75% (P: 92.71%)`, `1,024h = 74.38% (P: 86.05%)`, **`2,048h = 43.54% (P: 73.75%)`** (both seeds beat `32×`-larger `DeltaProduct S7`: `35.00% / P: 59.58%`). Third seed (`t2`): **`NOT RUN`**.
- **S7 Known Architectural Finding:** Hard constraining `dv_max <= 0.25` traps heads at the `90°` braid saddle (`br ≈ 0.078`), while `dv_max = 0.50` escapes the braid saddle (`br ≈ 0.010`) at the cost of partial axis splitting (`cm ≈ 0.19–0.25`). Soft anchor regularization (`dv_reg=0.5`) improved `2,048h` from `42.5% → 47.5%` but did not yet eliminate axis splitting across all 8 heads.

---

## 2. Verified Literature Positioning (No Novelty Overclaims)

| Paper | Real Link | Core Mechanism & Protocol | Key Difference from ÇINAR |
|---|---|---|---|
| **The Illusion of State in State-Space Models** (Merrill, Petty, Sabharwal, ICML 2024) | [arXiv:2404.08819](https://arxiv.org/abs/2404.08819) | Proves Transformers and diagonal/time-invariant SSMs (S4, Mamba) lie in $\mathsf{TC}^0$ and fail $\mathsf{NC}^1$-complete permutation composition ($S_5$); proposes input-dependent transitions (IDS4). | ÇINAR directly instantiates input-dependent exact $SO(m)$ transitions via parallel $O(\log_2 T)$ prefix scan + ProtoCE equivalence supervision, scaling to $S_5/S_6/S_7$ and now testing irreversible $T_n$. |
| **DeltaNet: Parallelizing Linear Transformers with the Delta Rule** (Yang et al., 2024) | [arXiv:2406.06484](https://arxiv.org/abs/2406.06484) | Single generalized Householder-like update $S_t = S_{t-1}(I - \beta_t k_t k_t^T) + \beta_t v_t k_t^T$ with chunkwise parallelization; scaled to 1.3B LM. | Rank-1 update has eigenvalue decay ($1-\beta_t$) and struggles on non-abelian $S_5+$ unless extended to products; excels at associative key-value overwrite. |
| **DeltaProduct: Improving State-Tracking in Linear RNNs via Householder Products** (Siems et al., 2025) | [arXiv:2502.10297](https://arxiv.org/abs/2502.10297) | Products of $n_h$ generalized Householder steps per token; evaluated on $S_3, S_4, A_5$ length extrapolation. | Still incurs $(1-\beta_t)$ spectral decay and uses large $d_k \times d_v$ state matrices (`32,768` floats in our $S_7$ test vs ÇINAR's `1,024` floats); ÇINAR enforces exact `sv=1.000000` in $SO(m)$ and adds ProtoCE equivalence learning. |
| **Unitary Evolution RNNs (uRNN)** (Arjovsky, Shah, Bengio, ICML 2016) | [arXiv:1511.06464](https://arxiv.org/abs/1511.06464) | Fixed (input-independent) unitary recurrent matrix $W$ to avoid vanishing/exploding gradients in sequential RNNs. | Input-independent $W$ cannot compose input-conditioned non-abelian group actions and is sequential $O(T)$; ÇINAR uses input-conditioned $Q(x_t) \in SO(m)$ with $O(\log_2 T)$ associative scan. |
| **Neural Turing Machines** (Graves, Wayne, Danihelka, 2014) | [arXiv:1410.5401](https://arxiv.org/abs/1410.5401) | External differentiable content/location-addressed slot memory with erase & write heads (copy, sort, recall). | Relevant reference for P1 (slot overwrite) and P3 (dynamic memory); sequential controller, $O(N_{\text{slots}})$ memory cost. |
| **Stack-Augmented RNNs** (Joulin & Mikolov, 2015) | [arXiv:1503.01007](https://arxiv.org/abs/1503.01007) | Differentiable soft stack (`push`/`pop`/`no-op`) coupled to an RNN for algorithmic counting & Dyck languages. | Key reference & structural-prior distinction for P3 (hierarchical reasoning). |
| **Scaling up Test-Time Compute with Latent Reasoning (Recurrent Depth)** (Geiping et al., 2025) | [arXiv:2502.05171](https://arxiv.org/abs/2502.05171) | Iterates a weight-tied recurrent Transformer block in latent space at test time (3.5B model) without explicit CoT tokens. | Direct reference for P5 (`h_{k+1} = F_\theta(h_k, x, M_k)` latent-depth reasoning). |
| **Group Equivariant CNNs** (Cohen & Welling, ICML 2016) | [arXiv:1602.07576](https://arxiv.org/abs/1602.07576) | Hard-wires symmetry group equivariance into convolutional filters. | Contrast: ÇINAR does not hardcode specific $S_n/T_n$ action tables; it provides an ambient Lie/monoid manifold and learns group/monoid homomorphisms from sequence data. |
| **Hamiltonian Neural Networks** (Greydanus et al., 2019) & **SympNets** (Jin et al., 2020) | [arXiv:1906.01563](https://arxiv.org/abs/1906.01563) · [arXiv:2001.03750](https://arxiv.org/abs/2001.03750) | Preserve symplectic phase-space structure / energy conservation in physical dynamics. | Direct reference for P6 physics: orthogonal norm conservation ($\|x\|_2$) is **not** Hamiltonian energy conservation; symplectic extensions must be derived separately in P6. |

---

## 3. Next Step (P1 Execution Plan)
- Complete P1 `T3`/`T4` unit-tested generator, independent solver, and 7-model benchmark suite (`C0 Orthogonal`, `C1 SelectiveContraction`, `C2 StochasticMonoid`, `C3 DualSemigroup`, `Transformer`, `GRU`, `DeltaProduct`).
- As soon as `S7 t1` (`task-2022`) finishes on XPU, launch the fast `T3`/`T4` P1 pilot on A770 (`~1–2 min/model`), analyze exact match + per-rank breakdown + ProtoCE ablation, and decide the exact architecture to scale to `T5` (`3,125`) and `T6` (`46,656`).
