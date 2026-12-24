# ÇINAR v4 · P1 Mathematical Design: Full Transformation Monoid $T_n$ & Irreversible Computation

**Date:** 2026-12-24 · **Branch:** `research/v4` · **Status:** Design & Pilot Specification

## 1. Scientific Question
Can ÇINAR's exact-isometry geometric recurrence (`Anchored HP-SO(m)`) be extended from reversible finite groups ($S_n$) to **irreversible transformation monoids ($T_n$, $|T_n| = n^n$)**—including information erasure, selective merge/copy, and global reset—while:
1. Maintaining $O(1)$ recurrent state and $O(\log_2 T)$ parallel scan,
2. Achieving strong OOD length generalization ($L_{\text{train}} \le 16 \to L_{\text{test}} = 256\text{–}4096$) across **all rank strata** $r \in \{1,\dots,n\}$,
3. Avoiding $>2$ percentage-point regression on $S_5/S_6/S_7$?

---

## 2. Two Fundamental Impossibility / Barrier Theorems

### Theorem 1 (Orthogonal Group Obstruction — Why Pure $SO(m)$ Must Fail on $T_n$)
Every $Q \in O(m)$ is invertible ($\det Q = \pm 1$, $\sigma_i(Q) = 1$). By Numakura's / Wallace's theorem, any closed subsemigroup of a compact group is a subgroup. In particular, the **only idempotent** ($Q^2 = Q$) in $O(m)$ is $Q = I_m$.
In $T_n$, every elementary merge $\mu_{a \to b}$ (mapping $a \mapsto b$ and fixing $x \neq a$) is a **non-identity idempotent** ($\mu_{a\to b}^2 = \mu_{a\to b}$, $\mathrm{rank}(\mu_{a\to b}) = n-1 < n$). Therefore, **no faithful homomorphism $\phi : T_n \to O(m)$ exists**. Any pure orthogonal scan $S_t = Q_t S_{t-1}$ must either collapse merges to reversible maps or rely on scalar global reset gates that erase unrelated state.

### Theorem 2 (Euclidean $\ell_2$-Contraction Barrier for $M_t = Q_t D_t M_{t-1} + B_t$)
Consider the natural row-stochastic faithful representation $P(f) \in \{0,1\}^{n \times n}$ where $P(f)_{i,j} = \mathbf{1}[f(i) = j]$, satisfying exact sequential composition:
$$P(g \circ f) = P(f)\, P(g) \quad \Longleftrightarrow \quad S_t = S_{t-1} A_t \quad (\text{or } S_t^T = A_t^T S_{t-1}^T).$$
For any merge $\mu_{a \to b}$, $P(\mu_{a\to b}) = I_n + e_a(e_b - e_a)^T$ has:
- Eigenvalues $\{1,\dots,1, 0\}$ (spectral radius $\rho = 1$, exact idempotent),
- **Singular values** $\{\sqrt{2}, 1, \dots, 1, 0\}$, hence **Euclidean operator norm $\|P(\mu_{a\to b})\|_2 = \sqrt{2} > 1$**!

Meanwhile, any strictly $\ell_2$-contractive operator $A_t = Q_t D_t$ ($Q_t \in SO(m)$, $D_t = \mathrm{diag}(\sigma(g_t)) \in (0,1)^m$) obeys $\|Q_t D_t\|_2 \le 1$. Thus $Q_t D_t$ cannot realize exact merge matrices in standard Euclidean basis without either (a) losing idempotence (shrinking merged coordinates), or (b) relying on additive injection $B_t$ which cannot *copy* unknown prior preimages $f_{t-1}^{-1}(a)$ into $b$ without state-dependent attention/nonlinearities.

---

## 3. Four Candidate Architectures (With Falsifiable Predictions)

All models share the same small backbone (`~1–2M` params in pilot, `d=128`, `n=4` layers, `h=4`), output **$n$ independent $n$-way logits** `(B, n, n)` predicting $(f_L(0),\dots,f_L(n-1))$ (no $n^n$ classification head!), and receive **zero hardcoded $T_n$ rules**.

| # | Candidate | Transition Operator | Parallel Scan | Recurrent State | Mathematical Prediction (Falsifiable) |
|---|---|---|---|---|---|
| **C0** | `CinarOrthogonal` (Unmodified `Anchored HP-SO(m)`) | $S_t = Q_t S_{t-1},\ Q_t \in SO(m)$ | $O(\log_2 T)$ | $O(1)$: $2 \cdot h_g m^2$ | Nails `pure_perm` ($S_n$) to 256+; **fails** `pure_merge` & `rank_stratified` $T_n$ (Theorem 1). |
| **C1** | `CinarSelectiveContraction` (Charter #2) | $M_t = (Q_t D_t) M_{t-1} + B_t$, $D_t = \mathrm{diag}(\sigma(g_t))$, $B_t = (1-D_t) \odot U_t$ | $O(\log_2 T)$ | $O(1)$: $2 \cdot h_g m^2$ | Solves `pure_perm` ($D_t \to I, B_t \to 0$) and `reset`; **struggles on deep compositional merges** due to Theorem 2 ($\sigma_{\max}=\sqrt{2} > 1$). |
| **C2** | `CinarStochasticMonoid` (**Novel Theorem 3 — Birkhoff/Row-Stochastic Semigroup $\mathcal{S}_m$**) | $S_t = S_{t-1} A_t$, $A_t \in \mathcal{S}_m = \{A \ge 0 : A\mathbf{1}=\mathbf{1}\}$, $A_t = \mathrm{softmax}_{\text{row}}(\tau^{-1}(\gamma I_m + W(x_t)))$ | $O(\log_2 T)$ | $O(1)$: $2 \cdot h_g m^2$ | **Exact $\ell_\infty$-isometry** ($\|A_t\|_\infty = 1.000000$ forever!); **every** $f \in T_n$ (perm, merge, reset) is an exact extreme point of $\mathcal{S}_n$! Predicted to crush **all** $T_n$ strata & OOD 256–1024+. Risk: non-negative entries alone cannot represent continuous $SO(3)$ in P2. |
| **C3** | `CinarDualSemigroup` (**Unified Orthogonal + Stochastic Multi-Head Core**) | Half heads: `Anchored HP-SO(m)` ($Q_t \in SO(m)$); Half heads: `RowStochasticMonoid` ($A_t \in \mathcal{S}_m$) | $O(\log_2 T)$ | $O(1)$: $2 \cdot h_g m^2$ | **Best of both worlds:** exact $T_n$ via $\mathcal{S}_m$ heads AND exact $S_n / SO(3)$ via $SO(m)$ heads with **zero regression** and **zero extra state bytes**! |

### Baselines (Equal Parameter & Token Budget)
- `BaselineTransformer`: Full causal self-attention + RoPE ($O(T)$ KV cache).
- `BaselineGRU`: Multi-layer GRU ($O(1)$ state, sequential $O(T)$).
- `BaselineDeltaProduct`: Householder/Delta-rule state update ($S_t = S_{t-1}(I - \beta_t k_t k_t^T) + \beta_t v_t k_t^T$).

---

## 4. Compositional ProtoCE for Large $T_n$ (No $n^n$ Prototype Table!)
For $T_5$ ($3,125$) and $T_6$ ($46,656$), enumerating all $n^n$ class IDs is intractable. Instead, we use **Exact Image-Hash Active-Batch LOO ProtoCE**:
- Map each sequence's ground-truth image tuple $y = (f_L(0),\dots,f_L(n-1)) \in \{0,\dots,n-1\}^n$ to its base-$n$ integer key $k(y) = \sum_{j=0}^{n-1} f_L(j)\, n^j$ (only used to identify *which* batch examples share the exact same final function $f_L$!).
- Inside each batch, `torch.unique(k(y))` restricts LOO ProtoCE exclusively to active equivalence classes present $\ge 2$ times in that batch—$O(B^2)$ cost, completely independent of $n^n$!
- **Tension between orthogonality and information erasure:** Under pure $SO(m)$, two paths ending in the same low-rank function $f_L$ cannot collapse onto a shared point without collapsing distinct preimages unless the operator itself drops rank (as in $\mathcal{S}_m$). Our pilot ablates `ProtoCE ON vs OFF` for every architecture.

---

## 5. Pilot Plan & Decision Gates
1. **Stage 1 (Fast Discriminative Pilot — `T3` ($27$ states) & `T4` ($256$ states), `~1–2 min/model` on A770):**
   - Train all 7 models (`C0, C1, C2, C3, Transformer, GRU, DeltaProduct`) on $L \in [1, 16]$ with rank-balanced batches (both identity-init and random-init tested!).
   - Evaluate on $L \in \{16, 32, 64, 128, 256, 512\}$ across all 7 regimes (`iid_mixed`, `pure_perm`, `pure_merge`, `rank_stratified`, `delayed_overwrite`, `multi_path_equiv`, `random_init`).
   - Also run `ProtoCE` ablation on winning candidates.
2. **Decision Gate to `T5` ($3,125$) & `T6` ($46,656$):**
   - Only advance candidates that achieve $\ge 98\%$ IID and $\ge 90\%$ OOD $L=256$ `rank_stratified` exact match on `T4` (plus separate `VarAssignTask` OOD value/register test).
   - Final `T5`/`T6` runs use $\ge 3$ seeds (5 seeds for flagship), $512$ samples per length/regime, full latency/VRAM/FLOP/drift table, and $S_5/S_6/S_7$ regression check.
