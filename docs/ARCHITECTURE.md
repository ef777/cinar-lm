# ÇINAR · Mimari / Architecture

[README](../README.md) · [Experiments](EXPERIMENTS.md) · [Running](RUNNING.md)

## Bir sembolün izlediği yol

Bir hamlenin gömmesi önce normalleştirilir. Model bu vektörden her biri beş boyutlu sekiz dönme matrisi üretir. Önceki durumu yeni dönmeyle çarpar ve gerektiğinde birim matrise yaklaştırır. Çarpım sırası önemlidir. Örneğin önce A ve B'yi, sonra B ve C'yi değiştirmek, ters sırayla aynı sonucu vermez.

İki kapı farklı işleri yönetir. Birincisi dönme bilgisinin ne kadarını bloğun çıktısına ekleyeceğini, ikincisi ne kadarını hafıza bloğuna göndereceğini belirler. Her biri token ve kanal başına bir katsayı üretir. Taşıma kapısı λ bunlardan ayrıdır. O, geçmiş durumun ne kadarının korunacağını belirler.

## v2.7 forward pass

```mermaid
flowchart TD
    X[Token representation x] --> N[RMS normalization]
    N --> Q[8 groups of 10 Givens angles and a reset scalar]
    Q --> S[Affine prefix scan]
    S --> P[Flatten 8 x 5 x 5]
    P --> H[Memory projection]
    P --> R[Residual projection]
    N --> G[Two optional sigmoid gates]
    G --> H
    G --> R
    X --> A[Add]
    H --> A
    A --> M[Sparse delta memory and feed-forward block]
    M --> B[Add]
    R --> B
    B --> W[Local causal attention and feed-forward block]
```

Two such pairs make four layers. The experiments use width 256, four attention heads, tied input and output weights and a final RMS normalization. [CinarS3Model](../s3_model.py) dispatches the full-attention, hybrid DeltaProduct and ÇINAR branches.

### 1. Rotation and reset

[LieTarama](../lie_tarama.py) composes ten Givens plane rotations in five rounds per group. Each round rotates two disjoint coordinate planes. For one group,

$$
P_{-1}=I_5, \qquad
P_t=\lambda_t Q_t P_{t-1}+(1-\lambda_t)I_5,\quad Q_t\in SO(5).
$$

The order of multiplications matters. With a reset gate, the accumulated state need not be orthogonal. A pure rotation preserves norms, but the derivative along the state path contains the product of retention coefficients. There is no guaranteed norm preservation for the full network.

The scan composes affine maps as $(M_2 M_1, M_2 C_1 + C_2)$. The reference implementation uses doubling offsets, logarithmic parallel depth and $O(T\log T)$ work. We test values and gradients against a sequential implementation.

### 2. Reading the state

Let $s$ be the flattened matrices, $h$ the normalized input and $H$ the entire sparse memory block. The dual-gate variant computes

$$
y=H(x+\sigma(W_h h+b_h)\odot U s) + \sigma(W_c h+b_c)\odot V s.
$$

An absent gate multiplies its path by one. In the single-gate setting only the second term is gated. At initialization the gates have zero matrix weights. Bias −3 gives a multiplier of about 0.047, while −1.5 gives 0.182. A small multiplier can attenuate gradients. A failed training run alone cannot establish that attenuation caused the failure.

### 3. Addressing memory

[CiftHafizaBlok](../katmanlar.py) uses four heads in its sparse configuration. Each head projects a query and a key to 128 coordinates, applies ReLU, keeps entries at or above the eighth largest value, then normalizes. Ties are possible. Each value has 32 coordinates. A learned delta update changes the content indexed by the key. The next layer applies local causal attention with rotary positions. During evaluation all local heads use a window of eight.

### 4. What changed?

| Snapshot | Main difference | Evidence |
|---|---|---|
| v1 | Two dense heads condition the query of two sparse heads through `c_to_h` | Separate S3 and recall trainings |
| v2 | One-column rotation readout | Historical metrics only |
| v2.1 | Full matrix readout and changed normalization | Historical metrics only |
| v2.2 | One content gate, ungated memory injection, AdamW on Lie parameters | Legacy token IDs |
| v2.3 | Second gate and optimizer variants | Exploratory runner |
| v2.6 | Disjoint IDs, two gates, optional answer and within-class loss | Three control runs |
| v2.7 | Leave-one-out prototype loss on the first rotation block | Current training protocol |

In v1 the bridge influences the **query**. It does not explicitly overwrite the dense state with a corrected value. The matrix coupling in v2 is a different mechanism. The names “cortex” and “hippocampus” are informal labels for modules.

### 5. Training with ProtoCE

At each valid equals sign, the first rotation block exposes a 200-dimensional vector. For class k, the prototype is the mean of its states in the current batch. Remove the query itself when computing its own prototype. Classes with fewer than two examples and queries belonging to them are excluded. The logit is the negative mean squared distance divided by 0.04.

The [runner](../sinav_v27_proto.py) adds 0.5 times prototype cross-entropy to next-token loss, plus an optional 0.15 times final-answer cross-entropy. It removes the training hook before the final evaluation. Identical states give a loss of ln(6) when all classes qualify. At exact collapse the distance gradients can vanish, so separation must be checked empirically.

### 6. Counting state

For sequence length 256, the full-attention KV estimate is $4 \times 2 \times 256 \times 256 = 524288$ scalar entries. For dual-gate ÇINAR the v2.7 counter gives

| Component | Entries |
|---|---:|
| Two sparse memories, 2 × 4 × 128 × 32 | 32,768 |
| Two rotation states, 2 × 8 × 25 | 400 |
| Two local KV windows, 2 × 2 × 8 × 256 | 8,192 |
| **Total** | **41,360** |

The ratio is about 12.7 at this length. The counter excludes model weights, convolution history, optimizer state, training activations and temporary tensors. The attention implementation builds dense masked score matrices. This estimate cannot be interpreted as measured VRAM, inference speed or a production streaming benchmark. Historical counters used the default per-head windows and may differ from the runtime windows.
