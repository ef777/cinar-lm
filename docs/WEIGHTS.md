# ÇINAR Model Checkpoints (`v2.7-final` Release)

Because PyTorch checkpoints (`14 MB – 139 MB` each, `2.37 GB` total across all 22 runs) exceed GitHub's 100 MB per-file Git push limit, **all 22 trained `.pt` weights** are published as direct-download assets on the official GitHub Release:

- **Release page:** [`https://github.com/ef777/cinar-lm/releases/tag/v2.7-final`](https://github.com/ef777/cinar-lm/releases/tag/v2.7-final)
- **Machine-readable checksums:** [`results/weights_sha256.txt`](../results/weights_sha256.txt)

## Complete Checkpoint Manifest (22 Files)

| File | Experiment / Role | Key Verified Result | Size | SHA256 (prefix) | Download |
|---|---|---|---:|---|---|
| `v27_proto_000_05_t0.pt` | **Winning ÇINAR-v2.7 (Seed 0)** — 64K TR + $S_3$ | BPB `1.8038`, `1..256h: 100%`, Dolgu `120/120`, Per256 `95.4%` | 139.1 MB | `d920005b08aa` | [Download](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/v27_proto_000_05_t0.pt) |
| `v27_proto_000_05_t1.pt` | **Winning ÇINAR-v2.7 (Seed 1)** — 64K TR + $S_3$ | BPB `1.8022`, `1..256h: 100%`, Dolgu `120/120`, Per256 `83.0%` | 139.1 MB | `f59d1b7782f3` | [Download](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/v27_proto_000_05_t1.pt) |
| `v27_proto_000_05_t2.pt` | **Winning ÇINAR-v2.7 (Seed 2)** — 64K TR + $S_3$ | BPB `1.8025`, `1..256h: 100%`, Dolgu `120/120`, Per256 `88.8%` | 139.1 MB | `a50b7f6b90b2` | [Download](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/v27_proto_000_05_t2.pt) |
| `v27_proto_015_05_t0.pt` | ÇINAR-v2.7 (`answer_w=0.15`, Seed 0) | BPB `1.7999`, `1..128h: 100%`, `256h: 97.5%`, Dolgu `120/120` | 139.1 MB | `e0c8d507edab` | [Download](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/v27_proto_015_05_t0.pt) |
| `cinar_v2_t0.pt` | **Unified ÇINAR-v2 (4-Set Turkish LM)** | 4/4 sets > KÖK-G (`web 1.2080`, +fast `1.1891`), `9.5×–37.8×` less mem | 81.7 MB | `2c83b27eeedb` | [Download](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/cinar_v2_t0.pt) |
| `kokg_t0.pt` | Full-Attention `KÖK-G` Baseline (4-Set TR LM) | `web 1.2126`, +fast `1.1927` (`589K–2.36M` KV cache) | 77.4 MB | `7f86443d07ee` | [Download](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/kokg_t0.pt) |
| `s5_cinar_gen5_t0.pt` | **ÇINAR $S_5$ (`gen5`, 120 states, `NC^1`)** | `16h 100%`, `32h 91.7%`, `64h 52.5%`, **`1024h` parity `97.1%`** | 16.0 MB | `e72416d3d9ea` | [Download](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/s5_cinar_gen5_t0.pt) |
| `s5_cinar_tam120_L2_t0.pt` | **ÇINAR $S_5$ (`120×120`, `L≤2` zero-shot)** | `1..2h 100%`, zero-shot `4h 90.8%` (pk `97.5%`), `8h 65.4%` (pk `80%`) | 16.0 MB | `08016e16e42f` | [Download](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/s5_cinar_tam120_L2_t0.pt) |
| `s5_dp_gen5_t0.pt` | **DeltaProduct + `ProtoCE` ($S_5$ `gen5`)** | `1..32h 100%`, `64h 99.6%`, `128h 93.8%`, `256h 83.3%`, `512h 55.4%` | 15.3 MB | `13416ac5ec4e` | [Download](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/s5_dp_gen5_t0.pt) |
| `s5_duz_gen5_t0.pt` | Transformer + `ProtoCE` ($S_5$ `gen5`) | `16h 94.6%` $\to$ `32h 0.83%` (zero extrapolation) | 14.3 MB | `37e595a32146` | [Download](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/s5_duz_gen5_t0.pt) |
| `v27_dp_proto_durum_t0.pt` | DeltaProduct + `ProtoCE` (raw `qᵀS` hook, 64K TR) | BPB `1.8049`, `8h 85.8%`, `16h 51.7%`, `256h 23.3%` | 138.5 MB | `babb0473d295` | [Download](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/v27_dp_proto_durum_t0.pt) |
| `v27_dp_proto_t0.pt` | DeltaProduct + `ProtoCE` (block output, 64K TR) | BPB `1.8040`, `8h 15.8%`, `256h 10.8%` | 138.5 MB | `752cec35ea15` | [Download](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/v27_dp_proto_t0.pt) |
| `v27_dp_kontrol_t0.pt` | DeltaProduct Control (`ProtoCE` off, 64K TR) | BPB `1.8029`, `8h 21.7%`, `256h 13.3%` | 138.5 MB | `03e0cc956f7b` | [Download](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/v27_dp_kontrol_t0.pt) |
| `v27_duz_proto_t0.pt` | Transformer + `ProtoCE` (64K TR) | BPB `1.7924`, `1..256h` chance | 137.4 MB | `54ad75037a32` | [Download](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/v27_duz_proto_t0.pt) |
| `v27_duz_kontrol_t0.pt` | Transformer Control (64K TR) | BPB `1.7963`, `1..256h` chance | 137.4 MB | `a31b16cd7613` | [Download](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/v27_duz_kontrol_t0.pt) |
| `v26_tutarli_015_1_t0.pt` | v2.6 Pure Within-Class `FinalStateLoss` | BPB `1.7993`, `lam(=)=0.007` collapse diagnostic | 139.1 MB | `7dfdd254b8ea` | [Download](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/v26_tutarli_015_1_t0.pt) |
| `v26_cevap_015_0_t0.pt` | v2.6 Answer-Only (`aw=0.15, cw=0.0`) | BPB `1.7998`, `1..5h 100%`, `16..256h` chance | 139.1 MB | `4e2e8e42b89f` | [Download](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/v26_cevap_015_0_t0.pt) |
| `v26_kontrol_0_0_t0.pt` | v2.6 Paired Control (`aw=0, cw=0`) | BPB `1.7970`, `1..2h 100%`, `16..256h` chance | 139.1 MB | `79c9a69e6de9` | [Download](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/v26_kontrol_0_0_t0.pt) |
| `v24_adamw_ikilikapi_t0.pt` | v2.4 Dual-Gate (`bias=-3.0`) | BPB `1.7962` (beats Transformer), `S3` chance | 139.1 MB | `05accdd10d0c` | [Download](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/v24_adamw_ikilikapi_t0.pt) |
| `v24_adamw_ikilikapi_b15_t0.pt` | v2.4 Dual-Gate (`bias=-1.5`) | BPB `1.7988`, `S3` chance | 139.1 MB | `042a1eb67703` | [Download](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/v24_adamw_ikilikapi_b15_t0.pt) |
| `v24_adamw_tekkapi_t0.pt` | v2.4 Single-Gate (`bias=-3.0`) | BPB `1.8130`, `S3` chance | 138.6 MB | `aa8c0ad992a2` | [Download](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/v24_adamw_tekkapi_t0.pt) |
| `v24_adamw_kapisiz_t0.pt` | v2.4 Ungated Ablation | BPB `1.8195`, `S3` chance | 138.1 MB | `0903829342a0` | [Download](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/v24_adamw_kapisiz_t0.pt) |

## Loading a Checkpoint in Python
```python
import torch
from sinav_v24_kesin import CinarV24Model, V_TEMIZ

ck = torch.load("v27_proto_000_05_t0.pt", map_location="cpu", weights_only=False)
model = CinarV24Model(V=V_TEMIZ, d=256, n=4, h=4, T_max=512, hg=8,
                      omurga="cinar", kapi_kipi="ikili", kapi_bias=-3.0)
model.load_state_dict(ck["m"])
model.eval()
```
