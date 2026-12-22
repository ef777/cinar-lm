# Deney günlüğü / Experiment ledger

[README](../README.md) · [Architecture](ARCHITECTURE.md) · [Reproduction](RUNNING.md) · [Machine-readable records](../results/)

## Kısa okuma

- **v1** için durum takibi ve ilişkisel hatırlama ayrı ayrı eğitildi. İki becerinin aynı ağırlıklarda birleştiğini bilmiyoruz.
- **v2.2** Türkçe ile birlikte eğitildi. Altı olası son durum arasından 64 hamlede 91/120 doğru tahmin üretti. Semboller eski Türkçe sözlüğündeki bazı kimliklerle çakışıyordu.
- **v2.4** görev sembollerini ayırdı. İki kapının başlangıç katsayısını yaklaşık %4,7'den %18,2'ye çıkarmak tek başına S3 başarısını geri getirmedi. Bu sonuçlar dil tahmini ve durum takibini aynı anda değerlendirmemiz gerektiğini gösteriyor.
- Yayımlanan tüm eğitim sonuçları **tohum 0** ile alındı. Yeni sorularla aynı modeli tekrar değerlendirmek bağımsız bir eğitim tekrarı sayılmaz.

## 1 · v1 single-task experiments

[Record](../results/algoritmik_hepsi_t0.json) · [Runner](../sinav_algoritmik.py)

| Model | S3 ×16 | ×32 | ×64 | ×128 | MQAR 16 pairs | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sparse memory | 25.0 | 18.8 | 18.8 | 18.4 | 99.4 | 99.2 | 97.8 |
| Dense DeltaProduct | 99.6 | 84.0 | 35.9 | 18.4 | 99.6 | 97.2 | 73.4 |
| ÇINAR v1 | 100 | 100 | 80.1 | 32.0 | 99.6 | 99.0 | 96.8 |

All accuracy entries are percentages. The two-layer S3 model saw intermediate labels at every position, trained for 3,000 steps on lengths 4–16 and was scored at the last position. The four-layer MQAR model trained for 2,500 steps with vocabulary 2,048 and length 256. Its learning rate differed by branch. State estimates for ÇINAR were 24,576 and 49,152 elements, respectively, versus 32,768 and 65,536 for the single-memory branches.

A separate earlier DÜŞÜN log reported 89% for a dense DeltaProduct implementation on 64-move S3 and 96.1% on 64-pair recall. Those historical runs lack a matched record here. The v1 comparison does not establish a general advantage over DeltaProduct. The effect of `c_to_h` would require toggling it under matched head counts.

### Carry and window experiments

A separate mixed run trained for 1,500 steps. The carry test asks only for the final carry bit of a specially constructed addition, with 100 examples per length.

| Model | Web BPB | 8 digits | 64 | 128 | 256 | 400 | State estimate | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full attention | 1.8454 | 100 | 53 | 48 | 49 | 48 | 524,288 | 165.2 |
| Fixed-window hybrid | 1.8453 | 100 | 100 | 100 | 100 | 100 | 39,936 | 237.7 |
| ÇINAR v1 | 1.8512 | 100 | 100 | 98 | 95 | 79 | 35,840 | 425.2 |

| Web BPB at forced window | 4 | 8 | 32 | 64 | 256 |
|---|---:|---:|---:|---:|---:|
| Fixed-window hybrid | 1.8505 | 1.8453 | 1.8648 | 1.8778 | 1.8861 |
| ÇINAR v1 | 1.8536 | 1.8586 | 1.8727 | 1.8793 | 1.8854 |

Both scored 100% on the 64-digit carry probe at every tested window. The fixed-window hybrid performed best at 400 digits.

## 2 · S5 did not generalize

The isolated S5 experiment composes permutations of five objects. It uses per-step supervision, 120 states and a random-choice reference of 0.83%. The Lie-only branch is labelled `cinar_v2` in the original S5 record. It excludes sparse memory. None of these runs demonstrate sustained S5 tracking.

| Model | 16 | 32 | 64 | 128 | 256 |
|---|---:|---:|---:|---:|---:|
| [Full attention](../results/lie_s5_saf_s5_t0.json) | 1.2 | 0.4 | 0.8 | 1.2 | 1.6 |
| [DeltaProduct](../results/lie_s5_saf_s5_t0.json) | 0.4 | 2.7 | 0.8 | 0.4 | 0.8 |
| [Earlier Lie branch](../results/lie_s5_saf_s5_t0.json) | 0.4 | 0.0 | 0.8 | 0.8 | 0.8 |
| [Full-matrix Lie branch](../results/lie_s5_v21_hizli_t0.json) | 0.4 | 1.6 | 0.8 | 0.0 | 1.2 |

## 3 · Mixed Turkish and S3 protocol

- Intel Arc A770, width 256, four layers, 2,000 optimizer steps, sequence length 256, batch size eight. Six rows sample Turkish tokens and two pack synthetic exercises. Each exercise has a start symbol, 1–8 permutations, an equals sign, a single final-state label and an end symbol.
- Next-token cross-entropy applies to the entire batch. No intermediate state labels occur in these S3 rows. We score exact top-1 prediction at the equals position over the full vocabulary. A random choice **restricted to six valid states** succeeds with probability 1/6.
- Each final evaluation has 120 examples per length. Intermediate evaluations repeatedly reuse the first 60 examples at the shorter lengths. This is a development benchmark. Turkish BPB uses the first 160 windows of 256 targets from the web split, 40,960 targets in all. BPB equals total negative log likelihood in bits divided by total target bytes.
- The historical vocabulary had 64,000 entries. In the local training array, the 15 IDs also used for S3 appeared 2,019 times among 50 million Turkish tokens. None occurred in the first 40,961 web IDs checked. The collision is a confound, not evidence of answer leakage.
- v2.4 has 64,064 entries. IDs 64000–64015 are reserved for the symbolic task, with one unused slot. Gate variants share common initialization within this version. The random sequence labels for evaluation changed. The full-attention and hybrid scores in the [main table](../README.md#tr) were obtained under the earlier protocol.

### Earlier models

| Record | Web BPB | 64 moves | Seconds incl. evaluation | Historical counter |
|---|---:|---:|---:|---:|
| [Full attention](../results/lie_s5_lm_s3_t0.json) | 1.7980 | 15.8 | 225.8 | 524,288 |
| [Hybrid DeltaProduct](../results/lie_s5_lm_s3_t0.json) | 1.8025 | 18.3 | 354.3 | 39,936 |
| [v2](../results/lie_s5_lm_s3_t0.json) | 1.9164 | 50.8 | 491.8 | 44,192 |
| [v2.1](../results/lie_s5_v21_hizli_t0.json) | 1.9808 | 72.5 | 486.4 | 44,432 |
| [v2.2](../results/v22_tekkapi_adamw_t0.json) | 1.8139 | 75.8 | 422.5 | 44,432 |

The v2.2 run changed normalization, initialization, optimizer assignments, training windows and gating. Its BPB improvement cannot be assigned solely to AdamW. The 64-move difference from v2.1 is four more correct answers. The v2.1 JSON was recovered from an archived copy after its working filename was reused. Earlier historical code revisions are incomplete.

### v2.3 partial observation

The project log records a projection-Muon dual-gate run at step 2,000 with intermediate BPB 1.8601 and roughly 20% S3. A device mask error interrupted final evaluation. No final JSON was available, so this point is excluded from rankings. The [runner](../sinav_v23_ablasyon.py) now collects the mask statistics on CPU.

### v2.4 controlled dual-gate settings

| Initialization | BPB | S3 ×8 | ×16 | ×32 | ×64 | ×128 | ×256 | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [−3.0](../results/v24_adamw_ikilikapi_t0.json) | 1.7962 | 15.0 | 15.8 | 22.5 | 13.3 | 11.7 | 15.8 | 420.3 |
| [−1.5](../results/v24_adamw_ikilikapi_b15_t0.json) | 1.7988 | 16.7 | 15.8 | 19.2 | 15.8 | 15.8 | 12.5 | 428.6 |

| Bias | Text · output / memory | S3 · output / memory | Equals sign · output / memory |
|---|---|---|---|
| −3.0 | 0.1311 / 0.0949 | 0.1755 / 0.1471 | 0.1350 / 0.1027 |
| −1.5 | 0.2601 / 0.2224 | 0.2705 / 0.2331 | 0.2240 / 0.1900 |

These descriptive averages use the first text batch and the first 32 S3 examples at length 16. The whole-sequence statistic includes the answer position. The equals-sign statistic is taken before the answer. Neither average measures causal importance.

## 4 · Verification and remaining questions

The [CPU evaluator](../evaluate_s3.py) omits the answer token completely. The original and fresh trials are recorded for [bias −3](../results/cpu_check_double_gate.json) and [bias −1.5](../results/cpu_check_double_gate_b15.json). At 64 moves both variants scored 85/512 (16.6%) on the same fresh examples. Each replay uses one previously trained checkpoint. A separate training replica would be needed to quantify seed variance.

The original integration log also reports 20,911 morphology groups over 64,000 entries, within-group normalization error up to 7.77e−16, zero observed changes before a future-token perturbation and maximum relative CPU/XPU gradient difference of 3.76e−6. These are historical local checks requiring external tables. They were not rerun as part of the portable test suite.

Next tests should hold the token split and evaluation sample fixed while varying gate count, optimizer and initialization, then repeat with independent training seeds. Natural-language updates, exceptions and misleading context remain untested. No measured total VRAM, speedup, general reasoning or priority claim follows from these results.
