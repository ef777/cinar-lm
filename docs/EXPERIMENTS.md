# ÇINAR v2.7 · Experiment ledger

[README](../README.md) · [PDF](CINAR_Technical_Report_EN.pdf) · [JSON](../results/) · [Model](ARCHITECTURE.md) · [Code](RUNNING.md) · [Weights](WEIGHTS.md)

## From eight moves to 256

ÇINAR tracked three objects through 256 moves. Each of three training runs got all 120 test sequences right. A fresh CPU evaluation produced the same result on 512 new sequences.

### Why does order matter?

Take three cups labelled A, B and C. Swapping the left pair and then the right pair gives BCA. Reversing the instructions gives CAB. Given the moves, the model must predict which of six orders remains at the end.

Training sequences contained at most eight moves. Only the final order was labelled. Each batch contained six rows of Turkish text and two rows of symbolic questions. The same weights learned both tasks. Special tokens represented the moves.

### Fresh questions · correct predictions at 256 moves

- ÇINAR · each run · 512 / 512
- DeltaProduct + ProtoCE · 122 / 512
- Transformer · 90 / 512
- Transformer + ProtoCE · 0 / 512

The DeltaProduct variant uses a pre-projection readout. Each comparison model has one training run. We score the highest logit over 64,064 tokens. Choosing randomly among the six valid answers would give 16.67% accuracy.

### Scope of the result

Average accuracy fell to 89.02% on repeated move patterns. The five-object and Turkish language experiments below used separately trained models. Training ran on one Intel Arc A770.

## How ÇINAR stores state

Different sequences can end in the same order. Training similar outcomes to have similar states was insufficient. The model also needed a reason to separate different outcomes.

### Rotation, reset and readout

The four-layer S3 model alternates two memory blocks with local attention. Each memory block keeps eight small matrices. Every input produces ten angles and a retention coefficient per matrix. Ten plane rotations in five rounds form Q.

P(t) = λ(t) Q(t) P(t−1) + (1 − λ(t)) I      ·      Q(t) ∈ SO(5)      ·      P(0) = I

As retention approaches zero the state returns to identity. Q preserves length. With reset enabled the accumulated P can lose that property. Two gates regulate the contributions to sparse memory and the direct output independently.

### ProtoCE · training only

We read 200 values from the first memory block at each equals sign. For each answer, we average the states in the batch. When comparing a query with its own group, we remove that query from the average. Classes with fewer than two examples are excluded from this loss.

The score is negative mean squared distance divided by 0.04. We add half the cross-entropy of these scores to next-token loss. No extra inference parameters are required. At exact collapse the gradient can vanish, so state separation needs empirical checks.

### Counting state entries

At 256 tokens, sparse memory contributes 32,768 values, rotation matrices 400 and local keys and values 8,192. This gives 41,360 entries against 524,288 for full attention. The 12.7× ratio covers those entries only. Training memory and actual GPU use require separate measurements.

### Computational cost

The scan composes consecutive affine updates. For length T the parallel depth is logarithmic and the implementation performs O(T log T) work. The released attention code constructs a dense mask. Fixed state size alone gives no guarantee of constant working memory or faster inference.

## Three objects and Turkish text

The strongest state tracking came without extra weight on the final answer. The three runs averaged 1.8028 bits per byte on Turkish web text. The Transformer with ProtoCE had the lowest text loss.

### Exact order accuracy (%) and language loss (BPB)

| Model | BPB | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ÇINAR + ProtoCE | 1.8028 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| DeltaProduct + P (R) | 1.8049 | 85.83 | 51.67 | 35.00 | 30.00 | 31.67 | 23.33 |
| DeltaProduct + P (B) | 1.8040 | 15.83 | 16.67 | 19.17 | 17.50 | 15.00 | 10.83 |
| DeltaProduct | 1.8029 | 21.67 | 15.83 | 13.33 | 19.17 | 17.50 | 13.33 |
| Transformer + P | 1.7924 | 22.50 | 14.17 | 16.67 | 20.00 | 16.67 | 0.00 |
| Transformer | 1.7963 | 22.50 | 14.17 | 16.67 | 15.83 | 14.17 | 15.00 |

P denotes ProtoCE. On the hybrid DeltaProduct model we tried two loss locations. R reads the state before projection and B reads the first block output. Transformer uses block output. The Transformer that scored 15% at 256 moves used no auxiliary loss.

### The same three models under stress

| Seed | BPB | 256 moves | Periodic | After text |
|---|---:|---:|---:|---:|
| 0 | 1.8038 | 120 / 120 | 246 / 258 | 120 / 120 |
| 1 | 1.8022 | 120 / 120 | 214 / 258 | 120 / 120 |
| 2 | 1.8025 | 120 / 120 | 229 / 258 | 120 / 120 |

We repeated patterns of one, two or three moves to length 256. Mean accuracy was 89.02%. The other test placed 48 Turkish tokens between a previous game and a new 64-move game. This tests a change of context. Understanding events described in prose remains untested.

Training lasted 2,000 steps. All models shared the same 120 final questions per length, separate from development examples. Web BPB covers the first 40,960 targets. Controls used seed 0 only.

## Five objects, 120 possible orders

We asked two questions. What is the exact order of the five objects? Is the number of swaps needed to reach that order odd or even? Knowing the second answer leaves many possible orders.

### Exact order and parity (%)

| Moves | ÇINAR | DeltaProduct | Transformer | ÇINAR parity |
|---|---:|---:|---:|---:|
| 16 | 100.00 | 100.00 | 94.58 | 100.00 |
| 32 | 91.67 | 100.00 | 0.83 | 100.00 |
| 64 | 52.50 | 99.58 | 0.42 | 99.17 |
| 128 | 15.00 | 93.75 | 0.42 | 97.08 |
| 256 | 2.92 | 83.33 | 0.42 | 96.67 |
| 512 | 1.25 | 55.42 | 0.42 | 96.67 |
| 1024 | 2.08 | 15.42 | 0.83 | 97.08 |

Separate models trained without Turkish text on four adjacent swaps and an identity move. The first 800 steps used up to four moves, followed by 3,200 steps with up to 16. All three models used ProtoCE and one training seed.

Exact match uses the whole vocabulary. Parity uses the best of 120 valid outputs. At 1,024 moves DeltaProduct reached 53.33% parity and Transformer 57.92%. DeltaProduct retained the exact order more reliably at long lengths.

### All 120 moves, trained on one or two steps

| Moves | 4 | 8 | 16 | 32 | 64 | 256 | 1024 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ÇINAR (%) | 90.83 | 65.42 | 42.08 | 16.25 | 7.50 | 4.17 | 3.75 |

These are the final weights at step 3,000. Evaluation sampled 240 examples per length. The 14,400 possible pairs were not exhaustively scored. Intermediate peaks are excluded from this comparison.

## Predicting Turkish text

ÇINAR used slightly fewer bits per byte than KÖK-G on all four collections. The gap was largest on web text and smallest on news. Both models saw the same number of training tokens.

### Four collections · lower is better

| BPB | Web | Wiki | News | Noisy |
|---|---:|---:|---:|---:|
| KÖK-G | 1.2126 | 1.2453 | 1.5118 | 2.1203 |
| ÇINAR | 1.2080 | 1.2420 | 1.5116 | 2.1183 |

KÖK-G had 20.28 million parameters and ÇINAR 21.41 million. Each saw 6,144,000 tokens over 1,500 steps. ÇINAR also used a morphology cache and a surprise signal. The small differences cannot be assigned to any single layer.

### Updating memory with frozen weights

| BPB | Web | Wiki | News | Noisy |
|---|---:|---:|---:|---:|
| KÖK-G · static | 1.2032 | 1.2488 | 1.3802 | 2.1152 |
| KÖK-G · fast | 1.1927 | 1.2373 | 1.3606 | 2.0880 |
| ÇINAR · static | 1.1988 | 1.2455 | 1.3798 | 2.1131 |
| ÇINAR · fast | 1.1891 | 1.2345 | 1.3602 | 2.0855 |

We selected fast-memory settings on the first 300,000 bytes and scored the remaining region with and without adaptation. ÇINAR improved by 0.82% to 1.43%. Because the top table covers a different region, we calculate the gains only within this second table.

### State accounting

Three memory layers hold 49,752 entries. Local attention adds 12,672 keys and values for a total of 62,424. Full attention stores 589,824 entries at 256 tokens and 2,359,296 at 1,024. This excludes external count tables, document caches and fast memory.

## Rechecking the results

We checked the three leading models on CPU without retraining. Each input stopped at the equals sign. The model never received the answer token during this replay.

### What changed across experiments?

The first prototype used separate runs for state tracking and associative recall. ÇINAR v1 reached 80.1% at 64 moves and 96.8% on recall with 64 key-value pairs. DeltaProduct scored 35.9% and 73.4%. These separate trainings do not establish both skills in a single checkpoint.

We reserved separate symbol IDs in v2.4. The dual-gate model retained substantial state between questions. In v2.6, minimizing only within-class distance allowed distinct answers to converge. In v2.7 the loss also compares across answer classes.

### Reproduction

Use the v27_proto_000_05 checkpoints with suffixes t0, t1 and t2. Run evaluate_s3.py at length 256. For the fresh trial set the split to cinar_release_check_01 and the count to 512. The six replay records are in cpu_replay_256.json.

Run verify_weights.py to compare the release files with the SHA-256 manifest. See docs/ARCHITECTURE.md for the model and docs/RUNNING.md for commands. Exact Turkish training requires the external corpus, tokenizer and count tables.

### Next experiment

Can the model replace an old rule while preserving a valid exception in a long Turkish document? Testing this requires natural documents, additional training seeds and controls with matched budgets.

### Code and experiment records

The shared model is in s3_model.py. See sinav_v27_proto.py for training, sinav_v27_bazlar.py for controls and sinav_s5_kesin.py for the five-object task. The Turkish text experiments use cinar.py and hizli_bellek.py.

## Krohn–Rhodes and label-free ProtoCE

S3 and S5 contain only reversible permutations. Real program tracing adds irreversible overwrites (SET) and state-dependent branches (IF). In addition, v2.7 ProtoCE relied on the equals marker and six class IDs during training. We tested both questions directly.

### 27-state Krohn–Rhodes program tracing · 3.70% chance

| Model (%) | MIX12 | MIX64 | MIX256 | OVR64 | BRN32 | CARRY |
|---|---:|---:|---:|---:|---:|---:|
| ÇINAR (native) | 86.7 | 50.4 | 50.4 | 97.4 | 23.0 | 3.3 |
| ÇINAR + ProtoCE | 78.5 | 44.4 | 34.8 | 95.2 | 18.9 | 2.6 |
| DeltaProduct + ProtoCE | 97.0 | 48.1 | 21.9 | 87.0 | 27.8 | 4.8 |
| Transformer + ProtoCE | 84.1 | 15.9 | 8.9 | 58.9 | 10.0 | 3.7 |

Training used up to 12 instructions with zero intermediate labels. Native ÇINAR stayed flat at 50.4% from 64 to 256 steps and reached 97.4% on 64-step selective overwrite (OVR64). Unreset 256-step nested branching (CARRY) remained at 3–5% chance for every model.

### Label-free SSL-ProtoCE · 64K Turkish + S3

| SSL-ProtoCE | BPB | 8h | 16h | 64h | 256h | Filler |
|---|---:|---:|---:|---:|---:|---:|
| Naive blind SSL | 1.8600 | 35.0 | 32.5 | 0.0 | 18.3 | 12/120 |
| SSL (0.02<H<1.95) | 1.8335 | 100.0 | 98.3 | 75.8 | 29.2 | 84/120 |
| SSL (H<1.95 · full) | 1.8346 | 100.0 | 100.0 | 100.0 | 100.0 | 66/120 |

With the equals marker and class IDs removed, gating SSL-ProtoCE purely by low predictive entropy (H<1.95) reached 100.0% (120/120) at 256 moves. On pure Turkish prose ungated SSL raised BPB from 1.7505 to 1.7978, while the entropy gate filtered most prose noise.

## Scaling from 59M to 150M and SFT

Finally we scaled the hybrid architecture to 59.13M and 151.85M parameters on a single Intel Arc A770 16GB. Both runs trained under an identical budget (14.75M clean filtered Turkish pre-training tokens followed by 1,400 steps of Turkish Q&A fine-tuning).

### Equal-budget scaling (14.75M tokens)

| Model | Param | O(1) state | Val BPB | SFT Loss |
|---|---:|---:|---:|---:|
| ÇINAR-59M (d=512, n=8) | 59.13M | 328,480 | 1.4627 | 5.4396 |
| ÇINAR-150M (d=832, n=12) | 151.85M | 738,480 | 1.4403 | 5.2685 |

### Validation BPB across training steps

| Model · Val BPB | 400 | 800 | 1200 | 1600 | 2000 | 2400 |
|---|---:|---:|---:|---:|---:|---:|
| ÇINAR-59M | 1.8112 | 1.6571 | 1.5614 | 1.5087 | 1.4792 | 1.4627 |
| ÇINAR-150M | 1.8066 | 1.6527 | 1.5506 | 1.4931 | 1.4587 | 1.4403 |

The 151.85M-parameter ÇINAR-150M trained at 3.94 GB peak VRAM (B=6) with fixed O(1) state 110x smaller than a full-attention KV cache at 4,096 tokens. The BPB advantage over 59M widened monotonically at every checkpoint to -0.0224 BPB, alongside a -0.1711 SFT validation loss drop.

### Live Turkish Q&A: honest assessment

On a 12-question live Turkish probe, ÇINAR-150M produced smoother conversational replies and topic-relevant explanations for AI and photosynthesis. However, 14.75M pre-training tokens (~0.1 tokens/parameter) is far below Chinchilla scale, so factual hallucinations persisted on geography and history questions. All raw outputs are archived in results/cinar_150m_ornekler.json.

[Historical experiment notes](https://github.com/ef777/cinar-lm/tree/e9b3c41/docs)
