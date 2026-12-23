# ÇINAR v3.0 · Experiment ledger

[README](../README.md) · [PDF](CINAR_Technical_Report_EN.pdf) · [JSON](../results/) · [Model](ARCHITECTURE.md) · [Code](RUNNING.md) · [Weights](WEIGHTS.md) · [CPU](../results/audit/) · [Q&A](ANSWERS.md)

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

## Program tracing and language trials

Three registers admit 27 states. Training used at most 12 instructions and only final answers. A correct prediction must recover all three register values.

### Original runs · exact state accuracy (%)

| Model | MIX 12 | MIX 64 | MIX 256 | OVR 64 | BRN 32 | CARRY 256 |
|---|---:|---:|---:|---:|---:|---:|
| ÇINAR | 86.7 | 50.4 | 50.4 | 97.4 | 23.0 | 3.3 |
| ÇINAR + P | 78.5 | 44.4 | 34.8 | 95.2 | 18.9 | 2.6 |
| DeltaProduct + P | 97.0 | 48.1 | 21.9 | 87.0 | 27.8 | 4.8 |
| Transformer + P | 84.1 | 15.9 | 8.9 | 58.9 | 10.0 | 3.7 |

P denotes ProtoCE. MIX combines operations, OVR tests selective overwrites, BRN emphasizes branching and CARRY allows no new assignments after initialization. Each cell covers 270 programs. Original sampling depended on Python process hashing. The next page uses fixed samples.

### Entropy thresholds · original runs

| Method | BPB | 8 (%) | 16 (%) | 64 (%) | 256 (%) | 96 + 64 |
|---|---:|---:|---:|---:|---:|---:|
| SSL τ = 0.04 | 1.8600 | 35.0 | 32.5 | 0.0 | 18.3 | 12/120 |
| SSL τ = 0.08 | 1.8399 | 13.3 | 13.3 | 15.8 | 14.2 | 20/120 |
| 0.02 < H < 1.95 | 1.8335 | 100.0 | 98.3 | 75.8 | 29.2 | 84/120 |
| H < 1.95 | 1.8346 | 100.0 | 100.0 | 100.0 | 100.0 | 66/120 |

The final column scores 64 moves after 96 Turkish tokens. There are 120 trials per length. The original v2.7 evaluation used a different context, with a previous question followed by 48 Turkish tokens and a new question.

### Scaling experiment · one run per size

| Model | Parameters | State | BPB | SFT loss |
|---|---:|---:|---:|---:|
| 59M | 59131264 | 328480 | 1.4627 | 5.4396 |
| 150M | 151852800 | 738480 | 1.4403 | 5.2685 |

State counts estimated entries. SFT loss uses the monitored validation sample. The final two pages cover separate checks and prompt overlap.

## Tracing the first instruction

We changed only the first assignment to register A, setting it to 0, 1 or 2. The next 255 commands stayed identical within each group. ÇINAR with ProtoCE recovered all three registers for all three variants in 71 of 90 groups.

### 256 commands · 90 triplets, 270 programs

| Model | A / 270 | ABC / 270 | 3 × A / 90 | 3 × ABC / 90 |
|---|---:|---:|---:|---:|
| ÇINAR + ProtoCE | 268 | 229 | 88 | 71 |
| ÇINAR | 240 | 210 | 60 | 52 |
| DeltaProduct + ProtoCE | 238 | 125 | 64 | 28 |
| Transformer + ProtoCE | 132 | 73 | 0 | 0 |

Only B and C change after the first instruction. Column A tests retention. ABC requires all three registers. The last two columns count groups for which all three starting assignments were answered correctly.

### Separate CPU evaluation · 270 programs per column

| Model | MIX 64 | MIX 256 | OVR 64 | BRN 32 | CARRY 256 |
|---|---:|---:|---:|---:|---:|
| ÇINAR + ProtoCE | 132 | 92 | 258 | 49 | 13 |
| ÇINAR | 146 | 124 | 263 | 57 | 17 |
| DeltaProduct + ProtoCE | 140 | 58 | 218 | 77 | 5 |
| Transformer + ProtoCE | 46 | 34 | 154 | 28 | 11 |

ÇINAR without the auxiliary loss led on mixed programs and selective writes at 64 commands. ProtoCE helped on the separate 256-command first-value test. DeltaProduct led on short branching programs. All struggled on CARRY without reassignments after initialization.

For 219 of 270 mixed programs, the last 32 instructions mapped all 27 possible incoming states to the same outcome. MIX accuracy alone is weak evidence of long retention. This diagnostic used the exact transition table.

## What does the entropy gate change?

The auxiliary loss does not look up the equals sign or a list of six classes. The training sequences still contain special move symbols, the equals sign and the correct answer token.

### Matched questions · correct out of 120

| Condition | L64 | 48 + 64 | 96 + 64 | L256 |
|---|---:|---:|---:|---:|
| H < 1.95 | 120 | 51 | 65 | 120 |
| 0.02 < H < 1.95 | 91 | 90 | 91 | 35 |
| ProtoCE v2.7 | 120 | 120 | 120 | 120 |
| Control | 32 | 25 | 26 | 17 |

The prefix columns add 48 or 96 Turkish tokens before a 64-move sequence. Unlike the earlier separate protocols, all models received the same moves. We withheld the answer and decoded over the full vocabulary. Each checkpoint used training seed 0.

### Changing the input format at 256 moves

| Model | Standard | 96 prefix | No “=” | Six choices |
|---|---:|---:|---:|---:|
| H < 1.95 | 120 | 52 | 0 | 23 |
| ProtoCE v2.7 | 120 | 120 | 0 | 15 |

The final two columns read the last move after removing the equals sign. Only the last column restricts decoding to six valid answers. Removing the delimiter changes the expected next token. This intervention cannot establish loss of the internal state.

### Language prediction and scope

In the original runs, removing the lower entropy threshold raised 256-move accuracy from 35/120 to 120/120, while prefixed 64-move accuracy fell from 84/120 to 66/120. Web BPB rose from 1.8335 to 1.8346. The ungated loss on Turkish alone also increased BPB from 1.7505 to 1.7978. The causes remain open.

## 59 million and 152 million parameters

At equal training token counts, the larger model achieved lower validation BPB at all six recorded steps. One run per size and two sizes are insufficient to infer a general scaling law.

### Pretraining · bits per byte, lower is better

| Step | 59.13M | 151.85M | Difference |
|---|---:|---:|---:|
| 400 | 1.8112 | 1.8066 | -0.0046 |
| 800 | 1.6571 | 1.6527 | -0.0044 |
| 1200 | 1.5614 | 1.5506 | -0.0108 |
| 1600 | 1.5087 | 1.4931 | -0.0156 |
| 2000 | 1.4792 | 1.4587 | -0.0205 |
| 2400 | 1.4627 | 1.4403 | -0.0224 |

Each run processed 2,400 × 24 × 256 = 14,745,600 target tokens. One of 24 rows per step came from question-answer data. The larger model received 0.097 tokens per parameter. Optimization settings also changed, so size alone cannot explain the entire gap.

### Separate check · 96 validation questions

| Model | Before SFT | After SFT | Difference |
|---|---:|---:|---:|
| 59M | 5.3498 | 5.2471 | -0.1027 |
| 150M | 5.2310 | 5.0722 | -0.1588 |

We measured mean negative log likelihood on the same 4,662 answer tokens after excluding questions seen verbatim in training or monitored validation. This score does not evaluate factual accuracy. Similar passages in the pretraining corpus were not screened.

The larger model has an estimated 738,480 state entries. The position table spans 512 tokens and generation uses up to 480. The 4,096-token comparison is theoretical. Device memory and performance at long contexts require separate measurements.

## How to read the chat samples

Eleven of the original twelve prompts occur verbatim in the training file. We treat them as demonstrations. None of the twelve new questions had an exact match in either the training or validation question sets.

Of 1,466 validation entries, 27 had a training question match. One was drawn in the first 160 validation draws. The separate 96-example check on page 10 excluded overlapping questions.

### First three fresh questions · excerpts in Turkish

### Türkiye Cumhuriyeti hangi şehirden yönetilir? Sadece şehir adını yaz.

59M  /  Atıklı, Atıklı.

150M  /  Bu bir şehir, nüfus açısından ülkenin nüfusu yaklaşık 4.5 milyondur.

### Osmanlılar İstanbul’u hangi yılda fethetti? Yalnızca yılı yaz.

59M  /  Bu yılda, 10.000 dolar olan 5.000 $ (0.000) dolardır.

150M  /  Bu gece, 13. yüzyılda yaşamış olan eski kaledir.

### Güneş çevresinde dönen gezegenlerden boyutu en büyük olan hangisidir?

59M  /  Güneş'in etrafında döndürülebilen, Güneş'in etrafında bir gezegendir.

150M  /  Güneşte bulunan gezegenlerden en büyük olan gezegenlerden biridir.

### Scope of these results

Both models used greedy decoding with a 1.10 repetition penalty, trigram blocking and a 40-token limit. The small prompt set is qualitative. See docs/ANSWERS.md for full outputs and short reference answers.

These results explore Turkish text prediction at a limited token budget and synthetic program tracking in separate models. The larger model still needs its own symbolic evaluation and broader tests of conversational reliability.

## 150M reasoning vs. Qwen2.5-3B

We evaluated natural-language Turkish state tracking and logic under an identical zero-CoT direct-answer protocol, comparing 151.85M ÇINAR-150M-Akıl v1 (39.3M tokens, SSL-ProtoCE) directly against the 20x larger 3.09B Qwen2.5-3B-Instruct across seven zero-overlap batteries.

### Natural Turkish zero-CoT reasoning · % accuracy

| Task | Rand | 150M Base | Akıl v1 | Qwen-3B |
|---|---:|---:|---:|---:|
| 3-Obj 1h / 2h / 4h | 16.7 | 30 / 13 / 13 | 100 / 100 / 30 | 56.7 / 10.0 / 3.3 |
| 5-Obj 1h / 2h / 4h | 0.8 | 0 / 0 / 0 | 100 / 100 / 70.8 | 0 / 0 / 0 |
| 5-Obj 8h (Parity) | 0.8 | 0.0 | 16.7 (P:100) | 0.0 (P:94) |
| Register 3-step | 25.0 | 20.0 | 90.0 | 25.0 |
| Ordering 3-item | 33.3 | 41.7 | 45.8 | 79.2 |
| Syllogism / Logic | 50.0 | 50.0 | 62.5 | 93.8 |
| Arithmetic 2 / 4 step | 25.0 | 25.0 / — | 30.0 / 25.0 | 70.0 / 15.0 |

While 3.09B Qwen2.5-3B excelled on syllogisms (93.8%) and ordering (79.2%), without external CoT it collapsed to 10.0% at 2-move 3-object, 0.0% across all 5-object lengths, and 25.0% on 3-step register tracing. The 20x smaller ÇINAR-150M-Akıl v1 reached 100% at 1–2h and 70.8% at 4h on 5-object (100% parity) and 90.0% on register tracing.

### Mechanistic finding: Post-attention SO(5) (v2)

Auditing v1 weights revealed that hooking SSL-ProtoCE pre-attention at b[0].lie left post-attention gates b[2..10] shut at 0.05 because natural-language moves span ~10 tokens. Moving SSL-ProtoCE to post-attention b[2].lie + b[4].lie in v2 cut SSL loss 3x (0.376) and improved clean Turkish val BPB to 1.4019.

[Historical experiment notes](https://github.com/ef777/cinar-lm/tree/e9b3c41/docs)
