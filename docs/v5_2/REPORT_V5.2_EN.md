# ÇINAR V5.2 — A Learned Neural Processor Inside a Language Model

_Research report · branch research/v5.2 · built 2026-12-30 03:16 · Intel Arc A770 16 GB · all headline numbers read from raw JSON_

## Abstract

ÇINAR plugs a small, learned **neural processor** into a 161M-parameter Turkish language model trained from scratch on a single consumer GPU. While reading text the model emits its own instructions to the processor (SET, COPY, SWAP, ADD, IF, …); the processor executes them in a fixed-size register state; the answer is still produced by the language model's own output head. At inference there is **no** external Python, parser, symbolic solver or oracle.

* **Program language (V5.2a+, test, 3 seeds):** the bridge matches the oracle-packet ceiling — IID Py/TR 97.8/97.4, numeric 96.7/96.9; random processor 5.5/7.0.
* **Natural-Turkish variable questions (P8b → Ext. 1 → Ext. 2):** official OOD (unseen names + 2–3× longer) 28.1 → 57.4 → **84.6** (LM only 20.5; equal-supervision no-processor 26.2). 3/3 seeds; pre-registered verdict **PARTIAL** (G8b-1..4 passed; G8b-5: with the processor idle, 2 of 50 graph questions lost, measured with the evidence gate off).
* **The language model is preserved:** Turkish BPB with the bridge on 1.6034 (base 1.6034); with the evidence gate, interference on non-program questions is zero.
* **Constant memory:** with the exact streaming engine, peak VRAM 353.0 → 353.0 MB from L=1,024 to 65,536 tokens; non-KV state 418,604 B (< 500 KB).

> This is a research prototype; tasks are synthetic/parametric and no general-benchmark (HumanEval, GSM8K) claim is made. Failed pre-registered experiments are reported, not deleted.

## 1. Architecture

* **Body:** CinarV5LM 161.3M (d=832, 12 blocks): even blocks are S3 memory with Lie SO(5)/HP-SO(6) scans + hippocampal delta memory, odd blocks are W=64 sliding-window attention; monoid slot and SoftStack layers. Weights stay FROZEN throughout V5.2 (SHA-256 verified).
* **Parser:** a mix of 14 layer features + 2-block SWA (d=256) + Horner number reader; one instruction packet per token (op, destination, source, immediate). Packet labels are used only in training.
* **Processor:** a learned tensor automaton (V5-A, 2,813 parameters; core v2), 4 registers × 6 bits (0–63) in these tasks, frozen; it steps only on the event tokens the model selects. A readout injects the queried register into the LM hidden state through a gate.
* **Symbol table (P8b Ext. 1/2):** a learned constant-memory name → register binding; the only fixed prior is 'name identity' (1–2 letter alphabetic token → fixed random vector). In Ext. 2 the pointer looks at 'which nearest name' rather than the token form.
* **Evidence gate (P8a):** injection is off until the processor has executed at least one instruction (hand-designed, documented rule).

## 2. Computation in a program language (V5.2a / V5.2a+)

![](fig/v52p_regimes_en.png)

| Model (Py / TR) | iid | len32 | len64 | len128 | struct | num_arith | num_held |
|---|---|---|---|---|---|---|---|
| V5.2a+ bridge | 97.8/97.4 | 92.8/95.1 | 88.4/91.8 | 86.6/85.7 | 64.5/74.9 | 96.7/96.9 | 96.2/95.4 |
| oracle-packet ceiling | 97.9/97.4 | 92.7/95.2 | 88.7/91.4 | 85.7/85.9 | 72.1/75.8 | 96.7/96.9 | 96.2/95.7 |
| random processor | 5.5/7.0 | 7.2/8.3 | 3.6/7.3 | 4.6/3.6 | 3.0/4.0 | 1.6/0.4 | 1.0/0.4 |
| V5.2a bridge | 91.9/95.4 | 85.5/86.5 | 79.3/82.0 | 70.7/71.2 | 52.7/73.6 | 67.8/68.6 | 39.3/39.8 |
| no processor | 24.6/20.2 | 16.3/20.4 | 17.3/18.8 | 17.7/14.3 | 3.5/3.5 | 12.6/9.1 | 6.6/8.7 |

_Test n=256/regime, mean of 3 seeds. Source: results/v5_2/v52a_plus/v52p_A_s*_test.json, results/v5_2/v52a/v52a_A_s*_test.json._

V5.2a (pre-registered) FAILED gates A1 (Python IID ≥ 95) and A4 (numbers ≥ 80); diagnosis showed two bottlenecks: error accumulation of the frozen core on long programs and context-dependent number reading. The separately pre-registered V5.2a+ (core v2 + Horner reader + decimal output) brought the bridge to the ceiling; but C1 (each of three core seeds flawless) remained FAIL: the seed-1 core is imperfect on equality comparison — the source of the large stds.

## 3. Natural-Turkish variable questions (P8b)

Task (V4 nl_vars): "Değişkenler: p=3, q=7, r=1, s=9. İşlemler: takas(p, s); r = q; q = (q + 2) mod 10; … Son durumda s kaçtır?" (Turkish: variables, operations, swap, final value of s?). Official OOD: names never seen in training (p, q, r, s) and 8–12 operations (training 2–5).

![](fig/nlvars_ladder_en.png)

| variant | iid | ood | ood_len | ood_name | seeds |
|---|---|---|---|---|---|
| P8b bridge | 46.7 | 28.1 | 26.2 | 32.2 | 1 |
| Ext. 1 bridge | 99.8 ± 0.0 | 57.4 ± 0.2 | 83.3 ± 4.3 | 91.1 ± 1.8 | 3 |
| Ext. 2 bridge | 99.8 ± 0.0 | 84.6 ± 3.1 | 99.2 ± 0.4 | 93.2 ± 2.1 | 3 |
| Ext. 2 oracle ceiling | 99.8 ± 0.0 | 98.7 ± 0.4 | 99.5 ± 0.2 | 99.9 ± 0.1 | 3 |
| Ext. 2 random processor | 32.7 ± 0.8 | 22.0 ± 0.4 | 23.5 ± 0.8 | 26.0 ± 1.0 | 3 |
| Ext. 2 no processor (equal supervision) | 34.0 ± 0.4 | 26.2 ± 0.6 | 26.7 ± 1.2 | 30.8 ± 1.7 | 3 |
| LM only | 30.7 ± 0.0 | 20.5 ± 0.0 | 21.1 ± 0.0 | 24.4 ± 0.0 | 3 |

_TEST n=512/regime. Source: results/v5_2/p8_integrated/p8b_test_nlvars{,_st,_st2}_s*.json._

* **Official 50-question NL_OOD nl_vars** (the 161M model's legacy evaluation; bridge off → on, evidence-gated): Ext. 1 28→64, 28→54, 28→60 (mean 59.3); Ext. 2 28→92, 28→82, 28→82.
* **P8b (pre-registered):** FAIL — the parser finds what to do perfectly but name → register binding is weak (dst 79%, src1 50%).
* **Ext. 1 (symbol table):** FAIL (G8b-1/2/5), OOD 57.4 — the remaining error comes from the tokenizer splitting a name differently by context: '(a' one token, '(' 'k' two tokens, ', s' merged. The pointer looks at the wrong name in swaps and misses COPYs in long programs.
* **Ext. 2 (name-rank pointer, the last hypothesis of the P8b line):** key = 'which nearest name'; OOD 84.6. 3/3 seeds; pre-registered verdict **PARTIAL** (G8b-1..4 passed; G8b-5: with the processor idle, 2 of 50 graph questions lost, measured with the evidence gate off).

Demo (CPU, Ext. 1 model): on the 9-operation question above the LM alone answers '3' (wrong), LM + processor '6' (correct); all 14 instructions the processor extracted from the text are correct. Command: python research/v5_2/demo/demo_cinar.py --model PN:p8b_bridge_st_s0 --soru "…"

## 4. The LM is preserved and an idle processor does not interfere (A6, P8a)

| domain | bridge off | on | on + evidence gate |
|---|---|---|---|
| nl_perm | 0.0 | 0.0 | 0.0 |
| nl_vars | 28.0 | 18.0 | 28.0 |
| nl_arith | 10.0 | 12.0 | 10.0 |
| nl_bool | 68.0 | 68.0 | 68.0 |
| nl_geom | 26.0 | 26.0 | 26.0 |
| nl_graph | 54.0 | 50.7 | 54.0 |

_V5.2a+ bridge, 6 NL domains × 50 questions, 3 seeds, CPU fp32. Source: results/v5_2/p8_integrated/diag_false_act_P{0,1,2}{,_ev1}.json._

A6 (bridge on, 3 seeds): Turkish BPB 1.6034 (base 1.6034); NL_OOD mean 27.4 (base 29.7); code IID 74.3 (base 75.0); V3.2 nine metrics identical — PASS. Source: results/v5_2/v52a/regress_*.json.

## 5. Memory and streaming (P9, A7)

**Correction:** V5-F's 'constant-memory streaming' was correct in memory but did not carry memory/monoid/stack states across chunks: token-by-token BPB 1.7553 vs full pass 1.7145, max |Δlogit| 8.46. The V5.2 exact engine: BPB 1.7145, max |Δlogit| 3.7e-05 (P9-1 PASS).

| L | peak VRAM MB (bridge on, exact) | prefill tok/s | decode tok/s |
|---|---|---|---|
| 1,024 | 353.0 | 464 | 3.99 |
| 4,096 | 353.0 | 583 | 4.72 |
| 16,384 | 353.0 | 571 | 4.63 |
| 65,536 | 353.0 | 574 | 4.88 |

_XPU Intel(R) Arc(TM) A770 Graphics, torch 2.15.0+xpu, bf16 LM + fp32 bridge, C=256. Source: results/v5_2/p9_stream/p9_xpu.json._

* Non-KV fixed state 418,604 B (P9-3 PASS); memory flat at 65K (P9-2 PASS); bridged streaming answers identical to the full pass but the bf16 logit difference exceeded tolerance (P9-4 FAIL).
* A fixed window / fixed state does not mean unlimited recall: training length is 256 tokens; BPB degrades for 16K–65K prefixes.
* XPU token-by-token decoding (bridge on ≈4–5 tok/s) is slower than CPU (15.1 tok/s, 4 threads, fp32): 4,194 Python calls per token — the bottleneck is kernel launch, not math.

## 6. Scorecard of the other phases

| phase | verdict | highlight | report |
|---|---|---|---|
| P1 syntax | pre-reg FAIL; it-2 PASS | learned indent counter to depth 3–8 (train ≤2) ≥ 96%; plain SWA 0% | p1_syntax/REPORT.md |
| P2-W width | PASS | frozen 6-bit core 6→32 bits 0 errors + margin certificate | p2_core/REPORT_width.md |
| P2 / P2-R reliability | FAIL / PARTIAL | flawless core 4/15 per init; verify-and-freeze needed | p2_core/REPORT_reliability.md |
| P3a loops | PASS | 104-param learned PC: ≤8 iterations → 63, nested 100% | p3_program/REPORT.md |
| P3c-a ISA-8 | PASS | V4 code_exec with oracle packets IID+OOD 100% | p3c/REPORT_a.md |
| P5 composition | FAIL | C4 27.8% (control 32.6) — line closed | p5_compose/REPORT.md |
| P6 adaptive | PARTIAL | +28.5 over equal-budget fixed; self-check FAIL | p6_adaptive/REPORT.md |
| P7a linear eq. | pre-reg PARTIAL; it-2 PASS | ood_coeff 3–8% → 99.0 | p7_math/REPORT.md |
| P7b polynomial | FAIL; Ext. 1 PASS | unseen tree 100% (control 52) | p7_math/REPORT_P7b.md |
| P7c physics | FAIL; Ext. 1 PASS | unit prior: pendulum error 1.21 → 0.006 (a prior, not discovery) | p7_math/REPORT_P7c.md |
| P8a | PASS | evidence gate removed NL loss | p8_integrated/REPORT_P8a.md |
| P9 | 1/2/3 PASS, 4 FAIL | exact streaming engine | p9_stream/REPORT_P9.md |
| V5.2a Phase B (joint training) | FAIL | with Turkish replay BPB 1.5964 (base 1.6034, no replay 1.6116); only failing criterion Py IID 92.2 = core ceiling 92.2 | V5.2a_REPORT.md |
| P3c-b 161M + V4 code_exec | PARTIAL | from raw text OOD 54.0% (no-processor control 21.0; LM alone 5.9); IID 77.4 < 90 (F1 parsing) | p3c/REPORT_b.md |
| V5.2b unified 161M | FAIL (R1 R2 PASS; R3 R4 R5 FAIL; R6 FAIL, R7 PASS) | Turkish 100% in 13 regimes; Python deep nesting 58.6 (seed-dependent count-gate shortcut) | v52b/REPORT.md |
| V5.2b it-2 (gate supervision) | FAIL (R1 R2 I2 I3 PASS; R3 R4 R5 I1 FAIL; R6 borderline PASS, R7 PASS) | shortcut removed but Python deep 72.0 < 90; gate half-open at true deep closures | v52b/REPORT_it2.md |
| P3b 161M + loop text | PASS (B1–B6, 3 seeds) | train ≤ 8 iterations → at 63 iterations Py 99.9 / TR 100.0; no-program 10.6, no-processor 17.8 (it32 Py); BPB 1.6035 | p3_program/REPORT_P3b.md |
| P4 supervision reduction | PASS; G4-F0 FAIL | 4,000 labelled programs (f=0.02) match full supervision: answer 94.1, correct chain 99.8; answer-only 9.7 = constant baseline; answer signal yields shortcuts (chain 0%) | p4_supervision/REPORT.md |

_Verdicts are each phase's pre-registered gates (research/v5_2/**/DESIGN*.md); numbers from those reports._

## 7. Honest limitations

* Intermediate labels are needed but few: 4,000 labelled programs match full supervision (P4); no learning from final answers alone (G4-F0 FAIL) — answer-verified pseudo-labels and answer gradients collapse to shortcuts.
* Deep nested Python blocks are seed-dependent (V5.2b, it-2 FAIL); with the P3b bridge per-question latency is ~4.9× (394 → 1,921 ms; core loop in Python).
* Task languages are synthetic/parametric; the 161M model's own NL ability is weak (NL_OOD mean ≈ 30%).
* Core training is sensitive to initialization; production protocol: train once, certify on exhaustive 0..63 + long programs, freeze.
* Composition (C4) and self-checking were not solved; those lines are closed.
* Structural priors are documented: 6-bit binary registers, name-identity vectors, the evidence-gate rule, digit splitting, unit prior (P7c).
* XPU training is non-deterministic; verdicts use 3 seeds. Two queue incidents (concurrent GPU job, wrong wait path) are recorded in the logs.

## 8. V6 / 500M — status

V6 (500M) training has NOT been started and will not be without the user's approval. Minimum conditions (agent brief §14): processor contribution on a real natural-language task (closest to proven with P8b Ext. 2), reproducible execution (verify-and-freeze protocol), preservation of old abilities (yes with a frozen body; with Turkish replay also under joint training, Phase B), 65K streaming (yes with the exact engine). The composition module should stay out of V6. The real bottleneck is data: the 161M model saw only ~55M Turkish tokens; 500M needs ~5–10B cleaned tokens. Detailed plan: research/v5_2/V5.2_FINAL.md; component decisions: research/v5_2/V6_ARCHITECTURE.md.

## 9. Reproduction

```
E:\code\turkce_llm\.venv\Scripts\python.exe -m unittest discover -s tests          # 121/121
python research/v5_2/p8_integrated/train_p8b.py --seed 0 --symtab 2 --tag _st2          # Ext. 2, A770 ~50 min
python research/v5_2/p8_integrated/eval_p8b.py --seed 0 --part nlvars --n 512 --tag _st2
python research/v5_2/p8_integrated/summarize_p8b.py --tag _st2                          # gates from raw JSON
python research/v5_2/demo/demo_cinar.py --model PN:p8b_bridge_st_s0 --soru "..."
C:\Python314\python.exe docs/v5_2/build_v52_report.py                                  # this report
```

> Live status: research/v5_2/CURRENT_STATE.md · phase reports: research/v5_2/**/REPORT*.md · raw results: results/v5_2/**. Weights (E:\cinar_cikti\v5_2\) are not uploaded to GitHub in this revision.
