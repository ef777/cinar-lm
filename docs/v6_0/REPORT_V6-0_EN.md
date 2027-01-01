# ÇINAR V6-0 — local continued training of the 161M model and bridge adaptation

_2027-01-01 · single Intel Arc A770 (16 GB) · pre-registration research/v6/DESIGN_V6_0.md (Ext. 1–5) · full report (Turkish) research/v6/REPORT_V6_0.md · all numbers from raw JSON (results/v6/v6_0/)_

## 1. Summary

The same 161M architecture (ÇINAR V5: a fixed-memory, state-tracking language model with a learned processor bridge) was trained for 9.6 more hours on 134.2M new tokens. Turkish BPB fell **1.6496 → 1.1350** (new validation set) and **1.6034 → 1.1775** (161M's own canonical set); memory stayed flat to 65K tokens. State-tracking scores held above their thresholds, two of them exactly at the threshold. The processor bridge collapses on the new body without adaptation; a 1,000-step adaptation warm-started from the best bridge reaches **98.89%** on unseen natural-Turkish questions (3 data orders, equal to the oracle ceiling).

| Gate | Metric | 161M | V6-0 | Threshold | Result |
|---|---|---|---|---|---|
| G1 | v6_val1024 BPB | 1.6496 | 1.1350 | ≤ 1.600 | PASS |
| G2 | canonical / full1024 BPB | 1.6034 / 1.5756 | 1.1775 / 1.1431 | ≤ base | PASS |
| G3 | NL_OOD avg. | 29.67 | 28.33 | ≥ 26.67 | PASS |
| G3 | V3.2 5 objects k4 mc | 79.17 | 70.83 | ≥ 70.83 | PASS (at threshold) |
| G3 | V3.2 5 objects k4 parity | 100.00 | 100.00 | ≥ 91.67 | PASS |
| G3 | V3.2 register mc | 25.00 | 15.00 | ≥ 15.0 | PASS (at threshold) |
| G4 | peak VRAM change 1K → 65K tokens | — | 0.0 MB | ≤ 5 MB | PASS |
| G5 | bridge OOD, 3-seed mean (300 steps) | 84.57 | 88.35 | ≥ 81.57 | PASS |

_Pre-registered gates. Body: PASS, bridge (G5): PASS. Source: results/v6/v6_0/V6_0_SUMMARY.json._

## 2. What was done

* **Start:** the V5 161M weights (161.3M parameters), strict load; same architecture, context 512 → 1,024 only.
* **Data:** a 400M-token new mix (FineWeb2-HQ Turkish, Turkish Wikipedia, FineWeb-Edu, FineMath, 2% synthetic state tracking), 20.3M tokens of permissively licensed GitHub Python, and 161M's old 55M-token Turkish data against forgetting; every step adds a replay batch from the old task mix.
* **Recipe:** T=1,024, 65,536 tokens per step, Muon + AdamW, WSD schedule, bf16. The evaluated model is the last step; no checkpoint picking.
* **Speed:** two mathematically identical speed-ups were on: fast delta and blocked sliding-window attention (relative difference to the reference in the start-of-training self-check 4.9e-07 and 1.7e-07). Blocked attention + micro-batch 4 made the forward+backward step 1.68× faster (results/v6/v6_0/bench_xpu.jsonl).
* **Run:** 2,047 steps, 134.2M tokens, 9.60 hours, no interruption.

## 3. Turkish language modelling

![](fig/bpb_curve_en.png)

| Step | Tokens | temiz_kanonik | temiz_tam1024 | v6_val1024 |
|---|---|---|---|---|
| 0 (161M) | 0.0M | 1.6034 | 1.5756 | 1.6496 |
| 406 | 26.6M | 1.3130 | 1.2873 | 1.2981 |
| 861 | 56.4M | 1.2577 | 1.2275 | 1.2368 |
| 1,326 | 86.9M | 1.2265 | 1.1966 | 1.2078 |
| 1,789 | 117.2M | 1.1995 | 1.1684 | 1.1787 |
| 2,047 (final, full set) | 134.2M | <b>1.1775</b> | <b>1.1431</b> | <b>1.1350</b> |

_BPB (lower is better). Interim measurements are for monitoring only. Source: results/v6/v6_0/logs/train_log.txt, V6_0_SUMMARY.json._

The curve was still falling during the final 20% learning-rate decay: **the model is not saturated**. Before reading such a large drop, leakage was checked: 1.82% and 0.79% of validation 13-grams appear in training (mostly from old data that 161M had also seen); even full memorisation would move BPB by less than 0.02. Context: 161M had been trained on a single ~55M-token Turkish corpus, so the size of the drop shows how data-starved the base was.

## 4. Other abilities (bridge off)

| Metric | 161M | V6-0 |
|---|---|---|
| Natural-language reasoning NL_OOD avg. (n=25/domain) | 29.67 | 28.33 |
| Adaptive thinking k0 → k2 | 2.67 → 32.00 | 4.00 → 29.33 |
| V3.2 5 objects k4 mc / parity | 79.17 / 100 | 70.83 / 100 |
| V3.2 5 objects k8 mc / parity | 25.00 / 100 | 12.50 / 100 |
| V3.2 register mc / free-form | 25.0 / 20.0 | 15.0 / 10.0 |
| Synthetic code tasks IID avg. | 75.00 | 85.42 |
| Synthetic code tasks OOD avg. | 18.75 | <b>70.83</b> |
| Code execution (exec) OOD | 4.17 | 4.17 |
| Peak VRAM, exact streaming 1K / 65K tokens (bridge on) | — | 354.5 / 354.5 MB |

_Source: results/v5_2/v52a/regress_base.json ↔ results/v6/v6_0/v52a/regress_base.json, p9_stream/p9_xpu.json._

* Parity was fully kept; most multiple-choice state-tracking items regressed (small samples, one item is 3–5 points). The replay batch protected these abilities, but not completely.
* The code gain most likely comes from the 20M GitHub Python tokens. The tasks are synthetic; this is not a HumanEval-like result. Code execution did not change: computation still needs the processor bridge.

## 5. Processor bridge

The bridge is a learned parser inside the language model plus a frozen algebraic processor; there is no external tool at inference. Task: natural-Turkish variable tracking ("let x be 5, add x to y…"). The official OOD combines variable names never seen in training (p–s) with longer programs (8–12 steps). Ceiling: oracle commands instead of the parser.

![](fig/bridge_ladder_en.png)

| Variant | s0 / s3 | s1 / s4 | s2 / s5 | Mean bridge | Mean ceiling |
|---|---|---|---|---|---|
| V5.2: old body, no extra training | 88.67 | 83.79 | 81.25 | 84.57 | 98.70 |
| D0: new body, no adaptation | 21.09 | 21.48 | 21.68 | 21.42 | 22.59 |
| G5: new body + 300 steps | 95.51 | 85.35 | 84.18 | <b>88.35</b> | 96.36 |
| D1: old body + 300 steps | 95.31 | 92.77 | 83.79 | 90.62 | 98.83 |
| Ext. 4: new body + 1,000 steps | 98.44 | 82.03 | 85.74 | 88.74 | 97.92 |
| Ext. 5: new body + 1,000 steps, always from the s0 bridge | 99.22 | 99.02 | 98.44 | <b>98.89</b> | 98.96 |

_Test n=512. Ext. 5 columns are seeds 3 / 4 / 5. Controls (random processor ~21–24, no processor ~25–28, LM only ~21) stay at baseline in every run. Source: results/v6/v6_0/p8_integrated/, d1_eski_govde/, results/v5_2/p8_integrated/._

* **D0:** the old bridge collapses on the new body without training (even the ceiling is ~22%). The reader reads the body's internal representations, so every body change needs an adaptation.
* **D1:** the same 300 steps on the old body give 90.62. The G5 gain comes from the extra training, not from the new body; by the pre-registered rule we cannot say "the new body improved the bridge".
* **Ext. 4:** 1,000 steps did not move the mean; seed 0 solves the combined shift, seeds 1 and 2 do not. The problem is the parser's event selection (table below).

| OOD split (bridge) | V5.2 old body s0 / s1 / s2 | Ext. 4 s0 / s1 / s2 | Ext. 5 s3 / s4 / s5 |
|---|---|---|---|
| IID | 99.8 / 99.8 / 99.8 | 99.8 / 99.8 / 99.8 | 99.8 / 99.8 / 99.8 |
| longer programs only | 99.6 / 98.6 / 99.2 | 99.2 / 98.6 / 99.4 | 99.6 / 99.4 / 99.2 |
| new names only | 96.1 / 92.4 / 91.2 | 99.6 / 94.1 / 94.5 | 99.4 / 100.0 / 99.8 |
| both (official OOD) | 88.7 / 83.8 / 81.2 | 98.4 / 82.0 / 85.7 | 99.2 / 99.0 / 98.4 |
| both, event selection exactly right | 51.4 / 42.6 / 30.3 | 96.1 / 38.7 / 42.6 | 97.3 / 99.2 / 99.4 |

_Test n=512, from the raw p8b_test_nlvars_*.json files._

**Ext. 5 (pre-registered before the run):** three new data orders all started from the old body's seed-0 bridge. The rule was "inheritance if at least 2 of 3 seeds reach ≥ 95"; the result is 3/3 → **inheritance from the warm start**. Good generalisation comes from the starting bridge, not from training luck. Pre-registered selection (highest final-step validation OOD among the six new-body 1,000-step bridges): **_ws0_s4** (validation 100.0) → test **99.02**. This is the recommended V6-0 bridge; the official G5 verdict is unchanged.

> Limits: seeds 3–5 are not independent initialisations; all three start from one bridge, so the result means "robust to data order", not "works from any initialisation". s0 was chosen as the start after the Ext. 4 test results had been seen; validation gives the same choice (old bridges' validation OOD 89.84 / 84.38 / 79.69).

## 6. Text samples

| Prompt | 161M | V6-0 |
|---|---|---|
| Türkiye'nin en uzun nehri | olan 5.8 m2 ve 5.8 m2'ye yakın parktır. Manzarada "En yüksek dağ"tır. Bu park, 3.8 m2'de bu ağaçtan başka bir ağaçt… | olan Seyhan Nehri'nde doğan, 3.5 milyon nüfuslu bir köy olan Seyhan Nehri'nde doğan ve 3 milyar nüfuslu bir ova ola… |
| Bugün hava çok güzel olduğu için | bu hava çok sıcak ve soğuk, kışları çok soğuk ve kışları çok sıcaktır. Dışarıda, yazlar çok sıcaktır, yazlar çok sı… | bu uçuştan sonra hava çok sert olduğu için bu uçuşa devam edemedim. Dünya'nın Çekirdeği Dünya'nın çekirdeği Dünya, … |
| Fotosentez, bitkilerin | , suyu ve besinlerini korumasını sağlayan bir ışıkla bir ışıkla enerji kazandırmasını sağlar. Bu ışıkla ışıkla elek… | büyüme hızını ve büyümesini ve gelişimini olumlu yönde etkiler. Dana, yaprak ve yapraklarda bulunan çeşitli maddele… |
| Osmanlı İmparatorluğu'nun kuruluşu | Hinduçka Hinduçka (d. 16 Şubat 1972), Japon futbolcudur. JC forma giymektedir. Dış bağlantılar 1982 doğumlular Yaşa… | ve bağımsızlık ilanı, 15. yüzyılın başlarına kadar varlığını sürdürmüştür. Osmanlı Devleti, 3. Dünya Savaşından son… |

_The first 4 prompts in file order (fixed before training, no picking); temperature 0.8, top-k 40, no bridge. All samples: results/v6/v6_0/samples.md._

V6-0 is clearly more fluent and stays on topic, but it is still a small language model: facts are often wrong (Turkey's longest river is the Kızılırmak, not the Seyhan) and greedy decoding falls into repetition. It is a text-continuation model, not a chat assistant.

## 7. Lessons for V6

* Continued training is very efficient: ~9.6 hours on one A770 cut Turkish BPB by 31%, and the model is not saturated.
* The share of state-tracking data should grow: 2% synthetic data plus replay did not fully keep the multiple-choice items.
* Bridge recipe: when the body changes, warm-start from the best validation bridge, adapt for 1,000 steps, and pick among a few data orders by validation (~50 min per seed). A from-scratch bridge chain (~13–15 hours) is unnecessary.
* Code writing rose quickly with GitHub data; code execution did not. Computation still needs the processor bridge.

> Weights are not in the repository: body E:\cinar_cikti\v6\v6_0\cinar_v6_S161_final.pt, bridges E:\cinar_cikti\v6\v6_0\kopru\. Pre-registration research/v6/DESIGN_V6_0.md; summary generator research/v6/summarize_v6_0.py; this document's generator docs/v6_0/build_v6_0_report.py.
