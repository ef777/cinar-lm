# P8b_st2 — doğal-dil `nl_vars` işlemciyle (161M LM) — ÖZET (otomatik, ham JSON)

TEST, n=512/rejim, gen = LM çıkış başının ürettiği cevap (öğretmen zorlamalı tam eşleşme = açgözlü). reg = işlemci durumu (işaretli) mod 10. Tohum ortalaması ± std.

Tohumlar: [0, 1, 2]

| varyant | iid | ood | ood_len | ood_name |
|---|---|---|---|---|
| `bridge` | 99.8 ± 0.0 | 84.6 ± 3.1 | 99.2 ± 0.4 | 93.2 ± 2.1 |
| `bridge@oracle` | 99.8 ± 0.0 | 98.7 ± 0.4 | 99.5 ± 0.2 | 99.9 ± 0.1 |
| `randproc` | 32.7 ± 0.8 | 22.0 ± 0.4 | 23.5 ± 0.8 | 26.0 ± 1.0 |
| `noproc_e2e` | 34.0 ± 0.4 | 26.2 ± 0.6 | 26.7 ± 1.2 | 30.8 ± 1.7 |
| `v52p_zeroshot` | 18.2 ± 6.8 | 11.1 ± 5.3 | 14.2 ± 4.9 | 12.3 ± 5.1 |
| `lm_only` | 30.7 ± 0.0 | 20.5 ± 0.0 | 21.1 ± 0.0 | 24.4 ± 0.0 |

İşlemci durumu / bölütleme (bridge): iid: reg 100.0 ± 0.0, seg 100.0 ± 0.0; ood: reg 85.5 ± 2.9, seg 41.4 ± 8.7; ood_len: reg 99.7 ± 0.2, seg 98.6 ± 1.1; ood_name: reg 93.4 ± 2.0, seg 74.2 ± 8.4

## Program testi (V5.2a+ unutma ölçümü, n=256, gen %)

| tohum | hücre | V5.2a+ | P8b | fark |
|---|---|---|---|---|
| s0 | 8 | 99.81 | 99.95 | +0.15 |
| s1 | 8 | 88.72 | 89.50 | +0.78 |
| s2 | 8 | 99.61 | 99.85 | +0.24 |

## Resmî NL_OOD (regress soruları, n=50/alan): köprü kapalı / açık

| tohum | nl_vars | nl_perm | nl_arith | nl_bool | nl_geom | nl_graph |
|---|---|---|---|---|---|---|
| s0 | 28 / **92** | 0 / 0 | 8 / 16 | 68 / 68 | 24 / 26 | 50 / 46 |
| s1 | 28 / **84** | 0 / 0 | 8 / 18 | 68 / 68 | 24 / 28 | 50 / 46 |
| s2 | 28 / **82** | 0 / 0 | 8 / 14 | 68 / 68 | 24 / 24 | 50 / 46 |

## Kapılar (DESIGN_P8b §5)

* **G8b-1** bridge ood 84.57 (≥80; lm_only 20.51+30; noproc_e2e 26.24+20): PASS
* **G8b-2** randproc ood 22.00 ≤ bridge − 40 (44.57): PASS
* **G8b-3** bridge iid 99.80 ≥ 95: PASS
* **G8b-4** program unutma (P8b − V5.2a+, 8 hücre, tohum ort.) +0.39 ≥ −2: PASS
* **G8b-5** yanlış etkinlik (5 alan): nl_perm 0.0→0.0, nl_arith 8.0→16.0, nl_bool 68.0→68.0, nl_geom 24.0→26.0, nl_graph 50.0→46.0 → FAIL
* İkincil — resmî 50 nl_vars OOD: köprü kapalı 28.0 → açık **86.0** (tohumlar [92.0, 84.0, 82.0])
* **Karar: PARTIAL**
