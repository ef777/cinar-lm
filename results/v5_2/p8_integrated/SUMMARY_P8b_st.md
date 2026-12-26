# P8b_st — doğal-dil `nl_vars` işlemciyle (161M LM) — ÖZET (otomatik, ham JSON)

TEST, n=512/rejim, gen = LM çıkış başının ürettiği cevap (öğretmen zorlamalı tam eşleşme = açgözlü). reg = işlemci durumu (işaretli) mod 10. Tohum ortalaması ± std.

Tohumlar: [0, 1, 2]

| varyant | iid | ood | ood_len | ood_name |
|---|---|---|---|---|
| `bridge` | 99.8 ± 0.0 | 57.4 ± 0.2 | 83.3 ± 4.3 | 91.1 ± 1.8 |
| `bridge@oracle` | 99.8 ± 0.0 | 97.5 ± 2.4 | 99.3 ± 0.2 | 99.8 ± 0.0 |
| `randproc` | 32.2 ± 0.4 | 22.3 ± 1.1 | 24.5 ± 0.6 | 25.5 ± 1.4 |
| `noproc_e2e` | 34.0 ± 0.5 | 26.2 ± 1.3 | 26.2 ± 1.1 | 31.1 ± 1.0 |
| `v52p_zeroshot` | 18.2 ± 6.8 | 11.1 ± 5.3 | 14.2 ± 4.9 | 12.3 ± 5.1 |
| `lm_only` | 30.7 ± 0.0 | 20.5 ± 0.0 | 21.1 ± 0.0 | 24.4 ± 0.0 |

İşlemci durumu / bölütleme (bridge): iid: reg 100.0 ± 0.0, seg 100.0 ± 0.0; ood: reg 58.9 ± 1.4, seg 70.1 ± 5.7; ood_len: reg 83.6 ± 4.2, seg 95.8 ± 0.9; ood_name: reg 91.4 ± 1.7, seg 95.7 ± 2.8

## Program testi (V5.2a+ unutma ölçümü, n=256, gen %)

| tohum | hücre | V5.2a+ | P8b | fark |
|---|---|---|---|---|
| s0 | 8 | 99.81 | 99.95 | +0.15 |
| s1 | 8 | 88.72 | 89.70 | +0.98 |
| s2 | 8 | 99.61 | 99.76 | +0.15 |

## Resmî NL_OOD (regress soruları, n=50/alan): köprü kapalı / açık

| tohum | nl_vars | nl_perm | nl_arith | nl_bool | nl_geom | nl_graph |
|---|---|---|---|---|---|---|
| s0 | 28 / **62** | 0 / 0 | 8 / 18 | 68 / 68 | 24 / 26 | 50 / 46 |
| s1 | 28 / **54** | 0 / 0 | 8 / 18 | 68 / 68 | 24 / 28 | 50 / 46 |
| s2 | 28 / **58** | 0 / 0 | 8 / 18 | 68 / 68 | 24 / 24 | 50 / 38 |

## Kapılar (DESIGN_P8b §5)

* **G8b-1** bridge ood 57.42 (≥80; lm_only 20.51+30; noproc_e2e 26.24+20): FAIL
* **G8b-2** randproc ood 22.26 ≤ bridge − 40 (17.42): FAIL
* **G8b-3** bridge iid 99.80 ≥ 95: PASS
* **G8b-4** program unutma (P8b − V5.2a+, 8 hücre, tohum ort.) +0.42 ≥ −2: PASS
* **G8b-5** yanlış etkinlik (5 alan): nl_perm 0.0→0.0, nl_arith 8.0→18.0, nl_bool 68.0→68.0, nl_geom 24.0→26.0, nl_graph 50.0→43.3 → FAIL
* İkincil — resmî 50 nl_vars OOD: köprü kapalı 28.0 → açık **58.0** (tohumlar [62.0, 54.0, 58.0])
* **Karar: FAIL**
