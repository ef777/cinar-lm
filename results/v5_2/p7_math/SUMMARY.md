# P7a SUMMARY (otomatik; ham JSON'dan, TEST = V5-D test kümeleri, n=512/rejim)

| kol | tohum | param | iid | ood_sym | ood_coeff | ood_tree | zincir iid / coeff / tree | süre (s) |
|---|---|---|---|---|---|---|---|---|
| `alg` | [0, 1, 2] | 254,688 | 100.00 ± 0.00 | 38.22 ± 11.80 | 73.37 ± 1.13 | 5.93 ± 0.94 | 100.0 / 73.6 / 0.0 | 381 |
| `noproc` | [0, 1, 2] | 254,688 | 67.06 ± 4.46 | 48.18 ± 1.06 | 4.75 ± 0.33 | 7.62 ± 1.46 | 0.0 / 0.0 / 0.0 | 217 |
| `noproc_aux` | [0, 1, 2] | 254,688 | 67.32 ± 2.71 | 43.30 ± 2.69 | 6.97 ± 0.40 | 5.99 ± 0.88 | 99.8 / 72.3 / 0.0 | 246 |
| `v5d_cinar_semantic_proto` | [0, 1, 2] | 145,763 | 60.09 ± 2.99 | 35.42 ± 0.49 | 5.27 ± 0.85 | 6.51 ± 1.21 | — | 154 |
| `v5d_cinar_ce_only` | [0, 1, 2] | 145,763 | 58.79 ± 0.73 | 31.45 ± 6.68 | 5.60 ± 0.33 | 6.25 ± 0.16 | — | 70 |
| `v5d_transformer_math` | [0, 1, 2] | 125,315 | 65.62 ± 0.32 | 44.86 ± 1.45 | 7.68 ± 0.33 | 5.93 ± 0.60 | — | 69 |
| `alg_cov` | [0, 1, 2] | 254,688 | 100.00 ± 0.00 | 42.19 ± 12.24 | 95.77 ± 1.89 | 99.93 ± 0.09 | 100.0 / 96.7 / 99.8 | 416 |
| `noproc_cov` | [0, 1, 2] | 254,688 | 58.85 ± 4.80 | 43.55 ± 0.28 | 6.44 ± 0.89 | 13.54 ± 0.97 | 0.0 / 0.0 / 0.0 | 261 |
| `noproc_aux_cov` | [0, 1, 2] | 254,688 | 63.61 ± 15.01 | 39.45 ± 11.15 | 8.98 ± 3.87 | 15.95 ± 2.15 | 99.8 / 91.6 / 94.9 | 306 |

## Tanı (`alg`, 3 tohum ort.)

| rejim | doğruluk | zincir | sembolik-yürütme | durma | >64 yuva | taşma | oracle-program tavanı |
|---|---|---|---|---|---|---|---|
| iid | 100.00 | 100.00 | 100.00 | 100.00 | 0.00 | 0.00 | 100.00 |
| ood_sym | 38.22 | 28.97 | 38.22 | 100.00 | 0.00 | 0.00 | 100.00 |
| ood_coeff | 73.37 | 73.57 | 73.37 | 100.00 | 0.00 | 0.98 | 99.02 |
| ood_tree | 5.93 | 0.00 | 5.93 | 99.93 | 0.00 | 0.00 | 100.00 |

Test ∩ eğitim (ilk 1.500 adım) metin çakışması: {"0": {"iid": 436, "ood_sym": 0, "ood_coeff": 0, "ood_tree": 0}, "1": {"iid": 427, "ood_sym": 0, "ood_coeff": 0, "ood_tree": 0}, "2": {"iid": 411, "ood_sym": 0, "ood_coeff": 0, "ood_tree": 0}}

## Kapılar (DESIGN §6)

* G7-1 alg ood_coeff 73.37 ≥ 80 → FAIL
* G7-2 alg − en iyi kontrol (v5d_transformer_math 7.68) = +65.69 ≥ 30 → PASS
* G7-3 alg iid 100.00 ≥ 95 → PASS
* **Karar: PARTIAL**
* İkincil G7-4: alg_cov ood_tree 99.93 (≥ 80) ve − en iyi cov kontrol (noproc_aux_cov 15.95) = +83.98 (≥ 30) → PASS
