# P7b SUMMARY (otomatik; TEST = V5-D poly_equiv test kümeleri, n=512/rejim; şans %50)

| kol | tohum | param | iid | ood_sym | ood_coeff | ood_tree | zincir iid / coeff / tree | süre (s) |
|---|---|---|---|---|---|---|---|---|
| `alg` | [0, 1, 2] | 377,393 | 100.00 ± 0.00 | 61.26 ± 2.87 | 99.54 ± 0.51 | 47.85 ± 0.00 | 100.0 / 97.4 / 0.0 | 588 |
| `noproc` | [0, 1, 2] | 377,393 | 62.24 ± 3.96 | 64.71 ± 3.38 | 54.10 ± 3.18 | 51.30 ± 2.30 | 0.0 / 0.0 / 0.0 | 369 |
| `noproc_aux` | [0, 1, 2] | 377,393 | 55.47 ± 0.55 | 55.92 ± 2.42 | 51.04 ± 0.56 | 50.91 ± 1.29 | 100.0 / 80.9 / 0.0 | 525 |
| `v5d_cinar_semantic_proto` | [0, 1, 2] | 142,562 | 63.34 ± 1.52 | 64.26 ± 2.50 | 55.08 ± 0.88 | 50.72 ± 1.52 | — | 224 |
| `v5d_cinar_ce_only` | [0, 1, 2] | 142,562 | 67.71 ± 3.13 | 66.99 ± 3.87 | 57.23 ± 1.57 | 50.52 ± 1.57 | — | 114 |
| `v5d_transformer_math` | [0, 1, 2] | 122,642 | 57.03 ± 0.32 | 59.77 ± 1.66 | 51.76 ± 0.48 | 47.85 ± 1.38 | — | 95 |
| `alg_cov` | [0, 1, 2] | 377,393 | 100.00 ± 0.00 | 57.62 ± 2.68 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.0 / 100.0 / 100.0 | 1111 |
| `noproc_aux_cov` | [0, 1, 2] | 377,393 | 52.73 ± 2.21 | 52.74 ± 1.20 | 50.65 ± 0.46 | 52.15 ± 2.63 | 100.0 / 100.0 / 100.0 | 1058 |

Oracle-program tavanı (alg s0): iid 100.00, ood_sym 100.00, ood_coeff 100.00, ood_tree 100.00
Test ∩ eğitim metin çakışması (alg): [{'iid': 11, 'ood_sym': 0, 'ood_coeff': 0, 'ood_tree': 0}, {'iid': 5, 'ood_sym': 0, 'ood_coeff': 0, 'ood_tree': 0}, {'iid': 8, 'ood_sym': 0, 'ood_coeff': 0, 'ood_tree': 0}]

## Kapılar (DESIGN_P7b §5; 3 tohum ort.)

* G7b-1 ood_coeff 99.54 (≥ 90) ve ood_tree 47.85 (≥ 80) → FAIL
* G7b-2 − en iyi kontrol: ood_coeff +42.32 (v5d_cinar_ce_only 57.23), ood_tree -3.45 (noproc 51.30) (≥ 25) → FAIL
* G7b-3 iid 100.00 (≥ 95) → PASS
* **Karar: FAIL**
* (Raporlanır, kapı değil) ood_coeff tek başına: alg 99.54 vs en iyi kontrol 57.23 → +42.32
* Ek 1 (sonuçlardan SONRA; ikincil): alg_cov ood_tree 100.00 (≥ 80), ood_coeff 100.00 (≥ 90), − en iyi kontrol ood_tree +47.85 (≥ 25) → PASS
