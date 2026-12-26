# P5 SUMMARY (otomatik; ham JSON'dan, TEST n=512/rejim)

| model | tohum | param | val C4 | iid | ood_single_long | ood_comp3 | ood_comp4 | ood_comp8 | ood_comp16 | ood_walk4 | ood_walk8 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `ctrl_dense` | 3 | 31,179 | 29.04 | 92.64 ± 5.90 | 60.42 ± 27.31 | 51.50 ± 7.63 | 27.80 ± 5.60 | 25.59 ± 3.43 | 21.16 ± 4.34 | 32.09 ± 3.74 | 25.13 ± 1.20 |
| `ctrl_sparse` | 3 | 31,179 | 22.92 | 85.81 ± 5.70 | 31.25 ± 12.18 | 35.74 ± 2.41 | 23.76 ± 5.25 | 23.57 ± 3.07 | 19.79 ± 2.32 | 31.51 ± 4.16 | 22.92 ± 3.12 |
| `ctrl_self_dense` | 3 | 32,203 | 25.26 | 83.33 ± 4.43 | 32.87 ± 12.28 | 45.70 ± 1.11 | 24.67 ± 2.15 | 19.60 ± 3.54 | 20.57 ± 1.29 | 26.76 ± 3.06 | 21.55 ± 2.74 |
| `ctrl_none_dense` | 3 | 31,179 | 33.20 | 90.11 ± 6.19 | 51.43 ± 23.60 | 47.46 ± 10.74 | 32.68 ± 5.66 | 27.80 ± 4.96 | 22.07 ± 4.47 | 35.35 ± 6.88 | 24.80 ± 4.66 |
| `transformer` | 3 | 118,416 | 25.78 | 96.16 ± 0.40 | 16.34 ± 1.04 | 50.39 ± 2.68 | 26.11 ± 0.56 | 18.16 ± 0.85 | 16.93 ± 1.29 | 29.04 ± 1.75 | 18.10 ± 0.72 |
| `ffn_moe` | 3 | 55,460 | 24.48 | 95.18 ± 2.11 | 70.90 ± 2.46 | 16.86 ± 1.24 | 24.68 ± 3.48 | 15.10 ± 1.12 | 16.60 ± 1.20 | 23.37 ± 1.17 | 18.75 ± 0.58 |
| `v5b_dense` | 3 | 63,897 | 30.60 | 87.24 ± 2.93 | 42.45 ± 3.68 | 41.15 ± 4.73 | 32.55 ± 2.74 | 22.07 ± 1.27 | 21.74 ± 0.37 | 38.67 ± 1.46 | 27.67 ± 1.63 |
| `v5b_sparse` | 3 | 63,897 | 23.70 | 75.33 ± 2.50 | 28.97 ± 5.20 | 28.97 ± 4.23 | 26.17 ± 4.07 | 19.59 ± 3.38 | 18.49 ± 2.31 | 32.23 ± 6.21 | 23.83 ± 5.13 |

Tanımlanabilirlik sınırı (`ident_p5.json`, test dizilerinin eğitimde görülen durumlarla belirlenen yüzdesi; ezber / eşdeğişimli):

```
{"n_seen_joint": 96, "n_seen_ctrl": 42, "iid": {"lookup": 100.0, "equiv": 100.0}, "ood_single_long": {"lookup": 100.0, "equiv": 100.0}, "ood_comp3": {"lookup": 100.0, "equiv": 100.0}, "ood_comp4": {"lookup": 54.69, "equiv": 73.83}, "ood_comp8": {"lookup": 36.91, "equiv": 53.12}, "ood_comp16": {"lookup": 15.43, "equiv": 20.51}, "ood_walk4": {"lookup": 52.34, "equiv": 64.65}, "ood_walk8": {"lookup": 21.48, "equiv": 25.78}}
```

## Nedensel ablasyon (C4 düşüşü, puan; tohum başına)

* `ctrl_dense` s0: ablate_0: -7.81, ablate_1: +5.27, ablate_2: +5.67
* `ctrl_dense` s1: ablate_0: -0.20, ablate_1: +6.44, ablate_2: +14.84
* `ctrl_dense` s2: ablate_0: -0.98, ablate_1: -4.10, ablate_2: +7.81
* `ctrl_sparse` s0: ablate_0: +5.66, ablate_1: +1.76, ablate_2: -2.15
* `ctrl_sparse` s1: ablate_0: -5.08, ablate_1: +3.71, ablate_2: +7.03
* `ctrl_sparse` s2: ablate_0: +1.37, ablate_1: -5.66, ablate_2: +1.96
* `ctrl_none_dense` s0: ablate_0: +2.15, ablate_1: +11.72, ablate_2: +8.99
* `ctrl_none_dense` s1: ablate_0: +0.39, ablate_1: +6.64, ablate_2: +11.52
* `ctrl_none_dense` s2: ablate_0: +0.98, ablate_1: -6.45, ablate_2: +0.59
* `v5b_dense` s0: ablate_0: +1.17, ablate_1: +0.00, ablate_2: +2.93, ablate_3: +4.30
* `v5b_dense` s1: ablate_0: +0.78, ablate_1: +0.78, ablate_2: +9.57, ablate_3: +13.67
* `v5b_dense` s2: ablate_0: +4.49, ablate_1: +0.58, ablate_2: +11.91, ablate_3: +8.01
* `v5b_sparse` s0: ablate_0: +0.00, ablate_1: -0.19, ablate_2: +0.98, ablate_3: -2.73
* `v5b_sparse` s1: ablate_0: +1.95, ablate_1: +0.98, ablate_2: +3.13, ablate_3: +8.40
* `v5b_sparse` s2: ablate_0: -2.14, ablate_1: -0.39, ablate_2: +8.40, ablate_3: +3.13

## Doğrusal prob (faktör bilgisi, tohum ort.)

| model | iid_perm | iid_face | iid_val | ood_comp4_perm | ood_comp4_face | ood_comp4_val | ood_walk4_perm | ood_walk4_face | ood_walk4_val |
|---|---|---|---|---|---|---|---|---|---|
| `ctrl_dense` | 86.7 | 85.9 | 94.2 | 5.9 | 27.3 | 21.7 | 21.6 | 39.1 | 25.5 |
| `ctrl_none_dense` | 84.1 | 86.2 | 89.7 | 2.3 | 29.2 | 27.0 | 22.5 | 40.8 | 24.1 |
| `ctrl_self_dense` | 88.8 | 77.4 | 77.3 | 8.2 | 14.5 | 17.8 | 20.4 | 30.9 | 18.9 |
| `ctrl_sparse` | 92.4 | 79.7 | 83.3 | 5.1 | 22.3 | 16.4 | 18.5 | 32.8 | 20.6 |

## Gerçek süre (test, ms / rejim, tohum ort.) ve uzman çağrısı / token (C4)

* `ctrl_dense`: C4 129.6 ms, iid 70.4 ms, çağrı/token C4 3.0
* `ctrl_none_dense`: C4 91.0 ms, iid 50.3 ms, çağrı/token C4 3.0
* `ctrl_self_dense`: C4 104.7 ms, iid 56.3 ms, çağrı/token C4 3.0
* `ctrl_sparse`: C4 68.6 ms, iid 57.6 ms, çağrı/token C4 1.0
* `ffn_moe`: C4 61.0 ms, iid 32.1 ms, çağrı/token C4 1.0
* `transformer`: C4 68.5 ms, iid 42.9 ms, çağrı/token C4 1.0
* `v5b_dense`: C4 121.9 ms, iid 65.3 ms, çağrı/token C4 4.0
* `v5b_sparse`: C4 69.8 ms, iid 58.4 ms, çağrı/token C4 1.0

## Kapılar (DESIGN §5)

* Seçim (doğrulama C4): H-P5 kolu `ctrl_dense` (val 29.04), en iyi kontrol `v5b_dense` (val 30.60)
* G5-1 `ctrl_dense` test C4 27.80 ≥ 80 → FAIL
* G5-2 `ctrl_dense` − `v5b_dense` = -4.75 ≥ 15 → FAIL
* G5-3 ctrl_dense − ctrl_self_dense = +3.13 ≥ 10 → FAIL
* G5-4 uzman ablasyonu C4 düşüşü (tohum ort.) {"ablate_0": -3.0, "ablate_1": 2.54, "ablate_2": 9.44} her biri ≥ 10 → FAIL
* **Karar: FAIL**
