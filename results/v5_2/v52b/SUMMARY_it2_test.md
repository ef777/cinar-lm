# V5.2b_it2 — özet (test, tohumlar [0, 1, 2]; ham JSON'dan otomatik)


## python — `gen` (cevap LM'nin kendi `cik` başından), ort ± örneklem std

| varyant | iid | len32 | len64 | len128 | struct | num_arith | num_held | long_block | deep | deep_long | ladder | cascade | deep_held |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bridge@oracle | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 97.9 ± 1.2 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.5 ± 0.9 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| bridge | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 97.9 ± 1.2 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.5 ± 0.9 | 68.0 ± 0.4 | 53.9 ± 0.8 | 95.3 ± 0.4 | 87.8 ± 0.2 | 75.5 ± 0.5 |
| randproc | 10.6 ± 1.0 | 10.7 ± 0.5 | 9.1 ± 0.2 | 13.8 ± 1.8 | 5.9 ± 0.0 | 6.5 ± 0.6 | 6.4 ± 0.6 | 19.8 ± 1.2 | 54.7 ± 1.0 | 36.7 ± 0.8 | 68.5 ± 0.2 | 62.9 ± 0.0 | 61.7 ± 0.8 |
| noproc | 10.5 ± 1.6 | 9.1 ± 1.0 | 7.7 ± 1.4 | 11.7 ± 1.6 | 6.4 ± 0.2 | 5.3 ± 1.0 | 2.7 ± 0.7 | 16.1 ± 1.2 | 54.2 ± 0.8 | 35.9 ± 2.1 | 68.8 ± 0.0 | 63.1 ± 0.5 | 60.5 ± 1.0 |
| seg(bridge) | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 8.5 ± 1.5 | 3.1 ± 0.8 | 28.8 ± 3.1 | 20.7 ± 2.8 | 11.1 ± 0.6 |
| cnt(bridge) | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 8.5 ± 1.5 | 3.1 ± 0.8 | 28.8 ± 3.1 | 20.7 ± 2.8 | 11.1 ± 0.6 |

## turkish — `gen` (cevap LM'nin kendi `cik` başından), ort ± örneklem std

| varyant | iid | len32 | len64 | len128 | struct | num_arith | num_held | long_block | deep | deep_long | ladder | cascade | deep_held |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bridge@oracle | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.9 ± 0.2 |
| bridge | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.7 ± 0.2 | 99.9 ± 0.2 |
| randproc | 9.2 ± 0.6 | 11.5 ± 1.6 | 10.2 ± 0.0 | 5.2 ± 0.5 | 3.0 ± 0.2 | 4.0 ± 0.8 | 6.1 ± 0.2 | 21.9 ± 3.6 | 57.9 ± 3.4 | 33.9 ± 4.0 | 60.4 ± 3.5 | 59.5 ± 3.8 | 53.6 ± 2.5 |
| noproc | 10.3 ± 0.2 | 13.5 ± 2.5 | 13.5 ± 1.4 | 10.2 ± 1.6 | 2.7 ± 0.4 | 6.6 ± 1.0 | 6.8 ± 2.6 | 21.4 ± 1.6 | 61.2 ± 1.6 | 38.5 ± 0.5 | 66.5 ± 0.5 | 63.3 ± 0.8 | 57.2 ± 0.2 |
| seg(bridge) | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.9 ± 0.2 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.6 ± 0.4 | 100.0 ± 0.0 |
| cnt(bridge) | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |

## Kapılar (ön kayıt §5; 3 tohum ortalaması)

| kapı | durum | değerler |
|---|---|---|
| R1 iid ≥ 97 | PASS | python 100.0, turkish 100.0 |
| R2 len128 ≥ 90 | PASS | python 97.9, turkish 100.0 |
| R3 deep/ladder/cascade/struct ≥ 90 | FAIL | python: deep 68.0, ladder 95.3, cascade 87.8, struct 100.0; turkish: deep 100.0, ladder 100.0, cascade 99.7, struct 100.0 |
| R4 num_arith ≥ 90, num_held ≥ 85, deep_held ≥ 80 | FAIL | python: num_arith 100.0, num_held 100.0, deep_held 75.5; turkish: num_arith 100.0, num_held 100.0, deep_held 99.9 |
| R5 ablasyon | FAIL | python: iid−rand 89.5, deep−noproc 13.8, held−noproc 97.3; turkish: iid−rand 90.8, deep−noproc 38.8, held−noproc 93.2 |

### İterasyon 2 kapıları (DESIGN_it2.md §4)

| kapı | durum | değerler |
|---|---|---|
| I1 Python derin rejimler her tohumda ≥ 90 | FAIL | s0: deep 68.0, ladder 94.9, cascade 87.9, deep_held 75.8; s1: deep 68.4, ladder 95.7, cascade 87.5, deep_held 75.0; s2: deep 67.6, ladder 95.3, cascade 87.9, deep_held 75.8 |
| I2 yanlış kapanış < %0,5 (doğrulama) | PASS | s0: deep 0.10%, cascade 0.00%; s1: deep 0.16%, cascade 0.03%; s2: deep 0.00%, cascade 0.00% |
| I3 iid/len128/num_held ≥ V5.2b − 2 | PASS | python: iid +0.0, len128 -1.6, num_held +0.0; turkish: iid +0.0, len128 +0.8, num_held +0.0 |

Normalize ablasyon (kapı değil, §5): deep (bridge − noproc)/(oracle − noproc): python 0.30, turkish 1.00

R6 (LM korunur) ve R7 (bellek) ayrı JSON'lardan raporlanır (regress_v52b / bellek profili).
