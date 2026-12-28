# V5.2b_it2 — özet (test2, tohumlar [0, 1, 2]; ham JSON'dan otomatik)


## python — `gen` (cevap LM'nin kendi `cik` başından), ort ± örneklem std

| varyant | iid | len32 | len64 | len128 | struct | num_arith | num_held | long_block | deep | deep_long | ladder | cascade | deep_held |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bridge@oracle | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 98.4 ± 0.8 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.7 ± 0.5 | 99.9 ± 0.2 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| bridge | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 98.4 ± 0.8 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 72.0 ± 0.5 | 50.8 ± 0.0 | 92.5 ± 1.3 | 90.9 ± 0.6 | 72.8 ± 0.2 |
| randproc | 9.5 ± 0.2 | 12.9 ± 0.0 | 11.3 ± 0.0 | 15.1 ± 0.5 | 3.9 ± 0.0 | 7.2 ± 0.8 | 8.6 ± 0.4 | 22.7 ± 1.6 | 58.9 ± 0.6 | 42.7 ± 3.2 | 65.9 ± 0.2 | 64.8 ± 0.0 | 56.5 ± 1.3 |
| noproc | 9.0 ± 0.8 | 8.9 ± 1.4 | 8.2 ± 0.7 | 5.5 ± 1.4 | 3.5 ± 0.0 | 5.2 ± 0.2 | 3.6 ± 0.6 | 21.4 ± 0.9 | 58.9 ± 0.8 | 42.4 ± 0.5 | 66.0 ± 0.4 | 64.8 ± 0.0 | 55.5 ± 1.4 |
| seg(bridge) | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 7.8 ± 0.8 | 2.1 ± 0.5 | 18.5 ± 2.3 | 21.5 ± 3.4 | 11.1 ± 1.6 |
| cnt(bridge) | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 7.8 ± 0.8 | 2.1 ± 0.5 | 18.5 ± 2.3 | 21.5 ± 3.4 | 11.1 ± 1.6 |

## turkish — `gen` (cevap LM'nin kendi `cik` başından), ort ± örneklem std

| varyant | iid | len32 | len64 | len128 | struct | num_arith | num_held | long_block | deep | deep_long | ladder | cascade | deep_held |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bridge@oracle | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.7 ± 0.5 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.9 ± 0.2 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| bridge | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.7 ± 0.5 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.9 ± 0.2 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.9 ± 0.2 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| randproc | 7.5 ± 0.8 | 9.9 ± 1.2 | 9.8 ± 0.7 | 11.2 ± 1.2 | 2.6 ± 1.3 | 6.0 ± 1.0 | 3.9 ± 0.8 | 16.9 ± 2.0 | 55.5 ± 4.4 | 35.2 ± 4.1 | 56.3 ± 4.1 | 59.0 ± 3.9 | 50.1 ± 3.6 |
| noproc | 8.6 ± 0.8 | 14.8 ± 2.4 | 10.3 ± 0.5 | 9.1 ± 2.0 | 3.3 ± 0.2 | 6.6 ± 1.0 | 5.5 ± 1.7 | 17.4 ± 0.5 | 61.1 ± 0.2 | 38.3 ± 0.8 | 62.6 ± 1.5 | 62.1 ± 0.7 | 54.7 ± 0.8 |
| seg(bridge) | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.9 ± 0.2 | 99.3 ± 0.6 | 99.9 ± 0.2 |
| cnt(bridge) | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |

## Kapılar (ön kayıt §5; 3 tohum ortalaması)

| kapı | durum | değerler |
|---|---|---|
| R1 iid ≥ 97 | PASS | python 100.0, turkish 100.0 |
| R2 len128 ≥ 90 | PASS | python 98.4, turkish 99.7 |
| R3 deep/ladder/cascade/struct ≥ 90 | FAIL | python: deep 72.0, ladder 92.5, cascade 90.9, struct 100.0; turkish: deep 100.0, ladder 99.9, cascade 100.0, struct 100.0 |
| R4 num_arith ≥ 90, num_held ≥ 85, deep_held ≥ 80 | FAIL | python: num_arith 100.0, num_held 100.0, deep_held 72.8; turkish: num_arith 100.0, num_held 99.9, deep_held 100.0 |
| R5 ablasyon | FAIL | python: iid−rand 90.5, deep−noproc 13.2, held−noproc 96.4; turkish: iid−rand 92.5, deep−noproc 38.9, held−noproc 94.4 |

### İterasyon 2 kapıları (DESIGN_it2.md §4)

| kapı | durum | değerler |
|---|---|---|
| I1 Python derin rejimler her tohumda ≥ 90 | FAIL | s0: deep 72.3, ladder 93.0, cascade 90.2, deep_held 73.0; s1: deep 72.3, ladder 93.4, cascade 91.0, deep_held 72.7; s2: deep 71.5, ladder 91.0, cascade 91.4, deep_held 72.7 |
| I2 yanlış kapanış < %0,5 (doğrulama) | PASS | s0: deep 0.10%, cascade 0.00%; s1: deep 0.16%, cascade 0.03%; s2: deep 0.00%, cascade 0.00% |
| I3 iid/len128/num_held ≥ V5.2b − 2 | PASS | python: iid +0.0, len128 -1.0, num_held +0.0; turkish: iid +0.0, len128 +0.5, num_held -0.1 |

Normalize ablasyon (kapı değil, §5): deep (bridge − noproc)/(oracle − noproc): python 0.32, turkish 1.00

R6 (LM korunur) ve R7 (bellek) ayrı JSON'lardan raporlanır (regress_v52b / bellek profili).
