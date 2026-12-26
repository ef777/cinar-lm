# P9 özet (otomatik, `summarize_p9.py`; ön kayıt `research/v5_2/p9_stream/DESIGN_P9.md`)

## P9-1 kesinlik (CPU fp32, L=512, konum 256–511, 3 dizi)

| motor | max abs Δlogit | BPB motor | BPB tam |
|---|---|---|---|
| exact_C256 | 2.6e-05 | 1.7145 | 1.7145 |
| exact_C64 | 2.4e-05 | 1.7145 | 1.7145 |
| exact_C1 | 3.7e-05 | 1.7145 | 1.7145 |
| old_C256 | 2.433956 | 1.7184 | 1.7145 |
| old_C64 | 4.792719 | 1.7224 | 1.7145 |
| old_C1 | 8.455664 | 1.7553 | 1.7145 |

Durum baytı (B=1, fp32): swa_kv 2,555,904, s3_mem 429,440, monoid_slot 1,664, stack 2,304, v5_exec 104, total 2,989,416

**P9-1:** PASS

## P9-A uzun bağlam BPB (CPU fp32, C=256 önek + son 64 token C=1; betimsel)

L=1024:

| motor | 0_256 | 256_512 | 512_1024 | üretim kuyruğu C=1 |
|---|---|---|---|---|
| old | 1.5724 | 1.5821 | 1.433 | 1.4249 |
| exact | 1.5724 | 1.5793 | 1.4167 | 1.3276 |

L=4096:

| motor | 0_256 | 256_512 | 512_1024 | 1024_4096 | üretim kuyruğu C=1 |
|---|---|---|---|---|---|
| old | 1.292 | 1.3957 | 1.4473 | 1.5836 | 1.9779 |
| exact | 1.292 | 1.3936 | 1.4454 | 1.5809 | 1.8642 |

L=16384:

| motor | 0_256 | 256_512 | 512_1024 | 1024_4096 | 4096_16384 | üretim kuyruğu C=1 |
|---|---|---|---|---|---|---|
| old | 1.5522 | 1.3772 | 1.4603 | 1.4301 | 1.4908 | 1.5408 |
| exact | 1.5522 | 1.3734 | 1.4592 | 1.4294 | 1.5007 | 1.4558 |

## P9-C CPU üretim profili (fp32, B=1, 4 iş parçacığı; makinede başka boşta-öncelik işleri vardı)

| motor | önek tok/s (C=128) | üretim tok/s | ms/token | Python çağrısı/token | linear payı |
|---|---|---|---|---|---|
| old | 410.8 | 15.08 | 66.3 | 4194 | 0.533 |
| exact | 422.9 | 15.59 | 64.1 | 3958 | 0.554 |

