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

## P9-B/C XPU (Intel(R) Arc(TM) A770 Graphics, torch 2.15.0+xpu, sürücü 1.17.39894+6; LM ağırlıkları bf16 + autocast; köprü (parser+backend) fp32; C=256; ağırlık 328.0 MB)

| yapılandırma | L | tepe VRAM MB | önek tok/s | üretim tok/s |
|---|---|---|---|---|
| old_bridge_off | 1024 | 348.8 | 911.5 | 6.18 |
| old_bridge_off | 4096 | 348.8 | 968.4 | 6.42 |
| old_bridge_off | 16384 | 348.8 | 952.9 | 6.36 |
| old_bridge_off | 65536 | 348.8 | 942.4 | 6.57 |
| exact_bridge_off | 1024 | 352.9 | 956.0 | 5.88 |
| exact_bridge_off | 4096 | 352.9 | 867.2 | 5.29 |
| exact_bridge_off | 16384 | 352.9 | 886.2 | 5.3 |
| exact_bridge_off | 65536 | 352.9 | 959.1 | 6.18 |
| old_bridge_on | 1024 | 353.4 | 552.8 | 5.09 |
| old_bridge_on | 4096 | 353.4 | 591.3 | 5.05 |
| old_bridge_on | 16384 | 353.4 | 565.0 | 4.98 |
| old_bridge_on | 65536 | 353.4 | 544.4 | 4.4 |
| exact_bridge_on | 1024 | 353.0 | 463.8 | 3.99 |
| exact_bridge_on | 4096 | 353.0 | 583.3 | 4.72 |
| exact_bridge_on | 16384 | 353.0 | 571.0 | 4.63 |
| exact_bridge_on | 65536 | 353.0 | 573.6 | 4.88 |

Köprülü kesin akış durum baytı (bf16 KV, fp32 diğerleri): lm_swa_kv 1,277,952, lm_s3_mem 414,080, lm_monoid_slot 1,088, lm_stack 2,304, lm_v5_exec 104, lm_total 1,695,528, parser_kv 131,072, horner 512, core_and_evidence 516, total 1,827,628
KV dışı toplam: 418,604 B

P9-D python: akış 98.44 / tam 98.44 (n=64), cevap satırı max |Δlogit| 0.92188
P9-D turkish: akış 100.0 / tam 100.0 (n=64), cevap satırı max |Δlogit| 1.5

**P9-2 (sabit bellek):** PASS · **P9-3 (KV dışı ≤ 500 KB):** True · **P9-4 (köprü eşdeğerliği):** False

## P9-A XPU 65K (bf16, 1 dizi; betimsel)

| motor | 0_256 | 256_512 | 512_1024 | 1024_4096 | 4096_16384 | 16384_65536 | üretim kuyruğu |
|---|---|---|---|---|---|---|---|
| old | 1.2606 | 1.5926 | 1.7167 | 1.6649 | 1.4838 | 1.5934 | 1.4736 |
| exact | 1.2606 | 1.5961 | 1.7227 | 1.6649 | 1.4959 | 1.6326 | 1.4441 |

