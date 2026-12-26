# P8b_st2 — doğal-dil `nl_vars` işlemciyle (161M LM) — ÖZET (otomatik, ham JSON)

TEST, n=512/rejim, gen = LM çıkış başının ürettiği cevap (öğretmen zorlamalı tam eşleşme = açgözlü). reg = işlemci durumu (işaretli) mod 10. Tohum ortalaması ± std.

Tohumlar: [0]

| varyant | iid | ood | ood_len | ood_name |
|---|---|---|---|---|
| `bridge` | 99.8 ± 0.0 | 88.7 ± 0.0 | 99.6 ± 0.0 | 96.1 ± 0.0 |
| `bridge@oracle` | 99.8 ± 0.0 | 99.2 ± 0.0 | 99.6 ± 0.0 | 100.0 ± 0.0 |
| `randproc` | 33.8 ± 0.0 | 22.5 ± 0.0 | 24.6 ± 0.0 | 27.3 ± 0.0 |
| `noproc_e2e` | 34.6 ± 0.0 | 25.4 ± 0.0 | 25.0 ± 0.0 | 32.8 ± 0.0 |
| `v52p_zeroshot` | 14.3 ± 0.0 | 7.6 ± 0.0 | 11.5 ± 0.0 | 8.8 ± 0.0 |
| `lm_only` | 30.7 ± 0.0 | 20.5 ± 0.0 | 21.1 ± 0.0 | 24.4 ± 0.0 |

İşlemci durumu / bölütleme (bridge): iid: reg 100.0 ± 0.0, seg 100.0 ± 0.0; ood: reg 89.5 ± 0.0, seg 51.4 ± 0.0; ood_len: reg 100.0 ± 0.0, seg 100.0 ± 0.0; ood_name: reg 96.1 ± 0.0, seg 85.0 ± 0.0

## Program testi (V5.2a+ unutma ölçümü, n=256, gen %)

| tohum | hücre | V5.2a+ | P8b | fark |
|---|---|---|---|---|

## Resmî NL_OOD (regress soruları, n=50/alan): köprü kapalı / açık

| tohum | nl_vars | nl_perm | nl_arith | nl_bool | nl_geom | nl_graph |
|---|---|---|---|---|---|---|

## Kapılar (DESIGN_P8b §5)

_Eksik tohum ([0]); kapılar ön bilgi amaçlıdır._
* **G8b-1** bridge ood 88.67 (≥80; lm_only 20.51+30; noproc_e2e 25.39+20): PASS
* **G8b-2** randproc ood 22.46 ≤ bridge − 40 (48.67): PASS
* **G8b-3** bridge iid 99.80 ≥ 95: PASS
