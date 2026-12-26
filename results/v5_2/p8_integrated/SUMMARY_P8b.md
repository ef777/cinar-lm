# P8b — doğal-dil `nl_vars` işlemciyle (161M LM) — ÖZET (otomatik, ham JSON)

TEST, n=512/rejim, gen = LM çıkış başının ürettiği cevap (öğretmen zorlamalı tam eşleşme = açgözlü). reg = işlemci durumu (işaretli) mod 10. Tohum ortalaması ± std.

Tohumlar: [0]

| varyant | iid | ood | ood_len | ood_name |
|---|---|---|---|---|
| `bridge` | 46.7 ± 0.0 | 28.1 ± 0.0 | 26.2 ± 0.0 | 32.2 ± 0.0 |
| `bridge@oracle` | 96.9 ± 0.0 | 96.1 ± 0.0 | 94.5 ± 0.0 | 98.8 ± 0.0 |
| `randproc` | 31.1 ± 0.0 | 20.5 ± 0.0 | 24.2 ± 0.0 | 24.8 ± 0.0 |
| `noproc_e2e` | 33.2 ± 0.0 | 22.5 ± 0.0 | 26.6 ± 0.0 | 26.2 ± 0.0 |
| `v52p_zeroshot` | 14.3 ± 0.0 | 7.6 ± 0.0 | 11.5 ± 0.0 | 8.8 ± 0.0 |
| `lm_only` | 30.7 ± 0.0 | 20.5 ± 0.0 | 21.1 ± 0.0 | 24.4 ± 0.0 |

İşlemci durumu / bölütleme (bridge): iid: reg 47.7 ± 0.0, seg 94.0 ± 0.0; ood: reg 23.8 ± 0.0, seg 21.7 ± 0.0; ood_len: reg 25.2 ± 0.0, seg 68.0 ± 0.0; ood_name: reg 33.4 ± 0.0, seg 54.7 ± 0.0

## Program testi (V5.2a+ unutma ölçümü, n=256, gen %)

| tohum | hücre | V5.2a+ | P8b | fark |
|---|---|---|---|---|

## Resmî NL_OOD (regress soruları, n=50/alan): köprü kapalı / açık

| tohum | nl_vars | nl_perm | nl_arith | nl_bool | nl_geom | nl_graph |
|---|---|---|---|---|---|---|

## Kapılar (DESIGN_P8b §5)

_Eksik tohum ([0]); kapılar ön bilgi amaçlıdır._
* **G8b-1** bridge ood 28.12 (≥80; lm_only 20.51+30; noproc_e2e 22.46+20): FAIL
* **G8b-2** randproc ood 20.51 ≤ bridge − 40 (-11.88): FAIL
* **G8b-3** bridge iid 46.68 ≥ 95: FAIL
* **Karar: FAIL** (ön kayıtlı erken durdurma: tohum 0 test bridge ood 28.12 < 40; tohum 1–2 koşulmadı)
