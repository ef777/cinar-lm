# V6-0 Ek 9 — serbest Türkçe biçimler (`_ek9`; otomatik özet, ham JSON'dan)

Hüküm: **FAIL**  ·  tamamlanan tohumlar: [6, 7, 8]

## Taban: Ek 7 öncesi köprü `_ws0_s4` (aynı test soruları)

| | ood | free_seen_ood | free_val_ood | free_new_iid | free_new_ood |
|---|---|---|---|---|---|
| base_bridge | 99.02 | 4.3 | 4.3 | 1.56 | 0.0 |
| base_bridge@oracle | 99.02 | 31.64 | 50.0 | 42.77 | 0.0 |
| lm_only | 21.09 | 11.52 | 24.41 | 27.15 | 13.09 |

## `_ek9` (3 tohum ortalaması)

| | ood | free_seen_ood | free_val_ood | free_new_iid | free_new_ood |
|---|---|---|---|---|---|
| bridge | 98.05 | 97.07 | 34.96 | 64.52 | 25.98 |
| bridge@oracle | 98.11 | 100.0 | 99.74 | 100.0 | 100.0 |
| randproc | 22.72 | 19.34 | 24.15 | 28.84 | 12.69 |
| noproc_e2e | 25.85 | 22.52 | 24.74 | 31.31 | 23.05 |
| lm_only | 21.09 | 11.52 | 24.41 | 27.15 | 13.09 |

Tohum başına köprü:

| | ood | free_seen_ood | free_val_ood | free_new_iid | free_new_ood |
|---|---|---|---|---|---|
| s6 | 98.24 | 98.63 | 40.43 | 67.77 | 24.41 |
| s7 | 98.44 | 96.29 | 32.23 | 63.48 | 24.22 |
| s8 | 97.46 | 96.29 | 32.23 | 62.3 | 29.3 |

## Kapılar

- G9-1 free_new_ood>=80: TUTMADI
- G9-2 free_new_ood-max(ctrl)>=30: TUTMADI
- G9-3 free_new_iid>=90: TUTMADI
- G9-4 ood>=95: TUTTU
- G9-5 free_seen_ood>=95: TUTTU

## Doğrulamayla seçim (son adım `free_val_ood`, V1 ailesi, n=128)

- s6: val free_val_ood 39.06, val ood 100.0 (4161 s)
- s8: val free_val_ood 30.47, val ood 99.22 (2704 s)
- s7: val free_val_ood 27.34, val ood 100.0 (2765 s)

Seçilen: **`p8b_bridge_ek9_s6`**; testi: {'ood': 98.24, 'free_seen_ood': 98.63, 'free_val_ood': 40.43, 'free_new_iid': 67.77, 'free_new_ood': 24.41}

