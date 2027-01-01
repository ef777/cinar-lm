# V6-0 Ek 7 — serbest Türkçe biçimler (`_ek7`; otomatik özet, ham JSON'dan)

Hüküm: **FAIL**  ·  tamamlanan tohumlar: [6, 7, 8]

## Taban: Ek 7 öncesi köprü `_ws0_s4` (aynı test soruları)

| | ood | free_seen_ood | free_val_ood | free_new_iid | free_new_ood |
|---|---|---|---|---|---|
| base_bridge | 99.02 | 4.3 | 4.3 | 1.56 | 0.0 |
| base_bridge@oracle | 99.02 | 31.64 | 50.0 | 42.77 | 0.0 |
| lm_only | 21.09 | 11.52 | 24.41 | 27.15 | 13.09 |

## `_ek7` (3 tohum ortalaması)

| | ood | free_seen_ood | free_val_ood | free_new_iid | free_new_ood |
|---|---|---|---|---|---|
| bridge | 97.85 | 97.2 | 11.52 | 18.29 | 9.11 |
| bridge@oracle | 98.44 | 100.0 | 100.0 | 100.0 | 100.0 |
| randproc | 22.14 | 16.6 | 23.44 | 26.76 | 10.87 |
| noproc_e2e | 27.02 | 21.94 | 24.87 | 31.51 | 22.85 |
| lm_only | 21.09 | 11.52 | 24.41 | 27.15 | 13.09 |

Tohum başına köprü:

| | ood | free_seen_ood | free_val_ood | free_new_iid | free_new_ood |
|---|---|---|---|---|---|
| s6 | 98.05 | 96.09 | 10.74 | 21.68 | 10.35 |
| s7 | 98.24 | 98.05 | 14.45 | 16.21 | 8.2 |
| s8 | 97.27 | 97.46 | 9.38 | 16.99 | 8.79 |

## Kapılar

- G7-1 free_new_ood>=80: TUTMADI
- G7-2 free_new_ood-max(ctrl)>=30: TUTMADI
- G7-3 free_new_iid>=90: TUTMADI
- G7-4 ood>=95: TUTTU
- G7-5 free_seen_ood>=95: TUTTU

## Doğrulamayla seçim (son adım `free_val_ood`, V1 ailesi, n=128)

- s6: val free_val_ood 14.06, val ood 100.0 (4182 s)
- s8: val free_val_ood 10.94, val ood 100.0 (2893 s)
- s7: val free_val_ood 7.81, val ood 100.0 (2768 s)

Seçilen: **`p8b_bridge_ek7_s6`**; testi: {'ood': 98.05, 'free_seen_ood': 96.09, 'free_val_ood': 10.74, 'free_new_iid': 21.68, 'free_new_ood': 10.35}

## Teşhis: ad önseli rule 0, tohum 6 (`_ek7r0`; kapı değil)

| | ood | free_seen_ood | free_val_ood | free_new_iid | free_new_ood |
|---|---|---|---|---|---|
| bridge | 97.66 | 94.53 | 14.65 | 16.02 | 15.04 |
| bridge@oracle | 98.44 | 100.0 | 100.0 | 100.0 | 100.0 |
| randproc | 21.09 | 17.58 | 23.44 | 27.93 | 10.74 |
| noproc_e2e | 27.73 | 21.68 | 24.8 | 31.64 | 22.27 |

