# V6-0 Ek 8 — serbest Türkçe biçimler (`_ek8`; otomatik özet, ham JSON'dan)

Hüküm: **FAIL**  ·  tamamlanan tohumlar: [6, 7, 8]

## Taban: Ek 7 öncesi köprü `_ws0_s4` (aynı test soruları)

| | ood | free_seen_ood | free_val_ood | free_new_iid | free_new_ood |
|---|---|---|---|---|---|
| base_bridge | 99.02 | 4.3 | 4.3 | 1.56 | 0.0 |
| base_bridge@oracle | 99.02 | 31.64 | 50.0 | 42.77 | 0.0 |
| lm_only | 21.09 | 11.52 | 24.41 | 27.15 | 13.09 |

## `_ek8` (3 tohum ortalaması)

| | ood | free_seen_ood | free_val_ood | free_new_iid | free_new_ood |
|---|---|---|---|---|---|
| bridge | 97.85 | 97.85 | 38.02 | 72.2 | 31.12 |
| bridge@oracle | 98.18 | 100.0 | 100.0 | 100.0 | 100.0 |
| randproc | 22.59 | 18.75 | 24.22 | 29.75 | 11.59 |
| noproc_e2e | 26.3 | 22.27 | 24.48 | 30.47 | 23.63 |
| lm_only | 21.09 | 11.52 | 24.41 | 27.15 | 13.09 |

Tohum başına köprü:

| | ood | free_seen_ood | free_val_ood | free_new_iid | free_new_ood |
|---|---|---|---|---|---|
| s6 | 98.44 | 99.02 | 33.2 | 68.55 | 26.37 |
| s7 | 98.44 | 98.63 | 40.04 | 72.66 | 27.73 |
| s8 | 96.68 | 95.9 | 40.82 | 75.39 | 39.26 |

## Kapılar

- G8-1 free_new_ood>=80: TUTMADI
- G8-2 free_new_ood-max(ctrl)>=30: TUTMADI
- G8-3 free_new_iid>=90: TUTMADI
- G8-4 ood>=95: TUTTU
- G8-5 free_seen_ood>=95: TUTTU

## Doğrulamayla seçim (son adım `free_val_ood`, V1 ailesi, n=128)

- s8: val free_val_ood 42.19, val ood 100.0 (2750 s)
- s7: val free_val_ood 41.41, val ood 100.0 (2762 s)
- s6: val free_val_ood 34.38, val ood 100.0 (3372 s)

Seçilen: **`p8b_bridge_ek8_s8`**; testi: {'ood': 96.68, 'free_seen_ood': 95.9, 'free_val_ood': 40.82, 'free_new_iid': 75.39, 'free_new_ood': 39.26}

