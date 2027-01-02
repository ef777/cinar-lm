# V6-0 Ek 10 — argüman çerçevesi dilbilgisi (`_ek10`; otomatik özet, ham JSON'dan)

Hüküm: **FAIL**  ·  tamamlanan tohumlar: [6, 7, 8]

Ana ölçüt yeni test aileleri T3–T4 (`fr_new_*`, 2–4 değişken); `free_new_*` eski T1–T2 (ikincil).

## Taban: Ek 8'in seçilen köprüsü `_ek8_s8` (aynı test soruları)

| | ood | free_seen_ood | free_new_iid | free_new_ood | fr_val_ood | fr_new_iid | fr_new_ood |
|---|---|---|---|---|---|---|---|
| base_bridge | 96.68 | 95.9 | 75.39 | 39.26 | 24.8 | 59.18 | 28.32 |
| base_bridge@oracle | 97.46 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| lm_only | 21.09 | 11.52 | 27.15 | 13.09 | 7.42 | 22.46 | 16.6 |

## `_ek10` (3 tohum ortalaması)

| | ood | free_seen_ood | free_new_iid | free_new_ood | fr_val_ood | fr_new_iid | fr_new_ood |
|---|---|---|---|---|---|---|---|
| bridge | 96.48 | 95.31 | 53.84 | 34.18 | 44.99 | 58.85 | 40.76 |
| bridge@oracle | 98.05 | 100.0 | 99.8 | 100.0 | 100.0 | 100.0 | 100.0 |
| randproc | 21.61 | 17.9 | 28.58 | 12.89 | 20.77 | 27.41 | 20.64 |
| noproc_e2e | 26.69 | 22.33 | 31.32 | 23.76 | 29.43 | 30.6 | 28.45 |
| lm_only | 21.09 | 11.52 | 27.15 | 13.09 | 7.42 | 22.46 | 16.6 |

Tohum başına köprü:

| | ood | free_seen_ood | free_new_iid | free_new_ood | fr_val_ood | fr_new_iid | fr_new_ood |
|---|---|---|---|---|---|---|---|
| s6 | 96.09 | 94.92 | 55.08 | 37.11 | 44.34 | 61.13 | 37.89 |
| s7 | 96.68 | 95.51 | 55.08 | 30.47 | 46.09 | 61.72 | 45.51 |
| s8 | 96.68 | 95.51 | 51.37 | 34.96 | 44.53 | 53.71 | 38.87 |

## Kapılar

- G10-1 fr_new_ood>=80: TUTMADI
- G10-2 fr_new_ood-max(ctrl)>=30: TUTMADI
- G10-3 fr_new_iid>=90: TUTMADI
- G10-4 ood>=95: TUTTU
- G10-5 free_seen_ood>=95: TUTTU

## Doğrulamayla seçim (son adım `fr_val_ood`, V2 ailesi)

- s6: val fr_val_ood 39.84, val ood 98.44 (4217 s)
- s8: val fr_val_ood 38.28, val ood 98.44 (3443 s)
- s7: val fr_val_ood 36.72, val ood 96.88 (3001 s)

Seçilen: **`p8b_bridge_ek10_s6`**; testi: {'ood': 96.09, 'free_seen_ood': 94.92, 'free_new_iid': 55.08, 'free_new_ood': 37.11, 'fr_val_ood': 44.34, 'fr_new_iid': 61.13, 'fr_new_ood': 37.89}

