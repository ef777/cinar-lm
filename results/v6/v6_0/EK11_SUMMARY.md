# V6-0 Ek 11 — çekim çeşitliliği (`_ek11`; otomatik özet, ham JSON'dan)

Hüküm: **FAIL**  ·  tamamlanan tohumlar: [6, 7, 8]

Ana ölçüt test aileleri T5–T7 (`ci_new_*`: görülmemiş çekim türleri -ArAk, -DIktAn sonra, geçmiş 3. tekil); `fr_new_*` Ek 10 testi (ikincil).

## Taban: Ek 10 köprüleri (aynı test soruları)

| | ood | free_seen_ood | ci_val_iid | ci_val_ood | ci_new_iid | ci_new_ood | fr_new_iid | fr_new_ood |
|---|---|---|---|---|---|---|---|---|
| _ek10_s6 | 96.09 | 94.92 | 73.44 | 34.96 | 60.94 | 29.69 | 61.13 | 37.89 |
| _ek10_s7 | 96.68 | 95.51 | 72.07 | 47.85 | 67.58 | 30.66 | 61.72 | 45.51 |
| _ek10_s8 | 96.68 | 95.51 | 63.67 | 40.43 | 56.05 | 28.52 | 53.71 | 38.87 |
| ortalama | 96.48 | 95.31 | 69.73 | 41.08 | 61.52 | 29.62 | 58.85 | 40.76 |

## `_ek11` (3 tohum ortalaması)

| | ood | free_seen_ood | ci_val_iid | ci_val_ood | ci_new_iid | ci_new_ood | fr_new_iid | fr_new_ood |
|---|---|---|---|---|---|---|---|---|
| bridge | 97.01 | 92.64 | 71.88 | 67.51 | 74.8 | 46.42 | 64.58 | 42.77 |
| bridge@oracle | 98.24 | 100.0 | 100.0 | 100.0 | 100.0 | 99.54 | 100.0 | 100.0 |
| randproc | 21.68 | 18.69 | 33.4 | 16.54 | 28.39 | 16.47 | 27.08 | 19.92 |
| noproc_e2e | 27.15 | 23.05 | 36.72 | 28.19 | 33.14 | 29.62 | 31.32 | 28.06 |
| lm_only | 21.09 | 11.52 | 29.1 | 12.89 | 21.48 | 8.98 | 22.46 | 16.6 |

Tohum başına köprü:

| | ood | free_seen_ood | ci_val_iid | ci_val_ood | ci_new_iid | ci_new_ood | fr_new_iid | fr_new_ood |
|---|---|---|---|---|---|---|---|---|
| s6 | 97.27 | 94.14 | 72.85 | 66.02 | 78.32 | 50.78 | 66.41 | 43.75 |
| s7 | 97.85 | 88.09 | 73.05 | 71.68 | 67.97 | 38.67 | 62.5 | 40.43 |
| s8 | 95.9 | 95.7 | 69.73 | 64.84 | 78.12 | 49.8 | 64.84 | 44.14 |

## Kapılar

- G11-1 ci_new_iid>=90: TUTMADI
- G11-2 ci_new_ood>=70: TUTMADI
- G11-3 ci_new_ood-max(ctrl)>=30: TUTMADI
- G11-4 ood>=95: TUTTU
- G11-5 free_seen_ood>=95: TUTMADI
- G11-6 ci_new_iid-Ek10>=5: TUTTU

## Doğrulamayla seçim (son adım `ci_val_ood`, V3a/V3c/V3d)

- s7: val ci_val_ood 65.62, val ood 98.44 (2896 s)
- s8: val ci_val_ood 59.38, val ood 98.44 (4111 s)
- s6: val ci_val_ood 57.81, val ood 98.44 (3512 s)

Seçilen: **`p8b_bridge_ek11_s7`**; testi: {'ood': 97.85, 'free_seen_ood': 88.09, 'ci_val_iid': 73.05, 'ci_val_ood': 71.68, 'ci_new_iid': 67.97, 'ci_new_ood': 38.67, 'fr_new_iid': 62.5, 'fr_new_ood': 40.43}

