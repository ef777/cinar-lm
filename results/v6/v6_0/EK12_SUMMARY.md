# V6-0 Ek 12 — geniş fiil sözlüğü (`_ek12`; otomatik özet, ham JSON'dan)

Hüküm: **FAIL**  ·  tamamlanan tohumlar: [6, 7, 8]

Ana ölçüt test aileleri T8–T9 (`lx_new_*`: eğitim kökleri, görülmemiş bağlaç / soru / giriş) ve el yazısı H12 (40 soru). `lx_held_*` (T10) yeni tutulan kökler: kontrol, kapı değil. `free_new_*` / `fr_new_*` / `ci_new_*` (T1–T7): kökleri ve çekimleri artık eğitimde — yalnız KAPSAMA ölçümü, genelleme değil.

## Taban: serbest Türkçe köprüsü `_ek8_s8` (aynı test soruları)

| | ood | free_seen_ood | lx_val_ood | lx_new_iid | lx_new_ood | lx_held_iid | lx_held_ood | free_new_iid | free_new_ood | fr_new_iid | fr_new_ood | ci_new_iid | ci_new_ood |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base_bridge | 96.68 | 95.9 | 32.62 | 61.13 | 28.71 | 56.25 | 38.87 | 75.39 | 39.26 | 59.18 | 28.32 | 56.45 | 34.18 |

## `_ek12` (3 tohum ortalaması)

| | ood | free_seen_ood | lx_val_ood | lx_new_iid | lx_new_ood | lx_held_iid | lx_held_ood | free_new_iid | free_new_ood | fr_new_iid | fr_new_ood | ci_new_iid | ci_new_ood |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bridge | 97.53 | 85.94 | 83.59 | 91.67 | 91.99 | 51.11 | 40.62 | 89.06 | 85.55 | 88.41 | 82.16 | 99.22 | 99.35 |
| bridge@oracle | 97.98 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| randproc | 21.75 | 17.51 | 13.61 | 28.45 | 16.66 | 30.79 | 15.69 | 30.01 | 14.84 | 26.11 | 19.21 | 28.19 | 16.93 |
| noproc_e2e | 26.76 | 23.05 | 25.0 | 34.7 | 30.79 | 34.12 | 25.91 | 31.31 | 23.11 | 30.08 | 28.58 | 34.31 | 31.64 |
| lm_only | 21.09 | 11.52 | 13.87 | 27.15 | 13.09 | 27.34 | 7.62 | 27.15 | 13.09 | 22.46 | 16.6 | 21.48 | 8.98 |

Tohum başına köprü:

| | ood | free_seen_ood | lx_val_ood | lx_new_iid | lx_new_ood | lx_held_iid | lx_held_ood | free_new_iid | free_new_ood | fr_new_iid | fr_new_ood | ci_new_iid | ci_new_ood |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s6 | 97.46 | 86.52 | 84.38 | 79.1 | 86.72 | 50.98 | 39.84 | 88.09 | 84.18 | 86.52 | 82.23 | 100.0 | 100.0 |
| s7 | 98.05 | 88.48 | 82.81 | 97.66 | 92.77 | 51.95 | 41.8 | 86.91 | 80.66 | 86.13 | 79.3 | 99.41 | 99.8 |
| s8 | 97.07 | 82.81 | 83.59 | 98.24 | 96.48 | 50.39 | 40.23 | 92.19 | 91.8 | 92.58 | 84.96 | 98.24 | 98.24 |

## El yazısı H12 (40 soru; açgözlü üretim, dizge eşitliği)

| köprü | köprü açık | yalnız dil modeli |
|---|---|---|
| p8b_bridge_ek12_s6 | 47.5 | 5.0 |
| p8b_bridge_ek12_s7 | 47.5 | 5.0 |
| p8b_bridge_ek12_s8 | 47.5 | 5.0 |
| p8b_bridge_ek8_s8 | 40.0 | 5.0 |
| p8b_bridge_ek10_s6 | 15.0 | 5.0 |
| p8b_bridge_ws0_s4 | 5.0 | 5.0 |

Ek 12 ortalaması: köprü 47.5, yalnız dil modeli 5.0

## Kapılar

- G12-1 lx_new_iid>=90: TUTTU
- G12-2 lx_new_ood>=70: TUTTU
- G12-3 lx_new_ood-max(ctrl)>=30: TUTTU
- G12-4 ood>=95: TUTTU
- G12-5 free_seen_ood>=95: TUTMADI
- G12-6 H12>=75 ve H12-lm>=30: TUTMADI

## Doğrulamayla seçim (son adım `lx_val_ood`, V5)

- s8: val lx_val_ood 89.06, val ood 100.0 (2990 s)
- s6: val lx_val_ood 88.28, val ood 98.44 (4419 s)
- s7: val lx_val_ood 86.72, val ood 98.44 (2917 s)

Seçilen: **`p8b_bridge_ek12_s8`**; testi: {'ood': 97.07, 'free_seen_ood': 82.81, 'lx_val_ood': 83.59, 'lx_new_iid': 98.24, 'lx_new_ood': 96.48, 'lx_held_iid': 50.39, 'lx_held_ood': 40.23, 'free_new_iid': 92.19, 'free_new_ood': 91.8, 'fr_new_iid': 92.58, 'fr_new_ood': 84.96, 'ci_new_iid': 98.24, 'ci_new_ood': 98.24}

