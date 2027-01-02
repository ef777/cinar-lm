# V6-0 Ek 13 — sözcük sonrası çapası (`_ek13`; otomatik özet, ham JSON'dan)

Hüküm: **FAIL**  ·  tamamlanan tohumlar: [6, 7, 8]

Veri Ek 12 ile aynı (aynı metinler); tek fark olay konumu: çapa sözcüğünün son tokenından SONRAKİ token. Ana ölçüt görülen aileler (`free_seen_ood`, F1–F5) ve Ek 12'ye göre yeni aileler (`lx_new_*`) ile H12.

## Taban: Ek 12 (3 tohum ortalaması, aynı test soruları)

| | ood | free_seen_ood | lx_val_ood | lx_new_iid | lx_new_ood | lx_held_iid | lx_held_ood | free_new_iid | free_new_ood | fr_new_iid | fr_new_ood | ci_new_iid | ci_new_ood |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bridge | 97.53 | 85.94 | 83.59 | 91.67 | 91.99 | 51.11 | 40.62 | 89.06 | 85.55 | 88.41 | 82.16 | 99.22 | 99.35 |

## `_ek13` (3 tohum ortalaması)

| | ood | free_seen_ood | lx_val_ood | lx_new_iid | lx_new_ood | lx_held_iid | lx_held_ood | free_new_iid | free_new_ood | fr_new_iid | fr_new_ood | ci_new_iid | ci_new_ood |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bridge | 93.42 | 80.15 | 80.6 | 93.75 | 86.78 | 51.5 | 23.57 | 86.33 | 81.19 | 100.0 | 97.2 | 99.8 | 88.02 |
| bridge@oracle | 98.31 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| randproc | 21.35 | 20.25 | 12.63 | 29.69 | 18.68 | 30.66 | 15.17 | 30.47 | 14.32 | 26.76 | 18.88 | 29.36 | 17.06 |
| noproc_e2e | 26.3 | 23.37 | 25.0 | 34.51 | 30.4 | 33.66 | 26.3 | 30.66 | 22.98 | 28.51 | 27.86 | 34.12 | 30.73 |
| lm_only | 21.09 | 11.52 | 13.87 | 27.15 | 13.09 | 27.34 | 7.62 | 27.15 | 13.09 | 22.46 | 16.6 | 21.48 | 8.98 |

Tohum başına köprü:

| | ood | free_seen_ood | lx_val_ood | lx_new_iid | lx_new_ood | lx_held_iid | lx_held_ood | free_new_iid | free_new_ood | fr_new_iid | fr_new_ood | ci_new_iid | ci_new_ood |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s6 | 93.95 | 78.52 | 84.18 | 93.95 | 84.38 | 57.42 | 19.14 | 86.13 | 81.84 | 100.0 | 96.09 | 100.0 | 89.06 |
| s7 | 93.55 | 83.4 | 65.23 | 89.84 | 82.42 | 47.27 | 25.78 | 86.72 | 80.47 | 100.0 | 98.63 | 100.0 | 86.72 |
| s8 | 92.77 | 78.52 | 92.38 | 97.46 | 93.55 | 49.8 | 25.78 | 86.13 | 81.25 | 100.0 | 96.88 | 99.41 | 88.28 |

## El yazısı H12 (40 soru; açgözlü üretim, dizge eşitliği)

| köprü | köprü açık | yalnız dil modeli |
|---|---|---|
| p8b_bridge_ek13_s6 | 60.0 | 5.0 |
| p8b_bridge_ek13_s7 | 55.0 | 5.0 |
| p8b_bridge_ek13_s8 | 57.5 | 5.0 |

Ek 13 ortalaması: köprü 57.5, yalnız dil modeli 5.0; Ek 12 ortalaması: köprü 47.5

## Kapılar

- G13-1 free_seen_ood>=95: TUTMADI
- G13-2 lx_new_iid ve lx_new_ood >= Ek12-5: TUTMADI
- G13-3 ood>=95: TUTMADI
- G13-4 H12 >= Ek12 H12 - 2,5: TUTTU

## Mekanizma tahmini (doğrulama bölmesi, görülen aileler; `research/v6/diag_seq.py`)

| köprü | F1 artırma bulundu | F3 artırma bulundu | F5 kopya doğru | F5 atama doğru |
|---|---|---|---|---|
| Ek 12 s6 | 0.0 | 47.5 | 58.5 | 86.8 |
| Ek 12 s7 | 0.0 | 55.0 | 85.2 | 74.1 |
| Ek 12 s8 | 0.0 | 2.5 | 50.0 | 82.7 |
| Ek 13 s6 | 83.3 | 100.0 | 65.5 | 100.0 |
| Ek 13 s7 | 86.1 | 100.0 | 65.5 | 100.0 |
| Ek 13 s8 | 83.3 | 100.0 | 59.9 | 96.1 |

Tahmin (F1 artırma ≥ 90, üç tohumda): False

## Doğrulamayla seçim (son adım ort.(`lx_val_ood`, `free_seen_ood`), doğrulama bölmesi)

- s8: val lx_val_ood 93.75, val free_seen_ood 70.31, val ood 95.31 (2859 s)
- s6: val lx_val_ood 85.16, val free_seen_ood 75.78, val ood 94.53 (4339 s)
- s7: val lx_val_ood 61.72, val free_seen_ood 78.91, val ood 96.09 (2894 s)

Seçilen: **`p8b_bridge_ek13_s8`**; testi: {'ood': 92.77, 'free_seen_ood': 78.52, 'lx_val_ood': 92.38, 'lx_new_iid': 97.46, 'lx_new_ood': 93.55, 'lx_held_iid': 49.8, 'lx_held_ood': 25.78, 'free_new_iid': 86.13, 'free_new_ood': 81.25, 'fr_new_iid': 100.0, 'fr_new_ood': 96.88, 'ci_new_iid': 99.41, 'ci_new_ood': 88.28}

## Prototip köprüsü (yalnız doğrulama bölmesi)

Aday koşulları: Ek 12 G12-6 False; Ek 13 G13-1 ve G13-3 False


Seçilen prototip köprüsü: **p8b_bridge_ek8_s8 (aday yok; değişmez)**

