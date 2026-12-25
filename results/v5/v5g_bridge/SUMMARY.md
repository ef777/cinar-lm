# V5-G özet (otomatik, ham JSON'dan: research/v5/v5g_bridge/summarize.py)

## Ana tablo (n=256, Python / Türkçe, %)

| Model | iid | len32 | len64 | len128 | struct | num |
|---|---:|---:|---:|---:|---:|---:|
| **oracle_packet tavanı** | 96.5 / 97.7 | 88.3 / 91.0 | 82.0 / 77.3 | 74.2 / 73.8 | 74.6 / 85.9 | 96.9 / 97.3 |
| v1 `bridge` (parse+ce+trace) | 67.2 / 68.0 <sub>seg 7/27</sub> | 36.7 / 39.5 <sub>seg 0/4</sub> | 33.6 / 28.1 <sub>seg 0/0</sub> | 31.6 / 26.2 <sub>seg 0/0</sub> | 37.9 / 6.6 <sub>seg 0/29</sub> | 5.9 / 5.5 <sub>seg 7/27</sub> |
| v1 `bridge_lit` | 69.9 / 73.4 <sub>seg 7/7</sub> | 39.8 / 47.7 <sub>seg 0/0</sub> | 35.2 / 35.9 <sub>seg 0/0</sub> | 34.8 / 28.1 <sub>seg 0/0</sub> | 23.8 / 52.3 <sub>seg 0/0</sub> | 17.2 / 15.2 <sub>seg 7/7</sub> |
| v2 sert kapı baştan | 12.9 / 9.0 <sub>seg 0/0</sub> | 12.1 / 11.7 <sub>seg 0/0</sub> | 9.4 / 9.4 <sub>seg 0/0</sub> | 8.2 / 5.1 <sub>seg 0/0</sub> | 4.7 / 4.7 <sub>seg 0/0</sub> | 3.9 / 4.3 <sub>seg 0/0</sub> |
| v3 sert kapı %60'tan | 31.2 / 35.9 <sub>seg 1/2</sub> | 12.5 / 13.7 <sub>seg 0/0</sub> | 12.5 / 12.9 <sub>seg 0/0</sub> | 12.5 / 14.4 <sub>seg 0/0</sub> | 2.7 / 6.2 <sub>seg 0/0</sub> | 5.1 / 5.9 <sub>seg 2/2</sub> |
| v3a ev_w=10, kapı yok | 59.4 / 62.5 <sub>seg 7/100</sub> | 30.1 / 39.1 <sub>seg 0/100</sub> | 30.5 / 32.8 <sub>seg 0/100</sub> | 28.9 / 28.9 <sub>seg 0/100</sub> | 8.6 / 6.6 <sub>seg 0/100</sub> | 7.0 / 5.9 <sub>seg 7/100</sub> |
| v4 yalnız-parse ev_w=10 | 90.2 / 89.8 <sub>seg 100/100</sub> | 76.2 / 67.2 <sub>seg 99/100</sub> | 67.2 / 51.2 <sub>seg 99/100</sub> | 55.1 / 50.8 <sub>seg 98/100</sub> | 25.4 / 46.9 <sub>seg 49/100</sub> | 5.9 / 3.1 <sub>seg 100/100</sub> |
| v4 yalnız-parse ev_w=1 | 87.1 / 93.0 <sub>seg 100/100</sub> | 62.1 / 75.4 <sub>seg 100/100</sub> | 50.8 / 53.9 <sub>seg 100/100</sub> | 48.4 / 46.5 <sub>seg 100/100</sub> | 43.0 / 70.7 <sub>seg 49/100</sub> | 6.6 / 5.5 <sub>seg 100/100</sub> |
| v4 yalnız-parse + lit | 93.8 / 88.3 <sub>seg 100/100</sub> | 77.0 / 66.8 <sub>seg 100/100</sub> | 66.4 / 52.0 <sub>seg 100/100</sub> | 59.0 / 51.2 <sub>seg 100/100</sub> | 59.8 / 42.2 <sub>seg 49/100</sub> | 92.2 / 87.9 <sub>seg 100/100</sub> |
| v4c +çağrı kuralı (yumuşak) | 96.5 / 97.7 <sub>seg 100/100</sub> | 88.3 / 91.4 <sub>seg 100/100</sub> | 84.0 / 77.0 <sub>seg 100/100</sub> | 75.4 / 74.6 <sub>seg 100/100</sub> | 51.2 / 85.9 <sub>seg 23/100</sub> | 8.6 / 4.7 <sub>seg 100/100</sub> |
| v4c +lit (yumuşak) | 96.5 / 97.7 <sub>seg 100/100</sub> | 88.3 / 91.4 <sub>seg 100/100</sub> | 83.2 / 77.7 <sub>seg 100/99</sub> | 75.4 / 73.8 <sub>seg 100/96</sub> | 47.3 / 85.9 <sub>seg 23/100</sub> | 96.9 / 97.3 <sub>seg 100/100</sub> |
| `body_aux` v1 (işlemcisiz) | 33.6 / 33.2 | 23.8 / 19.5 | 26.2 / 21.5 | 21.9 / 21.9 | 5.1 / 4.7 | 3.1 / 4.7 |
| `body_aux` v2 (işlemcisiz) | 30.9 / 30.1 | 21.1 / 19.9 | 24.6 / 21.9 | 23.1 / 20.3 | 5.5 / 4.3 | 3.1 / 3.9 |
| `body_aux` v4c 4000 adım (işlemcisiz, eşit bütçe) | 36.3 / 39.5 | 23.8 / 22.7 | 28.9 / 26.9 | 26.6 / 27.3 | 5.5 / 4.7 | 6.2 / 5.1 |
| `body_aux` v4c +lit 4000 adım | 35.5 / 31.2 | 24.6 / 21.5 | 28.5 / 24.6 | 25.4 / 21.5 | 5.9 / 4.3 | 4.7 / 3.1 |
| v4d keşif: +lit +ELSE'siz IF | 96.5 / 97.7 <sub>seg 100/100</sub> | 88.7 / 91.4 <sub>seg 100/100</sub> | 83.6 / 77.7 <sub>seg 100/100</sub> | 74.6 / 74.2 <sub>seg 99/100</sub> | 63.3 / 85.9 <sub>seg 46/100</sub> | 96.9 / 97.3 <sub>seg 100/100</sub> |

## Sert paket (modelin argmax kararları, tek-sıcak) — sonradan eklenen çıkarım kipi

| Model | iid | len32 | len64 | len128 | struct | num |
|---|---:|---:|---:|---:|---:|---:|
| **oracle_packet tavanı** | 96.5 / 97.7 | 88.3 / 91.0 | 82.0 / 77.3 | 74.2 / 73.8 | 74.6 / 85.9 | 96.9 / 97.3 |
| v4c +çağrı kuralı (sert) | 96.5 / 97.7 <sub>seg 100/100</sub> | 87.9 / 91.4 <sub>seg 100/100</sub> | 84.0 / 77.0 <sub>seg 100/100</sub> | 75.0 / 74.6 <sub>seg 100/100</sub> | 51.2 / 85.9 <sub>seg 23/100</sub> | 8.2 / 4.7 <sub>seg 100/100</sub> |
| v4c +lit (sert) | 96.5 / 97.7 <sub>seg 100/100</sub> | 88.3 / 91.4 <sub>seg 100/100</sub> | 83.2 / 77.7 <sub>seg 100/99</sub> | 75.4 / 74.2 <sub>seg 100/96</sub> | 47.3 / 85.9 <sub>seg 23/100</sub> | 96.9 / 97.3 <sub>seg 100/100</sub> |
| v4d keşif: +lit +ELSE'siz IF | 96.5 / 97.7 <sub>seg 100/100</sub> | 88.7 / 91.4 <sub>seg 100/100</sub> | 83.2 / 77.7 <sub>seg 100/100</sub> | 74.2 / 74.2 <sub>seg 99/100</sub> | 63.3 / 85.9 <sub>seg 46/100</sub> | 96.9 / 97.3 <sub>seg 100/100</sub> |

## v5g_bridge_v4c_p10: 3 tohum, yumuşak (ortalama ± std)

| Model | iid | len32 | len64 | len128 | struct | num |
|---|---:|---:|---:|---:|---:|---:|
| ort. (3 tohum) | 96.5±0.0 / 97.7±0.0 | 88.4±0.2 / 91.4±0.0 | 83.9±0.2 / 77.2±0.2 | 76.2±0.7 / 74.5±0.2 | 56.5±6.2 / 85.9±0.0 | 7.7±0.8 / 5.2±0.6 |
| v5g_bridge_v4c_p10_s0.json | 96.5 / 97.7 <sub>seg 100/100</sub> | 88.3 / 91.4 <sub>seg 100/100</sub> | 84.0 / 77.0 <sub>seg 100/100</sub> | 75.4 / 74.6 <sub>seg 100/100</sub> | 51.2 / 85.9 <sub>seg 23/100</sub> | 8.6 / 4.7 <sub>seg 100/100</sub> |
| v5g_bridge_v4c_p10_s1.json | 96.5 / 97.7 <sub>seg 100/100</sub> | 88.7 / 91.4 <sub>seg 100/100</sub> | 84.0 / 77.3 <sub>seg 100/100</sub> | 76.6 / 74.6 <sub>seg 100/100</sub> | 63.3 / 85.9 <sub>seg 71/100</sub> | 7.0 / 5.9 <sub>seg 100/100</sub> |
| v5g_bridge_v4c_p10_s2.json | 96.5 / 97.7 <sub>seg 100/100</sub> | 88.3 / 91.4 <sub>seg 100/100</sub> | 83.6 / 77.3 <sub>seg 100/100</sub> | 76.6 / 74.2 <sub>seg 100/100</sub> | 55.1 / 85.9 <sub>seg 23/100</sub> | 7.4 / 5.1 <sub>seg 100/100</sub> |

## v5g_bridge_v4c_p10_lit: 3 tohum, yumuşak (ortalama ± std)

| Model | iid | len32 | len64 | len128 | struct | num |
|---|---:|---:|---:|---:|---:|---:|
| ort. (3 tohum) | 96.5±0.0 / 97.7±0.0 | 88.3±0.0 / 91.4±0.0 | 83.6±0.4 / 77.2±0.5 | 75.7±0.2 / 74.0±0.2 | 46.4±0.8 / 85.9±0.0 | 96.5±0.4 / 97.3±0.0 |
| v5g_bridge_v4c_p10_lit_s0.json | 96.5 / 97.7 <sub>seg 100/100</sub> | 88.3 / 91.4 <sub>seg 100/100</sub> | 83.2 / 77.7 <sub>seg 100/99</sub> | 75.4 / 73.8 <sub>seg 100/96</sub> | 47.3 / 85.9 <sub>seg 23/100</sub> | 96.9 / 97.3 <sub>seg 100/100</sub> |
| v5g_bridge_v4c_p10_lit_s1.json | 96.5 / 97.7 <sub>seg 100/100</sub> | 88.3 / 91.4 <sub>seg 100/100</sub> | 84.0 / 77.0 <sub>seg 100/100</sub> | 75.8 / 73.8 <sub>seg 100/100</sub> | 45.7 / 85.9 <sub>seg 49/100</sub> | 96.1 / 97.3 <sub>seg 100/100</sub> |
| v5g_bridge_v4c_p10_lit_s2.json | 96.5 / 97.7 <sub>seg 100/100</sub> | 88.3 / 91.4 <sub>seg 100/100</sub> | 83.6 / 77.0 <sub>seg 100/100</sub> | 75.8 / 74.2 <sub>seg 100/100</sub> | 46.1 / 85.9 <sub>seg 23/100</sub> | 96.5 / 97.3 <sub>seg 100/100</sub> |

## Ön kayıtlı kapılar

_Kontrol (G4): `v5g_body_aux_v4c_s0.json` (4000 adım), tek tohum._

**v1 (ön kayıtlı ilk koşu, yumuşak)**

| Kapı | Sonuç | Değer |
|---|---|---|
| G1 köprü (Py ve TR IID ≥ 95) | FAIL | Py 67.2 / TR 68.0 |
| G2 uzunluk (ort. len32 ≥ 85, len64 ≥ 70) | FAIL | len32 38.1 · len64 30.9 |
| G3 yapı (ort. struct ≥ 75) | FAIL | struct 22.3 |
| G4 kontrol farkı (len32 ve struct ≥ +30) | FAIL | len32 +14.8 · struct +17.2 |
| G5 sayı (lit, ort. num ≥ 80) | FAIL | num 16.2 |

**v4c tohum 0 (5. iterasyon, yumuşak)**

| Kapı | Sonuç | Değer |
|---|---|---|
| G1 köprü (Py ve TR IID ≥ 95) | PASS | Py 96.5 / TR 97.7 |
| G2 uzunluk (ort. len32 ≥ 85, len64 ≥ 70) | PASS | len32 89.8 · len64 80.5 |
| G3 yapı (ort. struct ≥ 75) | FAIL | struct 68.6 |
| G4 kontrol farkı (len32 ve struct ≥ +30) | PASS | len32 +66.6 · struct +63.5 |
| G5 sayı (lit, ort. num ≥ 80) | PASS | num 97.1 |

**v4c tohum 0 (5. iterasyon, SERT)**

| Kapı | Sonuç | Değer |
|---|---|---|
| G1 köprü (Py ve TR IID ≥ 95) | PASS | Py 96.5 / TR 97.7 |
| G2 uzunluk (ort. len32 ≥ 85, len64 ≥ 70) | PASS | len32 89.7 · len64 80.5 |
| G3 yapı (ort. struct ≥ 75) | FAIL | struct 68.6 |
| G4 kontrol farkı (len32 ve struct ≥ +30) | PASS | len32 +66.4 · struct +63.5 |
| G5 sayı (lit, ort. num ≥ 80) | PASS | num 97.1 |

**v4c 3-tohum ortalaması (yumuşak) — ana sonuç**

| Kapı | Sonuç | Değer |
|---|---|---|
| G1 köprü (Py ve TR IID ≥ 95) | PASS | Py 96.5 / TR 97.7 |
| G2 uzunluk (ort. len32 ≥ 85, len64 ≥ 70) | PASS | len32 89.9 · len64 80.5 |
| G3 yapı (ort. struct ≥ 75) | FAIL | struct 71.2 |
| G4 kontrol farkı (len32 ve struct ≥ +30) | PASS | len32 +66.7 · struct +66.1 |
| G5 sayı (lit, ort. num ≥ 80) | PASS | num 96.9 |


## Keşif v4d (DESIGN Ek A; kapı değil): eğitimde %50 ELSE'siz IF

| Model | iid | len32 | len64 | len128 | struct | num |
|---|---:|---:|---:|---:|---:|---:|
| v4d +lit +ELSE'siz IF (yumuşak) | 96.5 / 97.7 <sub>seg 100/100</sub> | 88.7 / 91.4 <sub>seg 100/100</sub> | 83.6 / 77.7 <sub>seg 100/100</sub> | 74.6 / 74.2 <sub>seg 99/100</sub> | 63.3 / 85.9 <sub>seg 46/100</sub> | 96.9 / 97.3 <sub>seg 100/100</sub> |
