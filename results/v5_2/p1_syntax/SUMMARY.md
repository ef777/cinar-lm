# P1 pilot — özet (ham JSON'dan otomatik)

Test kümesi, n=256/rejim; değerler program başına `seg_exact` (%), ortalama ± örneklem std (tohum sayısı parantezde).

| Varyant (tohum) | iid | long_block | deep | deep_long | ladder | cascade | param |
|---|---|---|---|---|---|---|---|
| `flat` (2) | 100.0 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 747485 |
| `flat_cov` (2) | 100.0 ± 0.0 | 100.0 ± 0.0 | 18.8 ± 0.0 | 19.1 ± 0.0 | 26.2 ± 0.0 | 18.6 ± 3.0 | 747485 |
| `softstack` (1) | 100.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 879649 |
| `counter` (2) | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 698711 |
| `counter_ctx` (2) | 100.0 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.4 ± 0.6 | 699991 |
| `counter2` (3) | 100.0 ± 0.0 | 100.0 ± 0.0 | 95.3 ± 8.1 | 98.8 ± 2.0 | 88.9 ± 19.2 | 83.3 ± 28.9 | 698197 |
| `counter2_ctx` (2) | 100.0 ± 0.0 | 100.0 ± 0.0 | 96.3 ± 5.2 | 98.4 ± 2.2 | 98.4 ± 2.2 | 96.7 ± 4.1 | 699221 |
| `rule` (eğitimsiz, yalnız sayım) | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 0 |

## Sayım doğruluğu (gerçek sayım değerine göre, `deep`+`cascade` birleşik değil; `cascade` rejimi)

| Varyant | n=1 | n=2 | n=3 | n=4 | n=5 | n=6 | n=7 | n=8 |
|---|---|---|---|---|---|---|---|---|
| `flat` | 40.1 ± 4.4 | 31.3 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | — |
| `flat_cov` | 60.5 ± 0.8 | 45.7 ± 4.6 | 63.1 ± 10.2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | — |
| `softstack` | 33.1 | 31.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | — |
| `counter` | 65.7 ± 43.2 | 68.9 ± 13.2 | 78.4 ± 3.0 | 77.9 ± 8.1 | 84.5 ± 7.3 | 84.4 ± 22.1 | 100.0 ± 0.0 | — |
| `counter_ctx` | 34.2 ± 0.4 | 31.3 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | — |
| `counter2` | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | — |
| `counter2_ctx` | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | — |

## ENDIF olay precision / recall (test, tohum ortalaması)

| Varyant | iid | long_block | deep | deep_long | ladder | cascade |
|---|---|---|---|---|---|---|
| `flat` | 100.0 / 100.0 | 100.0 / 100.0 | 13.7 / 42.1 | 8.9 / 40.4 | 23.2 / 49.4 | 12.0 / 36.2 |
| `flat_cov` | 100.0 / 100.0 | 100.0 / 100.0 | 38.1 / 61.7 | 30.4 / 62.7 | 60.7 / 69.9 | 36.1 / 58.8 |
| `softstack` | 100.0 / 100.0 | 100.0 / 100.0 | 22.6 / 35.3 | 13.9 / 34.0 | 39.2 / 44.1 | 22.4 / 33.5 |
| `counter` | 32.7 / 100.0 | 20.5 / 99.2 | 25.5 / 71.8 | 18.6 / 68.1 | 33.0 / 80.4 | 37.6 / 78.0 |
| `counter_ctx` | 100.0 / 100.0 | 100.0 / 100.0 | 79.9 / 36.1 | 87.0 / 34.1 | 93.2 / 44.1 | 81.3 / 35.5 |
| `counter2` | 100.0 / 100.0 | 100.0 / 100.0 | 99.2 / 100.0 | 99.9 / 100.0 | 97.0 / 100.0 | 96.3 / 100.0 |
| `counter2_ctx` | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |

## Kapılar (ön kayıt, `counter`, 3 tohum ortalaması)

* K1 iid ≥ 95: **FAIL** (0.00; tohum=2)
* K2 her yeni rejim ≥ 90: long_block 0.0 FAIL, deep 0.0 FAIL, deep_long 0.0 FAIL, ladder 0.0 FAIL, cascade 0.0 FAIL
* K3 deep: counter−flat = +0.0, counter−flat_cov = -18.8 → **FAIL**
* **Karar: FAIL** (henüz 3 tohum yok — geçici)
* Ek 2 `counter2` (iterasyon 2; tohum=3): K1 100.0, K2 long_block 100.0, deep 95.3, deep_long 98.8, ladder 88.9, cascade 83.3, K3 +95.3/+76.6 → **PARTIAL**
* Ek 2 `counter2_ctx` (iterasyon 2; tohum=2): K1 100.0, K2 long_block 100.0, deep 96.3, deep_long 98.4, ladder 98.4, cascade 96.7, K3 +96.3/+77.5 → **PASS** (geçici)

Sızıntı (test programı eğitimde görüldü, en kötü koşu): {'iid': 0, 'long_block': 0, 'deep': 0, 'deep_long': 0, 'ladder': 0, 'cascade': 0}
Test kümesinde kompakt sözlük dışı token (en kötü koşu): 0

Süre (s, koşu başına, CPU 2 iş parçacığı): flat 3600.4 ± 687.6, flat_cov 5732.8 ± 111.6, softstack 6982.1, counter 4341.1 ± 673.2, counter_ctx 4780.0 ± 1240.4, counter2 3482.4 ± 1524.8, counter2_ctx 4779.7 ± 1239.4
