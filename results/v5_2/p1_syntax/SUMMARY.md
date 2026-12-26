# P1 pilot — özet (ham JSON'dan otomatik)

Test kümesi, n=256/rejim; değerler program başına `seg_exact` (%), ortalama ± örneklem std (tohum sayısı parantezde).

| Varyant (tohum) | iid | long_block | deep | deep_long | ladder | cascade | param |
|---|---|---|---|---|---|---|---|
| `flat` (3) | 100.0 ± 0.0 | 100.0 ± 0.0 | 0.1 ± 0.2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 747485 |
| `flat_cov` (3) | 100.0 ± 0.0 | 100.0 ± 0.0 | 18.6 ± 0.2 | 19.1 ± 0.0 | 26.0 ± 0.2 | 18.1 ± 2.3 | 747485 |
| `softstack` (1) | 100.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 879649 |
| `counter` (3) | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 698711 |
| `counter_ctx` (3) | 100.0 ± 0.0 | 100.0 ± 0.0 | 1.2 ± 2.0 | 0.0 ± 0.0 | 2.9 ± 5.0 | 4.3 ± 6.8 | 699991 |
| `counter2` (3) | 100.0 ± 0.0 | 100.0 ± 0.0 | 95.3 ± 8.1 | 98.8 ± 2.0 | 88.9 ± 19.2 | 83.3 ± 28.9 | 698197 |
| `counter2_ctx` (3) | 100.0 ± 0.0 | 100.0 ± 0.0 | 96.0 ± 3.8 | 97.4 ± 2.4 | 98.4 ± 1.6 | 96.1 ± 3.1 | 699221 |
| `rule` (eğitimsiz, yalnız sayım) | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 0 |

## Sayım doğruluğu (gerçek sayım değerine göre, `deep`+`cascade` birleşik değil; `cascade` rejimi)

| Varyant | n=1 | n=2 | n=3 | n=4 | n=5 | n=6 | n=7 | n=8 |
|---|---|---|---|---|---|---|---|---|
| `flat` | 41.3 ± 3.7 | 31.3 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | — |
| `flat_cov` | 60.2 ± 0.8 | 46.3 ± 3.4 | 64.1 ± 7.4 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | — |
| `softstack` | 33.1 | 31.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | — |
| `counter` | 55.5 ± 35.3 | 65.8 ± 10.8 | 79.1 ± 2.4 | 76.0 ± 6.6 | 86.2 ± 6.0 | 89.6 ± 18.0 | 100.0 ± 0.0 | — |
| `counter_ctx` | 35.4 ± 2.2 | 34.2 ± 5.0 | 15.5 ± 26.9 | 9.3 ± 16.1 | 8.0 ± 13.9 | 0.0 ± 0.0 | 0.0 ± 0.0 | — |
| `counter2` | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | — |
| `counter2_ctx` | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | — |

## ENDIF olay precision / recall (test, tohum ortalaması)

| Varyant | iid | long_block | deep | deep_long | ladder | cascade |
|---|---|---|---|---|---|---|
| `flat` | 100.0 / 100.0 | 100.0 / 100.0 | 15.2 / 42.2 | 9.9 / 41.6 | 23.9 / 49.1 | 13.4 / 36.6 |
| `flat_cov` | 100.0 / 100.0 | 100.0 / 100.0 | 33.6 / 64.3 | 26.1 / 65.8 | 52.8 / 70.7 | 31.5 / 60.5 |
| `softstack` | 100.0 / 100.0 | 100.0 / 100.0 | 22.6 / 35.3 | 13.9 / 34.0 | 39.2 / 44.1 | 22.4 / 33.5 |
| `counter` | 32.7 / 100.0 | 21.3 / 99.5 | 30.2 / 62.9 | 22.5 / 57.5 | 36.6 / 73.8 | 45.7 / 72.7 |
| `counter_ctx` | 100.0 / 100.0 | 100.0 / 100.0 | 69.6 / 38.5 | 71.3 / 35.7 | 88.6 / 47.0 | 69.5 / 37.6 |
| `counter2` | 100.0 / 100.0 | 100.0 / 100.0 | 99.2 / 100.0 | 99.9 / 100.0 | 97.0 / 100.0 | 96.3 / 100.0 |
| `counter2_ctx` | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |

## Kapılar (ön kayıt, `counter`, 3 tohum ortalaması)

* K1 iid ≥ 95: **FAIL** (0.00; tohum=3)
* K2 her yeni rejim ≥ 90: long_block 0.0 FAIL, deep 0.0 FAIL, deep_long 0.0 FAIL, ladder 0.0 FAIL, cascade 0.0 FAIL
* K3 deep: counter−flat = -0.1, counter−flat_cov = -18.6 → **FAIL**
* **Karar: FAIL**
* Ek 2 `counter2` (iterasyon 2; tohum=3): K1 100.0, K2 long_block 100.0, deep 95.3, deep_long 98.8, ladder 88.9, cascade 83.3, K3 +95.2/+76.7 → **PARTIAL**
* Ek 2 `counter2_ctx` (iterasyon 2; tohum=3): K1 100.0, K2 long_block 100.0, deep 96.0, deep_long 97.4, ladder 98.4, cascade 96.1, K3 +95.8/+77.3 → **PASS**

Sızıntı (test programı eğitimde görüldü, en kötü koşu): {'iid': 0, 'long_block': 0, 'deep': 0, 'deep_long': 0, 'ladder': 0, 'cascade': 0}
Test kümesinde kompakt sözlük dışı token (en kötü koşu): 0

Süre (s, koşu başına, CPU 2 iş parçacığı): flat 4184.4 ± 1122.3, flat_cov 6574.5 ± 1459.9, softstack 6982.1, counter 5054.2 ± 1323.6, counter_ctx 5321.7 ± 1284.3, counter2 3482.4 ± 1524.8, counter2_ctx 5122.2 ± 1058.3
