# P1 pilot — özet (ham JSON'dan otomatik)

Test kümesi, n=256/rejim; değerler program başına `seg_exact` (%), ortalama ± örneklem std (tohum sayısı parantezde).

| Varyant (tohum) | iid | long_block | deep | deep_long | ladder | cascade | param |
|---|---|---|---|---|---|---|---|
| `flat` (1) | 100.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 747485 |
| `counter` (1) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 698711 |
| `counter_ctx` (1) | 100.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.8 | 699991 |
| `rule` (eğitimsiz, yalnız sayım) | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 0 |

## Sayım doğruluğu (gerçek sayım değerine göre, `deep`+`cascade` birleşik değil; `cascade` rejimi)

| Varyant | n=1 | n=2 | n=3 | n=4 | n=5 | n=6 | n=7 | n=8 |
|---|---|---|---|---|---|---|---|---|
| `flat` | 43.2 | 31.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | — |
| `counter` | 35.2 | 59.6 | 80.5 | 72.1 | 89.7 | 100.0 | 100.0 | — |
| `counter_ctx` | 33.9 | 31.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | — |

## ENDIF olay precision / recall (test, tohum ortalaması)

| Varyant | iid | long_block | deep | deep_long | ladder | cascade |
|---|---|---|---|---|---|---|
| `flat` | 100.0 / 100.0 | 100.0 / 100.0 | 11.4 / 46.9 | 7.2 / 45.2 | 21.9 / 54.4 | 8.9 / 37.1 |
| `counter` | 32.7 / 100.0 | 22.7 / 100.0 | 39.6 / 45.1 | 30.2 / 36.5 | 43.6 / 60.8 | 62.0 / 62.0 |
| `counter_ctx` | 100.0 / 100.0 | 100.0 / 100.0 | 95.5 / 35.5 | 98.2 / 34.1 | 99.6 / 44.1 | 98.2 / 35.8 |

## Kapılar (ön kayıt, `counter`, 3 tohum ortalaması)

* K1 iid ≥ 95: **FAIL** (0.00; tohum=1)
* K2 her yeni rejim ≥ 90: long_block 0.0 FAIL, deep 0.0 FAIL, deep_long 0.0 FAIL, ladder 0.0 FAIL, cascade 0.0 FAIL
* K3 deep: counter−flat = +0.0, counter−flat_cov = +0.0 → **FAIL**
* **Karar: FAIL** (henüz 3 tohum yok — geçici)

Sızıntı (test programı eğitimde görüldü, en kötü koşu): {'iid': 0, 'long_block': 0, 'deep': 0, 'deep_long': 0, 'ladder': 0, 'cascade': 0}
Test kümesinde kompakt sözlük dışı token (en kötü koşu): 0

Süre (s, koşu başına, CPU 2 iş parçacığı): flat 3114.2, counter 3865.1, counter_ctx 3902.9
