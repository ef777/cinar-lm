# P4 ÖZET (otomatik; `summarize_p4.py`, ham JSON)

Referans `lab f=1,0`: M = 94.01, Z = 100.00 (n tohum = 3).

| yöntem | f | tohum | val M | test M (±σ) | test Z | spurious (M hücreleri) | len64 | struct | num |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| lab | 1.00 | 3 | 96.42 | 94.01 ± 0.09 | 100.00 | 0.00 | 79.7 | 72.0 | 96.4 |
| evst | 0.50 | 1 | 61.52 | 61.13 ± 0.00 | 0.00 | 61.13 | 41.6 | 43.9 | 71.1 |
| lab | 0.50 | 1 | 96.48 | 93.95 ± 0.00 | 100.00 | 0.00 | 79.3 | 64.5 | 96.5 |
| evst | 0.10 | 3 | 53.71 | 52.15 ± 12.71 | 0.00 | 52.15 | 38.0 | 34.5 | 59.6 |
| final | 0.10 | 3 | 4.75 | 4.17 ± 0.67 | 0.00 | 4.17 | 3.6 | 1.4 | 1.7 |
| lab | 0.10 | 3 | 96.42 | 94.08 ± 0.05 | 100.00 | 0.00 | 79.6 | 65.4 | 96.5 |
| self | 0.10 | 3 | 39.98 | 38.05 ± 16.44 | 0.00 | 38.05 | 27.7 | 17.9 | 43.8 |
| evst | 0.02 | 3 | 52.93 | 51.21 ± 14.04 | 0.00 | 51.21 | 35.4 | 30.1 | 50.9 |
| lab | 0.02 | 3 | 96.42 | 94.08 ± 0.09 | 99.81 | 0.10 | 79.6 | 71.9 | 93.3 |
| evst | 0.00 | 3 | 13.28 | 9.67 ± 0.00 | 0.00 | 9.67 | 12.3 | 7.6 | 4.1 |
| final | 0.00 | 3 | 9.31 | 7.49 ± 1.57 | 0.00 | 7.49 | 7.7 | 5.3 | 2.1 |

**Yöntem seçimi (f=0,1, doğrulama M):** lab 96.42, self 39.98, evst 53.71, final 4.75 → **lab**
* **G4-1** M 94.08 ≥ 0,9×94.01 = 84.61 → **PASS**
* **G4-2** Z 100.00 ≥ 0,9×100.00 = 90.00 → **PASS**
* **P4 hüküm (§5):** **PASS**

**G4-F0 (yalnız nihai cevap, f=0; seçim doğrulamadan: evst 13.28, final 9.31 → evst):** M 9.67 ≥ 47.01 ve Z 0.00 ≥ 50.00 → **FAIL**

**G4-D etiket bağımlılık eğrisi (test, tohum ort.)**

| f | lab M | lab Z | lab spur | evst M | evst Z | evst spur | final M | final Z |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.00 | 94.01 | 100.00 | 0.00 | — | — | — | — | — |
| 0.50 | 93.95 | 100.00 | 0.00 | 61.13 | 0.00 | 61.13 | — | — |
| 0.10 | 94.08 | 100.00 | 0.00 | 52.15 | 0.00 | 52.15 | 4.17 | 0.00 |
| 0.02 | 94.08 | 99.81 | 0.10 | 51.21 | 0.00 | 51.21 | — | — |
| 0.00 | — | — | — | 9.67 | 0.00 | 9.67 | 7.49 | 0.00 |

* f* (M ≥ 0,9× referans olan en küçük f; lab ya da evst): **0.02**

**G4-G (raporlanır): eğitim istatistikleri (son kayıt, tohum ort.)**

| koşu | doğrulanma % | sözde-etiket zincir hassasiyeti % | ‖∇cevap‖/‖∇ayrıştırma‖ (eğitim boyunca medyan) | ilk val M (st=500) |
|---|---:|---:|---:|---:|
| lab f=1.00 | 0.00 | 0.00 | — | 95.70 |
| evst f=0.50 | 84.29 | 0.00 | — | 64.06 |
| lab f=0.50 | 0.00 | 0.00 | — | 95.70 |
| evst f=0.10 | 74.67 | 0.00 | — | 55.21 |
| final f=0.10 | 0.00 | 0.00 | 17.61 | 5.47 |
| lab f=0.10 | 0.00 | 0.00 | — | 92.06 |
| self f=0.10 | 100.00 | 0.00 | — | 42.58 |
| evst f=0.02 | 58.47 | 0.00 | — | 10.55 |
| lab f=0.02 | 0.00 | 0.00 | — | 19.27 |
| evst f=0.00 | 21.92 | 0.00 | — | 14.84 |
| final f=0.00 | 0.00 | 0.00 | — | 4.42 |

Test∩eğitim program özeti (en kötü tohum, tüm hücreler toplamı): {'lab_f100': 0, 'evst_f050': 0, 'lab_f050': 0, 'evst_f010': 0, 'final_f010': 0, 'lab_f010': 0, 'self_f010': 0, 'evst_f002': 0, 'lab_f002': 0, 'evst_f000': 0, 'final_f000': 0}

Sabit-cevap tabanı (test, en sık cevap oranı): M hücreleri ort. **9.67**; python_iid 8.6, turkish_iid 8.6, python_len32 11.3, turkish_len32 10.2, python_len64 11.7, turkish_len64 12.9, python_struct 9.4, turkish_struct 5.9, python_num 4.3, turkish_num 3.9
