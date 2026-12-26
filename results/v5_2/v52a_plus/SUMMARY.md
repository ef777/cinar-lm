# V5.2a+ — Özet (ham JSON'dan otomatik; `research/v5_2/summarize_v52p.py`)

> Ön kayıt dışı geliştirme; kendi ön kaydı: `research/v5_2/DESIGN_v52a_plus.md` (+Ek 1). V5.2a sonuçları ayrı.

## 1. Çekirdek v2 (W_cmp + kontrol yığını yeniden öğrenildi; aritmetik V5-A'dan donmuş)

| Tohum | başlatma | 0..15 kapsamlı (GT/EQ hata) | **0..63 kapsamlı (genelleme)** | doğrulama oracle-paket (Py/TR) iid · len64 · len128 · struct |
|---|---|---|---|---|
| 0 | r0✓ → r0 | {'IF_GT_wrong_of_256': 0, 'IF_EQ_wrong_of_256': 0} | {'IF_GT_wrong_of_4096': 0, 'IF_EQ_wrong_of_4096': 0} | 100.0/100.0 · 100.0/100.0 · 100.0/100.0 · 77.3/83.6 |
| 1 | r0✗ r1✗ r2✗ → r0 | {'IF_GT_wrong_of_256': 8, 'IF_EQ_wrong_of_256': 16} | {'IF_GT_wrong_of_4096': 32, 'IF_EQ_wrong_of_4096': 64} | 100.0/96.9 · 85.9/87.5 · 70.3/70.3 · 60.2/72.7 |
| 2 | r0✗ r1✓ → r1 | {'IF_GT_wrong_of_256': 0, 'IF_EQ_wrong_of_256': 0} | {'IF_GT_wrong_of_4096': 0, 'IF_EQ_wrong_of_4096': 0} | 100.0/100.0 · 100.0/100.0 · 100.0/100.0 · 92.2/96.1 |

## 2. Test kümesi (n=256/rejim; Py / TR; tohum ort.±std) — `gen` = 161M LM'nin kendi çıkış başından cevap

| Model | iid | len32 | len64 | len128 | struct | num_arith | num_held |
|---|---:|---:|---:|---:|---:|---:|---:|
| V5.2a+ oracle-paket tavanı (çekirdek v2) (n_tohum=3) | 97.9±3.6 / 97.4±4.2 | 92.7±12.3 / 95.2±8.0 | 88.7±15.6 / 91.4±14.2 | 85.7±16.4 / 85.9±20.4 | 72.1±23.2 / 75.8±19.7 | 96.7±5.6 / 96.9±5.4 | 96.2±5.9 / 95.7±5.4 |
| **V5.2a+ köprü** (n_tohum=3) | 97.8±3.8 / 97.4±4.2 | 92.8±12.1 / 95.1±8.2 | 88.4±16.1 / 91.8±13.5 | 86.6±15.2 / 85.7±20.8 | 64.5±26.2 / 74.9±18.6 | 96.7±5.6 / 96.9±5.4 | 96.2±5.9 / 95.4±5.5 |
| V5.2a+ randproc (aynı ParserP) (n_tohum=3) | 5.5±0.4 / 7.0±0.0 | 7.2±0.8 / 8.3±1.0 | 3.6±0.6 / 7.3±2.2 | 4.6±0.8 / 3.6±0.6 | 3.0±0.2 / 4.0±0.8 | 1.6±0.8 / 0.4±0.4 | 1.0±0.8 / 0.4±0.4 |
| V5.2a köprü (karşılaştırma) (n_tohum=3) | 91.9±0.2 / 95.4±0.2 | 85.5±1.4 / 86.5±1.8 | 79.3±1.0 / 82.0±1.2 | 70.7±0.8 / 71.2±0.6 | 52.7±12.5 / 73.6±1.5 | 67.8±1.6 / 68.6±0.5 | 39.3±5.2 / 39.8±2.4 |
| V5.2a noproc (n_tohum=3) | 24.6±6.5 / 20.2±3.3 | 16.3±0.8 / 20.4±0.2 | 17.3±5.2 / 18.8±2.4 | 17.7±3.2 / 14.3±0.9 | 3.5±1.4 / 3.5±0.4 | 12.6±0.9 / 9.1±1.6 | 6.6±0.4 / 8.7±1.6 |

`reg` (çekirdekteki sorgu yazmacının doğrudan okunması):

| Model | iid | len32 | len64 | len128 | struct | num_arith | num_held |
|---|---:|---:|---:|---:|---:|---:|---:|
| V5.2a+ köprü (n_tohum=3) | 99.0±1.8 / 99.1±1.6 | 95.4±7.9 / 97.1±5.0 | 92.8±12.4 / 93.9±10.6 | 91.3±15.1 / 89.2±18.7 | 71.2±14.5 / 80.6±9.2 | 99.2±1.4 / 99.3±1.1 | 98.7±2.3 / 99.2±1.4 |
| V5.2a+ oracle (n_tohum=3) | 99.1±1.6 / 99.1±1.6 | 95.3±8.1 / 97.3±4.7 | 92.7±12.6 / 93.6±11.1 | 91.0±15.6 / 89.7±17.8 | 78.8±13.0 / 81.5±10.6 | 99.2±1.4 / 99.3±1.1 | 98.7±2.3 / 99.3±1.1 |
| V5.2a köprü (n_tohum=3) | 94.4±0.2 / 97.1±0.2 | 91.0±0.0 / 90.1±0.6 | 83.2±0.0 / 86.2±0.2 | 75.7±0.2 / 76.3±0.6 | 60.7±14.5 / 81.8±1.1 | 73.0±0.0 / 69.9±0.7 | 45.4±3.4 / 47.8±2.9 |

`seg` (olay dizisi etiketle birebir):

| Model | iid | len32 | len64 | len128 | struct | num_arith | num_held |
|---|---:|---:|---:|---:|---:|---:|---:|
| V5.2a+ köprü (n_tohum=3) | 100.0±0.0 / 100.0±0.0 | 100.0±0.0 / 100.0±0.0 | 100.0±0.0 / 100.0±0.0 | 100.0±0.0 / 100.0±0.0 | 39.5±27.7 / 91.1±15.3 | 100.0±0.0 / 100.0±0.0 | 100.0±0.0 / 100.0±0.0 |

Açgözlü üretim kontrolü (32/biçim): s0: Py 100.0/100.0 TR 100.0/100.0 · s1: Py 96.88/100.0 TR 93.75/100.0 · s2: Py 100.0/100.0 TR 100.0/100.0 (doğruluk/uyum %)

## 3. Kapılar

| Kapı | Sonuç | Değer |
|---|---|---|
| C1 çekirdek (3 tohum, 0..63 kapsamlı 4096/4096) | **FAIL** | [True, False, True] |
| P1 IID (Py ve TR ≥ 95) | **PASS** | Py 97.79 · TR 97.40 |
| P2 uzunluk (len32 ≥ 85, len64 ≥ 70) | **PASS** | len32 93.9 · len64 90.1 |
| P3 tavan verimi (≥ tavan − 3) | **PASS** | iid -0.1 · len32 +0.0 · len64 +0.1 |
| P4 sayılar (num_arith ≥ 80, num_held ≥ 80) | **PASS** | arith 96.8 · held 95.8 |
| P5 ablasyon (−noproc len32/num_arith ≥ +30; −randproc IID ≥ +30) | **PASS** | noproc len32 +75.6 · num_arith +85.9 · randproc IID +91.3 |
| P6 LM korunur (tohum 0, köprü AÇIK) | **PASS** | BPB 1.6034 (taban 1.6034) · NL -2.0 · V3.2 +0.0 · kod IID +2.1 · OOD -1.0 · k k0-0.7 k1+0.7 k2-0.7 k4-0.7 · kapı TR düzyazı ort. 0.000265 |

**V5.2a+ yetenek iddiası (C1+P1–P5): `FAIL`** · P6: True
