# V5.2a+ — Özet (ham JSON'dan otomatik; `research/v5_2/summarize_v52p.py`)

> Ön kayıt dışı geliştirme; kendi ön kaydı: `research/v5_2/DESIGN_v52a_plus.md` (+Ek 1). V5.2a sonuçları ayrı.

## 1. Çekirdek v2 (W_cmp + kontrol yığını yeniden öğrenildi; aritmetik V5-A'dan donmuş)

| Tohum | başlatma | 0..15 kapsamlı (GT/EQ hata) | **0..63 kapsamlı (genelleme)** | doğrulama oracle-paket (Py/TR) iid · len64 · len128 · struct |
|---|---|---|---|---|
| 0 | — | — | — | — |
| 1 | — | — | — | — |
| 2 | — | — | — | — |

## 2. Test kümesi (n=256/rejim; Py / TR; tohum ort.±std) — `gen` = 161M LM'nin kendi çıkış başından cevap

| Model | iid | len32 | len64 | len128 | struct | num_arith | num_held |
|---|---:|---:|---:|---:|---:|---:|---:|
| V5.2a+ oracle-paket tavanı (çekirdek v2) (n_tohum=0) | — / — | — / — | — / — | — / — | — / — | — / — | — / — |
| **V5.2a+ köprü** (n_tohum=0) | — / — | — / — | — / — | — / — | — / — | — / — | — / — |
| V5.2a+ randproc (aynı ParserP) (n_tohum=0) | — / — | — / — | — / — | — / — | — / — | — / — | — / — |
| V5.2a köprü (karşılaştırma) (n_tohum=1) | 91.8 / 95.3 | 84.0 / 87.1 | 80.5 / 82.0 | 71.5 / 71.1 | 65.6 / 74.6 | 68.8 / 69.1 | 37.1 / 39.1 |
| V5.2a noproc (n_tohum=1) | 17.2 / 16.4 | 15.6 / 20.7 | 11.3 / 16.0 | 14.1 / 13.3 | 1.9 / 3.5 | 12.1 / 7.4 | 6.6 / 7.4 |

`reg` (çekirdekteki sorgu yazmacının doğrudan okunması):

| Model | iid | len32 | len64 | len128 | struct | num_arith | num_held |
|---|---:|---:|---:|---:|---:|---:|---:|
| V5.2a+ köprü (n_tohum=0) | — / — | — / — | — / — | — / — | — / — | — / — | — / — |
| V5.2a+ oracle (n_tohum=0) | — / — | — / — | — / — | — / — | — / — | — / — | — / — |
| V5.2a köprü (n_tohum=1) | 94.1 / 97.3 | 91.0 / 90.6 | 83.2 / 86.3 | 75.8 / 76.2 | 75.8 / 82.4 | 73.0 / 70.3 | 42.6 / 44.5 |

`seg` (olay dizisi etiketle birebir):

| Model | iid | len32 | len64 | len128 | struct | num_arith | num_held |
|---|---:|---:|---:|---:|---:|---:|---:|
| V5.2a+ köprü (n_tohum=0) | — / — | — / — | — / — | — / — | — / — | — / — | — / — |

## 3. Kapılar

| Kapı | Sonuç | Değer |
|---|---|---|
