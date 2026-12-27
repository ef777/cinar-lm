# V5.2a özet (otomatik, ham JSON: `research/v5_2/summarize_v52a.py`)

Test kümeleri n=256/rejim/biçim; hücre = Python / Türkçe, ort.±örneklem std (tohumlar). Birincil ölçüt `gen` (LM başından cevap).

## Faz A — test, gen (%)

| Model | iid | len32 | len64 | len128 | struct | num_arith | num_held |
|---|---:|---:|---:|---:|---:|---:|---:|
| oracle-paket tavanı (n_tohum=3) | 91.9±0.2 / 95.2±0.2 | 85.2±1.4 / 87.0±1.4 | 79.6±0.8 / 82.2±1.0 | 70.2±0.6 / 72.3±0.0 | 66.4±1.0 / 74.1±2.4 | 90.5±1.9 / 93.0±1.0 | 77.6±2.2 / 75.9±1.0 |
| **köprü** (161M donmuş) (n_tohum=3) | 91.9±0.2 / 95.4±0.2 | 85.5±1.4 / 86.5±1.8 | 79.3±1.0 / 82.0±1.2 | 70.7±0.8 / 71.2±0.6 | 52.7±12.5 / 73.6±1.5 | 67.8±1.6 / 68.6±0.5 | 39.3±5.2 / 39.8±2.4 |
| rastgele işlemci (n_tohum=3) | 5.5±0.8 / 8.2±1.4 | 5.5±0.4 / 8.2±1.4 | 3.1±0.8 / 5.7±1.2 | 5.2±0.2 / 3.1±0.0 | 3.9±0.4 / 4.0±0.6 | 1.7±0.8 / 0.3±0.2 | 0.8±0.0 / 0.3±0.2 |
| işlemcisiz (n_tohum=3) | 24.6±6.5 / 20.2±3.3 | 16.3±0.8 / 20.4±0.2 | 17.3±5.2 / 18.8±2.4 | 17.7±3.2 / 14.3±0.9 | 3.5±1.4 / 3.5±0.4 | 12.6±0.9 / 9.1±1.6 | 6.6±0.4 / 8.7±1.6 |

## Faz A — reg (`[CEVAP]`'ta `p_val` argmax) ve seg (olay tam eşleşme)

| Model | iid | len32 | len64 | len128 | struct | num_arith | num_held |
|---|---:|---:|---:|---:|---:|---:|---:|
| köprü reg (n_tohum=3) | 94.4±0.2 / 97.1±0.2 | 91.0±0.0 / 90.1±0.6 | 83.2±0.0 / 86.2±0.2 | 75.7±0.2 / 76.3±0.6 | 60.7±14.5 / 81.8±1.1 | 73.0±0.0 / 69.9±0.7 | 45.4±3.4 / 47.8±2.9 |
| oracle reg (n_tohum=3) | 94.5±0.0 / 96.9±0.0 | 90.6±0.0 / 90.6±0.0 | 83.6±0.0 / 86.3±0.0 | 75.4±0.0 / 77.3±0.0 | 77.3±0.0 / 82.4±0.0 | 98.4±0.0 / 96.1±0.0 | 95.3±0.0 / 96.1±0.0 |
| rastgele işlemci reg (n_tohum=3) | 6.5±2.1 / 6.4±0.6 | 5.5±1.8 / 4.0±2.7 | 3.5±2.0 / 4.4±1.5 | 5.6±2.9 / 3.1±0.0 | 3.3±1.4 / 2.1±0.8 | 4.4±1.0 / 2.5±0.2 | 3.6±1.6 / 4.7±2.6 |

| Model | iid | len32 | len64 | len128 | struct | num_arith | num_held |
|---|---:|---:|---:|---:|---:|---:|---:|
| köprü seg (n_tohum=3) | 100.0±0.0 / 100.0±0.0 | 100.0±0.0 / 100.0±0.0 | 100.0±0.0 / 100.0±0.0 | 100.0±0.0 / 100.0±0.0 | 39.5±27.7 / 91.1±15.3 | 100.0±0.0 / 100.0±0.0 | 100.0±0.0 / 100.0±0.0 |

## Açgözlü üretim kontrolü (32 IID örnek/biçim)

- tohum 0: {'python': {'n': 32, 'greedy_acc': 90.62, 'agreement': 100.0}, 'turkish': {'n': 32, 'greedy_acc': 96.88, 'agreement': 100.0}}
- tohum 1: {'python': {'n': 32, 'greedy_acc': 90.62, 'agreement': 100.0}, 'turkish': {'n': 32, 'greedy_acc': 93.75, 'agreement': 100.0}}
- tohum 2: {'python': {'n': 32, 'greedy_acc': 90.62, 'agreement': 100.0}, 'turkish': {'n': 32, 'greedy_acc': 96.88, 'agreement': 100.0}}

## Faz B — test, gen (%)

| Model | iid | len32 | len64 | len128 | struct | num_arith | num_held |
|---|---:|---:|---:|---:|---:|---:|---:|
| ortak eğitim + Türkçe tekrar (n_tohum=3) | 92.2±0.4 / 95.8±0.5 | 86.7±0.7 / 88.7±0.4 | 80.0±1.0 / 83.3±0.6 | 72.9±0.9 / 71.5±2.2 | 54.0±14.2 / 74.3±0.8 | 69.3±0.8 / 68.9±0.5 | 40.5±4.7 / 43.0±4.9 |
| tavan (aynı model, oracle paket) (n_tohum=3) | 92.2±0.4 / 95.7±0.0 | 86.2±0.5 / 88.9±0.2 | 80.1±0.8 / 83.6±0.7 | 72.5±0.6 / 72.3±1.8 | 69.9±0.7 / 75.8±1.7 | 93.4±1.0 / 93.6±0.5 | 79.4±1.2 / 79.2±2.5 |
| ortak eğitim, tekrarsız (keşif) (n_tohum=1) | 91.8 / 96.1 | 86.7 / 88.7 | 80.9 / 84.0 | 73.8 / 73.0 | 73.0 / 74.6 | 70.3 / 69.5 | 38.7 / 37.9 |

## LM gerileme paketi (eşleştirilmiş; taban = orijinal 161M)

| Model | BPB kanonik | BPB genişletilmiş | NL_OOD ort. | k0 / k1 / k2 / k4 | V3.2 ort. (9) | 5N-k4 mc | kod IID ort. | kod OOD ort. (exec) | Türkçe kapı ort. / olay oranı |
|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| taban (orijinal 161M) (n=1) | 1.6034 | 1.5998 | 29.7 | 2.7 / 30.7 / 32.0 / 31.3 | 46.6 | 79.2 | 75.0 | 18.8 (4.2) | — |
| Faz A köprü AÇIK (n=3) | 1.6034±0.0001 | 1.5998±0.0000 | 27.4±1.2 | 3.3±1.8 / 30.4±0.8 / 32.0±0.7 / 30.9±1.0 | 46.6±0.0 | 79.2±0.0 | 74.3±2.2 | 18.4±0.6 (2.8±2.4) | 0.0±0.0 / 0.0±0.0 |
| Faz B tekrar, köprü AÇIK (n=3) | 1.5964±0.0001 | 1.5925±0.0001 | 28.2±1.1 | 6.2±0.8 / 31.6±3.8 / 31.8±1.0 / 28.9±2.5 | 45.8±0.6 | 79.2±0.0 | 76.4±2.2 | 18.8±1.0 (4.2±4.2) | 0.0±0.0 / 0.0±0.0 |
| Faz B tekrar, köprü KAPALI (n=3) | 1.5964±0.0001 | 1.5925±0.0002 | 27.6±1.3 | 1.8±0.4 / 31.8±1.5 / 31.3±2.3 / 28.7±2.9 | 45.6±0.3 | 79.2±0.0 | 75.3±0.6 | 20.1±0.6 (9.7±2.4) | — |
| Faz B tekrarsız (keşif), köprü AÇIK (n=1) | 1.6116 | 1.6087 | 28.0 | 6.0 / 31.3 / 32.0 / 30.7 | 47.0 | 83.3 | 74.0 | 16.7 (4.2) | 0.0 / 0.0 |

## Akış (tohum 0, B=1, C=256, gerçek Türkçe val)

Ağırlıklar (bf16 LM+parser, fp32 çekirdek/okuma): 324.0 MB

| L | KAPALI tepe MB | AÇIK tepe MB | AÇIK prefill tok/s | AÇIK decode tok/s | sabit çekirdek B (AÇIK) | toplam durum B (AÇIK) |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 349.4 | 349.4 | 643.4 | 5.16 | 400896 | 3089248 |
| 4096 | 349.4 | 349.4 | 866.1 | 5.78 | 400896 | 3089248 |
| 16384 | 349.4 | 349.4 | 874.0 | 5.07 | 400896 | 3089248 |
| 65536 | 349.4 | 349.4 | 860.7 | 5.58 | 400896 | 3089248 |

Akış modu doğruluğu (len64, ilk 64 test örneği/biçim): {'python': {'n': 64, 'stream_acc': 81.25, 'full_acc': 81.25, 'T_chunk': 256}, 'turkish': {'n': 64, 'stream_acc': 90.62, 'full_acc': 90.62, 'T_chunk': 256}}

## Ön kayıtlı kapılar (DESIGN.md §7)

| Kapı | Sonuç | Değer |
|---|---|---|
| A1 IID (Py ve TR ≥ 95) | FAIL | Py 91.9 / TR 95.4 |
| A2 uzunluk (len32 ≥ 85, len64 ≥ 70) | PASS | len32 86.0 · len64 80.7 |
| A3 tavan verimi (≥ tavan − 3) | PASS | iid +0.1 · len32 -0.1 · len64 -0.2 |
| A4 sayılar (num_arith ≥ 80, num_held ≥ 80) | FAIL | arith 68.2 · held 39.6 |
| A5 ablasyon (−noproc len32/num_arith ≥ +30; −randproc IID ≥ +30) | PASS | noproc len32 +67.6 · num_arith +57.4 · randproc IID +86.8 |
| A6 LM korunur (Faz A, köprü AÇIK) | PASS | BPB 1.6034 (taban 1.6034) · NL -2.2 · V3.2 +0.0 · kod IID -0.7 · OOD -0.3 · k k0+0.7 k1-0.2 k2+0.0 k4-0.4 |
| A7 bellek (sabit çekirdek < 512.000 B; tepe VRAM 65K ≤ 1K×1,01) | PASS | sabit çekirdek 400896 B · tepe 349.4 → 349.4 MB |
| B1 ortak eğitim + tekrar | FAIL | IID Py 92.2 / TR 95.8 · BPB 1.5964 · NL -1.4 · V3.2 -0.8 · kod IID +1.4 |

**Karar: `FAIL`** · V5.2a başarılı (A1–A7): **False**
