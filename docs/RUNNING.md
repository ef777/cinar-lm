# Deneyleri çalıştırma / Running the experiments

[README](../README.md) · [Protocol](EXPERIMENTS.md)

**Türkçe.** Demo ve birim testleri veri indirmeden CPU'da çalışır. Tam eğitim için yerel Türkçe veri gerekir. Kendi metninizi ayrı eğitim ve doğrulama dosyaları hâlinde hazırlayabilirsiniz. Bayt tabanlı örnek, tarihsel sonuçlarla doğrudan karşılaştırılamaz. Intel XPU ile aldığımız sonuçların aynısını farklı bir donanımda garanti etmiyoruz.

## Quick start

Use a fresh Python 3.12 environment. Select the PyTorch build for the hardware you will use. CPU validation used PyTorch 2.12.1+cpu and NumPy 2.5.5.

```bash
git clone https://github.com/ef777/cinar-lm.git
cd cinar-lm
python -m pip install -r requirements.txt
python demo.py
python -m unittest discover -s tests -v
python lie_tarama.py
```

The demo uses the v2.7 training objective in a small model with 16 symbols, width 64 and two layers. It trains for 12 steps with final-position cross-entropy and ProtoCE and prints a six-way prediction. This is a wiring check. For a longer demonstration try `python demo.py --steps 300`. The published full-language protocol predicts every next token and decodes over the whole vocabulary.

## Corpus-free benchmarks

```bash
python sinav_algoritmik.py --mod s3 --cihaz cpu --tohum 0
python sinav_algoritmik.py --mod mqar --cihaz cpu --tohum 0
python sinav_lie_s5.py --mod saf_s5 --cihaz cpu --tohum 0
```

These are long training jobs, not smoke tests. The current S5 runner uses the current rotation implementation. The archived S5 figures predate some code changes.

## Mixed Turkish and S3 training

Place a trusted `data/dusun_veri.npz` file at the repository root or set `CINAR_DATA` to its full path. It should contain one-dimensional integer arrays.

| Key | Meaning |
|---|---|
| `egitim` | Training token IDs in [0, 63999], at least 258 elements |
| `web` | Held-out web IDs, at least 40,961 elements |
| `bayt` | Byte length by token ID. The scored text must have a positive byte total |

For a runnable alternative, supply two distinct UTF-8 text files. Split by document and remove duplicates first. The helper assigns one ID per byte, leaves the unused vocabulary slots in place and refuses to overwrite an existing file.

```bash
python prepare_data.py train.txt heldout.txt
python sinav_v27_proto.py --kollar v27_proto_000_05 --tohumlar 0 --cihaz cpu
```

For a quick CPU gradient check without a corpus, run `python -c "from sinav_v27_proto import smoke_test; smoke_test('cpu')"`. Full training is expensive. The A770 commands for the controls and the three main seeds are below.

```bash
python sinav_v26_tutarli.py --tohumlar 0 --adim 2000 --cihaz xpu
python sinav_v27_proto.py --kollar v27_proto_000_05 --tohumlar 0,1,2 --adim 2000 --cihaz xpu
```

For the historical v2.2 configuration use `python sinav_lie_s5.py --mod v22 --cihaz xpu --tohum 0`. This intentionally retains the old overlapping token IDs. Runners write local metrics to `kos/` and the training code writes weights to `checkpoints/` or `CINAR_OUTPUT`. Rerunning the same configuration and seed reuses these paths. The published `results/` files remain untouched.

## Additional controls and five-object experiments

The two first commands require the original Turkish data for matching BPB. The four S5 commands need no external corpus.

```bash
python sinav_v27_proto.py --kollar v27_proto_015_05 --tohumlar 0 --cihaz xpu
python sinav_v27_bazlar.py --kollar v27_dp_kontrol,v27_dp_proto,v27_dp_proto_durum,v27_duz_kontrol,v27_duz_proto --tohumlar 0 --cihaz xpu
python sinav_s5_kesin.py --ad cinar_gen5 --omurga cinar --kume gen5
python sinav_s5_kesin.py --ad dp_gen5 --omurga melez_dp --kume gen5
python sinav_s5_kesin.py --ad duz_gen5 --omurga duz --kume gen5
python sinav_s5_kesin.py --ad cinar_tam120_L2 --omurga cinar --kume tam120 --max_uz 2 --adim 3000
```

## Recheck a saved v2.7 model

```bash
python evaluate_s3.py checkpoints/v27_proto_000_05_t0.pt
python evaluate_s3.py checkpoints/v27_proto_000_05_t0.pt --split cinar_release_check_01 --count 512 --lengths 256
```

The CPU evaluator passes only the prefix ending at the equals symbol. It uses the entire vocabulary for the final prediction. Changing `--split` changes the sample, not the training seed. Supply your own trusted checkpoints.

<a id="extras"></a>

## Optional KÖK and EKİN integration

The mixed S3 experiment is self-contained apart from the corpus. The larger Turkish pipeline is a separate research branch.

| File | Role |
|---|---|
| [cinar.py](../cinar.py) | Full Turkish training harness with optional count and morphology features |
| [morfo.py](../morfo.py) | Stem classes and morphology-aware document cache |
| [extras/ngram2.py](../extras/ngram2.py), [extras/devam.py](../extras/devam.py) | KÖK count and continuation lookup readers |
| [hizli_bellek.py](../hizli_bellek.py) | Experimental adaptation without optimizer updates |
| [uret_cinar.py](../uret_cinar.py) | Generation with the external EKİN tokenizer |
| [integration_checks.py](../integration_checks.py) | Optional distribution, causality and CPU/XPU checks |

`CINAR_KOK` defaults to `extras/`. Its `veri/` directory holds `bayt.npy`, `egitim.npy`, `test_*.npz` and, depending on configuration, `ngb/`, `dv/` and `N8b_F3.npz`. The morphology archive needs `tablo` and a non-pickled Unicode `ad` array. Set `CINAR_EKIN` to the directory containing `ekintok` and `t4/a8b.ekt`. External corpora, lookup tables, tokenizer binaries and model weights are not bundled. See [the paired evaluations](EXPERIMENTS.md) for four-domain results.


## Technical reports

Both PDFs and Markdown ledgers are generated together from the paired report text and the result files. Run from the repository root in Python 3.12.

```bash
python -m pip install pymupdf matplotlib
python docs/build_report_pdf.py
```

The historical implementation names remain available to replay previous gate experiments. The current shared S3 and S5 model is [s3_model.py](../s3_model.py).
