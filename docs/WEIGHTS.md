# ÇINAR · Model ağırlıkları / Checkpoints

**Üç bardak deneyini denemek için ilk dosya yeterli.** Aşağıdaki 22 dosya ayrı eğitimlerin sonuçlarıdır. Toplam boyut 2.558.310.792 bayt (2,38 GiB). Türkçe dil modelleri, S3 ve S5 deneyleri farklı ağırlıklar kullanır.

**Start with the first checkpoint for the three-object experiment.** Each file contains one run. All 22 checkpoints together total 2,558,310,792 bytes (2.38 GiB). The Turkish language models require additional data tables. See [the running guide](RUNNING.md).

[GitHub Release](https://github.com/ef777/cinar-lm/releases/tag/v2.7-final) · [SHA-256](../results/weights_sha256.txt) · [Deneyler](DENEY_GUNLUGU_TR.md) · [Experiments](EXPERIMENTS.md)

```bash
gh release download v2.7-final -p v27_proto_000_05_t0.pt -D checkpoints
python evaluate_s3.py checkpoints/v27_proto_000_05_t0.pt --lengths 256
python evaluate_s3.py checkpoints/v27_proto_000_05_t0.pt --lengths 256 --count 512 --split cinar_release_check_01
```

## Dosya doğrulama / Integrity check

```bash
python verify_weights.py
```

İlk komut GitHub’ın dosya özetlerini ve yükleme durumunu denetler. Tüm dosyaları ayrıca yerel olarak doğrulamak için aşağıdaki komutları kullanabilirsiniz.

The first command checks release metadata against the manifest, including the PDFs and manifest file itself. The optional download below verifies the exact byte count and SHA-256 of every local checkpoint against GitHub as well.

```bash
gh release download v2.7-final -p '*.pt' -D checkpoints
python verify_weights.py --directory checkpoints
```

## S3 + Türkçe / S3 and Turkish

| İndir / Download | MiB | SHA-256 · 12 | Kayıt / Record |
|---|---:|---|---|
| [v27_proto_000_05_t0.pt](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/v27_proto_000_05_t0.pt) | 139.1 | `d920005b08aa` | [JSON](../results/v27_proto_000_05_t0.json) |
| [v27_proto_000_05_t1.pt](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/v27_proto_000_05_t1.pt) | 139.1 | `f59d1b7782f3` | [JSON](../results/v27_proto_000_05_t1.json) |
| [v27_proto_000_05_t2.pt](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/v27_proto_000_05_t2.pt) | 139.1 | `a50b7f6b90b2` | [JSON](../results/v27_proto_000_05_t2.json) |
| [v27_proto_015_05_t0.pt](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/v27_proto_015_05_t0.pt) | 139.1 | `e0c8d507edab` | [JSON](../results/v27_proto_015_05_t0.json) |

## S3 · Karşılaştırmalar / Controls

| İndir / Download | MiB | SHA-256 · 12 | Kayıt / Record |
|---|---:|---|---|
| [v27_dp_kontrol_t0.pt](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/v27_dp_kontrol_t0.pt) | 138.5 | `03e0cc956f7b` | [JSON](../results/v27_dp_kontrol_t0.json) |
| [v27_dp_proto_durum_t0.pt](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/v27_dp_proto_durum_t0.pt) | 138.5 | `babb0473d295` | [JSON](../results/v27_dp_proto_durum_t0.json) |
| [v27_dp_proto_t0.pt](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/v27_dp_proto_t0.pt) | 138.5 | `752cec35ea15` | [JSON](../results/v27_dp_proto_t0.json) |
| [v27_duz_kontrol_t0.pt](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/v27_duz_kontrol_t0.pt) | 137.4 | `a31b16cd7613` | [JSON](../results/v27_duz_kontrol_t0.json) |
| [v27_duz_proto_t0.pt](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/v27_duz_proto_t0.pt) | 137.4 | `54ad75037a32` | [JSON](../results/v27_duz_proto_t0.json) |

## Türkçe / Turkish LM

| İndir / Download | MiB | SHA-256 · 12 | Kayıt / Record |
|---|---:|---|---|
| [cinar_v2_t0.pt](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/cinar_v2_t0.pt) | 81.7 | `2c83b27eeedb` | [JSON](../results/cinar_v2_t0.json) |
| [kokg_t0.pt](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/kokg_t0.pt) | 77.4 | `7f86443d07ee` | [JSON](../results/kokg_t0.json) |

## S5

| İndir / Download | MiB | SHA-256 · 12 | Kayıt / Record |
|---|---:|---|---|
| [s5_cinar_gen5_t0.pt](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/s5_cinar_gen5_t0.pt) | 16.0 | `e72416d3d9ea` | [JSON](../results/s5_cinar_gen5_t0.json) |
| [s5_cinar_tam120_L2_t0.pt](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/s5_cinar_tam120_L2_t0.pt) | 16.0 | `08016e16e42f` | [JSON](../results/s5_cinar_tam120_L2_t0.json) |
| [s5_dp_gen5_t0.pt](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/s5_dp_gen5_t0.pt) | 15.3 | `13416ac5ec4e` | [JSON](../results/s5_dp_gen5_t0.json) |
| [s5_duz_gen5_t0.pt](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/s5_duz_gen5_t0.pt) | 14.3 | `37e595a32146` | [JSON](../results/s5_duz_gen5_t0.json) |

## Arşiv / Earlier experiments

| İndir / Download | MiB | SHA-256 · 12 | Kayıt / Record |
|---|---:|---|---|
| [v24_adamw_ikilikapi_b15_t0.pt](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/v24_adamw_ikilikapi_b15_t0.pt) | 139.1 | `042a1eb67703` | [JSON](../results/v24_adamw_ikilikapi_b15_t0.json) |
| [v24_adamw_ikilikapi_t0.pt](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/v24_adamw_ikilikapi_t0.pt) | 139.1 | `05accdd10d0c` | [JSON](../results/v24_adamw_ikilikapi_t0.json) |
| [v24_adamw_kapisiz_t0.pt](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/v24_adamw_kapisiz_t0.pt) | 138.1 | `0903829342a0` | [JSON](../results/v24_adamw_kapisiz_t0.json) |
| [v24_adamw_tekkapi_t0.pt](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/v24_adamw_tekkapi_t0.pt) | 138.6 | `aa8c0ad992a2` | [JSON](../results/v24_adamw_tekkapi_t0.json) |
| [v26_cevap_015_0_t0.pt](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/v26_cevap_015_0_t0.pt) | 139.1 | `4e2e8e42b89f` | [JSON](../results/v26_cevap_015_0_t0.json) |
| [v26_kontrol_0_0_t0.pt](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/v26_kontrol_0_0_t0.pt) | 139.1 | `79c9a69e6de9` | [JSON](../results/v26_kontrol_0_0_t0.json) |
| [v26_tutarli_015_1_t0.pt](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/v26_tutarli_015_1_t0.pt) | 139.1 | `7dfdd254b8ea` | [JSON](../results/v26_tutarli_015_1_t0.json) |
