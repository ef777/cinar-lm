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

---

## v3.0 Uzantıları / v3.0 Extensions (`v3.0-extensions`, 14 dosya / files)

[GitHub Release (`v3.0-extensions`)](https://github.com/ef777/cinar-lm/releases/tag/v3.0-extensions) · [v3.0 SHA-256](../results/weights_v30_sha256.txt)

### Krohn–Rhodes (27 durum / states)

| İndir / Download | MiB | SHA-256 · 12 | Kayıt / Record |
|---|---:|---|---|
| [kr_cinar_kontrol_t0.pt](https://github.com/ef777/cinar-lm/releases/download/v3.0-extensions/kr_cinar_kontrol_t0.pt) | 14.5 | `b7b1ec6c5fc2` | [JSON](../results/kr_cinar_kontrol_t0.json) |
| [kr_cinar_proto_t0.pt](https://github.com/ef777/cinar-lm/releases/download/v3.0-extensions/kr_cinar_proto_t0.pt) | 14.5 | `2e131b7adc48` | [JSON](../results/kr_cinar_proto_t0.json) |
| [kr_dp_proto_t0.pt](https://github.com/ef777/cinar-lm/releases/download/v3.0-extensions/kr_dp_proto_t0.pt) | 13.8 | `bfc62582405a` | [JSON](../results/kr_dp_proto_t0.json) |
| [kr_duz_proto_t0.pt](https://github.com/ef777/cinar-lm/releases/download/v3.0-extensions/kr_duz_proto_t0.pt) | 12.8 | `90308e85356f` | [JSON](../results/kr_duz_proto_t0.json) |

### Etiketsiz / Label-Free `SSL-ProtoCE`

| İndir / Download | MiB | SHA-256 · 12 | Kayıt / Record |
|---|---:|---|---|
| [ssl_ent_kapi_tam_t0.pt](https://github.com/ef777/cinar-lm/releases/download/v3.0-extensions/ssl_ent_kapi_tam_t0.pt) | 139.1 | `2358b862bd6d` | [JSON](../results/ssl_ent_kapi_tam_t0.json) |
| [ssl_ent_kapi_t0.pt](https://github.com/ef777/cinar-lm/releases/download/v3.0-extensions/ssl_ent_kapi_t0.pt) | 139.1 | `d1fd622fb314` | [JSON](../results/ssl_ent_kapi_t0.json) |
| [ssl_nexttok_05_t0.pt](https://github.com/ef777/cinar-lm/releases/download/v3.0-extensions/ssl_nexttok_05_t0.pt) | 139.1 | `7eb589367faf` | [JSON](../results/ssl_nexttok_05_t0.json) |
| [ssl_nexttok_tau08_t0.pt](https://github.com/ef777/cinar-lm/releases/download/v3.0-extensions/ssl_nexttok_tau08_t0.pt) | 139.1 | `68c041c6ff56` | [JSON](../results/ssl_nexttok_tau08_t0.json) |
| [ssl_saf_tr_ssl_t0.pt](https://github.com/ef777/cinar-lm/releases/download/v3.0-extensions/ssl_saf_tr_ssl_t0.pt) | 139.1 | `1f73fcabc417` | [JSON](../results/ssl_saf_tr_ssl_t0.json) |
| [ssl_saf_tr_kontrol_t0.pt](https://github.com/ef777/cinar-lm/releases/download/v3.0-extensions/ssl_saf_tr_kontrol_t0.pt) | 139.1 | `bd9d63b98a90` | [JSON](../results/ssl_saf_tr_kontrol_t0.json) |

### Temiz Türkçe Ölçeklenme & SFT (`59M` & `150M`)

| İndir / Download | MiB | SHA-256 · 12 | Kayıt / Record |
|---|---:|---|---|
| [cinar_sohbet_59m_base.pt](https://github.com/ef777/cinar-lm/releases/download/v3.0-extensions/cinar_sohbet_59m_base.pt) | 350.7 | `a987f59afacd` | [JSON](../results/cinar_sohbet_59m_ornekler.json) |
| [cinar_sohbet_59m_sft.pt](https://github.com/ef777/cinar-lm/releases/download/v3.0-extensions/cinar_sohbet_59m_sft.pt) | 350.7 | `02f98fc99dc1` | [JSON](../results/cinar_sohbet_59m_ornekler.json) |
| [cinar_150m_base.pt](https://github.com/ef777/cinar-lm/releases/download/v3.0-extensions/cinar_150m_base.pt) | 782.7 | `0d4c8861363a` | [JSON](../results/cinar_150m_ornekler.json) |
| [cinar_150m_sft.pt](https://github.com/ef777/cinar-lm/releases/download/v3.0-extensions/cinar_150m_sft.pt) | 782.7 | `ab51745f7540` | [JSON](../results/cinar_150m_ornekler.json) |

---

## v3.1 150M Muhakeme & Eşit-Bütçe Kontrol Bazları (`v3.1-akil`, 4 dosya / files)

[GitHub Release (`v3.1-akil`)](https://github.com/ef777/cinar-lm/releases/tag/v3.1-akil) · [v3.1 SHA-256](../results/weights_v31_sha256.txt)

| İndir / Download | MiB | SHA-256 · 12 | Kayıt / Record |
|---|---:|---|---|
| [cinar_150m_akil_sft.pt](https://github.com/ef777/cinar-lm/releases/download/v3.1-akil/cinar_150m_akil_sft.pt) | 782.7 | `3e07446802e3` | [JSON](../results/muhakeme_150m_akil_rapor.json) |
| [cinar_150m_akil_v2_sft.pt](https://github.com/ef777/cinar-lm/releases/download/v3.1-akil/cinar_150m_akil_v2_sft.pt) | 782.7 | `9e0e176eae78` | [JSON](../results/muhakeme_150m_akil_v2_rapor.json) |
| [baz_duz_150m_akil_sft.pt](https://github.com/ef777/cinar-lm/releases/download/v3.1-akil/baz_duz_150m_akil_sft.pt) | 789.5 | `32a88bac9fe8` | [JSON](../results/muhakeme_duz_150m_akil_rapor.json) |
| [baz_melez_dp_150m_akil_sft.pt](https://github.com/ef777/cinar-lm/releases/download/v3.1-akil/baz_melez_dp_150m_akil_sft.pt) | 755.6 | `179e59b8432c` | [JSON](../results/muhakeme_dp_150m_akil_rapor.json) |

---

## v3.2 Cartan–Dieudonné Geometri: `S5` (3 Tohum, `8.192h`) & `S6` (`720` Durum, 2 Tohum) (`v3.2-geometri`, 6 dosya / files)

[GitHub Release (`v3.2-geometri`)](https://github.com/ef777/cinar-lm/releases/tag/v3.2-geometri) · [v3.2 SHA-256](../results/weights_v32_sha256.txt)

| İndir / Download | MiB | SHA-256 · 12 | Kayıt / Record |
|---|---:|---|---|
| [s5_geom_cinar_so6_hp1_t0.pt](https://github.com/ef777/cinar-lm/releases/download/v3.2-geometri/s5_geom_cinar_so6_hp1_t0.pt) | 11.33 | `61e6aab1d852` | [JSON](../results/s5_geom_cinar_so6_hp1_t0.json) · [CPU 8192h](../results/s5_cpu_8192_replay.json) |
| [s5_geom_cinar_so6_hp1_t1.pt](https://github.com/ef777/cinar-lm/releases/download/v3.2-geometri/s5_geom_cinar_so6_hp1_t1.pt) | 11.33 | `08fe73f97479` | [JSON](../results/s5_geom_cinar_so6_hp1_t1.json) |
| [s5_geom_cinar_so6_hp1_t2.pt](https://github.com/ef777/cinar-lm/releases/download/v3.2-geometri/s5_geom_cinar_so6_hp1_t2.pt) | 11.33 | `b35940ad664b` | [JSON](../results/s5_geom_cinar_so6_hp1_t2.json) |
| [s6_geom_cinar_s6_eksen_so7_t0.pt](https://github.com/ef777/cinar-lm/releases/download/v3.2-geometri/s6_geom_cinar_s6_eksen_so7_t0.pt) | 12.74 | `5c239e838056` | [JSON](../results/s6_geom_cinar_s6_eksen_so7_t0.json) |
| [s6_geom_cinar_s6_eksen_so7_t1.pt](https://github.com/ef777/cinar-lm/releases/download/v3.2-geometri/s6_geom_cinar_s6_eksen_so7_t1.pt) | 12.74 | `a4592da6c0e5` | [JSON](../results/s6_geom_cinar_s6_eksen_so7_t1.json) |
| [s6_geom_dp_s6_v2_t0.pt](https://github.com/ef777/cinar-lm/releases/download/v3.2-geometri/s6_geom_dp_s6_v2_t0.pt) | 14.92 | `71294e27445e` | [JSON](../results/s6_geom_dp_s6_v2_t0.json) |

---

## v4.0 Çok-Cebirli Dil Modeli & Kod Muhakemesi (`v4.0-lm-code`, 6 dosya / files)

[GitHub Release (`v4.0-lm-code`)](https://github.com/ef777/cinar-lm/releases/tag/v4.0-lm-code) · [v4.0 SHA-256](../results/weights_v4_sha256.txt) · [v4-LM & Kod Raporu](../research/v4/V4_LM_INTEGRATION_REPORT.md)

| İndir / Download | MiB | SHA-256 · 12 | Açıklama & Kayıt / Notes & Record |
|---|---:|---|---|
| [cinar_150m_v4_sft.pt](https://github.com/ef777/cinar-lm/releases/download/v4.0-lm-code/cinar_150m_v4_sft.pt) | 815.68 | `171369495803` | `160.5M` ÇINAR v4-LM (`val_BPB 1.5934`, NL IID `38.9%` / OOD `30.0%`, `k_think +26` pts) · [JSON](../results/v4/v4_lm_150m/cinar_150m_v4_eval.json) |
| [cinar_150m_v4_code.pt](https://github.com/ef777/cinar-lm/releases/download/v4.0-lm-code/cinar_150m_v4_code.pt) | 815.68 | `6d33637c37c9` | `160.5M` ÇINAR v4-Code (`val_BPB 1.6083`, Code IID `82.5%` / OOD `25.0%`, `3N k16 26.7%`) · [JSON](../results/v4/v4_lm_code/cinar_150m_v4_code_eval.json) |
| [small_lm_cinar_v4_full_s0.pt](https://github.com/ef777/cinar-lm/releases/download/v4.0-lm-code/small_lm_cinar_v4_full_s0.pt) | 149.95 | `99dfec3e41c3` | `22.9M` Small LM Full v4 (`BPB 2.0362`, OOD `22.5%`, `nl_vars OOD 30.0%`) · [JSON](../results/v4/v4_lm_small/small_lm_cinar_v4_full_s0.json) |
| [small_lm_cinar_v4_monslot_s0.pt](https://github.com/ef777/cinar-lm/releases/download/v4.0-lm-code/small_lm_cinar_v4_monslot_s0.pt) | 147.34 | `42d74ff359b4` | `22.2M` Small LM + P1 MonoidSlot (`BPB 2.0285`, `nl_vars OOD 22.5%`) · [JSON](../results/v4/v4_lm_small/small_lm_cinar_v4_monslot_s0.json) |
| [small_lm_cinar_v32_s0.pt](https://github.com/ef777/cinar-lm/releases/download/v4.0-lm-code/small_lm_cinar_v32_s0.pt) | 146.34 | `3ac57248b346` | `22.0M` Small LM V3.2 Control (`BPB 2.0282`, OOD `20.8%`) · [JSON](../results/v4/v4_lm_small/small_lm_cinar_v32_s0.json) |
| [small_lm_transformer_s0.pt](https://github.com/ef777/cinar-lm/releases/download/v4.0-lm-code/small_lm_transformer_s0.pt) | 143.53 | `5de5ed66cc59` | `21.2M` Small LM Transformer Control (`BPB 2.0404`, OOD `17.1%`, `5.3×` state) · [JSON](../results/v4/v4_lm_small/small_lm_transformer_s0.json) |
