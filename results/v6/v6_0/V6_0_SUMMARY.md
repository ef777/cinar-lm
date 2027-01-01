# V6-0 özeti (ham JSON'dan otomatik; ön kayıt research/v6/DESIGN_V6_0.md)

**Gövde hükmü: PASS** · **Köprü hükmü (G5): PASS**

Eğitim: 2047 adım, 134.2M token, 9.603 sa; ağırlık sha256 `4eb8c184e2ea03e7cc2b8bb7c5f01f08d103a93faa79eb77aa0c6c992bd4fd4a`

| Kapı | Ölçüm | 161M | V6-0 | Eşik | Sonuç |
|---|---|---|---|---|---|
| G1 | v6_val1024 BPB | 1.6496 | 1.135 | ≤ 1,600 | PASS |
| G2 | temiz_kanonik / temiz_tam1024 | 1.6034 / 1.5756 | 1.1775 / 1.1431 | ≤ taban | PASS |
| G3 | nl_ood_avg | 29.67 | 28.33 | >= 26,67 | |
| G3 | 5_nesne_k4_mc | 79.17 | 70.83 | >= 70,83 | |
| G3 | 5_nesne_k4_parite | 100.0 | 100.0 | >= 91,67 | |
| G3 | yazmac_mc | 25.0 | 15.0 | >= 15,0 | |
| G3 | k2_eksi_k0 | 29.33 | 25.33 | >= 20 | |
| G3 | (tümü) | | | | PASS |
| G4 | akış tepe VRAM 1.024→65.536 (köprü kapalı) | | 0.0 MB fark | ≤ 5 MB | PASS |
| G5 | P8b nl_vars OOD (köprü, 3 tohum ort.) | 84,57 | 88.35 | ≥ 81,57 | PASS |

**Ek 4:** yeni gövde 1.000 adım köprü ort. 88.74 (tavan 97.92) → fark yeni gövde bedeli (< 90,62).

**Ek 5 (H):** sıcak başlangıç hep s0, veri tohumu 3–5: [99.22, 99.02, 98.44] (ort. 98.89); ≥ 95 olan 3/3 → **sıcak başlangıçtan miras**.

**Ek 5 seçim (doğrulama OOD'una göre):** p8b_bridge_ws0_s4 (doğrulama OOD 100.0) → test OOD **99.02** (tavan 99.02).

| köprü | doğrulama OOD | doğrulama IID | test OOD | tavan |
|---|---|---|---|---|
| p8b_bridge_w1000_s0 | 99.22 | 100.0 | 98.44 | 98.83 |
| p8b_bridge_w1000_s1 | 84.38 | 100.0 | 82.03 | 96.48 |
| p8b_bridge_w1000_s2 | 87.5 | 100.0 | 85.74 | 98.44 |
| p8b_bridge_ws0_s3 | 99.22 | 100.0 | 99.22 | 99.22 |
| p8b_bridge_ws0_s4 | 100.0 | 100.0 | 99.02 | 99.02 |
| p8b_bridge_ws0_s5 | 99.22 | 100.0 | 98.44 | 98.63 |

**D1 (Ek 3, teşhis):** G5 − D1 köprü farkı tohum başına [0.2, -7.42, 0.39], ort. -2.28 → yeni gövde katkısı gösterilemedi (kural: ort >= 2 ve 3 tohumda > 0).

**Referans: V5.2 P8b Ek 2 (eski gövde, ek eğitimsiz)** — nl_vars OOD, tohum başına ve ortalama:

| değişke | s0 | s1 | s2 | ort. |
|---|---|---|---|---|
| bridge | 88.67 | 83.79 | 81.25 | 84.57 |
| bridge@oracle | 99.22 | 98.44 | 98.44 | 98.7 |
| lm_only | 20.51 | 20.51 | 20.51 | 20.51 |
| noproc_e2e | 25.39 | 26.56 | 26.76 | 26.24 |
| randproc | 22.46 | 22.07 | 21.48 | 22.0 |
| v52p_zeroshot | 7.62 | 7.03 | 18.55 | 11.07 |

**D0 (teşhis): eski köprü yeni gövdede, uyarlamasız** — nl_vars OOD, tohum başına ve ortalama:

| değişke | s0 | s1 | s2 | ort. |
|---|---|---|---|---|
| bridge | 21.09 | 21.48 | 21.68 | 21.42 |
| bridge@oracle | 21.48 | 23.83 | 22.46 | 22.59 |
| lm_only | 21.09 | 21.09 | 21.09 | 21.09 |
| noproc_e2e | 21.68 | 21.09 | 21.88 | 21.55 |
| randproc | 21.09 | 20.9 | 20.9 | 20.96 |
| v52p_zeroshot | 20.9 | 19.53 | 21.09 | 20.51 |

**G5: yeni gövde + sıcak başlangıç, 300 adım** — nl_vars OOD, tohum başına ve ortalama:

| değişke | s0 | s1 | s2 | ort. |
|---|---|---|---|---|
| bridge | 95.51 | 85.35 | 84.18 | 88.35 |
| bridge@oracle | 96.88 | 95.9 | 96.29 | 96.36 |
| lm_only | 21.09 | 21.09 | 21.09 | 21.09 |
| noproc_e2e | 27.73 | 26.76 | 25.2 | 26.56 |
| randproc | 22.07 | 21.48 | 23.05 | 22.2 |
| v52p_zeroshot | 20.9 | 19.53 | 21.09 | 20.51 |

**D1 (Ek 3, teşhis): eski gövde + aynı sıcak başlangıç, 300 adım** — nl_vars OOD, tohum başına ve ortalama:

| değişke | s0 | s1 | s2 | ort. |
|---|---|---|---|---|
| bridge | 95.31 | 92.77 | 83.79 | 90.62 |
| bridge@oracle | 99.22 | 98.05 | 99.22 | 98.83 |
| lm_only | 20.51 | 20.51 | 20.51 | 20.51 |
| noproc_e2e | 27.93 | 27.73 | 26.37 | 27.34 |
| randproc | 22.66 | 22.85 | 24.22 | 23.24 |
| v52p_zeroshot | 7.62 | 7.03 | 18.55 | 11.07 |

**Ek 4: yeni gövde + sıcak başlangıç, 1.000 adım** — nl_vars OOD, tohum başına ve ortalama:

| değişke | s0 | s1 | s2 | ort. |
|---|---|---|---|---|
| bridge | 98.44 | 82.03 | 85.74 | 88.74 |
| bridge@oracle | 98.83 | 96.48 | 98.44 | 97.92 |
| lm_only | 21.09 | 21.09 | 21.09 | 21.09 |
| noproc_e2e | 24.8 | 27.73 | 27.54 | 26.69 |
| randproc | 22.27 | 23.05 | 23.24 | 22.85 |
| v52p_zeroshot | 20.9 | 19.53 | 21.09 | 20.51 |

**Ek 5: yeni gövde, sıcak başlangıç hep s0, veri tohumu 3–5, 1.000 adım** — nl_vars OOD, tohum başına ve ortalama:

| değişke | s3 | s4 | s5 | ort. |
|---|---|---|---|---|
| bridge | 99.22 | 99.02 | 98.44 | 98.89 |
| bridge@oracle | 99.22 | 99.02 | 98.63 | 98.96 |
| lm_only | 21.09 | 21.09 | 21.09 | 21.09 |
| noproc_e2e | 26.17 | 26.56 | 25.98 | 26.24 |
| randproc | 22.27 | 22.85 | 20.7 | 21.94 |
