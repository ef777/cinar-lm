# P3b — özet (test, tohumlar [0, 1, 2]; ham JSON'dan otomatik)


## python — `gen` (cevap LM'nin kendi çıkışından), ort ± örneklem std

| varyant | iid | it16 | it32 | it63 | zero | nested | nested_long | loop_in_if | seq2 | noloop |
|---|---|---|---|---|---|---|---|---|---|---|
| bridge@oracle | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.9 ± 0.2 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| bridge | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.9 ± 0.2 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.9 ± 0.2 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| noprog | 17.6 ± 0.8 | 8.7 ± 0.2 | 10.6 ± 0.7 | 11.2 ± 0.6 | 99.0 ± 0.6 | 37.9 ± 1.8 | 22.5 ± 0.8 | 55.1 ± 0.8 | 22.4 ± 1.6 | 98.4 ± 0.8 |
| noproc | 23.3 ± 1.6 | 20.2 ± 0.6 | 17.8 ± 1.3 | 20.7 ± 1.6 | 31.1 ± 1.6 | 18.5 ± 1.0 | 0.4 ± 0.4 | 33.3 ± 5.8 | 22.9 ± 0.9 | 11.1 ± 0.5 |
| durma (bridge) | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| bölütleme (bridge) | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |

## turkish — `gen` (cevap LM'nin kendi çıkışından), ort ± örneklem std

| varyant | iid | it16 | it32 | it63 | zero | nested | nested_long | loop_in_if | seq2 | noloop |
|---|---|---|---|---|---|---|---|---|---|---|
| bridge@oracle | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| bridge | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 98.2 ± 2.8 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| noprog | 16.5 ± 0.2 | 9.0 ± 0.4 | 8.6 ± 0.0 | 11.1 ± 1.0 | 98.8 ± 0.4 | 39.8 ± 0.4 | 23.4 ± 2.1 | 52.3 ± 1.0 | 23.2 ± 1.3 | 97.5 ± 1.2 |
| noproc | 21.9 ± 1.0 | 19.9 ± 0.7 | 16.1 ± 1.2 | 20.7 ± 1.4 | 29.3 ± 2.0 | 17.2 ± 1.4 | 0.4 ± 0.4 | 41.8 ± 4.1 | 23.7 ± 0.5 | 12.2 ± 0.6 |
| durma (bridge) | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| bölütleme (bridge) | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |

## Kapılar (DESIGN_P3b.md §5; 3 tohum ortalaması, Py ve TR ayrı)

| kapı | durum | değerler |
|---|---|---|
| B1 noloop ≥ 97 ve iid ≥ 95 | PASS | python: noloop 100.0; turkish: noloop 100.0 | python: iid 100.0; turkish: iid 100.0 |
| B2 it16/it32/it63 ≥ 90 | PASS | python: it16 100.0, it32 100.0, it63 99.9; turkish: it16 100.0, it32 100.0, it63 100.0 |
| B3 zero/nested/nested_long/loop_in_if/seq2 ≥ 90 | PASS | python: zero 100.0, nested 100.0, nested_long 100.0, loop_in_if 99.9, seq2 100.0; turkish: zero 100.0, nested 100.0, nested_long 100.0, loop_in_if 98.2, seq2 100.0 |
| B4 it32 ablasyon ≥ 50 | PASS | python: bridge−noprog 89.5, bridge−noproc 82.2; turkish: bridge−noprog 91.4, bridge−noproc 83.9 |
| B5 durma ≥ 99 (her rejim) | PASS | python: en düşük iid 100.0; turkish: en düşük iid 100.0 |
| B6 LM korunur (tohum 0) | PASS | BPB kanonik 1.6034→1.6035; NL_OOD ort. 29.67→28; V3.2 ort. 46.574→46.574; kod IID 75→75; kod OOD 18.75→18.75; k-eğrisi k0 2.67→2; k-eğrisi k1 30.67→30.67; k-eğrisi k2 32→32.67; k-eğrisi k4 31.33→30.67 |

**Hüküm (B1–B5 kuralı): PASS**. B6 ayrıca raporlanır.
