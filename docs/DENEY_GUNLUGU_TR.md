# ÇINAR v4.0 · Deney Günlüğü (Özet Kayıt)

Tam 10 sayfalık akademik makale: [`CINAR_Teknik_Rapor_TR.pdf`](CINAR_Teknik_Rapor_TR.pdf) · [v4 Ana Raporu](../research/v4/V4_MASTER_SUMMARY.md) · [v4-LM & Kod Raporu](../research/v4/V4_LM_INTEGRATION_REPORT.md)

- **v4.0 160,5M Dil Modeli (`cinar_150m_v4_sft.pt`):** V3.2 BPB iyileşti (`1,6445 → 1,5934`, `-0,0511`), 6-alan NL muhakeme `IID %38,9 / OOD %30,0`, gizli düşünme `k_think 0→1: %4,7 → %30,7 (+26 puan)`, `400 KB` sabit + `1,15 KB` paralel yığın (`5,83×` XPU hızlanması), `6,3 GB` VRAM.
- **v4.0 160,5M Kod Modeli (`cinar_150m_v4_code.pt`):** Temiz Türkçe `BPB 1,6083`, yalıtılmış birim-test doğrulamalı **Kod IID `%82,5`** (`code_gen/algo/fix %100`, `code_exec %30`) / **Kod OOD `%25,0`** (V3.2 baz: `%0,0`), V3.2 `3-nesne 16h` `%10 → %26,7` (`2,7×`), `5-nesne 4h` `%58,3 → %66,7` (`parite %100`).
- **v4.0 P1–P6 Çekirdekleri:** `T5 2.048h %95,9`, `SlotMonoidRouter 6 OOD %100 (3/3)`, `SO(3) 4.096h 0,866°`, `SE(3) 1.024h 1,12°`, `Dyck-2 d64 %99,8`, `P4-v2 (görev-ID'siz) S5 %98,4 / Comp1 %100 / Comp2 %96,9`, `P5 gizli yineleme %50→%100 (3/3)`, `P6 SympNet 125× düşük enerji hatası`.
- **v3.2 `S5/S6/S7`:** `S5` 4.096h `%100` / 8.192h `%98,44`, `S6` 1.024h `%95,63`, `S7` (5.040 durum) `32×` az bellekle `DeltaProduct` üstü.
- **v2.7–v3.1:** 64K Türkçe+S3 `256h %100` (etiketsiz `SSL-ProtoCE` ile bile), Krohn-Rhodes `%50,4`, 150M eşit bütçede Transformer (`-0,063 BPB`) ve DeltaProduct (`-0,074 BPB`) üstü.
