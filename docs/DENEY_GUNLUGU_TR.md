# ÇINAR v3.2 · Deney Günlüğü (Özet Kayıt)

Tam 8 sayfalık akademik makale: [`CINAR_Teknik_Rapor_TR.pdf`](CINAR_Teknik_Rapor_TR.pdf)

- **v3.2 120-Durumlu `S5` (`HP-SO(6) k=1`, 3 tohum):** `1..32h = %100`, `2.048h = %96,11` ort., CPU t0 **`4.096h = %100,0`**, **`8.192h = %98,44` (`512×`!)**, `576` float (`DeltaProduct 1.024h: %15,4`).
- **v3.2 720-Durumlu `S6` (`Anchored HP-SO(7)`, 2 tohum):** `1..512h = %100,0`, **`1.024h = %95,63` (`Parite %100`)**, `2.048h = %77,29` (`784` float — `DeltaProduct 32.768` float: `%25,42 / %10,42`).
- **v2.7 64K Türkçe + S3 (3 tohum):** `1..256h = %100,0` (`360/360`), CPU `512/512`, `TR BPB = 1,8028` (DeltaProduct `%23,3`, Transformer `%15,0`).
- **%100 Etiketsiz SSL-ProtoCE (`H<1,95`):** Görev işareti ve sınıf etiketi olmadan `256h = %100,0` (`120/120`, `TR BPB = 1,8346`).
- **27-Durumlu Krohn-Rhodes (`SET + IF`):** Doğal ÇINAR `256h = %50,4` (`DeltaProduct %21,9`, `Transformer %8,9`), `OVR64 = %97,4`.
- **151,85M 6-Model Kıyaslaması:** Eşit `34,41M` tokenda hem `Transformer-150M`'i (`-0,0630 BPB`, `111×` küçük bellek) hem `DeltaProduct-150M`'i (`-0,0738 BPB`) geçti (`1,4019 BPB`, `4,95 SFT`, `%90` yazmaç).
