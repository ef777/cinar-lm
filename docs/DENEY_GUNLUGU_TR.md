# ÇINAR v3.2 · Deney Günlüğü (Özet Kayıt)

Tam 8 sayfalık akademik makale: [`CINAR_Teknik_Rapor_TR.pdf`](CINAR_Teknik_Rapor_TR.pdf)

- **v3.2 120-Durumlu `S5` (`HP-SO(6) k=1`, 3 tohum):** `1..32h = %100`, `2.048h = %96,11` ort., CPU t0 **`4.096h = %100,0`**, **`8.192h = %98,44` (`512×`!)**, `576` float (`DeltaProduct 1.024h: %15,4`).
- **v3.2 720-Durumlu `S6` (`Anchored HP-SO(7)`, 2 tohum):** `1..512h = %100,0`, **`1.024h = %95,63` (`Parite %100`)**, `2.048h = %77,29` (`784` float — `DeltaProduct 32.768` float: `%25,42 / %10,42`).
- **v3.2 5.040-Durumlu `S7` (`Polar Anchored HP-SO(8)`, 2 tohum):** `1..16h = %100,0`, `256h = %89,17`, `512h = %88,75`, `1.024h = %74,38 (P: %86,05)`, **`2.048h = %43,54 (P: %73,75)`** (`1.024` float = `DeltaProduct 32.768`'in `32×` küçüğü: `%35,00 / P: %59,58`); CPU `4.096h = %8,59` vs `%1,56` (`5,5×`!); tek sadık kafa (`64` float = `512×`↓): `512h = %100`, `1.024h = %98,33`, `2.048h = %71,25` (`Parite %100`).
- **v3.2 `ÇINAR-150M` (`152,17M`, `Anchored HP-SO(6)`):** Eşit `34,41M` tokenda `val_BPB = 1,4084`, **rekor `SFT = 4,9465`**, **`5-Nesne 4h = %95,8` (`6/6` serbest)**, **`Kıyas = %75,0`**, **`Sıralama = %62,5 / OOD5 %30`**, **`Aritmetik = %55,0 / OOD4 %30`** (`60×` `Bilge-9B` `%45/%5`'i geçti!).
- **v2.7 64K Türkçe + S3 (3 tohum):** `1..256h = %100,0` (`360/360`), CPU `512/512`, `TR BPB = 1,8028` (DeltaProduct `%23,3`, Transformer `%15,0`).
- **%100 Etiketsiz SSL-ProtoCE (`H<1,95`):** Görev işareti ve sınıf etiketi olmadan `256h = %100,0` (`120/120`, `TR BPB = 1,8346`).
- **27-Durumlu Krohn-Rhodes (`SET + IF`):** Doğal ÇINAR `256h = %50,4` (`DeltaProduct %21,9`, `Transformer %8,9`), `OVR64 = %97,4`.
- **151,85M 6-Model Kıyaslaması:** Eşit `34,41M` tokenda hem `Transformer-150M`'i (`-0,0630 BPB`, `111×` küçük bellek) hem `DeltaProduct-150M`'i (`-0,0738 BPB`) geçti (`1,4019 BPB`, `4,95 SFT`, `%90` yazmaç).
