# ÇINAR v3.1 · Deney Günlüğü (Özet Kayıt)

Tam 8 sayfalık akademik makale: [`CINAR_Teknik_Rapor_TR.pdf`](CINAR_Teknik_Rapor_TR.pdf)

- **v2.7 64K Türkçe + S3 (3 tohum):** `1..256h = %100,0` (`360/360`), CPU `512/512`, `TR BPB = 1,8028` (DeltaProduct `%23,3`, Transformer `%15,0`).
- **%100 Etiketsiz SSL-ProtoCE (`H<1,95`):** Görev işareti ve sınıf etiketi olmadan `256h = %100,0` (`120/120`, `TR BPB = 1,8346`).
- **120-Durumlu S5 (`NC1-tam`):** `16h = %100`, `32h = %91,7`, `1.024h` parite **`%97,1`**.
- **27-Durumlu Krohn-Rhodes (`SET + IF`):** Doğal ÇINAR `256h = %50,4` (`DeltaProduct %21,9`, `Transformer %8,9`), `OVR64 = %97,4`.
- **Resmi 4-Set Türkçe LM:** ÇINAR-v2 4/4 sette durağan ve 0-backward hızlı bellekle `KÖK-G`'yi geçti (`9,5x–37,8x` küçük sabit bellek).
- **151,85M Ölçeklenme & Sıfır-CoT Muhakeme:** Eşit bütçede `Transformer-150M`'i `-0,029` (`14,75M`) → `-0,051 BPB` (`29,5M`) geçti (`val_BPB = 1,4019`, `111x` küçük bellek); doğal Türkçe 5-nesne `4h = %79,2` (`Bilge-9B %0`, `Qwen-3B %0`), yazmaç `%90,0` (`Bilge-9B %5`, `Qwen-3B %25`).
