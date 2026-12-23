# ÇINAR v3.2 · Experiment Ledger (Summary)

Full 8-page academic paper: [`CINAR_Technical_Report_EN.pdf`](CINAR_Technical_Report_EN.pdf)

- **v3.2 120-State `S5` (`HP-SO(6) k=1`, 3 seeds):** `1..32h = 100%`, `2,048h = 96.11%` mean, CPU t0 **`4,096h = 100.0%`**, **`8,192h = 98.44%` (`512x`!)**, `576` floats (`DeltaProduct 1,024h: 15.4%`).
- **v3.2 720-State `S6` (`Anchored HP-SO(7)`, 2 seeds):** `1..512h = 100.0%`, **`1,024h = 95.63%` (`100%` parity)**, `2,048h = 77.29%` (`784` floats vs `DeltaProduct 32,768` floats: `25.42% / 10.42%`).
- **v2.7 Joint 64K Turkish + S3 (3 seeds):** `1..256h = 100.0%` (`360/360`), CPU `512/512`, `TR BPB = 1.8028` (DeltaProduct `23.3%`, Transformer `15.0%`).
- **100% Label-Free SSL-ProtoCE (`H<1.95`):** Zero task markers / class IDs -> `256h = 100.0%` (`120/120`, `TR BPB = 1.8346`).
- **27-State Krohn-Rhodes (`SET + IF`):** Native ÇINAR `256h = 50.4%` (`DeltaProduct 21.9%`, `Transformer 8.9%`), `OVR64 = 97.4%`.
- **v3.2 `ÇINAR-150M` (`152.17M`, `Anchored HP-SO(6)` in `b[2]+b[4]`, `b[2]`-only Per-Head `SSL-ProtoCE`):** Equal `34.41M` tokens -> **`val_BPB = 1.4084`** (`-0.0565` vs `TR-150M`, `-0.0673` vs `DP-150M`), **record `SFT = 4.9465`**, **`5-Obj 4h = 95.8%` (`6/6` free)**, **`Syllogism = 75.0%`**, **`Ordering = 62.5% / OOD5 30.0%`**, **`Arithmetic = 55.0% / OOD4 30.0%`** (beat `60x` `Bilge-9B` `45/5%` & `20x` `Qwen-3B` OOD4 `15%`), `Register = 40.0%` (`v1`: `90.0%`).
- **v3.1 `151.85M` 6-Model Benchmark:** Beat equal-budget `Transformer-150M` (`-0.0630 BPB`, `111x` less state) and `DeltaProduct-150M` (`-0.0738 BPB`) at `1.4019 BPB`, `4.95 SFT`, `90%` register.
