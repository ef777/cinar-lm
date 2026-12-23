# ÇINAR v3.1 · Experiment Ledger (Summary)

Full 8-page academic paper: [`CINAR_Technical_Report_EN.pdf`](CINAR_Technical_Report_EN.pdf)

- **v2.7 Joint 64K Turkish + S3 (3 seeds):** `1..256h = 100.0%` (`360/360`), CPU `512/512`, `TR BPB = 1.8028` (DeltaProduct `23.3%`, Transformer `15.0%`).
- **100% Label-Free SSL-ProtoCE (`H<1.95`):** Zero task markers / class IDs -> `256h = 100.0%` (`120/120`, `TR BPB = 1.8346`).
- **120-State S5 (`NC1-complete`):** `16h = 100%`, `32h = 91.7%`, `1,024h` parity **`97.1%`**.
- **27-State Krohn-Rhodes (`SET + IF`):** Native ÇINAR `256h = 50.4%` (`DeltaProduct 21.9%`, `Transformer 8.9%`), `OVR64 = 97.4%`.
- **Official 4-Set Turkish LM:** ÇINAR-v2 beat `KÖK-G` on 4/4 sets statically and with zero-backward fast memory (`9.5x–37.8x` less state).
- **151.85M Scaling & Zero-CoT Reasoning:** Beat equal-budget `Transformer-150M` by `-0.029` (`14.75M`) -> `-0.051 BPB` (`29.5M`), reaching `1.4019 BPB` (`111x` less fixed state); natural-Turkish 5-object `4h = 79.2%` (`Bilge-9B 0%`, `Qwen-3B 0%`), register `90.0%` (`Bilge-9B 5%`, `Qwen-3B 25%`).
