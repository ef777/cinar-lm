# ÇINAR v4.0 · Experiment Ledger (Summary)

Full 10-page academic paper: [`CINAR_Technical_Report_EN.pdf`](CINAR_Technical_Report_EN.pdf) · [v4 Master Summary](../research/v4/V4_MASTER_SUMMARY.md) · [v4-LM & Code Report](../research/v4/V4_LM_INTEGRATION_REPORT.md)

- **v4.0 160.5M Language Model (`cinar_150m_v4_sft.pt`):** Improved clean Turkish BPB (`1.6445 → 1.5934`, `-0.0511`), 6-domain NL reasoning `IID 38.9% / OOD 30.0%`, latent thinking `k_think 0→1: 4.7% → 30.7% (+26 pts)`, `400 KB` fixed + `1.15 KB` parallel stack (`5.83x` XPU speedup), `6.3 GB` VRAM.
- **v4.0 160.5M Code Model (`cinar_150m_v4_code.pt`):** Clean Turkish `BPB 1.6083`, unit-test verified **Code IID `82.5%`** (`gen/algo/fix 100%`, `exec 30%`) / **Code OOD `25.0%`** (V3.2 baseline: `0.0%`), `3-obj 16h` `10% → 26.7%` (`2.7x`), `5-obj 4h` `58.3% → 66.7%` (`100%` parity).
- **v4.0 P1–P6 Cores:** `T5 2,048h 95.9%`, `SlotMonoidRouter 6 OOD 100% (3/3)`, `SO(3) 4,096h 0.866 deg`, `SE(3) 1,024h 1.12 deg`, `Dyck-2 d64 99.8%`, `P4-v2 (no task-ID) S5 98.4% / Comp1 100% / Comp2 96.9%`, `P5 latent recurrence 50%→100% (3/3)`, `P6 SympNet 125x lower energy error`.
- **v3.2 `S5/S6/S7`:** `S5` 4,096h `100%` / 8,192h `98.44%`, `S6` 1,024h `95.63%`, `S7` (5,040 states) beats `DeltaProduct` with `32x` smaller state.
- **v2.7–v3.1:** Joint 64K Turkish+S3 `256h 100%` (even label-free `SSL-ProtoCE`), Krohn-Rhodes `50.4%`, 150M beats equal-budget Transformer (`-0.063 BPB`) and DeltaProduct (`-0.074 BPB`).
