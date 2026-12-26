# P2-R özet (otomatik, `summarize_reliability.py`)

| meta-tohum | başlatma (r: kriter, exh64 hata) | seçilen | R1 exh64 | R2 rand_L128 | R2 p1_deep |
|---|---|---|---|---|---|
| 10 | r0: ✓, 0 | `core_v2_pr_r0_s10` | 0 | 93.75 | 42.58 |
| 11 | r0: ✗, 64; r1: ✗, 38; r2: ✓, 58 | `core_v2_pr_r2_s11` | 58 | 100.0 | 32.42 |
| 12 | r0: ✗, 157; r1: ✗, 64; r2: ✗, 64; r3: ✗, 128; r4: ✓, 0 | `core_v2_pr_r4_s12` | 0 | 100.0 | 37.89 |

R1 (exh64 0 hata) 2/3 · R2 (rand_L128 ≥95 ve p1_deep ≥95) 0/3 → **PARTIAL**

Başlatma başına kusursuz oran: bu deney 2/9, önceki `cf` 2/6, toplam 4/15. Toplam CPU eğitim süresi 2.40 sa (ortalama 3.00 başlatma / meta-tohum).

Seçim ölçütü (0..15) ↔ 0..63 uyumu: pr_r0_s10 ✓/✓, pr_r0_s11 ✗/✗, pr_r1_s11 ✗/✗, pr_r2_s11 ✓/✗, pr_r0_s12 ✗/✗, pr_r1_s12 ✗/✗, pr_r2_s12 ✗/✗, pr_r3_s12 ✗/✗, pr_r4_s12 ✓/✓
