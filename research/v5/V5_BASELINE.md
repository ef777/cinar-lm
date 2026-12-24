# ÇINAR V5 Başlangıç Referans Noktası (`V5_BASELINE.md`)

> **Dal:** `research/v5` (temel commit: `research/v4 @ 27fc736`)  
> **Donanım:** Tek `Intel(R) Arc(TM) A770 Graphics` (16 GB VRAM, PyTorch `2.15.0+xpu`) + deterministik CPU pilotları  
> **Mevcut Test Kapısı:** `39/39` V4 testi + `4/4` V5-A Neural Execution testi = **`43/43` PASS**

---

## 1. V5 Öncesi Doğrulanmış Referans Metrikleri (Eşit Karşılaştırma Çıpaları)

| Sistem | Parametre | Durum Belleği (`L=256`) | Temiz TR `val_BPB ↓` | Güçlü Yönü | Zayıf Yönü / V5 Hedefi |
| :--- | ---: | ---: | :---: | :--- | :--- |
| `V3.2-150M` (`cinar_150m_akil_v32_sft.pt`) | `152,17M` | `2,95 MB` (`388 KB` sabit + `2,56 MB` SWA) | `1,6445` *(base `1,4084`)* | `5N-4h %95,8`, `S5/S6/S7` geometri | Yeni 6-alan NL (`%0,5`), Kod (`%0` sıfır-atış) |
| `V4-150M-SFT` (`cinar_150m_v4_sft.pt`) | `160,51M` | `2,96 MB` (`400 KB` sabit + `1,15 KB` yığın + `2,56 MB` SWA) | **`1,5934`** | NL OOD `%30,0`, `k_think +26` puan | `k=1→4` platosu, `5N-4h` `%58,3`, `nl_vars OOD %16,7` |
| `V4-150M-Code` (`cinar_150m_v4_code.pt`) | `160,51M` | `2,96 MB` (`6,20 GB` Peak VRAM) | **`1,6083`** | Kod IID `%82,5` (`gen/algo/fix %100`), `3N-16h %26,7` | **`code_exec` IID `%30` / OOD `%10`** (V5-A öncelik #1!), Kod OOD `missing_fn` |

## 2. V5 Araştırma Yol Haritası & Sıralı Kapılar
1. **V5-A (Birinci Öncelik — Neural Execution):** 100% öğrenilebilir sinirsel işlemci (`CinarBitDigitALU` vs `CinarTorusALU` vs `LearnedSoftALU` vs `V4MonoidSlot` vs `GRU` vs `Transformer`) — 5 ayrı OOD ekseninde (`len, regs, num, struct, combined`, `n=512`/rejim) pilot → 3 tohum → çok-biçimli (ISA + Python + Türkçe NL) → LM aktarımı.
2. **V5-B (Bileşimsel Muhakeme & Seyrek Yönlendirme):** Görev-ID'siz `3–16` operatörlü zincirlerde dense soft gate vs gerçek top-k/conditional dispatch + nedensel müdahale.
3. **V5-C (Adaptif Gizli Düşünme):** `k=1` platosunu kırıp `k=0..128` FLOP/gecikme eğrisinde zor OOD'de `≥+10` puan kazanım + erken durma.
4. **V5-D/E (Matematik & Fizik):** Doğrusal denklem/polinom + Semantic ProtoCE; `SympNet` $S^1$ periyodikliği ve katı-cisim (`SO(3)/SE(3)`).
5. **V5-F & Bölüm 8 (Tek 160M Dil Modeli + Gerçek $O(1)$ Streaming Ring Buffer):** `L=256..65536` gerçek streaming çıkarım + V4'ün `≤1,25×` durum belleği (`≤500 KB` sabit çekirdek).
