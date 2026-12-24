# ÇINAR V5 Bellek, Hız ve Streaming Bütçe Sözleşmesi (`MEMORY_BUDGET.md`)

> **Araştırma Sözleşmesi:** `CINAR_V5_RESEARCH_AGENT.md` — Bölüm 8 (Değiştirilemez Tasarım Önceliği)  
> **İlke:** Sabit $O(1)$ durum belleği ile $O(D)$ dinamik yığın, $O(R)$ dinamik yazmaç, $O(W)$ SWA KV ve geçici aktivasyon belleği ASLA karıştırılmaz; her biri ayrı byte cinsinden raporlanır.

---

## 1. Mevcut V4 Ölçülen Bellek Profili (`Intel Arc A770 16GB`, `bf16`, `batch=1`)

| Model | Ağırlık (`bf16`) | Sabit Çekirdek ($O(1)$) | Dinamik Yığın ($O(D)$) | Dikkat KV (`L=256` / `L=4096`) | Toplam Durum (`L=256`) | Gerçek XPU Prefill & Peak VRAM (`L=256 / 1024`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`CinarV4LM-160M`** (`d=832, n=12`) | `~306 MB` | **`400.384 B` (`391 KB`)** | **`1.152 B` (`1,1 KB`)** | `2,56 MB` / **`2,56 MB`** *(sabit $W=64$)* | **`2,96 MB`** | `L=256: 347 MB` · `L=1024: 651 MB` *(aşağıdaki OOM teşhisine bakın!)* |
| `V3.2-152M` (`d=832, n=12`) | `~290 MB` | `388.096 B` (`379 KB`) | `0 B` | `2,56 MB` / `2,56 MB` | `2,95 MB` | — |
| `Transformer-154M` (Tam Dikkat) | `~294 MB` | `0 B` | `0 B` | `20,4 MB` / **`327,2 MB`** *($O(L)$!)* | `20,4 MB` | `L=4096`'da `111×` daha büyük KV |

### ⚠️ Kritik Bölüm-8 Mühendislik Bulgusu (Dürüst OOM / TDR Teşhisi!)
`research/v5/measure_memory_streaming.py` ile A770 XPU üzerinde `L=256, 1024, 4096` gerçek streaming ölçümü yapıldığında:
- `L=256` (`peakVRAM = 347,3 MB`) ve `L=1024` (`peakVRAM = 651,4 MB`, `prefill = 602,9 ms`) sorunsuz çalıştı.
- **`L=4096` noktasında Intel Level-Zero sürücüsü `UR_RESULT_ERROR_DEVICE_LOST` hatası verdi!**
- **Kök Neden:** Teorik durum belleği `2,96 MB` sabit olmasına rağmen, mevcut `KademeliDikkatBlok` (`katmanlar.py`) `forward()` sırasında **yoğun `(L, L)` dikkat maskesi ve $O(L^2)$ skor tensörü** ayırmakta ve `forward()` durumsuz tam-bağlam yeniden hesaplama yapmaktadır!
- **V5 Bölüm-8 Mühendislik Hedefi:** V5-F'de `CinarV5LM` için **gerçek durumlu $O(1)$ streaming çıkarım (`step_cache`: SWA dairesel tampon + yerinde güncellenen Lie/Monoid/Slot/Yığın durumları)** yazılarak `L=4096, 16384, 65536` uzunluklarında sıfır $O(L^2)$ aktivasyonla gerçek streaming ölçülecektir.

---

## 2. Ön-Kayıtlı V5 Bellek & Hız Kapıları

| Bileşen | V4-160M Referans | **V5 Hedef Kapısı (Kilitli)** | Ölçüm Birimi |
| :--- | ---: | ---: | :--- |
| **Sabit Çekirdek Durumu ($O(1)$)** | `400.384 B` (`391 KB`) | **`≤ 512.000 B` (`≤ 500 KB`)** | `fixed_core_bytes` |
| **Toplam Durum (`L=256`, aynı dtype/D/R)** | `2,96 MB` | **`≤ 3,70 MB` (`≤ 1,25×` V4)** | `total_state_bytes_at_L` |
| **Dinamik Yazmaç Maliyeti (V5-A ALU)** | *—* | **`48 B / yazmaç`** (`CinarBitDigitALU` & `CinarTorusALU`) | `bytes / register` |
| **Dinamik Yığın Maliyeti** | `96 B / çerçeve` (`12×24×4`) | **`≤ 96 B / çerçeve`** (`32 B` kontrol yığını) | `bytes / stack_frame` |
| **Hız Hedefi (Küçük V5-LM vs V4)** | `6.207 tok/s` (`0,48×` TF) | Paralel tarama + füzyonla V4/TF hız açığını daraltma | `tok/s` & `ms/token` |
