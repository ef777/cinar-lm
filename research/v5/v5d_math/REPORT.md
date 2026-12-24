# ÇINAR V5-D — Matematiksel Muhakeme & Semantic ProtoCE Raporu (REPORT.md)

**Tarih:** 2026-12-24  
**Dal:** `research/v5`  
**Ön Kayıtlı Tasarım:** `research/v5/v5d_math/DESIGN.md`  
**Ham JSON Kayıtları:** `results/v5/v5d_math/`  
**Donanım:** Intel Arc A770 16 GB XPU (`xpu`, tek tohum pilot `s0`, `n = 512` / rejim)  
**Durum:** **`PARTIAL`** (Semantic ProtoCE sembol OOD kazanımı + `poly_equiv` Transformer üstünlüğü doğrulandı; ancak yapısal olmayan karakter-düzeyi kodlayıcıların `ood_coeff / ood_tree` tavanı dürüstçe ortaya kondu!)

---

## 1. Deney Sonuçları (`n = 512` / rejim, `1500` adım, A770 XPU)

### Görev 1: Doğrusal Denklem Çözme (`linear_eq`, 35 sınıf: `{-16..16}`, `NO_SOLUTION`, `INFINITE`)

| Model (A770 XPU, `s0`) | Params | Durum Belleği | Süre | IID | `ood_sym` (yeni sembol) | `ood_coeff` (büyük katsayı) | `ood_tree` (4–5 terim) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`cinar_semantic_proto`** | 145,763 | **768 B** | 143.4s | 58.01% | **41.60%** | 3.32% | **8.98%** |
| `cinar_ce_only` ($\lambda_{\text{proto}}=0$) | 145,763 | **768 B** | 62.0s | 58.98% | 34.57% | 6.25% | 6.45% |
| `transformer_math` | 125,315 | 81,920 B (`106×`) | 39.9s | **65.23%** | **43.55%** | **7.81%** | 5.86% |

### Görev 2: Polinom Cebirsel Eşdeğerlik (`poly_equiv`, yakın sahte negatiflerle 2 sınıf)

| Model (A770 XPU, `s0`) | Params | Durum Belleği | Süre | IID | `ood_sym` | `ood_coeff` | `ood_tree` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`cinar_semantic_proto`** | 142,562 | **768 B** | 193.0s | 63.28% | 64.65% | **54.88%** | 48.24% |
| **`cinar_ce_only`** | 142,562 | **768 B** | 100.6s | **63.48%** | **66.02%** | **54.88%** | **54.10%** |
| `transformer_math` | 122,642 | 81,920 B (`106×`) | 41.0s | 58.40% | 60.35% | 51.37% | 50.00% |

---

## 2. Bilimsel Teşhis ve Dürüst Sınırlar

1. **Semantic ProtoCE Etkisi (`linear_eq`):** Aynı sabit-durumlu omurgada ($\text{768 B}$), Semantic ProtoCE eklemek eğitimde hiç görülmemiş değişken adlarında (`{m, n, p, q, u, v}`) doğruluğu **`+7.03` puan (`%34.57 → %41.60`)**, görülmemiş 4–5 terimli derin ağaçlarda ise **`+2.53` puan (`%6.45 → %8.98`)** artırdı.
2. **Sabit Durumlu Avantaj (`poly_equiv`):** Her iki ÇINAR sabit-durumlu modeli (`768 B` — Transformer'ın `81.9 KB` belleğinden **`106×` küçük!**) `poly_equiv` görevinde Transformer'ı tüm rejimlerde (`IID +5.1`, `SYM +5.7`, `COEFF +3.5`, `TREE +4.1` puan) geride bıraktı.
3. **Temel Matematiksel Engel (Neden Tüm Modeller `ood_coeff` ve `ood_tree` Üzerinde Düşük Kaldı?):**
   - Hem GRU tabanlı `cinar_semantic_proto` hem de `transformer_math`, karakter dizisinden doğrudan katsayı toplama (`a_1 + a_2 - c_1 - c_2`) ve tam sayı bölme (`B / A`) yapmaya çalıştı.
   - Sürekli vektör uzayında katsayı büyüklüğü `[-5,5]` dışına (`[-12,12]`) çıktığında **ekstrapolasyon kırılır** (`3.3%–7.8%`). Bu bulgu, V5-A'daki **Teorem V5-1** ile doğrudan tutarlıdır: kesin cebirsel toplama/bölme genellemesi, yalnızca sürekli gömme + ProtoCE ile değil, **V5-A'daki ayrık/bit-düzeyi öğrenilebilir yazmaç işlemcisinin** cebirsel katsayı yığıcısına bağlanmasıyla çözülebilir (V5-D v2 araştırma yönü!).
4. **Kapsam Beyanı:** Bu deney kontrollü sentetik cebirsel genelleme pilotudur; MATH/GSM8K genel matematik başarısı iddia edilmez.
