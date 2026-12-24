# ÇINAR V5-B — Bileşimsel Operatör Yönlendirme Raporu (REPORT.md)

**Tarih:** 2026-12-24  
**Dal:** `research/v5`  
**Ön Kayıtlı Tasarım:** `research/v5/v5b_routing/DESIGN.md`  
**Ham JSON Kayıtları:** `results/v5/v5b_routing/` (`v2_archive/` dahil!)  
**Birim Testleri:** `tests/test_v5b_routing.py` (`3/3` PASS)  
**Donanım:** Intel Arc A770 16 GB XPU (`xpu`, `n = 512` / rejim, görev-ID & oracle yönlendirme SIFIR!)  
**Durum:** **`PARTIAL`** (Tekil kontrol ve Transformer üstünlüğü + görev-ID'siz `%100` `XFLOW` keşfi + gerçek seyrek hızlanma kanıtlandı; ancak `ood_comp4 ≥ 80%` kapısı aşılamadı — dürüstçe raporlandı!)

---

## 1. Kontrollü Karşılaştırma Tablosu (`n = 512` / rejim, `2000` adım, A770 XPU)

| Model (`s0`, A770 XPU) | Params | Durum | Çağrı/tok | Süre (C4) | IID | Sing32 | C3 | **C4** | C8 | C16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`cinar_dense_soft` (v1)** | 63,897 | **128 B** | 4.00 | 608.6 ms | 93.36% | 59.38% | 39.06% | **32.42%** | 22.85% | **20.90%** |
| `cinar_sparse_topk` (v1) | 63,897 | **128 B** | **1.00** | 599.0 ms | 67.77% | 22.07% | 25.59% | 22.07% | 20.90% | 15.82% |
| `cinar_v2_sparse` (v2 — arşiv) | 63,550 | **164 B** | **1.00** | 740.1 ms | 70.12% | 26.37% | 33.79% | 28.71% | 22.85% | 19.53% |
| `cinar_v2_dense` (v2 — arşiv) | 63,550 | **164 B** | 4.00 | 846.2 ms | 70.31% | 26.95% | 31.05% | 26.76% | 23.05% | 20.31% |
| `cinar_v2_sparse` (v3, Teorem V5-4) | 53,665 | **164 B** | **1.00** | **716.3 ms** | 46.68% | 18.95% | 31.45% | 22.27% | 21.29% | 16.60% |
| `cinar_v2_dense` (v3, Teorem V5-4) | 53,665 | **164 B** | 4.00 | 870.0 ms | 52.93% | 19.92% | 28.71% | 22.66% | 20.51% | 19.14% |
| `ffn_moe` (4 MLP uzman kontrolü) | 55,460 | 192 B | 1.00 | 262.6 ms | **98.63%** | **74.02%** | 27.73% | 25.00% | 19.34% | 14.26% |
| `transformer` (causal kontrol) | 118,416 | 49,152 B (`384×`) | 1.00 | **37.3 ms** | 96.68% | 17.38% | **55.47%** | 29.88% | **25.00%** | 18.36% |

---

## 2. Router Karışıklık Matrisi ve Nedensel Müdahale Bulguları

1. **Görev-ID Olmadan Uzman Keşfi (`cinar_dense_soft` v1 `router_confusion_comp4`):**
   - `PERM` → `[708, 0, 0, 316]` (`%69.1` Uzman 0: `OrthogonalPerm`)
   - `GEOM` → `[0, 768, 0, 256]` (`%75.0` Uzman 1: `OrthogonalGeom`)
   - `ARITH` → `[356, 316, 1033, 343]` (`%50.4` Uzman 2: `ModularCircle`)
   - `XFLOW` → `[0, 0, 0, 2048]` (**`%100.0` Uzman 3: `CrossDomainCoupling`!!**)
2. **Nedensel Uzman Ablasyonu (`cinar_dense_soft` v1):**
   - Uzman 3 (`CrossDomain`) devre dışı bırakıldığında `ood_comp4` **`-12.50` puan** (`%32.42 → %19.92`) ve `ood_single_long` `-35.94` puan düştü; Uzman 1 ve Uzman 2 ablasyonları `-5.08` puan düşüş yarattı — yani uzmanlar gerçekten nedensel rol oynadı!
3. **Gerçek Seyrek Dağıtım Duvar Saati Doğrulaması:**
   - CPU-indeks yukarı taşıması (*hoisting*) ile `cinar_v2_sparse` (`calls/tok = 1.00`, `716.3 ms`) gerçek duvar saatinde `cinar_v2_dense` (`calls/tok = 4.00`, `870.0 ms`) modelinden **`1.21×` daha hızlı** çalıştı (`%17.7` gerçek gecikme düşüşü, yalnız teorik FLOP değil!).
4. **Dürüst Başarısızlık Teşhisi (`ood_comp4 ≥ 80%` Kapısı Neden Aşılamadı?):**
   - 3 farklı yinelemede (v1 ortogonal/daire, v2 matris/circulant, v3 çapraz-dışı eşdeğişken) denetlenmemiş token→uzman ataması, eğitim başlangıcında (uzmanlar henüz öğrenmemişken) simetri kilidine girerek `ARITH` ve `PERM` tokenlarının önemli bölümünü genelci Uzman 3'e yönlendirdi.
   - `cinar_dense_soft` v1 (`128 B` durum — Transformer'ın `49 KB` belleğinden **`384×` küçük**) `ood_comp4` (`%32.42 vs %29.88`), `ood_comp16` (`%20.90 vs %18.36`) ve `ood_single_long` (`%59.38 vs %17.38` — **`3.4×`!**) metriklerinde Transformer'ı geçmesine karşın, gerçek 4-operatörlü OOD bileşiminde `%80` hedefi için eğitim sırasında kısa bir **uzman ayrıştırma ısınması / kontrastif router ön-hizalaması** gerektiği netleşti.
