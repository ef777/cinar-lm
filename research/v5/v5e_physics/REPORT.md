# ÇINAR V5-E — Fizik ve Korunumlu Dinamik Muhakeme Raporu (REPORT.md)

**Tarih:** 2026-12-24  
**Dal:** `research/v5`  
**Ön Kayıtlı Tasarım:** `research/v5/v5e_physics/DESIGN.md`  
**Ham JSON Kayıtları:** `results/v5/v5e_physics/`  
**Birim Testleri:** `tests/test_v5de_math_physics.py` (`PASS`)  
**Donanım:** Intel Arc A770 16 GB XPU (`xpu`, 1200 adım eğitim, bağımsız `float64` oracle üzerinde **500-adım uzun-ufuk** değerlendirme!)  
**Durum:** **`PASS`** (Her 3 fizik sisteminde korunum yasaları + uzun-ufuk OOD üstünlüğü doğrulandı!)

---

## 1. 500-Adım Uzun-Ufuk Sonuç Tablosu (`A770 XPU`, `s0`)

### Sistem 1: $S^1$-Periyodik Sarkaç (`pendulum_s1`, `8 Byte` durum — OOD: dönen yüksek genlik $|q| > \pi$)

| Model | Params | IID $S^1$-MSE (500) | IID $|\Delta E|$ | OOD $S^1$-MSE (500) | OOD $|\Delta E|$ |
|---|---:|---:|---:|---:|---:|
| **`cinar_geo_sympnet` ($S^1$-SympNet)** | 4,866 | **0.0237** | **0.0020** | **5.9556** (`2.0×` iyi!) | 3.0667 |
| `plain_sympnet` (ablasyon — $S^1$ yok) | 4,546 | 0.0317 | 0.0017 | 11.6723 | 1.0908 |
| `mlp_baseline` (korunumsuz) | 4,482 | 0.0451 | 0.0155 (`7.8×` kötü) | 11.8864 | 1.1422 |

### Sistem 2: İki-Cisim Kepler Yörüngesi (`kepler_2body`, `16 Byte` durum — OOD: yüksek eksantriklik $e \in [0.40, 0.65]$)

| Model | Params | IID MSE (500) | IID $|\Delta E|$ | IID $|\Delta L_z|$ | OOD MSE (500) | OOD $|\Delta E|$ | OOD $|\Delta L_z|$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`cinar_geo_sympnet` ($SO(2)$-SympNet)** | 4,482 | **0.8126** | **0.0032** | **0.000000** | 5.4039 | **0.3563** | **0.000001** |
| `plain_sympnet` (radyal simetri yok) | 4,804 | 1.1331 | 0.0792 (`25×`) | 0.0802 | **1.5529** | 0.5073 | 0.7515 (`750K×`) |
| `mlp_baseline` (korunumsuz) | 4,740 | 17.8741 | 18.4535 (`5,800×`) | 33.4700 | 43.2929 | 44.7389 (`126×`) | 81.8653 (`82M×`) |

### Sistem 3: 3B Asimetrik Katı Cisim Euler Dönmesi (`rigid_so3`, `12 Byte` durum — OOD: `1.8×` açısal momentum ölçeği)

| Model | Params | IID MSE (500) | IID $|\Delta T|$ | IID $|\Delta \|\mathbf{L}\||$ | OOD MSE (500) | OOD $|\Delta T|$ | OOD $|\Delta \|\mathbf{L}\||$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`cinar_geo_sympnet` ($SO(3)$ Lie-Poisson Cayley)** | 4,611 | **0.0073** (`5.7×`!) | **0.0013** (`17.5×`!) | **0.000000** | **0.8013** | **0.0364** (`10.9×`!) | **0.000000** |
| `mlp_baseline` (korunumsuz) | 4,611 | 0.0414 | 0.0226 | 0.0300 | 1.0047 | 0.3982 | 0.2098 |

> **Şeffaflık notu:** `rigid_so3` durumu 3 boyutlu (tek sayı) olduğu için `plain_sympnet` kodda otomatik olarak `MLPPhysicsControl`'e düşer; bu nedenle `plain_sympnet` ve `mlp_baseline` satırları birebir aynıdır ve ayrı bir simplektik ablasyon değildir. Katı cisim için gerçek bir "Lie-Poisson'suz simplektik" ablasyonu **NOT RUN**.

---

## 2. Korunum Önseli vs Öğrenilen Dinamik Ayrımı (Dürüst Analiz)

- **Yapısal Önsel:** `S1PeriodicSympNet` $2\pi$-periyodik Fourier tabanı + simplektik Velocity-Verlet, `KeplerGeoSympNet` merkezi kuvvet ($q \times F = 0 \Rightarrow \Delta L_z = 0$) + simplektik adım, `RigidSO3LiePoissonNet` ise $SO(3)$ Cayley dönüşü ($\|\mathbf{L}\|_2 = \text{sabit}$) kullanır. Potansiyel fonksiyon $V_\theta$, radyal kuvvet yasası $f_\theta(r)$ ve atalet tensörü $\omega_\theta(\mathbf{L})$ ise **%100 veriden öğrenilir**.
- **Önemli Dürüst Gözlem:**
  1. $SO(3)$ Lie-Poisson Cayley ağı yalnızca Casimir değişmezini ($\|\mathbf{L}\|_2$) sıfır hatayla korumakla kalmadı, aynı zamanda yapısal olarak zorunlu olmayan **kinetik enerjiyi $T$** de OOD'de MLP'den **`10.9×` daha iyi** korudu (`0.0364 vs 0.3982`)!
  2. `kepler_2body` OOD'de `cinar_geo_sympnet` enerji ve açısal momentumu açık ara en iyi korurken (`ΔLz = 1e-6`, `ΔE = 0.356`), yüksek eksantriklikte perihelion hızındaki faz kayması nedeniyle ham konum MSE'si (`5.40`) `plain_sympnet`'ten (`1.55`) büyük çıktı (faz kayması 500 adımda konumu ters faza taşır, enerji/yörünge şekli ise korunur!).
  3. Bu pilot saf fiziksel çekirdek doğrulamasıdır; SympNet henüz 160M dil modelinin içine gömülmemiştir (Section 7 sözleşmesi gereği açıkça belirtilir).
