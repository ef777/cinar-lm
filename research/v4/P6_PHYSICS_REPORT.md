# ÇINAR v4 — P6 Fizik Pilot Raporu: Hamiltonyen / Symplectic Dinamik (Doğrusal-Olmayan Sarkaç)

> **Araştırma Sözleşmesi:** `CINAR_V4_RESEARCH_AGENT.md` — Bölüm 8 ve 9  
> **Temel Soru (Bölüm 8):** *Ortogonal $SO(n)$ norm koruması enerji koruması değildir; doğrusal-olmayan fiziksel sistemlerde uzun rollout (`T=1,000`) ve görülmemiş zaman adımı (`dt=2×`) kararlılığı için Hamiltonyen/symplectic genişletme (`CinarSympNet`) ne kadar kazanım sağlar?*  
> **Epistemik Şeffaflık:** Hiçbir öğrenilmiş modelde $\sin(q)$ veya $\cos(q)$ sarkaç potansiyeli gömülü değildir; tüm modeller yalnızca `1`-adımlık (`dt=0.05`) yörünge geçişlerinden sıfırdan eğitilmiştir. Bağımsız referans çözücü **float64** 100-alt-adımlı Velocity-Verlet (`max_drift < 1e-5`, birim testli) kullanır.

---

## 1. Matematiksel Türetme

1. **Teorem P6-1 (Ortogonal Norm Koruması $\neq$ Doğrusal-Olmayan Enerji Koruması):**  
   Doğrusal-olmayan sarkaç Hamiltonyeni $H(q, p) = \frac{p^2}{2 m L^2} + m g L (1 - \cos q)$ sabit enerji eğrileri çember değil oval/separatris olduğundan, saf ortogonal $SO(2)$ dönüşümü ($q^2 + (p/s)^2 = \text{sabit}$) gerçek fiziksel enerjiyi koruyamaz.
2. **Ayrılabilir Hamiltonyen + Tam Symplectic Leapfrog (`CinarSympNet`):**  
   Ayrı sinir ağları $T_\theta(p)$ ve $V_\theta(q)$ öğrenip Störmer–Verlet (Leapfrog) integratörü ile ilerletildiğinde:
   $$\det\!\left(\frac{\partial(q_{t+1}, p_{t+1})}{\partial(q_t, p_t)}\right) \equiv 1{,}000000 \quad \forall\,\Delta t,\, \forall\,T$$
   Liouville faz-uzayı hacim koruması tam sağlanır ve enerji hatası 1.000 adımda patlamadan sınırlı kalır.

---

## 2. Sonuç Tablosu (`3` Bağımsız Tohum `s0, s1, s2` Ort ± SD, `n=128` Yörünge)

Eğitim: Yalnız `1`-adımlık `dt=0.05`, `|q| ≤ 1.8 rad`, `|p| ≤ 2.5`.  
Test: `1,000` adımlık uzun rollout (`dt=0.05`), `2×` görülmemiş zaman adımı (`dt=0.10, T=500`) ve görülmemiş yüksek genlik (`|q| ∈ [1.9, 2.7] rad`).

| Model | Param | `T=1,000` Faz Hatası | **`T=1,000` Enerji Sürüklenmesi `dE`** | `OOD dt=2×` Faz Hatası | **`OOD dt=2×` `dE`** | `OOD Yüksek Genlik` `dE` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`cinar_sympnet` (Symplectic Leapfrog)** | **8,706** | **`0.456 ± 0.007`** | **`0.00624 ± 0.00102`** | **`1.026 ± 0.017`** | **`0.0535 ± 0.0008`** | `26,521` *(uyarı: aşağıda)* |
| `hnn_rk4` (HNN + RK4) | 4,417 | `1.256 ± 0.143` (`2.8×`) | `0.02794 ± 0.00901` (`4.5×`) | `1.241 ± 0.157` | `0.0332 ± 0.0042` | `646` |
| `pure_so2_ortho` (Saf $SO(2)$ Norm) | 322 | `1.982 ± 0.058` | **`1.0460 ± 0.0140`** (`168×`) | `1.972 ± 0.145` | `1.0452 ± 0.0141` | `2.20` *(sınırlı norm)* |
| `mlp_direct` (Doğrudan Artık) | 4,546 | `1.541 ± 0.296` | **`0.7821 ± 0.1921`** (`125×`) | `5.251 ± 0.926` | **`24.60 ± 10.38`** (`460×`) | `12.28` |

---

## 3. Hata Analizi ve Dürüst Sınırlamalar

- **Temel Başarı:** `cinar_sympnet`, 3/3 tohumda `T=1,000` adımda `MLP`'den **`125×`**, saf `SO(2)`'den **`168×`**, `HNN-RK4`'ten **`4.5×`** daha düşük enerji sürüklenmesi ve **`2.8×`** daha düşük faz hatası sağlamış; görülmemiş `dt=2×` zaman adımında `MLP` `dE=24.6` ile patlarken `0.053` kararlılığını korumuştur.
- **Dürüst Sınırlama (`OOD_HiAmp` `|q| ∈ [1.9, 2.7]`):** Ham skaler `q` girdili `V_net(q)` ağı, açının $S^1$ üzerinde $2\pi$-periyodik olduğunu bilmediğinden eğitim aralığı dışındaki (`|q| > 1.8`) yüksek genliklerde türevi kontrolsüz ekstrapole ederek patlamıştır (`dE ≈ 26,500`). Gerçek çok-genlikli sarkaç/iki-cisim genellemesi için faz uzayı topolojisine ($S^1$ periyodikliği veya merkezî kuvvet $r^{-1}$ invaryantı) uygun girdi/çekirdek tasarımı gereklidir.
- **Kapsam Notu (Bölüm 8):** İki-cisim (Kepler), sembolik denklem keşfi ve 150M dil modeli entegrasyonu bu aşamada `NOT RUN` olarak işaretlenmiştir; P1–P6 çekirdek kanıtları tamamlandıktan sonra ayrı fazda ele alınacaktır.
