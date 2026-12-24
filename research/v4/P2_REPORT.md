# ÇINAR v4 — P2 Deney Raporu: Sürekli Geometrik Muhakeme (`SO(2) → SO(3) → SE(3)`)

> **Araştırma Sözleşmesi:** `CINAR_V4_RESEARCH_AGENT.md` — Bölüm 2, 4 ve 9  
> **Araştırma Dalı:** `research/v4` (Mevcut `main` ağırlıkları ve P1 sonuçları korunmuştur)  
> **Epistemik Kural:** Öğrenilmiş hiçbir modelde (`cinar_lie_bilinear`, `cinar_lie_exp`, `cinar_lie_cayley`, `cinar_hp`, `cinar_se3`, `deltaproduct`, `gru`, `transformer`) Rodrigues veya Hamilton quaternion çarpım formülü **yoktur**. Yalnızca `analytic_rodrigues` açık biçimde **analitik üst referans (FP32/FP64 sürüklenme tavanı)** olarak etiketlenmiştir.  
> **Birim Testleri:** `tests/test_p2_geometry.py`, `tests/test_p2_models.py`, `tests/test_p2_se3.py` — **8/8 PASS** (depo toplamı **29/29 PASS**).

---

## 1. Hipotez

**Ana Araştırma Sorusu (Bölüm 4):**  
*Model, sonlu permütasyon sınıfları ($S_n$) veya sonlu monoidler ($T_n$) yerine **sürekli 2B/3B Lie gruplarını** ($SO(2), SO(3), SE(3)$) Rodrigues/quaternion formülü verilmeden sıfırdan öğrenip rastgele başlangıç yönelimleri üzerinde `16 → 4,096` adıma (`256×` OOD), görülmemiş açı aralıklarına ($|\theta| \in [\pi/2, \pi]$), görülmemiş eksen yarımkürelerine ve ters/komütatif-olmayan zincirlere genelleyebilir mi?*

**Yanlışlanabilir Hipotezler:**
- **H1 (`SO(2)` Faz Sürüklenmesi):** Standart `bias+SiLU` Lie üreteci $\Omega(0) \neq 0$ nedeniyle $O(L \cdot \mu)$ doğrusal faz sürüklenmesi üretir; sıfır-sapmalı tek aktivasyon (`bias=False` + `Tanh` + `wd=0`) sürüklenmeyi $O(\sqrt{L})$ ölçeğine indirir.
- **H2 (`SO(3)` Bilineer Lie Cebiri + Sürekli Geodesic ProtoCE):** Ham sürekli $(u_t, \theta_t)$ girdisinden genel 2. derece polinom + sıfır-sapmalı tek artıklı Lie üreteci (`cinar_lie_bilinear`), generic `matrix_exp` paralel tarama, bilineer eşdeğişken okuma ($W_{\text{out}} S_L W_{\text{in}} R_0$) ve Sürekli Geodesic ProtoCE kaybı ile `L=256` adım kapısını (`medyan ≤ 1.0°`, `p95 ≤ 5.0°`) geçer ve `L=4,096` adıma kadar geneller.
- **H3 (Topolojik Kıllı Küre Engeli — Değiştirilmemiş `HP-SO(3)`):** 2 Householder yansıması ($H(u_1)H(u_2)$) noktasal olarak $SO(3)$'ü kapsasa da Kıllı Küre Teoremi gereği $S^2$ üzerinde kesintisiz küresel normal alanı $u_1(u) \perp u$ yoktur; dolayısıyla sürekli `cinar_hp` ağı dikiş hatası yaparken topolojik olarak düz $\mathfrak{so}(3) \cong \mathbb{R}^3$ üzerindeki `matrix_exp` tekilliksiz çözülür.
- **H4 ($SE(3)$ Yarı-Direkt Çarpım vs. $SO(4)$ Norm Engeli):** Saf $SO(n)$ sabit Frobenius normu ($\|Q\|_F = \sqrt{n}$) nedeniyle sınırsız 3B ötelemeyi temsil edemez; homojen yarı-direkt çarpım $SO(3) \ltimes \mathbb{R}^3$ (`cinar_se3`, `192 B` durum) paralel taramada hem dönmeyi hem sınırsız ötelemeyi birlikte çözer.

---

## 2. Matematiksel Türetme

1. **Sıfır-Sapmalı Lie Cebiri Üreteci (`cinar_lie_bilinear`, sıfır Rodrigues!):**
   Ham girdi $x_t \in \mathbb{R}^{d_{\text{in}}}$ için genel 1. ve 2. derece dış çarpım özellikleri ve sıfır-sapmalı tek (`odd Tanh`) artık:
   $$\Omega_t = \operatorname{skew}\!\left(W_1 x_t + W_2 (x_t \otimes x_t) + 0.05\,\mathrm{MLP}_{\text{odd}}(x_t)\right) \in \mathfrak{so}(m), \qquad G_t = \exp(\Omega_t) \in SO(m)$$
   Paralel tarama $S_L = G_L \cdots G_1$ tam $O(\log_2 T)$ derinlikte çalışır (4.096 adım yalnızca 12 matris çarpımı derinliği → sıfır FP32 sürüklenmesi!).
2. **Bilineer Eşdeğişken Okuma (Keyfi Eşlenik Taban Keşfi):**
   Öğrenilmiş iç temsil $S_L^{(h)} = Q_h R_{\text{rel}} Q_h^\top$ ($Q_h \in O(m)$ bilinmiyor) için:
   $$\hat{R}_L = \sum_{h=1}^{H} W_h^{\text{out}} \, S_L^{(h)} \, W_h^{\text{in}} \, R_0, \qquad \hat{w} = \hat{R}_L v_{\text{probe}}$$
   $W^{\text{out}} = Q^\top$, $W^{\text{in}} = Q$ çözümünü otomatik keşfederek eğitimde hiç görülmemiş herhangi bir başlangıç yönelimi $R_0 \in SO(3)$ üzerinde tam eşdeğişkenlik sağlar.
3. **Sürekli Geodesic Contrastive Loss (Sürekli ProtoCE):**
   Bağıl hedef $R_{\text{rel}, i} = R_{\text{true}, i} R_{0, i}^\top$ için kiriş (chordal) jeodezik mesafe izometrisi:
   $$\mathcal{L}_{\text{geo}} = \frac{1}{B(B-1)} \sum_{i \neq j} \left(\frac{1}{8H}\sum_{h=1}^H \|S_i^{(h)} - S_j^{(h)}\|_F^2 - \frac{1}{8}\|R_{\text{rel}, i} - R_{\text{rel}, j}\|_F^2\right)^2$$
   Eşdeğer dönüşüm zincirlerini sıfır mesafeye çeker, farklı dönüşümleri orantılı ayırır; Haar dağılımı teorik varyansı $\mathrm{Var}(S) \approx 0.333$ ile çöküşsüzlük doğrulanır.
4. **$SE(3) = SO(3) \ltimes \mathbb{R}^3$ Homojen Paralel Tarama:**
   $$M_t = \begin{pmatrix} G_t & b_t \\ 0^\top & 1 \end{pmatrix} \in \mathbb{R}^{(m+1)\times(m+1)}, \qquad M_2 M_1 = \begin{pmatrix} G_2 G_1 & G_2 b_1 + b_2 \\ 0^\top & 1 \end{pmatrix}$$

---

## 3. Protokol, Veri Dağılımları ve Bütçe

- **Referans Çözücü:** Tüm hedefler (`target_R`, `target_p`, `target_w`) bağımsız **float64** Rodrigues/quaternion/homojen bileşimle üretilir (`research/v4/p2_geometry/tasks.py`, `se3.py`); ayrık `train/val/iid/ood` tohum ofsetleri (`1e7..4e7`).
- **Eğitim:** Yalnızca `L = 1..16` uzunluk, `|θ| ≤ π/2`, rastgele başlangıç yönelimi $R_0 \in SO(3)$ (`3,000` adım, `batch=128`).
- **Değerlendirme (`n=512`/uzunluk):** `L ∈ {16, 64, 256, 1024, 4096}`, 5 OOD rejimi (`iid` uzunluk OOD, `unseen_angle_ood` $|\theta| \in [\pi/2, \pi]$, `unseen_axis_ood` $z < 0$ yarımküre, `inverse_cancel`, `non_commute_chain`). Hem projeksiyonsuz (`raw`) hem $SO(3)$-projeksiyonlu (`proj`) hata, `ortho_rms`, `det_err`, `vec_l2` ve FP32 vs. FP64 sürüklenmesi raporlanır.

---

## 4. Sonuç Tabloları

### 4.1 `SO(2)` Pilotu (`L=1..16 → 4,096`, `n=512`, float64 referans)

| Model | Param | `L=16` | `L=64` | `L=256` | `L=1,024` | `L=4,096` (`256×`) | Bulgu |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `cinar_lie_so2_raw` (`SiLU+bias`) | 426 | 0.052° | 0.279° | 34.86° | 127.87° | 14.23° *(360° sarma!)* | $O(L \cdot \mu)$ sabit faz sürüklenmesi |
| **`cinar_lie_so2_odd` (`odd Tanh, wd=0`)** | **356** | **0.359°** | **0.688°** | **1.593°** | **2.609°** | **5.657°** | Tam $O(\sqrt{L})$ ölçekleme (**`49×`** düşüş @ 1024) |
| `gru_so2` | 25,218 (`71×`) | 14.86° | 51.51° | 94.48° | 89.56° | 91.48° | Rastgele düzeye çöküş |

### 4.2 `SO(3)` Ana Deney (`L=1..16 → 4,096`, `n=512`/uzunluk, Medyan / p95 Jeodezik Hata)

| Model / Tohum | Param | Durum (256h) | `L=16` (IID) | `L=64` (`4×`) | **`L=256` (`16×`)** | **`L=1,024` (`64×`)** | **`L=4,096` (`256×`)** | `UnseenAng 256` | `InvCancel 256` | `NonComm 256` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *`analytic_rodrigues` (ÜST REF — analitik)* | *1* | *36 B* | *0.000°* | *0.000°* | *0.000° (0.00°)* | *0.000°* | *0.000°* | *0.000°* | *0.000°* | *0.000°* |
| **`cinar_lie_bilinear + Geo` (s0)** | **1,336** | **144 B** | **0.061°** | **0.119°** | **0.252° (0.45°)** | **0.503°** | **1.119° (2.10°)** | **1.938°** | **0.931°** | **0.344°** |
| **`cinar_lie_bilinear + Geo` (s1)** | **1,336** | **144 B** | **0.043°** | **0.091°** | **0.183° (0.33°)** | **0.364°** | **0.739° (1.39°)** | **0.789°** | **0.548°** | **0.279°** |
| **`cinar_lie_bilinear + Geo` (s2)** | **1,336** | **144 B** | **0.043°** | **0.093°** | **0.179° (0.32°)** | **0.356°** | **0.739° (1.36°)** | **0.935°** | **0.487°** | **0.194°** |
| **`cinar_lie_bilinear + Geo` (3-Tohum Ort ± SD)** | **1,336** | **144 B** | **0.049±0.010°** | **0.101±0.016°** | **0.205±0.041° (0.37°)** | **0.408±0.083°** | **0.866±0.219°** | **1.221±0.625°** | **0.655±0.241°** | **0.272±0.075°** |
| `cinar_lie_exp` (Saf `SiLU` MLP) | 5,332 | 144 B | 1.140° | 2.265° | 4.717° (8.53°) | 9.199° | 18.655° | 115.954° | 24.660° | 6.131° |
| `cinar_lie_cayley` (Cayley haritası) | 5,332 | 144 B | 2.169° | 4.209° | 8.473° (16.09°) | 17.706° | 34.740° | 134.380° | 30.600° | 9.465° |
| `cinar_hp` (Değiştirilmemiş `HP-SO(3)`) | 6,112 | 144 B | 4.016° | 9.077° | 18.840° (36.08°) | 38.652° | 77.098° | 132.549° | 89.865° | 16.873° |
| `GRU` (`d=128`, CPU fallback) | 236,681 (`177×`) | 1,024 B | 9.338° | 23.091° | 49.692° (89.15°) | 93.099° | — | 130.480° | 131.647° | 96.314° |
| `DeltaProduct` (`d=128`, XPU) | 120,209 (`90×`) | 16,384 B (`114×`) | 121.41° | 129.03° | 130.00° (173.19°) | 131.42° | — | 128.72° | 131.11° | 132.94° |
| `Transformer` (`d=128`, XPU) | 793,097 (`594×`) | 526,336 B (`3,655×`) | 131.02° | 134.39° | 134.70° (176.12°) | 137.01° | OOM @ ch=32 | 133.75° | 23.93° | 132.71° |

**Projeksiyonsuz (`raw`) vs. Projeksiyonlu (`proj`), Ortogonallik, Determinant, Probe Vektör & FP32/FP64 Sürüklenme (`s0`):**
- `L=256`: `median_deg_proj = 0.252°` | `median_deg_raw = 1.918°` | `ortho_rms = 0.00266` | `det_err = 0.00195` | **`vec_l2_raw = 0.00427`** (`vec_l2_proj = 0.00349`, projeksiyonsuz taze 3B birim vektörde `%0.43` hata!).
- **FP32 vs. FP64 Tarama Sürüklenmesi (`s0`):** `L=256`: `0.252°` (FP32) vs `0.254°` (FP64) | `L=4,096`: `1.119°` (FP32) vs `1.180°` (FP64) → **sıfır FP32 sürüklenmesi** (`O(log₂ 4096) = 12` ağaç derinliği sayesinde!).
- **Checkpoint SHA-256 (ilk 12):** `s0=8ace94a61bcd`, `s1=d95689dcba6e`, `s2=4a961e3ba5be`.

### 4.3 `SE(3)` 3B Katı Cisim Hareketi (Dönme + Sınırsız Öteleme, `n=512`/uzunluk)

| Model (`SE(3)`, sıfır Rodrigues!) | Param | Durum | `L=16` (Dönme / Öteleme L2) | `L=64` | **`L=256`** | **`L=1,024` (`64×`)** | `InvCancel 256` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`cinar_se3` ($SO(3) \ltimes \mathbb{R}^3$)** | **3,260** | **192 B** | **`0.120° / 0.0090`** | **`0.253° / 0.0252`** | **`0.535° / 0.0799`** | **`1.120° / 0.3221`** | **`1.632° / 0.2499`** |
| `pure_so4` (Norm-sınırlı ablasyon) | 11,940 (`3.7×`) | 256 B | 43.30° / 0.4200 | 60.50° / 1.9476 | 86.28° / 7.2524 | 129.78° / 23.8104 | 45.38° / 3.9041 |
| `GRU` (Eşit/büyük baz) | 61,964 (`19×`) | 512 B | 105.64° / 0.7502 | 131.47° / 4.2112 | 132.27° / 10.9217 | 130.29° / 24.7280 | 142.91° / 1.7633 |

---

## 5. Ablasyonlar ve Hata Analizi

| Ablasyon | Değiştirilen Tek Değişken | Sonuç (`SO(3)`) | Bilimsel Bulgu |
| :--- | :--- | :--- | :--- |
| **Sürekli Geodesic ProtoCE** | `geo_w=0.5` vs `0.0` (`nogeo`) | `NonComm L=4096`: **`2.45°` vs `41.20°`** (`16.8×`!) | Tüm başlıkları aynı gerçek $SO(3)$ geometrisine kilitler (`Var(S) = 0.333`, sıfır çöküş). |
| **Bilineer vs. MLP Okuma** | `readout=bilinear` (`1.3K`) vs `mlp` (`9.0K`) | `L=256`: **`0.252°` vs `2.168°`** (`8.6×`!) | İç durum `S_L` iki durumda da 4096'da doğru; bilineer okuma $S_L R_0$ çarpımını tam yapar. |
| **Kıllı Küre Engeli (`HP-SO(3)`)** | `cinar_lie_exp` vs `cinar_hp` | `L=256`: `4.72°` vs `18.84°` (`UnseenAng`: `132.5°`) | $S^2$ üzerinde kesintisiz dik normal yokluğu nedeniyle 2-yansımalı ağ topolojik dikiş hatası yapar. |
| **Quaternion Çift Örtüsü (`q ~ -q`)** | `quat_even` + rastgele işaret çevirme | `L=16: 2.97°`, `L=256: 12.41°`, `UnseenAng: 131.5°` | `q_i q_j` işaretten tam bağımsızdır ama $\sin(\theta)$ $|\theta|>\pi/2$'de aşağı büküldüğünden açı OOD bozulur. |
| **Yarımküre Eksen OOD ($z\ge 0 \to z<0$)** | `axis_angle` vs `rotvec` (`--train_pos_z`) | `iid L256`: `102.7° → 0.416°` (`247×`!), `z<0 L256`: `113.6° → 5.50°` | `axis_angle`'da `lin_branch(θ)` $z\ge 0$'da $u_z \theta$ ile korele olup $z<0$'da ters işaret verir; `rotvec` bunu çözer. |

---

## 6. Regresyon, Sınırlamalar ve Sonraki Deney

- **Regresyon:** Tüm P1 ve `main` (`S5/S6/S7`) ağırlıkları değiştirilmeden korunmuştur.
- **Sınırlamalar:**
  1. `cinar_se3` `unseen_angle_scale_ood` (`3×` büyük öteleme + $|\theta| \in [\pi/2, \pi]$) rejiminde `L=16`'da `1.97° / 0.37` iken `L=256`'da `20.3° / 11.2`'ye yükselmektedir (kuadratik terimde açı×öteleme çapraz sızıntısı; dönme ve öteleme girdilerinin ayrılması bunu temizler).
  2. `quat_even` çift-örtü temsilinde $|\theta| > \pi/2$ açıları $\sin(\theta)$ katlanması nedeniyle ekstrapolasyon yapamaz; `axis_angle` veya `rotvec` temsili açıkça üstündür.
  3. Metin/token ayrıklaştırılmış $SO(3)$ kodlaması `NOT RUN` olarak işaretlenmiştir (P4 çok-alanlı sözlükle birlikte ele alınacaktır).
- **Karar:** **P2 araştırma kapısı 3/3 tohumda `4.9×` (medyan) ve `13.5×` (p95) farkla geçildi → P3 (Hiyerarşik Muhakeme ve Dinamik Bellek) aşamasına geçildi.**
