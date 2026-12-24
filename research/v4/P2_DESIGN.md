# ÇINAR v4 — P2 Tasarım Belgesi: Sürekli Geometrik Muhakeme (`SO(2) → SO(3) → SE(3)`)

> **Araştırma Sözleşmesi Referansı:** `CINAR_V4_RESEARCH_AGENT.md` — Bölüm 4  
> **Soru:** Model sonlu permütasyon sınıfları ($S_n$) veya sonlu dönüşüm monoidleri ($T_n$) yerine **sürekli Lie gruplarını** ($SO(2), SO(3), SE(3)$) sıfırdan öğrenip görülmemiş uzunluklara ($16 \to 4{,}096$), görülmemiş açılara ($|\theta| \in [\pi/2, \pi]$), görülmemiş eksenlere ve ters/komütatif-olmayan zincirlere genelleyebilir mi?

---

## 1. Epistemik Hijyen — Analitik Önbilgi vs. Öğrenilmiş Dönüşüm Ayrımı

Bölüm 4'ün temel bilimsel uyarısı:
> *"Rodrigues/quaternion formülünü doğrudan modele gömmek öğrenme iddiasını değiştirir; analitik yapı verilmiş ve öğrenilmiş dönüşüm deneylerini ayır."*

Bu nedenle P2 deneylerinde üç sınıfı **kesin biçimde** ayırıyoruz:

| Sınıf | Mimari | İçinde Rodrigues / Hamilton var mı? | Bilimsel rolü |
| :--- | :--- | :---: | :--- |
| **A. Öğrenilmiş Çekirdekler** | `cinar_lie_exp` (MLP → $\mathfrak{so}(m)$ → $\exp$) | **HAYIR** | Ham $(u_t,\theta_t)$ veya $q_t$'den Lie cebiri üretecini sıfırdan öğrenir. |
| **A. Öğrenilmiş Çekirdekler** | `cinar_lie_bilinear` (Lineer+Kuadratik+MLP → $\mathfrak{so}(m)$ → $\exp$) | **HAYIR** | Genel 2. derece polinom özellikleriyle görülmemiş açı ($|\theta|>\pi/2$) ekstrapolasyonunu test eder. |
| **A. Öğrenilmiş Çekirdekler** | `cinar_lie_cayley` (MLP → $\mathfrak{so}(m)$ → Cayley) | **HAYIR** | Mevcut ÇINAR Cayley haritasının $\theta \to \pi$ tekilliğini (`unseen_angle_ood`) ablasyonla gösterir. |
| **A. Öğrenilmiş Çekirdekler** | `cinar_hp` (Değiştirilmemiş ÇINAR `HP-SO(m)`, 2 yansıma) | **HAYIR** | Cartan–Dieudonné teoremi: 2 Householder yansıması tüm $SO(3)$'ü ($\theta=\pi$ dahil!) kapsar. |
| **A. Öğrenilmiş SE(3)** | `cinar_se3` ($SO(m) \ltimes \mathbb{R}^m$ homojen paralel tarama) | **HAYIR** | Dönme norm korumasını bozmadan sınırsız ötelemeyi $(m+1)\times(m+1)$ yarı-direkt çarpımda öğrenir. |
| **B. Analitik Üst Referans** | `analytic_rodrigues` (Rodrigues + FP32/FP64 tarama) | **EVET (açık önbilgi)** | Öğrenme hatasını saf FP32 uzun-zincir sayısal sürüklenmesinden ayırır. |
| **C. Eşit Bütçeli Bazlar** | `deltaproduct`, `gru`, `transformer`, `pure_so4` | **HAYIR** | Eşit parametre ve eğitim bütçesiyle adil karşılaştırma + $SO(4)$ öteleme tıkanması kanıtı. |

---

## 2. Matematiksel Türetmeler

### Teorem P2-1 — Bilineer Eşdeğişken Okuma ile Keyfi Eşlenik Tabanın Keşfi
Öğrenilmiş bir çekirdek $S_L^{(h)} \in SO(m)$, gerçek birleşik dönüşümün keyfi bir dik eşlenik temsilini öğrenebilir: $S_L = Q R_{\text{true}} Q^\top$ ($Q \in O(m)$ bilinmiyor). Sabit bir MLP başlığı rastgele başlangıç yönelimi $R_0 \in SO(3)$ üzerinde OOD genelleme yapmakta zorlanırken, öğrenilebilir taban matrisleriyle bilineer okuma:
$$\hat{R}_L = \sum_{h=1}^{H} W_h^{\text{out}} \, S_L^{(h)} \, W_h^{\text{in}} \, R_0$$
$W^{\text{out}} = Q^\top$, $W^{\text{in}} = Q$ çözümünü otomatik keşfederek **eğitimde hiç görülmemiş herhangi bir başlangıç yönelimi $R_0$** ve **taze test vektörü $v_{\text{probe}}$** üzerinde tam eşdeğişken ($SO(3)$-equivariant) kompozisyon sağlar. (Saf `mlp` okuma ablasyonu ile karşılaştırılacaktır.)

### Teorem P2-2 — Cayley Tekilliği vs. Üstel Harita & 2-Yansımalı Householder
Cayley dönüşümü $C(\Omega) = (I + \Omega/2)^{-1}(I - \Omega/2)$ özdeğeri $-1$ olan ($\theta = \pi$) dönüşümlerde $\|\Omega\| \to \infty$ tekilliğine sahiptir. Buna karşılık hem $\exp(\Omega)$ hem de Cartan–Dieudonné gereği $k=2$ Householder çarpımı $H(u_1) H(u_2)$ tüm $SO(3)$'ü sınırlı parametrelerle tekilliksiz kapsar.

### Teorem P2-3 — Sürekli Geodesic Contrastive Loss (Sürekli ProtoCE)
Sürekli uzayda sonlu prototip sınıfı olmadığından, eşdeğer zincirleri yaklaştıran ve temsil çöküşünü engelleyen **metrik-izometri (chordal geodesic) kaybı**:
$$\mathcal{L}_{\text{geo}} = \frac{1}{B(B-1)} \sum_{i \neq j} \left(\frac{1}{4mH}\sum_{h=1}^H \|S_i^{(h)} - S_j^{(h)}\|_F^2 - \frac{1}{8}\|R_i^{\text{true}} - R_j^{\text{true}}\|_F^2\right)^2$$
Aynı net dönüşüme ulaşan farklı zincirler ($R_i^{\text{true}} = R_j^{\text{true}}$) için iç durumları sıfır mesafeye çekerken, farklı dönüşümleri gerçek jeodezik mesafeleriyle orantılı ayrıştırır; ayrıca $\mathrm{Var}(S)$ sürekli izlenir.

### Teorem P2-4 — $SE(3)$'te $SO(n)$ Norm Engeli ve Yarı-Direkt Çarpım $SO(m) \ltimes \mathbb{R}^m$
Herhangi bir $Q \in SO(n)$ matrisi $\|Q\|_F = \sqrt{n}$ sabit normuna sahip olduğundan, uzunlukla $O(\sqrt{L})$ veya $O(L)$ büyüyen sınırsız öteleme $p_t \in \mathbb{R}^3$'ü doğrudan taşıyamaz. Buna karşılık homojen temsil:
$$M_t = \begin{pmatrix} G_t & b_t \\ 0^\top & 1 \end{pmatrix}, \qquad M_2 M_1 = \begin{pmatrix} G_2 G_1 & G_2 b_1 + b_2 \\ 0^\top & 1 \end{pmatrix}$$
hem dönmede tam ortogonaliteyi ($\|G_t\|_2 = 1$) hem ötelemede sınırsız ölçeklemeyi korur ve **birebir aynı $O(\log_2 T)$ paralel tarama** ile çalışır.

---

## 3. Deney Planı ve Başarı Kapısı (Önceden Sabitlenmiş)

1. **`SO(2)` Hızlı Pilot:** $1..16 \to 256 / 1{,}024$ adım açı toplamı, 30 sn doğrulama.
2. **`SO(3)` Ana Deney (`L=1..16` eğitim → `16, 64, 256, 1024, 4096` OOD, `n=512`, `3` seed):**
   - `cinar_lie_exp` vs `cinar_lie_bilinear` vs `cinar_lie_cayley` vs `cinar_hp` vs `deltaproduct` vs `gru` vs `transformer` vs `analytic_rodrigues` (FP32/FP64 sürüklenme üst sınırı).
   - Ablasyonlar: (i) `bilinear` vs `mlp` okuma, (ii) `geo_w=0` vs `geo_w=0.5` sürekli ProtoCE, (iii) `axis_angle` vs `quat` vs `quat_even` (double-cover $q \sim -q$ işareti çevirme testi!), (iv) `train_pos_z` ile `unseen_axis_ood` ($z<0$ yarımküre) testi.
3. **`SE(3)` 3B Katı Cisim Hareketi (`16..1024` adım, `n=512`):**
   - `cinar_se3` vs `pure_so4` (norm engeli kanıtı) vs `gru` — dönme ve öteleme hataları ayrı raporlanır.
4. **Başarı Kapısı (Bölüm 4):** `SO(3)` 256 adımda medyan dönme hatası $\le 1.0^\circ$, p95 $\le 5.0^\circ$; 1.024 ve 4.096 adım hata eğrileri; eşit bütçeli bazlara karşı tekrarlanabilir üstünlük.
