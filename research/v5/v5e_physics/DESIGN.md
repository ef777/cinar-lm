# ÇINAR V5-E — Fiziksel ve Korunumlu Dinamik Muhakeme (DESIGN.md)

**Tarih:** 2026-12-24  
**Dal:** `research/v5`  
**Konum:** `research/v5/v5e_physics/`  
**Donanım:** Intel Arc A770 16 GB XPU (`xpu`)

---

## 1. V4 Sarkaç Pilotunun Ötesi: $S^1$-Periyodik SympNet + İki-Cisim Kepler + Katı Cisim $SO(3)$

V4 P6 pilotunda standart `SympNet` küçük genlikli sarkaçta enerji koruyarak MLP'yi `18×` geçmişti; ancak iki kritik sınır açık kalmıştı:
1. **$S^1$ Açısal Periyodiklik & Yüksek Genlik OOD:** Lineer $q \in \mathbb{R}$ kullanan standart SympNet, $|q| > \pi$ dönen (rotational) yüksek genlikli sarkaçta $2\pi$ periyodikliğini bilmediği için sapar!
2. **Çok-Serbestlik-Dereceli & Korunum Yasaları:** Enerji ($E$), çizgisel momentum ($P$) ve açısal momentum ($L_z = x p_y - y p_x$) korunumu gerektiren **İki-Cisim Kepler Yörüngesi** (4B faz uzayı $(x, y, p_x, p_y)$) ile **3B Katı Cisim Euler Dönmesi** ($SO(3)$ üzerinde $I \dot{\omega} = (I\omega) \times \omega$, $\|\mathbf{L}\|_2$ ve dönme enerjisi $T = \frac{1}{2}\omega^\top I \omega$ korunumu!).

## 2. Mimari Çözümler (Korunum Önseli vs Öğrenilen Dinamik Ayrımı!)

Her sistemde **3 kontrollü model** eşit parametre ve eğitim bütçesiyle kıyaslanır:
1. **`cinar_geo_sympnet` ($S^1$-Periodic / Separable Symplectic Integrator):**
   - **Sarkaç ($S^1 \times \mathbb{R}$):** $p \leftarrow p - \Delta t \nabla_q V_\theta(\sin q, \cos q)$, $q \leftarrow q + \Delta t \nabla_p T_\theta(p)$ (tam $S^1$ periyodikliği + tam simplektik hacim korunumu $\det J = 1$!).
   - **İki-Cisim Kepler ($\mathbb{R}^4$):** Radyal-simetrik potansiyel önseli olmayan genel öğrenilmiş $V_\theta(q_x, q_y)$ + simplektik Störmer-Verlet katmanı (hem $E$ hem $L_z$ sapması bağımsız float64 RK4/Verlet oracle'ına karşı `T=500` adıma kadar ölçülür!).
   - **3B Katı Cisim ($SO(3) \times \mathbb{R}^3$):** Öğrenilmiş $SO(3)$ Lie-Poisson / Cayley-Euler adımı + açısal hız evrimi ($\|\mathbf{L}\|_2$ ve $T$ korunumu + 500 adım uzun-ufuk yörünge hatası!).
2. **`plain_sympnet` (Ablasyon — Periyodiklik Önseli YOK):** V4 tarzı düz $(q, p)$ SympNet (korunum önseli ile $S^1$ geometrik önselinin katkısını ayırır!).
3. **`mlp_baseline` (Korunumsuz Kontrol):** Eşit parametreli rezidüel MLP dinamiği.

## 3. Bağımsız Float64 Doğrulama ve Metrikler
- Tüm referans yörüngeler bağımsız `float64` yüksek-hassasiyetli (RK4 / alt-adımlı Velocity-Verlet, $\delta t = 10^{-3}$) fizik integratörüyle üretilir (yalnız veri & eval!).
- Eğitim: Yalnız kısa 1-adım/4-adım kesitler + **düşük enerji/genlik** aralığı.
- OOD Test: **Yüksek genlik / dönen sarkaç** ($E > E_{\text{sep}}$), **yüksek eksantriklikli Kepler yörüngeleri** ($e \in [0.4, 0.7]$), ve **500 adım uzun-ufuk** rollout!
- Raporlanan metrikler: Yörünge MSE, Maksimum/Ortalama Enerji Sapması $|\Delta E|$, Açısal Momentum Sapması $|\Delta L|$, Faz Hatası, $S^1$ Açı Sarma Hatası.
