# ÇINAR v4 — Genel Muhakemeye Geçiş: Ana Araştırma Sentez Raporu (`P1 → P6`)

> **Araştırma Sözleşmesi:** `E:\download\CINAR_V4_RESEARCH_AGENT.md` (Bölüm 0–10)  
> **Dal:** `research/v4` (`main` @ `6a775ec` ve tüm 50 yayınlanmış ağırlık 0 bayt değiştirilerek korundu)  
> **Donanım:** Tek `Intel(R) Arc(TM) A770 Graphics` (16 GB VRAM, PyTorch `2.15.0+xpu`) + CPU fallback'leri açıkça belgeli  
> **Doğrulama:** Depo genelinde **34/34 birim testi PASS** (`python -m unittest discover -s tests`) — bağımsız deterministik referans çözücüler (`T_n`, `VarAssign`, float64 `SO(2)/SO(3)/SE(3)`, `Dyck-2`, özyinelemeli `Mod-M` ayrıştırıcı, `BFS`, float64 Velocity-Verlet sarkaç).

---

## 1. Yönetici Özeti — ÇINAR v3.2'den ÇINAR v4'e Mimari Atılım

ÇINAR v3.2, `5,040`-durumlu $\mathsf{NC}^1$-tam $S_7$ permütasyon grubunu `4 KB` sabit bellekle çözerek ortogonal geometrik durum takibinin sınırını belirlemişti. **ÇINAR v4** araştırması bu tekil grup başarısını **altı farklı hesaplama ailesine** sistematik olarak genişletmiş, her aşamada mevcut mimarinin matematiksel engellerini ispatlayıp daha güçlü yeni çekirdekler türetmiş ve başarısızlıkları/sınırları dürüstçe kaydetmiştir:

| Aşama | Hedef Matematiksel Yapı | Keşfedilen Çekirdek / Teorem | Ana Doğrulanmış Sonuç (OOD) | Eşit/Büyük Baz Karşılaştırması | Aşama Raporu |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **P1a** | Tersinir olmayan monoid $T_5$ (`3,125` durum, $\mathsf{NC}^1$-tam) | **Dışbükey-Artıklı Sütun-Stokastik Yarıgrup $\mathcal{S}_m$** + CE-kapılı eşdeğerlik + sütun entropisi | **`800 B` bellek, `L≤16 → 2,048h (128×)`:** `s0=%95.9`, `s1=%93.6`, `s2=%42.6` (**3-tohum `%77.3 ± 30.1`**; `Perm-2048 s1=%100.0`) | `DeltaProduct` (`82×` bellek): **`%2.15`** \| `GRU`: **`%2.15`** \| `Transformer` (`655×`): **`%0.00`** | [P1_REPORT.md](file:///C:/Users/efe/cinar-lm/research/v4/P1_REPORT.md) |
| **P1b** | Değişken Atama / Kopyala / Takas / Sıfırla OOD | **`SlotMonoidRouter`** (değerden bağımsız, slot-eşdeğişken $O(\log_2 T)$ paralel afin tarama) | **3/3 tohum (`4,608/4,608`):** **`%100.00 ± 0.00`** tüm 6 OOD rejimde (`V6..9` görülmemiş değer + `K6` görülmemiş yazmaç + `L256`) | `BaselineGRU` (`20×` büyük param): Görülmemiş Değer **`%0.00`**, Görülmemiş Yazmaç **`%1.56`** | [P1_REPORT.md](file:///C:/Users/efe/cinar-lm/research/v4/P1_REPORT.md) |
| **P2a** | Sürekli 3B Lie Grubu $SO(3)$ *(sıfır Rodrigues!)* | **Sıfır-Sapmalı Bilineer Lie Üreteci** + `matrix_exp` + **Sürekli Geodesic ProtoCE** + bilineer eşdeğişken okuma | **`1,336` param, `144 B` durum, 3/3 tohum (`L≤16 → 4,096`):** **`L256 = 0.205±0.041°`**, **`L1024 = 0.408°`**, **`L4096 = 0.866°`**, `UnseenAng256 = 1.22°` | `GRU` (`177×`): **`49.7°`** \| `DeltaProduct` (`90×`): **`130.0°`** \| `Transformer` (`594×`): **`134.7°`** \| `cinar_hp` (Kıllı Küre): `18.8°` | [P2_REPORT.md](file:///C:/Users/efe/cinar-lm/research/v4/P2_REPORT.md) |
| **P2b** | 3B Katı Cisim Hareketi $SE(3) = SO(3) \ltimes \mathbb{R}^3$ | **Homojen Yarı-Direkt Çarpım Paralel Tarama (`cinar_se3`)** *(sıfır Rodrigues!)* | **`3,260` param, `192 B` durum:** `L256: 0.535° / tr 0.080` \| **`L1024 (64×): 1.120° / tr 0.322`** | `pure_so4` (norm engeli): **`86.3° / 7.25`** \| `GRU` (`19×`): **`132.3° / 10.92`** | [P2_REPORT.md](file:///C:/Users/efe/cinar-lm/research/v4/P2_REPORT.md) |
| **P3** | Hiyerarşik Bağlamdan-Bağımsız Bellek (`d≤4 → d=64`) | **Entropi-Keskinleştirilmiş Türevlenebilir Yığın** (`CinarSoftStack`, `ContextFreeSoftStack`) + açık `HardStackPrior` üst ref | **Sıfır kural:** `Dyck-2 d64 = %99.80` (`9.5 KB`), `Boolean d64 = %90.62` \| **Açık HardStack önbilgisi:** `Mod-7 d16 = %97.27`, `d64 = %95.51`, `Fix61 d15 = %97.66` | `GRU`: `Dyck d64 = %50.0`, `Mod-7 d64 = %20.3` \| `Transformer`: `Dyck d64 = %49.0`, `Mod-7 d64 = %19.1` | [P3_REPORT.md](file:///C:/Users/efe/cinar-lm/research/v4/P3_REPORT.md) |
| **P4** | Tek Ağırlık Seti Çok-Alanlı + Görülmemiş Bileşimler | **`CinarUnifiedCore`** (`539K` param, `%3.1` adaptör; `S5 + T4 + SO(3) + Dyck-2` + 2 görülmemiş bileşim) | **`KISMİ GEÇİŞ`:** `T4(256)=%98.05`, **`SO3(256)=0.295°`**, `Dyck(16)=%74.2`, **`Comp1 (Dyck16→SO3-64)=%72.7 (0.014°)`**; `S5(64)=%1.6` *(girişim teşhis edildi)* | `UnifiedGRU`: `T4=%29.7`, `SO3=132.8°`, `Dyck(16)=%49.6`, **`Comp1=%48.1 (43.1°)`** | [P4_REPORT.md](file:///C:/Users/efe/cinar-lm/research/v4/P4_REPORT.md) |
| **P5** | Gizli Uzayda Tekrarlayan Derinlik ($h_{k+1}=F_\theta(h_k,x_0,A)$) | **Tropikal Maksimum-Havuzlamalı Tekrarlayan Blok** + 2-adımlı sabit-nokta tutarlılığı | **3/3 tohum (`N=8..12, d≤6` eğitim → `N=48, d=24` OOD):** **`k=1..16: %50.0` → `k=32..128: %100.00 ± 0.00`** (**`+50.0` puan**, kapının `5×` üstü!) | `FixedDepthTransformer` (`2.3×` param): **`%75.78`** (`-24.2` puan geride) \| `final`-only: `+28.5` puan sonra aşırı-düşünme | [P5_REPORT.md](file:///C:/Users/efe/cinar-lm/research/v4/P5_REPORT.md) |
| **P6** | Fizik (Doğrusal-Olmayan Sarkaç — Hamiltonyen/Symplectic) | **`CinarSympNet`** (ayrılabilir $T_\theta(p)+V_\theta(q)$ + Symplectic Leapfrog, sıfır `sin/cos`!) | **3/3 tohum (`T=1,000`):** **`dE = 0.00624 ± 0.00102`**, faz `0.456°` \| `OOD dt=2×`: `dE = 0.0535` | `HNN-RK4`: `dE = 0.0279` (`4.5×`) \| `MLP`: `dE = 0.782` (`125×`, `dt2×: 24.6`) \| `PureSO2`: `dE = 1.046` (`168×`) | [P6_PHYSICS_REPORT.md](file:///C:/Users/efe/cinar-lm/research/v4/P6_PHYSICS_REPORT.md) |

---

## 2. Çapraz-Aşama Matematiksel Keşifler (Tek Bir Birleşik Teori)

Altı aşamanın deneyleri tesadüfi yamalar değil, **üç derin birleştirici prensip** ortaya çıkarmıştır:

1. **Geometrik Yapı Uyumu (Representation–Algebra Matching):**
   - Tersinir permütasyonlar ($S_n$) → $SO(m)$ (`det=+1`, $\ell_2$-izometri).
   - Tersinir olmayan birleştirme/üzerine-yazma ($T_n$) → $\mathcal{S}_m$ sütun-stokastik yarıgrup ($\ell_1$-izometri; Teorem 1 & 2 ortogonal ve $\ell_2$-kontraksiyon engellerini ispatladı).
   - Sürekli 3B dönme ($SO(3)$) → topolojik olarak düz $\mathfrak{so}(3)$ + $\exp$ (Teorem P2-6: Kıllı Küre Teoremi `HP-SO(3)`'ü engeller).
   - Sınırsız ötelemeli katı cisim ($SE(3)$) → homojen yarı-direkt çarpım $SO(3) \ltimes \mathbb{R}^3$ ($SO(4)$ norm engeli).
   - İç içe bağlamdan-bağımsız ağaçlar → $O(D)$ büyüyen dinamik yığın (Myhill–Nerode sabiti).
   - Doğrusal-olmayan fizik → Symplectic Leapfrog (Liouville $\det J \equiv 1$, ortogonal norm $\neq$ enerji).
   - Çok-adımlı graf planlama → Tropikal `max` yarıhalkalı gizli tekrarlayan derinlik (`mean` aşırı düzleştirme engeli).
2. **Entropi-Keskinleştirilmiş Simpleks Uç Noktaları (P1 → P3 Aktarımı):**
   - Hem $T_5$ $\mathcal{S}_5$ sütunlarında (`2,048` hamle sıfır difüzyon) hem `Dyck-2` türevlenebilir yığın eylemlerinde (`d=64` `%99.8`, `9×` hata düşüşü), **CE-öz-kapılı entropi keskinleştirmesi** sürekli yumuşak geçişleri sonlu-adımlı keskin cebirsel uç noktalara dönüştürür.
3. **Sıfır-Sapmalı Simetri + Sürekli Metrik İzometrisi (P2):**
   - `SO(2)` ve `SO(3)`'te `bias+SiLU` ağların $O(L \cdot \mu)$ doğrusal faz sürüklenmesi yaptığı saptanıp sıfır-sapmalı tek (`odd Tanh`, `wd=0`) üreteçle $O(\sqrt{L})$ ölçeğine indirilmiş; Sürekli Geodesic ProtoCE ise komütatif-olmayan `4,096`-adımlık zincirlerde hatayı **`16.8×` (`41.2° → 2.45°`)** azaltmıştır.

---

## 3. Dürüst Sınırlamalar ve `NOT RUN` Envanteri (Bölüm 9 Uyumu)

- **P1 Sınırları:** `T5` tohum 2 (`%42.6` yatay plato); `T6` (`46,656` durum) doğum günü çakışma darboğazı nedeniyle yüksek-rank genellemede çözülmedi (`RS-256=%3.1`); `T5 random_init` 5-token sol-çarpım dizilimiyle `%15.4 @ 256h` (sağdan başlangıç enjeksiyonu gerekiyor).
- **P2 Sınırları:** `quat_even` temsilinde $\sin(\theta)$ katlanması nedeniyle $|\theta|>\pi/2$ ekstrapolasyonu bozulur; `cinar_se3` `3×` büyük öteleme + büyük açı birleşiminde (`unseen_angle_scale_ood`) sürüklenir; ayrık metin/token $SO(3)$ kodlaması `NOT RUN`.
- **P3 Sınırları:** Sıfırdan `Mod-7` üzerinde saf yumuşak yığın keşfi modüler çarpımın sıfır-korelasyonlu kredi-atama bariyerine takılır (`d4≈%32`); `Mod-7 d64=%95.5` açıkça bildirilen `HardStackPrior` ile alınmıştır.
- **P5 Sınırları:** Öğrenilmiş durma başlığı kolay graflarda `3.75` adımda `%100` verirken OOD uzak graflarda eğitim zaman-aşımına (`k=6`) takılır; sabit-nokta yakınsama durması `d24`'ü `%50 → %78.3`'e taşımış ancak eşik ayarı daha fazla rafine edilmelidir.
- **P6 Sınırları:** `cinar_sympnet` skaler `q` girdisiyle $S^1$ periyodikliğini bilmediğinden eğitim dışı yüksek genlikte (`|q|>1.8`) patlar; iki-cisim (Kepler), sembolik denklem keşfi ve **150M Türkçe dil modeli entegrasyonu** henüz `NOT RUN` (küçük çekirdeklerde tüm P1–P6 kanıtları tamamlandığı için artık bir sonraki fazda 150M'ye kontrollü aktarım için hazır!).
