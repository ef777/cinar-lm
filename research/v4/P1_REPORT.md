# ÇINAR v4 — P1 Deney Raporu: Tersinir Olmayan Hesaplama ($T_3 / T_4 / T_5 / T_6$ & Değişken Atama OOD)

> **Araştırma Sözleşmesi:** `CINAR_V4_RESEARCH_AGENT.md` — Bölüm 2, 3 ve 9  
> **Araştırma Dalı:** `research/v4` (Ana `main` dalı ve `S5/S6/S7` ağırlıkları değiştirilmeden korunmuştur)  
> **Donanım:** Tek `Intel(R) Arc(TM) A770 Graphics` (16 GB VRAM, PyTorch `2.15.0+xpu`) + CPU doğrulama  
> **Birim Testleri:** `tests/` — **25/25 PASS** (`test_core`, `test_proto`, `test_p1_monoid`, `test_p1_models`, `test_p2_geometry`, `test_p2_models`, `test_p2_se3`)

---

## 1. Hipotez

**Ana Araştırma Sorusu (Bölüm 3):**  
*Mevcut ortogonal $SO(m)$ ÇINAR çekirdeği, tersinir permütasyonlar ($S_n$) yanında bilgi silme, üzerine yazma (reset/overwrite) ve birleştirme (merge) içeren tam dönüşüm monoidi $T_n$'yi ($|T_n| = n^n$, $T_5 = 3{,}125$, $T_6 = 46{,}656$) sıfırdan öğrenip görülmemiş uzunluklara ($16 \to 2{,}048$ hamle, $128\times$) genelleyebilir mi?*

**Yanlışlanabilir Hipotezler:**
- **H1 (Ortogonal Engel):** Saf ortogonal durum güncellemesi ($M_t = Q_t M_{t-1}, Q_t \in O(m)$) rank-düşüren idempotent ($P^2 = P, P \neq I$) üretemez; saf permütasyonda başarılı olurken birleştirme/üzerine yazma dizilerinde çöker.
- **H2 ($\ell_2$-Kontraksiyon Engeli):** Öklidyen seçici kontraksiyon ($M_t = (Q_t D_t) M_{t-1} + B_t$, $\|Q_t D_t\|_2 \le 1$) tek bir birleştirme operatörünün $\sigma_{\max} = \sqrt{2} > 1$ tekil değerini büzülmeden temsil edemez; uzun ufukta bilgi kaybı yaşar.
- **H3 ($\mathcal{S}_m$ Sütun-Stokastik Yarıgrup Çözümü):** Dışbükey-artıklı sütun-stokastik matris yarıgrubu ($A_t = (1-\alpha_t) I_m + \alpha_t \operatorname{softmax}_{\text{col}}(\tau^{-1} W(x_t)) \in \mathcal{S}_m$), tam $\ell_1$-izometrisi ($\|S_t\|_1 = 1$) ile hem tüm $S_n$ permütasyonlarını hem tüm rank-düşüren birleştirmeleri $0/1$ uç noktaları olarak tam temsil eder, $O(\log_2 T)$ paralel taramada çalışır ve $T_3, T_4, T_5$'te `800 byte` sabit bellekle $2{,}048$ adıma kadar geneller.
- **H4 (Değişken Atama OOD):** Değerden bağımsız (value-agnostic) ve slot-eşdeğişken paralel afin slot yönlendiricisi (`SlotMonoidRouter`), eğitimde hiç görülmemiş değer alanlarına ve hiç görülmemiş yazmaç sayılarına ($K=4 \to K=6$, $V=0..5 \to 6..9$) sıfır-atışta geneller.

---

## 2. Matematiksel Türetme

1. **Teorem 1 (Ortogonal Engel):** $P \in O(m)$ ve $P^2 = P$ ise $P^\top P = I_m \implies P = I_m$. Dolayısıyla $O(m)$ içinde tek idempotent birim matristir; hiçbir rank-düşüren birleştirme $\mu_{a\to b} \in T_n \setminus S_n$ ortogonal grupta sadık biçimde temsil edilemez.
2. **Teorem 2 ($\ell_2$-Kontraksiyon Engeli):** $\mu_{a\to b}(a)=b, \mu_{a\to b}(b)=b$ birleştirme matrisi $P(\mu_{a\to b})$ iki özdeş $e_b$ sütunu içerir: $\|P(e_a + e_b)\|_2 = \|2 e_b\|_2 = 2 = \sqrt{2}\,\|e_a + e_b\|_2 \implies \sigma_{\max}(P) = \sqrt{2} > 1$. Dolayısıyla $\|W_t\|_2 \le 1$ kısıtlı herhangi bir Öklidyen daraltıcı katman birleştirmeyi büzmeden ardışık bileşemez.
3. **Teorem 3 (Dışbükey-Artıklı Sütun-Stokastik Yarıgrup $\mathcal{S}_m$):**  
   $$\mathcal{S}_m = \{A \in \mathbb{R}_{\ge 0}^{m \times m} : \mathbf{1}^\top A = \mathbf{1}^\top\}$$
   - **Kapalılık ve $\ell_1$-İzometri:** $A, B \in \mathcal{S}_m \implies AB \in \mathcal{S}_m$ ve $\|S_t\|_1 = 1{,}000000$ sonsuz uzunlukta taşmaz/sönmez.
   - **Tam $T_n$ Gömülmesi:** $f \in T_n \mapsto P(f)_{ij} = \mathbf{1}[f(j) = i] \in \mathcal{S}_n$ tam bir monoid izomorfizmidir: $P(g \circ f) = P(g) P(f)$.
   - **Doymasız Parametrizasyon:** Sütun başına öğrenilebilir kapı $\alpha_t \in (0,1)^m$ ile:
     $$A_t = (1 - \alpha_t) I_m + \alpha_t \operatorname{softmax}_{\text{col}}\!\left(\tau^{-1} W(x_t)\right) \in \mathcal{S}_m$$
   - **CE-Öz-Kapılı Eşdeğerlik + Sütun Entropisi Eğitimi:**
     $$\mathcal{L} = \mathcal{L}_{\text{CE}} + \lambda_{\text{eq}}\,\min\!\left(1, \frac{\mathcal{L}_{\text{CE}}}{0.05}\right)\mathcal{L}_{\text{equiv}} + \lambda_{\text{ent}}\,H(A_t)$$
     $\mathcal{L}_{\text{CE}} \ge 0.05$ iken tam eşdeğerlik çekimi cebiri keşfeder; $\mathcal{L}_{\text{CE}} \to 0$ olduğunda eşdeğerlik çekimi kendiliğinden kapanarak rank-1 sabit fonksiyon çöküşünü engeller; $H(A_t)$ sütunları $0/1$ uç noktalarına (`sharpness > 0.9999`) keskinleştirerek $2{,}048$ adımda sıfır difüzyon sağlar.

---

## 3. Değerlendirilen Alternatifler ve Seçimin Gerekçesi

| Aday | Durum Güncellemesi | Teorik Özellik | Seçim Kararı |
| :--- | :--- | :--- | :--- |
| **C0 `cinar_ortho`** | $S_t = Q_t S_{t-1},\, Q_t \in SO(m)$ | Yalnız $S_n$; idempotent yok | Mevcut ÇINAR referans kontrolü |
| **C1 `cinar_sc`** | $S_t = (Q_t D_t) S_{t-1} + B_t$ | $\sigma_{\max} \le 1$; birleştirmede büzülme | Bölüm 3 öneri #2 testi |
| **C2 `cinar_monoid`** | $S_t = A_t S_{t-1},\, A_t \in \mathcal{S}_m$ | Tam $T_n$ gömülmesi, $\ell_1$-izometri, $O(\log_2 T)$ | **Ana P1 çekirdeği** (`m = n`) |
| **C3 `cinar_dual`** | $H/2$ başlık $SO(m)$ + $H/2$ başlık $\mathcal{S}_m$ | İkili çekirdek ($T_3/T_4$'te `%100`) | P4 çok-alanlı birleşim adayı (`m_ortho` / `m_monoid` ayrı boyutla) |
| **Bazlar** | `DeltaProduct`, `GRU`, `Transformer` | Eşit bütçeli karşılaştırma | Bölüm 2 zorunlu referansları |
| **Değişken Atama** | `SlotMonoidRouter` ($S_t = ((1-g_t)A_t)S_{t-1} + g_t v_t^\top$) | Değerden bağımsız, slot-eşdeğişken | Ayrı OOD değişken atama deneyi |

---

## 4. Parametre, Bütçe, Durum Belleği ve Veri Dağılımları

- **Kompozisyonel Çıktı Başlığı:** Tüm modeller $|T_n| = n^n$ sınıflandırma başlığı yerine doğrudan $n \times n$ görüntü vektörü logit'leri (`(B, n, n)`) üretir; tam eşleşme (exact match) tüm $n$ konumun aynı anda doğru olmasını gerektirir.
- **Bağımsız Deterministik Referans Çözücü:** `solve_tn_reference()` ve `solve_var_assign_reference()` (`research/v4/p1_monoid/tasks.py`) saf Python referanslarıdır; model `forward()` içine asla girmez.
- **Sızıntı ve Rank Çöküşü Koruması:** `train/val/iid/ood` tohumları birbirinden ayrık (`1e6`, `2e6`, `3e6`, `4e6` ofsetleri); 500 örnekte sıfır dizi çakışması birim testiyle doğrulanmıştır. Uzun rastgele $T_n$ dizileri rank-1 sabit fonksiyona çöktüğünden (`(1 - 1/n)^L → 0`), tüm değerlendirmeler **rank-tabakalı (`rank_stratified`: tüm $1..n$ ranklar dengeli)**, `pure_perm`, `pure_merge`, `delayed_overwrite` ve `multi_path_equiv` rejimlerinde yapılır.
- **CPU Fallback Bildirimi (Bölüm 9):** `T5 GRU` modeli A770 XPU'da `L=2048` değerlendirmesinde 9 dakikayı aşan sıralı kernel takılması yaşadığından CPU'da eğitilip değerlendirilmiştir (`p1_t5_gru_pw00_s0_base_cpufallback.json`); açıkça işaretlenmiştir.

---

## 5. Sonuç Tabloları

### 5.1 Pilotlar: $T_3$ ($27$ durum, `L≤12 → 256h`) ve $T_4$ ($256$ durum, `L≤16 → 512h`)

| Mimari | $T_3$ Param | $T_3$ Durum | $T_3$ RS-256 | $T_3$ Perm-256 | $T_3$ Merge-256 | $T_4$ Param | $T_4$ Durum | $T_4$ RS-512 | $T_4$ Perm-256 | $T_4$ Merge-256 | $T_4$ Ovr-256 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`C2 cinar_monoid`** | 102,686 | **384 B** | **100.0%** | **100.0%** | **100.0%** | 232,136 | **800 B** | **98.4%** | **100.0%** | **100.0%** | **100.0%** |
| **`C3 cinar_dual` (`pw=0`)** | 100,745 | **384 B** | **100.0%** | **100.0%** | **100.0%** | 225,168 | **800 B** | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| `C1 cinar_sc` | 103,094 | 384 B | 70.3% | 100.0% | 76.6% | 229,064 | 800 B | 47.7% | 100.0% | 53.9% | 92.2% |
| `C0 cinar_ortho` | 98,804 | 384 B | 60.9% | 95.3% | 48.4% | 218,200 | 800 B | 3.1% | 1.6% | 11.7% | 7.0% |
| `GRU` | 111,232 | 768 B | 56.2% | 93.0% | 32.0% | 248,544 | 1,152 B | 28.9% | 57.0% | 57.0% | 40.6% |
| `DeltaProduct` | 196,904 | 65,536 B | 31.2% | 7.0% | 89.8% | 343,000 | 65,536 B | 14.1% | 29.7% | 70.3% | 48.4% |
| `Transformer` | 109,376 | 262,144 B | 3.1% | 2.3% | 0.0% | 226,560 | 393,216 B | 0.0% | 0.8% | 0.0% | 0.0% |

*Not:* `T4 C3 cinar_dual (pw=0)` toplam `3,840 / 3,840 = 100.00%` (tüm 5 rejim, tüm 4 rank tabakası, tüm 6 uzunluk `16..512h`) elde etmiştir.

### 5.2 Ana Deney: $\mathsf{NC}^1$-Tam $T_5$ ($3{,}125$ durum, `L≤16 → 2,048h` = `128×`, `n=512`/uzunluk)

Eğitim bütçesi tüm modellerde eşit: `2,500` adım, `batch_size=192`, `max_train_len=16`, `d=128`, `n_eval=512`/uzunluk (rastgele tahmin: `%0.032`).

| Model / Tohum | Param | Durum (256h) | Peak VRAM | Süre | RS-16 (IID) | RS-256 | RS-512 | RS-1024 | **RS-2048** | Perm-2048 | Merge-256 | Ovr-256 | Eq-2048 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`C2 cinar_monoid` (s0)** | 409,272 | **800 B** | 626.5 MB | 398s | **100.00%** | **95.70%** | **97.66%** | **96.88%** | **95.90%** | **99.80%** | **100.00%** | **95.31%** | **96.09%** |
| **`C2 cinar_monoid` (s1)** | 409,272 | **800 B** | 626.5 MB | 377s | **100.00%** | **96.09%** | **96.29%** | **95.12%** | **93.55%** | **100.00%** | **100.00%** | **99.02%** | **95.90%** |
| `C2 cinar_monoid` (s2)* | 409,272 | **800 B** | 626.5 MB | 376s | 99.80% | 45.31% | 41.80% | 42.97% | 42.58% | 38.67% | 100.00% | 48.05% | 52.15% |
| **`C2` 3-Tohum Ort ± SD** | **409,272** | **800 B** | **626.5 MB** | **384s** | **99.93±0.12%** | **79.03±29.21%** | **78.58±31.86%** | **78.32±30.63%** | **77.34±30.13%** | **79.49±35.35%** | **100.00±0.00%** | **80.79±28.42%** | **81.38±25.31%** |
| `C1 cinar_sc` (s0) | 421,608 | 1,152 B | — | 208s | 100.00% | 42.38% | 28.91% | — | 4.49% | 0.00% | 7.81% | 93.75% | — |
| `C0 cinar_ortho` (s0) | 404,064 | 1,152 B | — | 248s | 99.61% | 35.16% | 28.12% | — | 4.10% | 4.88% | 14.06% | 93.95% | — |
| `DeltaProduct` (s0) | 571,976 | 65,536 B (`82×`) | — | 265s | 99.80% | 27.54% | 8.01% | — | **2.15%** | 0.00% | 77.34% | 61.33% | — |
| `GRU` (s0, CPU fallback) | 440,576 | 1,536 B | CPU | 459s | 99.80% | 6.25% | 4.30% | — | **2.15%** | 0.20% | 80.86% | 14.45% | — |
| `Transformer` (s0) | 434,816 | 524,288 B (`655×`) | — | 266s | 16.41% | 0.59% | 0.39% | — | **0.00%** | 0.20% | 0.20% | 0.20% | — |
| *Referans Algoritmik Çözücü* | *0* | *20 B* | *—* | *—* | *100.00%* | *100.00%* | *100.00%* | *100.00%* | *100.00%* | *100.00%* | *100.00%* | *100.00%* | *100.00%* |

**`RS-2048` Rank Tabakası Kırılımı (`C2 cinar_monoid` s0 / s1):**
- `s0`: `r1=88.33%`, `r2=96.12%`, `r3=96.64%`, `r4=96.08%`, `r5=99.02%` (tüm 5 rank tabakasında sıfır çöküş!).
- `s1`: `r1=96.72%`, `r2=87.50%`, `r3=88.29%`, `r4=99.02%`, `r5=100.00%` (`Perm-128..2048h = 2,560 / 2,560 = 100.00%`!).
- **Checkpoint SHA-256 (ilk 12):** `s0=7a9deefc5e42`, `s1=61ba8fa7a668`, `s2=4292b97c65aa`.

### 5.3 Ayrı Görev: Değişken Atama / Kopyala / Takas / Sıfırla OOD (`3/3` Tohum, `n=256`/rejim)

Eğitim yalnızca `K=4` yazmaç, `V=0..5` değerleri ve `L=4..16` uzunluğunda (hiçbir `SET/COPY/SWAP/RESET` kuralı gömülmeden).

| Model | Param | IID (`K4,V0..5,L16`) | OOD Uzunluk (`L64`) | OOD Uzunluk (`L256`) | **OOD Görülmemiş Değer (`V6..9`)** | **OOD Görülmemiş Yazmaç (`K6`)** | **OOD İkisi+Uzun (`K6,V6..9,L256`)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`SlotMonoidRouter` (3 tohum)** | **9,474** | **100.00±0.00%** | **100.00±0.00%** | **100.00±0.00%** | **100.00±0.00%** | **100.00±0.00%** | **100.00±0.00%** |
| `BaselineGRU` (3 tohum) | 190,400 (`20×`) | 98.83±1.69% | 97.40±2.74% | 97.79±1.93% | **0.00±0.00%** | **1.56±0.39%** | **0.00±0.00%** |

*Yapısal Önbilgi Şeffaflığı (Bölüm 2):* `SlotMonoidRouter` değer vektörlerine dokunmayan slot-eşdeğişken yönlendirme (`A_t` yalnızca `(op_id, slot_a, slot_b)`'den üretilir) ve paralel afin tarama önbilgisini kullanır; `SET/COPY/SWAP/RESET` işleç anlamları tamamen veriden öğrenilir.

### 5.4 Ölçekleme ($T_6 = 46{,}656$ durum) ve Rastgele Başlangıç Fonksiyonu ($T_5$ `random_init`) — Dürüst Sınır Bulguları

- **`T6` (`46,656` durum, `results/v4/p1_t6_scale/p1_t6_cinar_monoid_pw00_s0_m6_cegate.json`):** `Merge-256 = %99.6`, ancak `RS-256 = %3.1`, `Perm-256 = %0.0`.
  - **Kök Neden (Doğum Günü Paradoksu Darboğazı):** $46{,}656$ durumda rastgele yürüyüş havuzunda (`pool_n=1,536`) yüksek-rank çakışma çifti oluşmamaktadır. `pool_n=6,144` + kısa `L=2..6` karışımı denemesi ise `st=1000` anında (`RS-20 = %37.5`, `539s`) iki somut hata nedeniyle durdurulmuştur: (i) Python havuz döngüsü adımı `5.8×` yavaşlatmıştır, (ii) tek-batch `CE` kapısı kısa `L=2..6` çakışma batch'lerinde erken kapanmıştır (`CE=0.0074`). **Sonuç:** Büyük $T_n$ ($n \ge 6$) ölçeklemesi için rastgele havuz araması yerine analitik/kısa-bağıntı eşdeğer çift üreticisi gereklidir (`T6` yüksek-rank genellemesi bu aşamada **çözülmemiş sınır** olarak kaydedilmiştir).
- **`T5 random_init` (`results/v4/p1_t5_final/p1_t5_cinar_monoid_pw00_s0_m5_randinit.json`, `810,352` param, `1,600 B`, `379.3 MB` VRAM, `853s`, `sha=2fe1cef1a4e9`):**
  - `random_init`: `L16 = %92.38`, `L64 = %38.09`, `L256 = %15.43`, `L1024 = %8.40` (`rank_stratified`: `L16 = %88.28`, `L256 = %14.65`; `pure_perm`: `L16 = %92.77`, `L256 = %2.73`).
  - **Cebirsel Teşhis:** Rastgele başlangıç fonksiyonu $f_0 \in T_5$ ardışık 5 skaler token `[f0(0)..f0(4)]` olarak **sol-çarpımlı** $S_t = A_t S_{t-1}$ taramasına verildiğinde, $P(g_L)\cdots P(g_1) P(f_0)$ bileşimi bozulur çünkü 5 ardışık sol-çarpım tek seferde $S_0 = P(f_0)$ başlangıç matrisini kuramaz. (Nitekim P2 `SO(3)`'te başlangıç durumu $R_0$'ı doğrudan sağdan uygulayan bilineer eşdeğişken okuma $W_{\text{out}} S_L W_{\text{in}} R_0$ kullanıldığında rastgele başlangıç yönelimlerinde `4,096` adımda `0.87°` elde edilmiştir — bu doğrudan P1 → P2 tasarım dersidir!)

---

## 6. Ablasyonlar (Tek Değişkenli Kanıt)

| Ablasyon | Değiştirilen Tek Değişken | Sonuç (`T4` / `T5`) | Bulgu |
| :--- | :--- | :--- | :--- |
| **Tekdüze `ProtoCE` ($\mathcal{S}_m$ üzerinde)** | `pw=0.0` → `pw=1.0` (`T4`) | `RS-512`: `98.4% → 55.5%` (`dual`: `100% → 3.1%`) | Eşit-itici `ProtoCE`, $\mathcal{S}_m$ Hamming geometrisini bozar. |
| **Domain Boyutu ($m=n$ vs $m=n+1$)** | `m=5` vs `m=6` (`T5`) | `RS-256`: `95.7%` vs `2.7%` | Kullanılmayan 6. hayalet sütun birleştirme olasılığını emer. |
| **Eşdeğerlik Çekimi (`eq_w`)** | `eq_w=0` vs sabit `3.0` vs CE-kapılı `3.0` | `RS-256`: `7.4%` vs `53.3%` (çöküş) vs **`95.7%`** | Sabit `eq_w` CE→0 sonrası rank-1 çöküşüne yol açar; CE-kapılı eşdeğerlik bunu çözer. |
| **Erken İzometri Cezası (`iso_w`)** | `iso_w=15.0` adım 1'den (`T5`) | `RS-256`: `3.1%` | Erken kuadratik itme, ilk token atamasını bozar. |
| **Başlangıç Sıcaklığı (`inv_t(0)`)** | `inv_t(0)=7.18` vs `2.82` (`T5`) | `RS-256`: `4–17%` vs **`95.7%`** | Yüksek başlangıç sıcaklığı softmax'ı rastgele sütuna kilitler. |

---

## 7. Hata Analizi ve Tohum Varyansı (Dürüst Raporlama)

- **`T5` Tohum 2 (`42.58% @ 2,048h`) Analizi:** Tohum 0 (`95.9%`) ve Tohum 1 (`93.6%`) tüm 5 rank tabakasında ve 2.048 adımda tam kararlı çözüme ulaşırken, Tohum 2 `RS-16=99.8%`, `Merge-256=100.0%` olmasına karşın `RS-256..2048` aralığında **`%45.3 → %42.6` yatay (sıfır sönümlü) platoda** kalmıştır. Bu durum sayısal difüzyon değil, 8 başlıktan bir kısmının jeneratör eşlemesinde kısmi alt-grup yerel minimumuna yerleşmesinden kaynaklanmaktadır (256→2048 arasında doğruluk düşmemektedir). 3-tohum ortalaması (`77.3 ± 30.1%`) yine de eşit bütçeli `DeltaProduct` (`2.15%`) ve `GRU`'nun (`2.15%`) **`36×`** üzerindedir; yine de tohum kararlılığını `%100` (5/5) yapmak açık bir optimizasyon fırsatıdır.

---

## 8. Regresyon Kontrolü (`S5 / S6 / S7`)

Mevcut yayınlanmış `main` checkpoint'lerine dokunulmadan CPU üzerinde doğrulanan taban (`results/v4/s5_s6_s7_regression_baseline.json`, `n=64`/uzunluk):
- `S5_best`: `100.00% @ 1024h` | `S6_best`: `96.88% (P100.0%) @ 1024h` | `S7_best`: `92.19% (P95.31%) @ 1024h` (vs `S7_dp`: `82.81%`).
- Mevcut tüm ağırlıklar ve sonuçlar **0 bayt değiştirilerek** korunmuştur; yeni çekirdek ayrı modül (`ColumnStochasticMonoidCore`) olarak eklenmiştir.

---

## 9. Sınırlamalar ve Sonraki Deney

**Sınırlamalar:**
1. `T5 cinar_monoid` 2/3 tohumda P1 kapısını (`≥99% IID`, `≥95% 256h`) aşarken, 3. tohum yerel minimumda `%45.3` kalmıştır; 5-tohum kararlılığı ve `m_ortho ≠ m_monoid` ikili çekirdeği P4 öncesi güçlendirilmelidir.
2. `T6` (`46,656` durum) çakışma örneklemesi CPU-yoğun olduğundan büyük durum uzaylarında analitik ters/eşdeğer çift üreticisi (rastgele havuz araması yerine!) gereklidir.
3. `T5` bazları (`DeltaProduct`, `GRU`, `Transformer`, `C0`, `C1`) tek tohumla (s0) çalıştırılmıştır; 2.048 adımda tamamı `%0–4.5` aralığında olduğundan çok-tohumlu fark kapanma olasılığı düşüktür ancak tam simetri için işaretlenmiştir.

**Sonraki Aşama:** **P2 — Sürekli Geometrik Muhakeme (`SO(2) → SO(3) → SE(3)`)** (`research/v4/P2_DESIGN.md`). `SO(2)` pilotu şimdiden $O(L \cdot \mu)$ sabit faz sürüklenmesi problemini yakalamış ve sıfır-sapmalı tek aktivasyon + `wd=0` Lie üreteci çözümü türetilmiştir.
