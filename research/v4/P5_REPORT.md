# ÇINAR v4 — P5 Deney Raporu: Gizli Uzayda Tekrarlayan Muhakeme (`Latent Recurrent Depth`)

> **Araştırma Sözleşmesi:** `CINAR_V4_RESEARCH_AGENT.md` — Bölüm 2, 7 ve 9  
> **Donanım:** Intel Arc A770 16 GB (PyTorch XPU) | **Değerlendirme:** `n = 512` örnek/rejim, 3 bağımsız tohum (`s0, s1, s2`)  
> **Birim Testleri:** `tests/test_p5_recurrent.py` — **2/2 PASS** (bağımsız deterministik BFS doğrulaması + sıfır-kısayol mesafe garantisi).

---

## 1. Hipotez ve Matematiksel Türetme

**Ana Soru (Bölüm 7):** *Model ek girdi tokenı almadan gizli uzayda daha fazla iç hesaplama adımı ($h_{k+1} = F_\theta(h_k, x_0, A)$) yaparak eğitimde görülmemiş zor OOD problemlerde ölçülebilir kazanım sağlayabilir mi?*

1. **Teorem P5-1 (Sabit Derinlik Alıcı Alan Engeli):** $L$ sabit katmanlı bir graf ağı veya Transformer en fazla $L$-adımlık komşuluk bilgisini doğrudan iletebilir; $d > L$ mesafeli graf erişilebilirliği ve planlama problemlerinde sabit derinlik yapısal olarak yetersiz kalır.
2. **Tropikal Maksimum-Havuzlama Teşhisi (Aşırı-Düzleştirme Önlemi):** İlk pilotta ortalama-havuzlama (`mean` + `LayerNorm`) `st=500`'de `OOD_d16 = %50.0` (rastgele) düzeyinde kaldı; nedeni derece-$b$ graflarda $1/b^d$ üstel sinyal sönümlemesidir. Erişilebilirlik/en kısa yol tropikal yarıhalkasında ($\max / \mathrm{OR}$) çalıştığından vektörleştirilmiş komşu `max + 0.25·mean` + kalıcı girdi enjeksiyonu (`inj_proj(x0)`) ile aşırı düzleştirme tamamen ortadan kalkmıştır.
3. **Sabit-Nokta Kararlılığı ve Aşırı-Düşünme Kontrolü:** Yalnız son adımda (`sup=final`) denetlenen ağırlık-paylaşımlı tekrarlayan blok ekstra adımlarda ($k=8 \to 32$) aşırı-düşünmeye (over-thinking) sürüklenebilir; buna karşılık 2-adımlı son-adım tutarlılığı (`L(k=8) + 0.5·L(k=7)`) gizli durumu gerçek bir sabit noktaya (fixed point) kilitler.

---

## 2. Protokol ve OOD Eksenleri

- **Eğitim:** Yalnız küçük graflar (`N = 8..12`), kısa mesafeler (`dist = 1..6`), `k_train = 8` iç adım (`1,500` adım, `batch=128`, dengeli 50/50 erişilebilir / zor erişilemez çiftler).
- **OOD Test Eksenleri (`n=512`/rejim):** Bağımsız olarak büyütülmüş düğüm sayısı (`N = 24, 32, 48`) ve görülmemiş en kısa yol mesafesi (`dist = 12, 16, 24`); iç adım grid'i `k ∈ {1, 2, 4, 8, 16, 32, 64, 128}` (`16×` eğitim derinliği!).
- **Eşit/Büyük Bütçeli Baz:** 4 katmanlı sabit-derinlikli `FixedDepthTransformer` (`326,022` param = `2.3×` daha büyük, `49,152 B` durum = `4×` büyük!).

---

## 3. Sonuç Tablosu (`n = 512`/rejim, Doğruluk %)

| Model / Denetim | Param | Rejim | `k=1` | `k=2` | `k=4` | `k=8` | **`k=16`** | **`k=32`** | **`k=64`** | **`k=128`** | `k1 → k32` Kazanç |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`CinarRecurrent` (3-Tohum Ort ± SD)** | **139,683** | `IID N12 d4` | 50.0 | 67.1 | 94.7 | **100.0** | **100.0** | **100.0** | **100.0** | **100.0** | **+50.0 puan** |
| **`CinarRecurrent` (3-Tohum Ort ± SD)** | **139,683** | `OOD N24 d12` | 50.0 | 50.0 | 50.0 | 50.0 | **100.0±0.0** | **100.0±0.0** | **100.0±0.0** | **100.0±0.0** | **+50.0 puan** |
| **`CinarRecurrent` (3-Tohum Ort ± SD)** | **139,683** | `OOD N32 d16` | 50.0 | 50.0 | 50.0 | 50.0 | **100.0±0.0** | **100.0±0.0** | **100.0±0.0** | **100.0±0.0** | **+50.0 puan** |
| **`CinarRecurrent` (3-Tohum Ort ± SD)** | **139,683** | **`OOD N48 d24`** | 50.0 | 50.0 | 50.0 | 50.0 | 50.0 | **100.0±0.0** | **100.0±0.0** | **100.0±0.0** | **+50.0 puan** |
| **`CinarRecurrent` (3-Tohum Ort ± SD)** | **139,683** | `OOD Easy d2` | 74.8 | 91.4 | 93.1 | **100.0** | **100.0** | **100.0** | **100.0** | **100.0** | +25.2 puan |
| `CinarRecurrent` (`final`-only ablasyon) | 139,683 | `OOD N32 d16` | 50.0 | 83.0 | 66.6 | 72.7 | **78.5** | 71.9 | 72.1 | 71.9 | **+28.5** (`k1→k16`, sonra aşırı-düşünme) |
| `CinarRecurrent` (`final`-only ablasyon) | 139,683 | `OOD N48 d24` | 50.0 | 69.5 | 69.1 | 68.6 | 65.8 | 62.7 | 60.6 | 60.2 | +15.8 (`k1→k16`) |
| `FixedDepthTransformer` (`4` katman, `2.3×`) | 326,022 | `OOD N24 / N32 / N48` | — | — | — | — | 86.9 / 85.0 / **75.8** | *(sabit 4 katman)* | — | — | **0.0** (`-24.2` puan geride @ `d24`) |

---

## 4. Hata Analizi, Ablasyonlar ve Dürüst Sınırlamalar

1. **P5 Araştırma Kapısı (Bölüm 7):** Önerilen kapı zor OOD alt kümesinde `1 → 16/32` adımda `≥ +10` puan iyileşme ve tohum tutarlılığıdır. `CinarRecurrentReasoner` **3/3 bağımsız tohumda (`s0, s1, s2`, `1,536/1,536` örnek)** tam **`+50.0` yüzde puan** (`%50.0 → %100.0`, kapının **`5×`** üstü!) iyileşme ve `k = 128` (`16×` derinlik) adımına kadar sıfır çöküş (`var = 0.630–0.643`) göstermiştir.
2. **`final`-only vs. 2-Adımlı Tutarlılık Ablasyonu:** Yalnız son adımda denetlenen sürüm (`sup=final`) yine de `k1→k16`'da `+28.5` puan kazanmıştır, ancak sabit-nokta zorlaması olmadığından `IID N12 d4`'te `k=8: %99.8 → k=32: %68.4` aşırı-düşünme (over-thinking) sergilemiştir. İki ardışık son adımın birlikte denetlenmesi (`k=7, 8`) bu aşırı-düşünmeyi %100 ortadan kaldırmıştır.
3. **Öğrenilebilir Durma (Adaptive Halting) Dürüst Teşhisi:** Öğrenilmiş durma başlığı kolay `OOD_Easy_N32_d2` graflarında ortalama **`3.75` adımda `%100.0`** ile gereksiz hesabı başarıyla kesmiştir; ancak `OOD_d12/16/24` zor graflarında eğitimdeki `max_train_dist=6` zaman-aşımını ezberlediği için `k=6.0` adımında erken durmuştur (`%50.0`). **Sonuç:** OOD mesafelerde durma kriteri sabit adım zaman-aşımı yerine küresel sabit-nokta yakınsaması ($\max_v \|h_v^{(k)} - h_v^{(k-1)}\| < \epsilon$) ile kurulmalıdır.
