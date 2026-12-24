# ÇINAR v4 — P3 Deney Raporu: Hiyerarşik Muhakeme ve Dinamik Bellek (`Dyck-2 → Boolean → Mod-7 Ağaçları`)

> **Araştırma Sözleşmesi:** `CINAR_V4_RESEARCH_AGENT.md` — Bölüm 2, 5 ve 9  
> **Epistemik Şeffaflık (Bölüm 5):** *Hard stack* ve *soft differentiable stack* kesin biçimde ayrılmıştır. `CinarSoftStack` ve `ContextFreeSoftStack` hiçbir parantez veya operatör kuralı gömülmeden tamamen uçtan-uca öğrenilen türevlenebilir yığın modelleridir. `HardStackAlgorithmicPrior` ise yığın yönlendirmesinin yapısal olarak verildiği (yalnızca mod-7 halka cebirini öğrenen) **açıkça etiketli algoritmik önbilgi üst referansıdır**.  
> **Dinamik Bellek Maliyeti:** Tüm modellerde gerçek byte maliyeti açıkça raporlanmıştır (`cap=72` slot → `9,472–13,824 B`).

---

## 1. Hipotez ve Matematiksel Türetme

**Ana Soru (Bölüm 5):** *ÇINAR iç içe alt problemleri ve geri dönüşleri (`depth 1..4 → 8 / 16 / 32 / 64`) öğrenebilir mi?*

1. **Teorem P3-1 (Myhill–Nerode Sabit-Durum Engeli):** Sabit $B$-bitlik duruma sahip herhangi bir model (`GRU`, sabit `SO(m)`, `DeltaProduct`) en fazla $2^B$ durum ayırt edebilir; derinliği $D$ olan $V$-sembollü bir yığın ise $V^D$ durum gerektirir. Sınırsız derinlik için $O(D \cdot d_s)$ byte büyüyen dinamik bellek matematiksel zorunluluktur.
2. **P1 → P3 Aktarımı (Entropi-Keskinleştirilmiş Türevlenebilir Yığın — `CinarSoftStack`):** Klasik yumuşak yığınlarda $p_{\text{push}} = 0.992$ gibi küçük belirsizlikler 64 derinlikte $0.992^{64} = 0.598$ üstel bulanıklaşmaya yol açar. P1'den aktarılan eylem-entropisi keskinleştirme ($\lambda_{\text{ent}} H(a_t)$), 5-yönlü eylem dağılımını (`NOOP, PUSH, POP, UPDATE_TOP, REDUCE`) `0.9998+` uç noktalarına iterek `d=64` bulanıklaşmasını ortadan kaldırır.
3. **Teorem P3-2 (Bağlamdan-Bağımsız Yığın Değişmezliği — `ContextFreeSoftStack`):** Küresel tekrarlayan durum $h_t$'nin yığın yazıcılarına verilmesi aynı alt-ifadenin (`(a & b)`) farklı derinliklerde farklı vektörlerle temsil edilmesine yol açar. $h_t$'yi kaldırıp geçişleri yalnızca $(x_t, r_0, r_1)$'e ve bilineer $r_0 \odot r_1$ etkileşimine bağlamak bağlamdan-bağımsız alt-ağaç değişmezliği sağlar.
4. **Sıfır-Korelasyon Kredi-Atama Sınırı (Modüler Çarpım Teşhisi):** `(a * b) mod 7` işlemi tekil terimlerle sıfır birinci-derece korelasyona sahip olduğundan (parite analoğu), rastgele başlangıçtan saf final-cevap CE ile eşzamanlı yığın keşfi + 147 elemanlı halka tablosu öğrenimi kredi-atama darboğazına takılır. Bu hipotez, sıfır-korelasyonsuz **Boolean ağaçları** (`&`, `|`) ile doğrulanmıştır.

---

## 2. Sonuç Tabloları (`train depth 1..4` → `OOD 8 / 16 / 32 / 64`, `n=512`/derinlik)

### 2.1 `Dyck-2` Dengeli Parantez Tanıma (Zor Negatifler: Eşit Açma/Kapama Sayısı, Rastgele = `%50.0`)

| Model | Yığın Türü | Param | Bellek (`d=64`) | `d=4` (IID) | `d=8` (`2×`) | `d=16` (`4×`) | `d=32` (`8×`) | **`d=64` (`16×` OOD)** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`CinarSoftStack` (`ent=0.05`)** | **Tam Öğrenilmiş Yumuşak** | **100,264** | 9,472 B (`cap=72`) | **100.00%** | **100.00%** | **100.00%** | **99.80%** | **99.80%** |
| `CinarSoftStack` (`ent=0.0`, ablasyon) | Tam Öğrenilmiş Yumuşak | 100,264 | 9,472 B (`cap=72`) | 100.00% | 100.00% | 99.61% | 98.63% | 98.24% *(`9×` fazla hata)* |
| `FixedGRU` | Sabit $O(1)$ | 199,298 (`2.0×`) | 1,024 B | 100.00% | 81.05% | 55.86% | 50.00% | **50.00%** *(rastgele)* |
| `Transformer` | KV-Önbellek | 331,906 (`3.3×`) | 524,288 B (`55×`) | 66.21% | 50.39% | 50.39% | 50.20% | **49.02%** *(rastgele)* |

### 2.2 Boolean İfade Ağaçları (`&`, `|`, Rastgele = `%50.0`)

| Model | Yığın Türü | Param | Bellek (`d=64`) | `d=4` (IID) | `d=8` | `d=16` | `d=32` | **`d=64` (`16×` OOD)** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`ContextFreeSoftStack` (`ent=0.05`)** | **Tam Öğrenilmiş Yumuşak** | **164,552** | 13,824 B (`cap=72`) | **99.61%** | **95.31%** | **92.19%** | **89.84%** | **90.62%** |
| `FixedGRU` | Sabit $O(1)$ | 199,938 | 1,024 B | 100.00% | 89.45% | 75.78% | 73.83% | 77.54% |

### 2.3 Mod-7 Aritmetik İfade Ağaçları (`+, -, *` mod 7, Rastgele = `%14.29`) + Sabit Uzunluk (61 Token) Derinlik Kontrolü

| Model | Yığın Türü | Param | Bellek | `d=4` | `d=8` | **`d=16`** | `d=32` | **`d=64`** | `Fix61 d=4` | `Fix61 d=8` | **`Fix61 d=15`** | `d16 Sol/Sağ` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`HardStackPrior` + Öğrenilmiş Halka** | **AÇIK HARD-STACK ÖNBİLGİSİ** | 137,191 | 13,824 B | **99.80%** | **99.02%** | **97.27%** | **95.90%** | **95.51%** | **99.22%** | **99.61%** | **97.66%** | 94.1% / 98.8% |
| `CinarSoftStack` / `CFSoftStack` (sıfırdan) | Tam Öğrenilmiş Yumuşak | 165–201K | 9.6–13.8 KB | ~24–32%* | ~17–26%* | ~16–21%* | — | — | — | — | — | *(kredi-atama sınırı)* |
| `FixedGRU` | Sabit $O(1)$ | 200,967 | 1,024 B | 33.98% | 23.05% | 20.90% | 20.31% | 20.31% | 17.58% | 17.97% | 22.27% | 25.4% / 22.7% |
| `Transformer` | KV-Önbellek | 333,575 | 524,288 B | 19.73% | 16.41% | 15.62% | 16.99% | 19.14% | 21.09% | 21.09% | 24.22% | 24.6% / 18.0% |

---

## 3. Hata Analizi, Ablasyonlar, Sınırlamalar ve Sonuç

- **Ablasyon (Entropi Keskinliği):** `Dyck-2`'de `ent_w=0.05` (`sharp=0.9998`) ile `d=64` hatası `1/512 (%0.20)` iken `ent_w=0.0` (`sharp=0.9922`) `9/512 (%1.76)` — **`9×`** daha fazla hata.
- **Sabit-Token-Uzunluğu Derinlik Kontrolü (Bölüm 5):** Tam olarak `61` token uzunluğunda (`n_ops=15`) derinlik `4 → 8 → 15` artırıldığında `HardStackPrior` `%99.2 → %99.6 → %97.7` korurken `GRU` `%17.6–22.3`, `Transformer` `%21.1–24.2` (rastgele) düzeyinde kalmıştır.
- **Dürüst Sınırlamalar:**
  1. Sıfırdan (hiçbir yardımcı yığın sinyali olmadan) **Mod-7 (`+, -, *`)** üzerinde saf yumuşak yığın keşfi, modüler çarpımın sıfır-korelasyonlu kredi-atama bariyeri nedeniyle başarısız olmuştur (`d4 ≈ %32`); buna karşılık aynı mimari **Dyck-2 (`%99.8 @ d64`)** ve **Boolean ağaçlarında (`%90.6 @ d64`)** sıfır sabit kuralla başarılı olmuştur.
  2. `Mod-7`'de **`d16=%97.27, d64=%95.51`** skoru **açıkça bildirilen `HardStackAlgorithmicPrior`** ile elde edilmiştir (yığın yönlendirmesi verilmiş, `+, -, *` mod 7 cebiri tamamen sinir ağıyla öğrenilmiştir).
  3. Tüm P3 deneyleri şu an tek tohumla (`s0`) yürütülmüştür; çok-tohumlu (`3` seed) doğrulama ve Boolean→Mod-7 yığın aktarımı açık sonraki adımdır.
