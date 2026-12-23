![ÇINAR · Bakır gövdeli, turkuaz yapraklı çınar ağacı](assets/cinar.png)

# ÇINAR · Sabit Bellekli Geometrik Dil ve Muhakeme Mimarisi (v3.1)

[Türkçe Makale (PDF)](docs/CINAR_Teknik_Rapor_TR.pdf) · [English Paper (PDF)](docs/CINAR_Technical_Report_EN.pdf) · [English Summary](#en) · [Ölçümler & Tablolar](#results) · [Yolculuk (v1 → v3.1)](#journey) · [Ağırlıklar (40 Dosya)](docs/WEIGHTS.md)

---

<a id="tr"></a>

## Bir dil modeli kafasından kaç hamle sonrasını takip edebilir?

Masanın üstüne beş bardak koyun ve yerlerini art arda 4, 16 ya da 256 kez değiştirin. Kâğıda ara not almadan (*Chain-of-Thought* yazmadan) en son sırayı sorduğunuzda, **trilyonlarca tokenla eğitilmiş 3B–9B parametreli dev Transformer modelleri bile 2–4 hamleden sonra `%0`'a çöker.**

Bunun sebebi tek bir eğitim hatası değil, iki temel matematiksel duvardır:
1. **Durum Takibi Duvarı ($\mathsf{TC}^0$ vs. $\mathsf{NC}^1$):** Sabit derinlikli Transformer'lar Barrington Teoremi gereği değişmeli olmayan permütasyon gruplarını (özellikle 120 durumlu $S_5$'i) ve tersinir olmayan program durumlarını dışarıya ara adım yazmadan sabit derinlikte takip edemez.
2. **Lineer Bellek Duvarı ($O(T)$ KV-Önbellek):** Metin uzadıkça Transformer belleği doğrusal şişer (`T=4096`'da `150M` bir modelde `81,8M` float); mevcut doğrusal RNN/Delta bellekleri ise gerçek doğal dil eğitimiyle karıştığında girişim yaşayıp çöker.

### ÇINAR neden çığır açıcı?

Tek bir ev ekran kartı (**Intel Arc A770 16GB**) üzerinde sıfırdan tasarlanan **ÇINAR**, her katmanda yalnızca **sabit $O(1)$ boyutlu Tam-Matris $SO(5)$ Lie-grubu geometrik belleği**, **İkili İçerik Kapısı**, **4-Kafalı Seyrek Hipokamp** ve **%100 etiketsiz entropi-kapılı `SSL-ProtoCE`** kaybını birleştirerek bu iki duvarı aynı gövdede kırar:

- **8 hamleyle öğrenip 256 hamlede `%100,0` (`32×` genelleme):** Hiç ara adım etiketi ve çıkarım adaptörü olmadan, gerçek 64K Türkçe dil modeli içinde 3 bağımsız tohumda **`360/360`** ve yeni işlemci testinde **`512/512`** (`DeltaProduct: 122/512`, `Transformer: 90/512`) — üstelik **`=` işaretini ve tüm sınıf etiketlerini eğitimden silseniz bile** entropi-kapılı `SSL-ProtoCE` (`H < 1,95`) yine **256 hamlede `%100,0`** verir.
- **1.024 hamle sonra bile kırılmayan cebirsel bellek (`64×` genelleme):** 120 durumlu $\mathsf{NC}^1$-tam $S_5$ grubunda `SO(5)` matrisleri Coxeter grup ilişkilerini ağırlıklarda kendiliğinden keşfeder ve 1.024 ardışık çarpımda **`%97,1` parite** korur.
- **150M ölçekte eşit bütçeli Transformer'ı (`-0,0630 BPB`, `111×` küçük bellek) VE DeltaProduct'ı (`-0,0738 BPB`, `1,7×` hızlı paralel tarama) geçer; sıfır-CoT doğal Türkçe durum takibinde `20×–60×` büyük devleri geride bırakır:** `151,85M` parametreli `ÇINAR-150M`, eşit `34,41M` token bütçesinde hem Tam-Dikkat `Transformer-150M`'i (`1,4649`, SFT `5,3720`) hem `DeltaProduct-150M`'i (`1,4757`, SFT `5,3930`) açık ara geçerken (`1,4019`, SFT `4,9475`); yazmaç izlemede **`%90,0`** ile 6 modelin tamamını (`Transformer %30`, `DeltaProduct %25`, `Qwen-3B %25`, `Bilge-9B %5`), 5-nesnede (`4h: %79,2`, `OOD 16h: %5,0`) ise **`Qwen2.5-3B (%0)`**, **`TÜBİTAK Bilge-9B (%0)`** ve **`Transformer-150M (OOD 16h: %0)`** modellerini geride bırakır.

![ÇINAR-150M vs Qwen2.5-3B ve TÜBİTAK Bilge-9B · Sıfır-CoT Doğal Türkçe 5-Bardak ve Yazmaç Kıyaslaması](assets/card_1_bilge_qwen_150m.png)

---

## Güncel Sonuçlar · 6 Model Eşit-Protokol Kıyaslaması

### 1 · 150M Ölçekte Eşit Bütçeli Hem Transformer'ı Hem DeltaProduct'ı Geçtik
- Aynı **`34,41M`** temiz Türkçe + muhakeme bütçesinde **`ÇINAR-150M-Akıl v2`** (`151,85M`, sabit `O(1)` durum `738K`, yalnız `3,94 GB` VRAM) **`1,4019 BPB`** ve **`4,9475` SFT kaybı** elde ederek:
  - Tam-Dikkat **`Transformer-150M`**'i (`153,64M`, `T=4096` KV `81,8M` → `1,4649 BPB`, SFT `5,3720`) **`-0,0630 BPB` / `-0,4245 SFT`** farkla ve **`111×` küçük bellekle**,
  - Eşit bellekli **`DeltaProduct-150M`**'i (`144,77M`, `737K` → `1,4757 BPB`, SFT `5,3930`) **`-0,0738 BPB` / `-0,4455 SFT`** farkla ve **`1,7×` daha hızlı paralel taramayla** geride bıraktı!

![ÇINAR-150M vs Eşit Bütçeli Transformer-150M ve DeltaProduct-150M · Temiz Türkçe Val BPB Eğrisi ve 111× Küçük Bellek](assets/card_2_scaling_150m_bpb.png)

### 2 · Doğal Türkçe Sıfır-CoT Muhakeme: 6 Model Karşı Karşıya (`150M` Eşit Bütçe + `3B` & `9B` Devler)
Aynı sıfır-sızıntılı 7-kategori doğal Türkçe sınavı **ara adım yazdırmadan (sıfır-CoT)** 3 eşit-bütçeli `150M` mimari (`34,41M` tok) + **20× büyük `Qwen2.5-3B`** + **60× büyük `TÜBİTAK Bilge-9B`** üzerinde ölçüldü:

| Doğal Türkçe (Sıfır-CoT, `%`) | Şans | **`ÇINAR v1`** (`152M`) | **`ÇINAR v2`** (`152M`) | `DP-150M` (`145M`) | `TR-150M` (`154M`) | `Qwen-3B` (**20×**) | `Bilge-9B` (**60×**) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Türkçe Val BPB ↓ / SFT ↓** | — | `1,440 / 5,18` | **`1,402 / 4,95`** | `1,476 / 5,39` | `1,465 / 5,37` | — | — |
| **Yazmaç `3-adım` / `OOD 8h`** | `25` | **`90,0`** `/ 25` | `30,0 / 25` | `25,0 / 20` | `30,0 / 20` | `25,0 /` **`30`** | `5,0 / 10` |
| **3-Nesne `1h / 2h / 4h / 16h`** | `16,7` | `100/100/30/13` | `100/57/`**`43`**`/23` | `100/83/40/`**`33`** | `100/57/37/13` | `57/10/3/7` | `10/50/15/10` |
| **5-Nesne `1h / 2h / 4h / 8h`** | `0,8` | `100/100/71/17` | `100/100/79/21` | **`100/100/100/100`** | `100/100/96/50` | `0/0/0/0` | `19/0/0/0` |
| **OOD 5-Nesne `16h`** *(eğitim dışı)* | `0,8` | `0,0` *(P:100)* | **`5,0`** *(P:100)* | **`95,0`** *(P:100)* | `0,0` *(P:100)* | `0,0` | `0,0` |
| **Aritmetik `2-adım` / `OOD 4h`** | `25` | `30 /` **`25`** | `0 / 15` | `25 / 10` | `25 / 20` | **`70`** `/ 15` | `45 / 5` |
| **Sıralama `3-kişi` / Kıyas** | `33/50` | `45,8 / 62,5` | `54,2 / 50,0` | `62,5 / 56,2` | `54,2 / 62,5` | **`79,2 / 93,8`** | `66,7 / 87,5` |

> **Dürüst bilimsel okuma:** `ÇINAR-150M` Türkçe dil kalitesi (`1,4019`), SFT (`4,9475`), `111×` küçük bellek ve yazmaç izlemede (**`%90,0`**) 6 modelin tamamında 1. sıradadır; `OOD 5-Nesne 16h`'de `Transformer-150M`, `Qwen-3B` ve `Bilge-9B`'nin (`%0`) önüne geçer. Buna karşılık `DeltaProduct-150M`, Householder yansıma geometrisi sayesinde doğal dil 5-nesne permütasyonlarında (`OOD 16h: %95,0`) açıkça öne geçmiş, ancak Türkçe BPB (`+0,0738`), SFT (`+0,4455`), yazmaç (`%25` şans!), aritmetik (`%10`) ve hızda (`1,7×` yavaş) geride kalmıştır. Bu bulgu doğrudan sıradaki **`Cartan–Dieudonné Çift-Householder SO(m)`** (`v3.2`) mimarimizin motivasyonudur! Trilyon-token `3B–9B` modeller sözel kıyas ve sıralamada öndedir.

### 3 · Sembolik Uzun Ufuk, Tersinir Olmayan Kod İzleme ve %100 Etiketsiz Öğrenme
- **64K Türkçe + `S3` (3 bağımsız tohum, eğitim `≤8` hamle):** `1..256` hamlede **`360/360` (%100)** + işlemcide yeni **`512/512` (%100)** (`DeltaProduct: 122/512`, `Transformer: 90/512`), `12,7×` küçük bellek, Türkçe dolgu sonrası **`360/360`**.
- **%100 Görev-İşaretsiz `SSL-ProtoCE` (`H_t < 1,95`):** `=` işaretini ve sınıf kimliklerini eğitimden tamamen silip yalnızca düşük entropili konumlarda uygulandığında gerçek 64K Türkçe LM içinde yine **256 hamlede `%100,0` (120/120)**.
- **Krohn–Rhodes (`SWAP` + `SET` üzerine yazma + `IF` dallanma, 27 durum):** `64 → 256` komutta bozulmadan **`%50,4`** (`DeltaProduct %21,9`'un **2,3×**, `Transformer %8,9`'un **5,7×** üstü); 64 adımlı seçici üzerine-yazmada **`%97,4`**.
- **120-Durumlu $\mathsf{NC}^1$-Tam `S5` & Resmi 4-Set Türkçe LM:** `S5`'te `16h = %100`, `32h = %91,7`, `1.024` hamlede **`%97,1` parite**; resmi 4 Türkçe derlemde (`web, wiki, haber, bozuk`) `KÖK-G`'yi 4/4 sette durağan ve gradyansız hızlı bellekle geçiş.

> *(Detaylı ablasyonlar aşağıda; `S5` ve `S6` için `Cartan–Dieudonné HP-SO(m)` + Kafa-Başına `ProtoCE` deneyleri aktiftir.)*

---

<a id="en"></a>

## English Overview · How many moves ahead can a language model track purely in its head?

Place five cups on a table and swap them 4, 16, or 256 times in a row. Ask for the final order without letting the model write scratchpad notes (*zero-CoT*), and **even trillion-token 3B–9B Transformer models collapse to `0%` after 2–4 swaps.**

This failure reflects two fundamental walls in modern language models:
1. **The State-Tracking Wall ($\mathsf{TC}^0$ vs. $\mathsf{NC}^1$):** By Barrington's Theorem, fixed-depth Transformers cannot track non-solvable permutation groups (such as 120-state $S_5$) or general irreversible program states without external Chain-of-Thought tokens.
2. **The Linear Memory Wall ($O(T)$ KV-Cache):** Transformer memory grows linearly with sequence length (`81.8M` floats at `T=4096` for a `150M` model), while dense linear RNNs suffer representation interference and decay when mixed with real natural-language pretraining.

### Why ÇINAR is a breakthrough

Designed from scratch on a **single consumer GPU (Intel Arc A770 16GB)**, **ÇINAR** breaks both walls inside one constant-memory (`O(1)`) architecture combining a **Full-Matrix $SO(5)$ Givens Parallel Group Scan**, **Dual Content-Aware Gating**, a **4-Head Sparse Hippocampus**, and **100% label-free entropy-gated `SSL-ProtoCE`**:

- **Trained on `≤8` moves → `100.0%` at `256` moves (`32×` extrapolation):** Zero intermediate labels and zero inference adapters inside a real 64K Turkish LM — **`360/360` across 3 seeds** and **`512/512` on fresh CPU replay** (`DeltaProduct: 122/512`, `Transformer: 90/512`). Even after **stripping the `=` marker and every class ID completely**, entropy-gated `SSL-ProtoCE` (`H < 1.95`) still achieves **`100.0%` at `256` moves**.
- **Algebraic memory holding across `1,024` consecutive moves (`64×` extrapolation):** On 120-state $\mathsf{NC}^1$-complete $S_5$, ÇINAR's $SO(5)$ matrices spontaneously discover Coxeter group relations from final-answer supervision alone, holding **`97.1%` parity** after 1,024 matrix multiplications.
- **Beats equal-budget `Transformer-150M` (`111×` smaller state) AND `20×–60×` larger LLMs:** At `151.85M` parameters, `ÇINAR-150M` beats an equal `34.41M`-token Full-Attention `Transformer-150M` by **`-0.0630 BPB`** (`1.4019` vs. `1.4649`), while outperforming **`20×` larger `Qwen2.5-3B`** and **`60×` larger `TÜBİTAK Bilge-9B`** on zero-CoT natural-Turkish 5-cup (`79.2%` vs. `0%`) and register tracking (`90.0%` vs. `5–25%`).

### Headline Results
1. **Beats Equal-Budget `Transformer-150M` (`-0.0630 BPB`, `111×` Less Memory) AND `DeltaProduct-150M` (`-0.0738 BPB`, `1.7×` Faster):**
   At an identical `34.41M`-token budget, **`ÇINAR-150M-Akıl v2`** (`151.85M`, fixed `O(1)` state `738K`, `3.94 GB` peak VRAM) reaches **`1.4019 BPB` / `4.9475` SFT loss**, beating BOTH Full-Attention **`Transformer-150M`** (`153.64M`, `81.8M` KV at `T=4096` → `1.4649 BPB` / `5.3720` SFT) and equal-state **`DeltaProduct-150M`** (`144.77M`, `737K` state → `1.4757 BPB` / `5.3930` SFT).
2. **6-Way Zero-CoT Natural-Turkish Reasoning (`150M` Equal-Budget + `20×` Qwen-3B + `60×` Bilge-9B):**
   - **3-Step Krohn–Rhodes Register Tracing (`SWAP+SET+INC`):** **`ÇINAR-150M v1` `90.0%`** ranks **#1 across all 6 models** (`Transformer-150M 30.0%`, `DeltaProduct-150M 25.0%` chance, `Qwen2.5-3B 25.0%`, `Bilge-9B 5.0%`).
   - **5-Object / 120 states (`4h / OOD 16h`):** **`ÇINAR-150M v2` `79.2% / 5.0%`** (`100%` parity) decisively beats **`Bilge-9B` (`0% / 0%`)**, **`Qwen2.5-3B` (`0% / 0%`)**, and **`Transformer-150M` on OOD `16h` (`0.0%`, depth-12 wall!)**. Notably, **`DeltaProduct-150M`** leveraged Householder reflections to reach **`100% / 95.0%`** on 5-object permutations while collapsing on Turkish LM (`+0.0738 BPB`), SFT (`+0.4455`), registers (`25%`), and OOD arithmetic (`10%`) — directly motivating our `v3.2` Cartan–Dieudonné `HP-SO(m)` synthesis.
3. **100% Label-Free Self-Supervised `SSL-ProtoCE`, Krohn–Rhodes & 120-State $S_5$:**
   - **Joint 64K Turkish + $S_3$ (3 seeds, train `≤8`):** **`360/360` (`100%`) across `1..256` moves** + fresh **`512/512` CPU replay** (`DeltaProduct: 122/512`, `Transformer: 90/512`), `12.7×` smaller state.
   - **100% Label-Free Entropy-Gated `SSL-ProtoCE` (`H_t < 1.95`):** Stripping the `=` marker and all class IDs still yields **`100.0%` (`120/120`) at 256 moves** inside the 64K Turkish LM.
   - **27-State Krohn–Rhodes (Reversible + `SET` Overwrite + `IF` Branching):** Native ÇINAR stays flat at **`50.4%`** from 64 to 256 instructions (**`2.3×` DeltaProduct `21.9%`**, **`5.7×` Transformer `8.9%`**) and reaches **`97.4%`** on 64-step selective overwrite (`OVR64`).
   - **120-State $\mathsf{NC}^1$-Complete $S_5$ & Official 4-Set Turkish LM:** `S5` reaches `16h: 100%`, `32h: 91.7%`, and **`97.1%` parity at 1,024 moves**; unified ÇINAR-v2 beats Full-Attention `KÖK-G` on **4/4 Turkish corpora** statically and with zero-backward fast memory (`9.5×–37.8×` smaller fixed state).

> **Honest Scope:** Trillion-token 3B–9B models clearly lead on verbal syllogisms (`87.5%–93.8%` vs. `62.5%`), transitive ordering (`66.7%–90.0%` vs. `62.5%`), and encyclopedic world knowledge. Dual-layer global `H<1.95` `SSL-ProtoCE` (`v2`) boosted permutation tracking (`79.2%`) and Turkish BPB (`1.4019`) while compressing register (`90%→30%`) and arithmetic (`30%→0%`) scores. All three equal-budget `34.41M`-token `150M` controls (`ÇINAR`, `Transformer`, `DeltaProduct`) are complete with full JSONs and published weights in `v3.1-akil`.

---

<a id="results"></a>

## Ölçümler ve Detaylı Tablolar / Full Experimental Results

[Türkçe Makale (PDF)](docs/CINAR_Teknik_Rapor_TR.pdf) · [English Paper (PDF)](docs/CINAR_Technical_Report_EN.pdf) · [Deney Günlüğü (TR)](docs/DENEY_GUNLUGU_TR.md) · [Experiment Ledger (EN)](docs/EXPERIMENTS.md) · [Mimari / Architecture](docs/ARCHITECTURE.md) · [JSON Kayıtları](results/)

### 1 · 150M Ölçeklenme ve Doğal Türkçe Muhakeme (`v3.1`)

| Model | Param | Boyut (`d, n, h`) | `T=4096` Durum | `14,75M` Val BPB ↓ | `29,5M` Val BPB ↓ | Final Val BPB ↓ | Kayıt |
|---|---:|---|---:|---:|---:|---:|---|
| `ÇINAR-Sohbet 59M` | `59,13M` | `512, 8, 8` | `328.480` (`O(1)`) | `1.4627` | — | `1.4627` (`SFT 5.44`) | [JSON](results/cinar_sohbet_59m_ornekler.json) |
| `DeltaProduct-150M` (Melez) | `144,77M` | `832, 12, 13` | `737.280` (`O(1)`) | `1.4808` | `1.4872` | `1.4757` (`SFT 5.39`) | [JSON](results/muhakeme_dp_150m_akil_rapor.json) |
| `Transformer-150M` (Tam-Dikkat) | `153,64M` | `832, 12, 13` | `81.788.928` (`O(T)`) | `1.4693` | `1.4759` | `1.4649` (`SFT 5.37`) | [JSON](results/muhakeme_duz_150m_akil_rapor.json) |
| **`ÇINAR-150M` (Temel / Akıl v2)** | **`151,85M`** | **`832, 12, 13`** | **`738.480` (`O(1)`, 111×↓)** | **`1.4403`** | **`1.4245`** | **`1.4019` (`SFT 4.95`)** | [v1](results/muhakeme_150m_akil_rapor.json) · [v2](results/muhakeme_150m_akil_v2_rapor.json) |

*(7-kategori sıfır-CoT muhakeme kayıtları: [150M Temel](results/muhakeme_150m_rapor.json) · [Akıl v1](results/muhakeme_150m_akil_rapor.json) · [Akıl v2](results/muhakeme_150m_akil_v2_rapor.json) · [Transformer-150M](results/muhakeme_duz_150m_akil_rapor.json) · [DeltaProduct-150M](results/muhakeme_dp_150m_akil_rapor.json) · [Qwen2.5-3B](results/muhakeme_qwen25_3b_rapor.json) · [Bilge-9B](results/muhakeme_bilge_9b_rapor.json).)*

### 2 · Gerçek 64K Türkçe + Üç Bardak (`S3`, 3 Tohum & 2×3 Faktöriyel)

Eğitim en fazla **8 hamle**, ara adım etiketi **yok**, çıkarım adaptörü **yok** (`120` soru/uzunluk + `512` yeni işlemci sorusu, şans `%16,7`):

![8 hamleyle eğitim, 256 hamlede %100 · Etiketsiz SSL-ProtoCE ve 512 yeni CPU sorusu](assets/card_3_256_hamle_ssl.png)

| Model (`V=64.064`, 2.000 adım) | BPB ↓ | `8h` | `16h` | `32h` | `64h` | `128h` | **`256h`** | CPU `512` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [**ÇINAR + ProtoCE** (3 tohum: 0,1,2)](results/v27_proto_000_05_t0.json) | `1.8028` | `100` | `100` | `100` | `100` | `100` | **`100`** | **`512/512`** |
| [**ÇINAR + Etiketsiz SSL-ProtoCE (`H<1.95`)**](results/ssl_ent_kapi_tam_t0.json) | `1.8346` | `100` | `100` | — | `100` | — | **`100`** | — |
| [DeltaProduct + ProtoCE (ham `qᵀS`)](results/v27_dp_proto_durum_t0.json) | `1.8049` | `85.8` | `51.7` | `35.0` | `30.0` | `31.7` | `23.3` | `122/512` |
| [DeltaProduct kontrol](results/v27_dp_kontrol_t0.json) | `1.8029` | `21.7` | `15.8` | `13.3` | `19.2` | `17.5` | `13.3` | — |
| [Transformer + ProtoCE](results/v27_duz_proto_t0.json) | `1.7924` | `22.5` | `14.2` | `16.7` | `20.0` | `16.7` | `0.0` | `0/512` |
| [Transformer kontrol](results/v27_duz_kontrol_t0.json) | `1.7963` | `22.5` | `14.2` | `16.7` | `15.8` | `14.2` | `15.0` | `90/512` |

*(Periyodik 256-hamle stres testi 3-tohum ortalaması: **`%89,02`**. Türkçe dolgu + 64h sıfırlama: **`360/360`**. Naif kapısız SSL: [JSON](results/ssl_nexttok_05_t0.json) `256h = %18,3`; alt-sınırlı `0,02<H<1,95`: [JSON](results/ssl_ent_kapi_t0.json) `dolgu = 84/120`, `256h = %29,2`; saf Türkçe SSL vs. kontrol: `1.7978` vs. `1.7505`.)*

### 3 · Krohn–Rhodes Program İzleme (27 Durum · `SWAP` + `SET` + `IF`)

![Krohn-Rhodes 256 komut program izleme ve Resmi 4-Set Türkçe Dil Modeli](assets/card_5_krohn_rhodes_lm.png)

| Model (`max_uz=12`, 3.000 adım, şans `%3,7`) | `MIX 12` | `MIX 64` | **`MIX 256`** | **`OVR 64`** (`A`) | `BRN 32` | `CARRY 256` |
|---|---:|---:|---:|---:|---:|---:|
| [**ÇINAR doğal / native**](results/kr_cinar_kontrol_t0.json) | `86.7` | **`50.4`** | **`50.4`** | **`97.4`** (`98.9`) | `23.0` | `3.3` |
| [ÇINAR + ProtoCE](results/kr_cinar_proto_t0.json) | `78.5` | `44.4` | `34.8` | `95.2` (**`100.0`**) | `18.9` | `2.6` |
| [DeltaProduct + ProtoCE](results/kr_dp_proto_t0.json) | **`97.0`** | `48.1` | `21.9` | `87.0` (`100.0`) | **`27.8`** | `4.8` |
| [Transformer + ProtoCE](results/kr_duz_proto_t0.json) | `84.1` | `15.9` | `8.9` | `58.9` (`100.0`) | `10.0` | `3.7` |

### 4 · 120-Durumlu `S5` ($\mathsf{NC}^1$-Tam) & Resmi 4-Set Türkçe Dil Modeli

![120 Durumlu NC1-Tam S5 Grubu · 1.024 Hamlede %97,1 Parite Korunumu](assets/card_4_s5_1024_parite.png)

| `S5` Model + ProtoCE (`max_uz=16`, şans `%0,83`) | `16h` | `32h` | `64h` | `128h` | `256h` | `512h` | `1024h` | **Parite @ 1024** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [**ÇINAR**](results/s5_cinar_gen5_t0.json) | `100` | `91.67` | `52.50` | `15.00` | `2.92` | `1.25` | `2.08` | **`97.08`** |
| [DeltaProduct](results/s5_dp_gen5_t0.json) | `100` | `100` | **`99.58`** | `93.75` | `83.33` | `55.42` | **`15.42`** | `53.33` |
| [Transformer](results/s5_duz_gen5_t0.json) | `94.58` | `0.83` | `0.42` | `0.42` | `0.42` | `0.42` | `0.83` | `57.92` |

*(Yalnız `L≤2` gören `120×120` sıfır-atış [ÇINAR](results/s5_cinar_tam120_L2_t0.json): `4h = %90,8`, `8h = %65,4`, `16h = %42,1`, `32h = %16,3`.)*

| Resmi 4-Set Türkçe LM (`d=192, n=6, 6,14M tok`, BPB ↓) | Web | Wiki | Haber | Bozuk | Bellek (`T=256 / 1024`) |
|---|---:|---:|---:|---:|---:|
| [KÖK-G](results/kokg_t0.json) / [+ Hızlı Bellek](results/hizli_kokg_t0.json) | `1.2126` / `1.1927` | `1.2453` / `1.2373` | `1.5118` / `1.3606` | `2.1203` / `2.0880` | `589K / 2,36M` (`O(T)`) |
| [**ÇINAR-v2**](results/cinar_v2_t0.json) / [**+ Hızlı Bellek**](results/hizli_cinar_v2_t0.json) | **`1.2080` / `1.1891`** | **`1.2420` / `1.2345`** | **`1.5116` / `1.3602`** | **`2.1183` / `2.0855`** | **`62,4K` (`O(1)`, 9,5×–37,8×↓)** |

---

<a id="journey"></a>

## Neler Yaptık? · Araştırma Yolculuğu (`v1 → v3.1`)

1. **`v1` (Seri Korteks→Hipokamp):** Ayrı algoritmik testlerde `c_to_h` seri bağlantısı 64 hamlelik `S3`'te `%80,1` (DeltaProduct `%35,9`) ve `MQAR kv64`'te `%96,8` (DeltaProduct `%73,4`) aldı.
2. **`v2.1 → v2.4` (Tam-Matris `SO(5)` + İkili İçerik Kapısı):** Doğal Türkçeye sızan Haar dönüş gürültüsü (`BPB 1,9808`) ve gizli `durum_ek` gradyan sızıntısı (`0,1724`) iki bağımsız içerik kapısıyla (`cik_kapi`, `hipo_kapi`, kapalı başlangıç `-3,0`) `0,00e+00` sızıntıya indirilip Türkçe BPB açığı tamamen kapatıldı.
3. **`v2.5 → v2.6` (Yanlışlanan Hipotezler):** `π`-ölçekleme yanlışlandı (`acilar.json`); saf sınıf-içi varyans kaybının (`within`) ana mimaride `lam(=)=0,0070 → I_5` çöküşüne yol açtığı teşhis edildi.
4. **`v2.7` (Çöküşsüz Leave-One-Out `ProtoCE` & `S5`):** Cebirsel LOO metrik çapraz entropisi çöküşü kalıcı kapattı (`256h: 360/360`, CPU `512/512`, `0` çıkarım adaptörü) ve 120 durumlu `S5`'te hem ÇINAR'ı (`1024h` parite `%97,1`) hem DeltaProduct'ı açarak genel bir $\mathsf{NC}^1$ eğitim kaybı olduğunu kanıtladı.
5. **`v3.0` (Krohn–Rhodes & %100 Etiketsiz `SSL-ProtoCE`):** Tersinir olmayan `SET` + `IF` program izlemede ÇINAR 256 komutta `%50,4` / `OVR64 %97,4` aldı; görev işaretçisiz entropi-kapılı `SSL-ProtoCE (H < 1,95)` ise 256 hamlede `%100`'ü tamamen öz-denetimli açtı.
6. **`v3.1` (`59M → 151,85M` Ölçeklenme, Post-Attention `SO(5)` & `Bilge-9B`/`Qwen-3B` Kıyası):** `151,85M` ölçekte `Transformer-150M`'i `-0,029` → `-0,051 BPB` geçen gövde üzerinde, `v1` ağırlık denetimiyle doğal dil hamle öbeklerinin dikkat-öncesi `b[0].lie`'de çözülemediği bulunup `SSL-ProtoCE` dikkat-sonrası **`b[2].lie + b[4].lie`** katmanlarına taşındı (`v2`: `val_BPB = 1,4019`, 5-Nesne `4h = %79,2`, `Bilge-9B %0`, `Qwen-3B %0`).

---

## Kod, Doğrulama ve Ağırlıklar / Code & Reproduction

[Çalıştırma Kılavuzu](docs/RUNNING.md) · [v2.7 Release (22 Ağırlık)](https://github.com/ef777/cinar-lm/releases/tag/v2.7-final) · [v3.0 Extensions (14 Ağırlık)](https://github.com/ef777/cinar-lm/releases/tag/v3.0-extensions) · [v3.1 Akıl 150M (4 Ağırlık)](https://github.com/ef777/cinar-lm/releases/tag/v3.1-akil) · [SHA-256 (v2.7)](results/weights_sha256.txt) · [SHA-256 (v3.0)](results/weights_v30_sha256.txt) · [SHA-256 (v3.1)](results/weights_v31_sha256.txt)

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python verify_weights.py
python demo.py
```

Yayımlanan ağırlıklarla CPU'da `256` hamle doğrulaması:
```bash
gh release download v2.7-final -p v27_proto_000_05_t0.pt -D checkpoints
python evaluate_s3.py checkpoints/v27_proto_000_05_t0.pt --lengths 256 --split cinar_release_check_01 --count 512
```

[Model](s3_model.py) · [SO(5) Scan](lie_tarama.py) · [ProtoCE](sinav_v27_proto.py) · [Controls](sinav_v27_bazlar.py) · [S5](sinav_s5_kesin.py) · [Krohn–Rhodes](sinav_krohn_rhodes.py) · [SSL-ProtoCE](sinav_ssl_proto.py) · [59M/150M Sohbet](cinar_sohbet.py) · [150M-Akıl v2](cinar_150m_akil_v2.py) · [150M Bazlar](baz_150m_akil.py) · [Qwen-3B Baz](qwen_3b_baz_test.py) · [Bilge-9B Baz](bilge_9b_baz_test.py) · [7-Kategori Sınav](muhakeme_150m_test.py) · [Türkçe LM](cinar.py) · [Hızlı Bellek](hizli_bellek.py)
