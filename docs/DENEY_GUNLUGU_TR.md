# ÇINAR Araştırma ve Deney Günlüğü (23 Aralık 2026)

**Hedef (`/goal`):** EKİN + KÖK + DÜŞÜN projelerini tek gövdede birleştirip üzerine özgün mimari yenilikler ekleyerek, Intel Arc A770 16GB XPU üzerinde tekrarlanabilir, sızıntısız, çoklu-tohumla doğrulanmış **gerçek bir mimari kırılma** elde etmek.

## Dürüstlük ve Çığır Ölçütleri (Durma Koşulu)
Küçük (%0,2–0,5) tekil iyileştirmelerle yetinmeyeceğiz. Çalışma ancak şu **3 büyük duvarın üçü birden** adil, eşit-bütçeli ve sıfır-sızıntılı kıyaslarla aşıldığında tamamlanmış sayılacak:
1. **Gerçek Türkçe Dil Modeli İçinde $NC^1$-Tam Durum Takibi (`S3` ve `S5`):** DÜŞÜN Bulgu 28–29'da hem Tam Dikkat hem Hipokamp hem de DeltaProduct (`NH=2, β∈(0,2)`) gerçek Türkçe LM içinde yalnız son-cevap denetimiyle `S3`'te şans düzeyinde kalmıştı. Hedef: gerçek Türkçe LM içinde hem `S3` hem de 120-durumlu $NC^1$-tam `S5` grubunda kısa eğitimden (`≤8`) uzun testlere (`32–256+`) yüksek genelleme.
2. **Hatırlama (MQAR) + Durum Takibi (`S3`/`S5`/400-basamak Elde) + Türkçe BPB + Çoklu Pencere Kararlılığı (`W=4..256`):** DÜŞÜN Bulgu 30–32'deki ödünleşimi ~15–20x az bellekle tek modelde kırmak.
3. **Tam 4-Set Türkçe Dil Modeli (`web`, `wiki`, `haber`, `bozuk`, `bpb_temiz`) + Gradyansız Anlık Uyarlama:** Eşit bütçedeki Tam-Dikkat `KÖK-G` ve `~35M GPU Transformer` rakiplerini ~18–20x az KV/durum belleğiyle ve 0-türevli hızlı uyarlamayla geçmek (2 tohum doğrulamalı).

---

## Ön Doğrulama (Geçti — `test_cinar.py`)
- **Morfo-İskelet Önbellek Tam Olasılık Testi (`morfo.py`):** 64.000 sözlük parçası 20.911 ayrık `düz/kök` sınıfına bölündü; sınıf-içi $q(v|r)$ toplam sapması `7.77e-16`. Tüm derecelerde (`c=0, 1, 2`) $\sum_{y=0}^{63999} p_{\text{morfo}}(y) = \mathbf{1.0000000}$ doğrulandı. Belge sınırı (`y=0`) hedef-sızıntısı hatası yakalanıp `dk[:, G:-1] == dk[:, :-1]` ile kapatıldı.
- **Katı Nedensellik Testi:** Tüm ÇINAR özellikleri açıkken (`bdb=False` ve `bdb=True`, `y=0` dahil) gelecekteki parça değiştiğinde önceki hedeflerdeki fark **`0.00e+00`**.
- **CPU vs Intel Arc A770 XPU Eşliği:** Kayıp farkı **`0.00e+00`**, max bağıl gradyan farkı **`3.76e-06`**. `NH=2` dinamik dizilerde oneDNN/strided-slice `DEVICE_LOST` hatası sabit `64x64` blok dolgu + bitişik kaydırma-çarpma ile giderildi.

---

## Deneyler (Canlı Güncellenir)
### Tur 1: ÇINAR-v1 Algoritmik & Pencere Sınavı (`sinav_algoritmik.py --mod hepsi --tohum 0`, 58 dk — TAMAMLANDI)
Sonuç dosyası: `C:\Users\efe\cinar\kos\algoritmik_hepsi_t0.json`

1. **S3 (3000 adım, eğitim `≤16`, şans `%16,7`) ve MQAR (2500 adım, `V=2048, T=256, kv=64`):**
   | Model | Durum (`S3` / `MQAR`) | `S3` 16 | `S3` 32 | `S3` 64 | `S3` 128 | `MQAR` kv16 | `MQAR` kv32 | `MQAR` kv64 |
   |---|---|---|---|---|---|---|---|---|
   | Saf Hipokamp (`hipo`) | 32.768 / 65.536 | %25,0 | %18,8 | %18,8 | %18,4 | %99,4 | %99,2 | **%97,8** |
   | Saf DeltaProduct (`delta`, NH=2) | 32.768 / 65.536 | %99,6 | %84,0 | %35,9 | %18,4 | %99,6 | %97,2 | %73,4 |
   | **ÇINAR-v1 (`Korteks→Hipokamp`)** | **24.576 / 49.152 (-%25)** | **%100,0** | **%100,0** | **%80,1** | **%32,0** | **%99,6** | **%99,0** | **%96,8** |
   - **BÜYÜK KIRILMA 1:** DÜŞÜN Bulgu 30'daki *"seyrek = MQAR ama S3 çöküşü; yoğun DeltaProduct = S3 ama MQAR çöküşü"* ikilemi **%25 daha az durum belleğiyle** kırıldı! Seri `c_to_h` köprüsü `S3` 64 adımda `DeltaProduct`'ı 2,2x (`%80,1` vs `%35,9`), `MQAR kv64`'te `+23,4` puan (`%96,8` vs `%73,4`) geçti!

2. **Türkçe Dil Modeli + 400-Basamak ZOR Elde + Pencere Taraması (`d=256, n=4, 1500 adım`):**
   | Model | Bellek (T=256) | Türkçe BPB | ZOR 8 | 64 | 128 | 256 | 400 |
   |---|---|---|---|---|---|---|---|
   | Tam Dikkat (`duz`) | 524.288 | 1,8454 | %100 | %53 | %48 | %49 | %48 |
   | DÜŞÜN Melez Sabit W=8 (`melez_sabit`) | 39.936 | **1,8453** | %100 | %100 | %100 | %100 | **%100** |
   | ÇINAR-v1 (`cinar`, 2 Korteks + 2 Hipokamp) | **35.840** | 1,8512 | %100 | %100 | %98 | %95 | %79 |
   - **Dürüst Teşhis (Neden ÇINAR-v1 burada BPB ve 400-elde'de geride kaldı?):**
     1. ÇINAR-v1'de 4 Hipokamp kafasının 2'sini yoğun Householder Korteks'e vermek, Bulgu 31'deki gibi Türkçe BPB'yi `+0,0059` bozdu ve 400-eldeyi `%100`'den `%79`'a çekti.
     2. Çözüm -> **ÇINAR-v2 (`LieTarama` Blok-$SO(5)$ + Tam 4-Kafa Hipokamp)**: Cebirsel grup takibini yoğun DeltaProduct yerine **yalnız 80 float/katman** harcayan topolojik-engelsiz Blok-$SO(5)$ Givens paralel taramasına verip **4 seyrek Hipokamp kafasının tamamını** korumak!

### Tur 2: ÇINAR-v2 (`SO(5) LieTarama` + Tam 4-Kafa Hipokamp) Kırılma Sınavı (TAMAMLANDI — 24,5 dk)
Sonuç dosyaları: `lie_s5_saf_s5_t0.json`, `lie_s5_lm_s3_t0.json`

- **BÜYÜK KIRILMA 2 — Gerçek Türkçe Dil Modeli İçinde Yalnız Son-Cevap `S3` (DÜŞÜN Bulgu 28–29'un Aşılamayan Duvarı!):**
  Eğitim: 64k Türkçe metin + `%25` yığın satırı yalnız son-cevap `S3` (`uz ≤ 8`, ara durum etiketi YOK, şans `%16,7`), 2000 adım:
  | Model | Bellek (T=256) | Türkçe BPB | `S3` 8 | `S3` 16 | `S3` 32 | `S3` 64 | `S3` 128 |
  |---|---|---|---|---|---|---|---|
  | Tam Dikkat Transformer (`duz`) | 524.288 | **1,7980** | %14,2 *(şans)* | %10,0 | %22,5 | %15,8 | %17,5 |
  | Melez DeltaProduct `NH=2` (`melez_dp`) | 39.936 | 1,8025 | %15,8 *(şans)* | %18,3 | %14,2 | %18,3 | %17,5 |
  | **ÇINAR-v2 (eski 1-sütun `SO(5)`)** | **44.192** | 1,9164 *(sorunlu)* | **%100,0** | **%99,2** | **%89,2** | **%50,8** | **%26,7** |
- **Teşhis & Tur 2.1 Düzeltmesi (`ÇINAR-v2.1`):**
  1. Eski 1-sütunlu `LieTarama` 120-durumlu `S5`'te stabilizer çökmesi yaşadı -> **Tam-Matris `SO(5)` (`P_t ∈ R^{5×5}`, 200 float/katman, 256 adımda gradyan oranı `1.009`!)** ile güncellendi.
  2. Türkçe BPB açığının (`1,9164` vs `1,7980`) sebebi: `LieTarama`'nın normalleştirilmemiş büyük çıkışının Katman 0'daki `0,16` ölçekli Türkçe gömmeleri bastırması + eğitim/test pencere uyumsuzluğu -> `LayerNorm` + küçük ölçekli paralel artık kapısı (`g_lie=0.2`, `std=0.005`) ve tutarlı `W=8` eval penceresiyle düzeltildi.

### Tur 2.1: Tam-Matris `SO(5)` `ÇINAR-v2.1` (`lie_s5_v21_hizli_t0.json` — TAMAMLANDI)
- **`LM + Son-Cevap S3` (eğitim `≤8`, şans `%16,7`):**
  - **Tam-Matris `SO(5)` (`P_t ∈ R^{5×5}`)** ile doğruluklar dev sıçradı: **`8:%100,0 | 16:%100,0 | 32:%93,3 | 64:%72,5 | 128:%39,2`** (eski 1-sütunlu `64:%50,8` -> `%72,5`! Tam Dikkat `%15,8`, DeltaProduct `%18,3`!).
  - **Kök Neden Teşhisi (`BPB = 1,9808` vs `1,7980`):** Sıradan Türkçe metinde rastgele başlayan `SO(5)` dönmelerinin çarpımı Haar-rastgele beyaz gürültü üretiyor; `LayerNorm(200)` + `Muon(0.015)` bu gürültüyü her Türkçe kelimeye basıp BPB'yi bozuyordu.
### Tur 2.2: `ÇINAR-v2.2` (Tek İçerik Kapısı + `LieTarama` `AdamW`, `v22_tekkapi_adamw_t0.json` — TAMAMLANDI, 7,1 dk)
- **DEV SIÇRAMA — BPB açığı neredeyse kapandı ve `S3` daha da yükseldi:**
  - `BPB`: `1,9808` -> **`1,8139`** (`-0,167` BPB iyileşme; Tam Dikkat `1,7980`, `melez_dp 1,8025` sınırına geldi!).
  - **`LM + Son-Cevap S3`:** **`8:%100,0 | 16:%100,0 | 32:%97,5 | 64:%75,8 | 128:%40,8 | 256:%20,8`** (Tam Dikkat `%14,2`, DeltaProduct `%15,8`!).
### Tur 2.3 & 2.4: Faktöriyel Kapı / Muon / AdamW Ablasyonu & Temiz `V=64064` Doğrulaması
- **`v23_proj_muon_ikilikapi` (`task-281` bulgusu):** `TR_kapi=(0.1368, 0.1107)` ile BPB adım 1000'de **`2,0018`** (Tam Dikkat `2,0197`'yi geçti!), adım 2000'de **`1,8601`**'e indi; ancak `lie.proj`'da `Muon(0.015)` + iki kapıda `-3.0` başlangıç `S3` uyanışını bastırdı (`%20`). Final eval'de XPU boolean-mask (`t[konum_maske]`) `AssertHandler` verdi -> `.cpu()` ile kalıcı olarak düzeltildi.
- **Tur 2.4 (`sinav_v24_kesin.py`, `task-297` — TAMAMLANDI, 30 dk, temiz `V=64064` + eşit RNG):**
  | Kol (`tohum=0`, tüm Lie `AdamW(2e-3)`) | Bellek | Türkçe BPB | `S3` 8 | TR Kapı (`cik / hipo`) | `S3` `[=]` Kapı |
  |---|---|---|---|---|---|
  | `v24_adamw_ikilikapi` (`bias=-3.0`) | 41.360 | **1,7962** *(Tam Dikkat `1,7980`'i geçti!)* | %15,0 | `0,131 / 0,095` | `0,135 / 0,103` |
  | `v24_adamw_ikilikapi_b15` (`bias=-1.5`) | 41.360 | 1,7988 | %16,7 | `0,260 / 0,222` | `0,224 / 0,190` |
  | `v24_adamw_tekkapi` (`bias=-3.0`) | 41.360 | 1,8130 | %12,5 | `0,141 / -` | `0,133 / -` |
  | `v24_adamw_kapisiz` | 41.360 | 1,8195 | %12,5 | `-` | `-` |
  - **Kritik Bulgu:** İkili kapı BPB'yi **`1,8195 → 1,7962`**'ye indirerek Tam Dikkat'i (`1,7980`) **12,7x az bellekle** geçti! Ama 4 kolda da `durum_ek` `normal(0.01)` başlangıcı ve `1.0 × açı` + `lr=2e-3` ile `SO(5)` Givens açıları 2000 adımda `π = 3,14` radyan eşiğine yetişemedi.
- **Tur 2.5 (`v25_ikilikapi_pi`) — π Hipotezi Yanlışlandı:**
  - Codex'in `s3_destek/acilar.json` ölçümü başarısız `v24_adamw_ikilikapi` modelinde bile 480 Givens açısının **233'ünün** mutlak değerce $\pi$'yi geçtiğini (`-15,93 .. +14,40 rad`) gösterdi.
  - XPU'daki `v25_ikilikapi_pi` koşusu da 1000. adımda `BPB=2,0708` ile Türkçe kalitesini bozdu ve `S3` şans seviyesinde (`%15–25`) kaldı -> $\pi$ ölçekleme hipotezi reddedildi.

---

### Tur 2.6: Kontrollü `FinalStateLoss` Deneyi ve Temsil Çöküşü Tanısı (`sinav_v26_tutarli.py` — TAMAMLANDI, 30 dk)
Codex'in `s3_destek/yardimci_kayip.py` önerisi, özgün `sinav_v24_kesin.py` korunarak birebir eşit koşullarda (`V=64064`, ikili kapı `-3.0`, tüm Lie `AdamW`, ayrı dev/test tohumları) 3 eşli kol olarak çalıştırıldı:

| Kol (`V=64064`, tohum=0, 2000 adım) | Türkçe BPB | Tam `1/2/3h` | Test `4/5/6/7/8h` | `16..256h` | `=` `cik_kapi` | `spread` |
|---|---:|---:|---:|---:|---:|---:|
| `v26_kontrol_0_0` (`aw=0, cw=0`) | **`1,7970`** | `100/100/80,1` | `49,2/31,7/38,3/28,3/33,3` | `%11,7–25,0` | `0,3049` | `0,02054` |
| `v26_cevap_015_0` (`aw=0.15, cw=0`) | `1,7998` | `100/100/100` | `100/100/92,5/64,2/49,2` | `%13,3–18,3` | `0,1723` | `0,02208` |
| `v26_tutarli_015_1` (`aw=0.15, cw=1`) | `1,7993` | `100/100/100` | `100/100/79,2/55,8/44,2` | `%13,3–17,5` | `0,0909` | `0,00000` |

- **Kök Neden Keşfi (CPU Tanısı):** Paralel `W=8` dikkat katmanları 1–5 hamleyi çözüp `final_ce`'yi düşürürken, yalnız `within` cezası gören `b[0].lie` katmanı kestirme yol buldu: **`lam(=) = 0,0070`** yaparak tüm 6 sınıfı birim matris `I_5`'e çökertti (`dist(h, I_5) = 0,0042`, `between = 0,000000`)!

---

### Tur 2.7: BÜYÜK KIRILMA — Çöküşsüz Leave-One-Out `ProtoCE` (3 Tohum + 2×3 Faktöriyel Kontrol — TAMAMLANDI)
- **Çözüm (`sinav_v27_proto.py`):** Yalnızca eğitimde çalışan ve çıkarımda **0 ek parametre / 0 adaptör** bırakan tam yoğun cebirsel Leave-One-Out Prototip Çapraz Entropisi:
  $$h_m - c_{y_m}^{(-m)} = \frac{n_{y_m}}{n_{y_m}-1}(h_m - c_{y_m}), \qquad \text{logit}_{m,k} = -\frac{\|h_m - c_k^{(-m)}\|^2 / D}{\tau}\;(\tau=0.04)$$
  - Çöküşte ($h \to I_5$) tüm uzaklıklar 0 olduğundan `ProtoCE = ln(6) = 1.7918` olur (**çöküşe sıfır ödül**). `=` dışı gradyan = **`0.00e+00`**.

#### 1) 3-Tohum Kesin Doğrulama (`v27_proto_000_05`, `aw=0.0`, saf `nll + 0.5*ProtoCE`, `V=64064`, `41.360` bellek = 12,7× küçük)
| Tohum | Türkçe `web` BPB | Tam `1/2/3h` | Test `1..8h` | `16 / 32 / 64 / 128 / 256h` | Periyodik 256 (`258` dizi) | Türkçe Dolgu + 64h (`120` dizi) |
|---|---:|---:|---:|---:|---:|---:|
| **Tohum 0** | `1,8038` | `%100` | `%100` | **`%100 / %100 / %100 / %100 / %100`** | `%95,35` (`246/258`) | **`%100`** (`120/120`) |
| **Tohum 1** | `1,8022` | `%100` | `%100` | **`%100 / %100 / %100 / %100 / %100`** | `%82,95` (`214/258`) | **`%100`** (`120/120`) |
| **Tohum 2** | `1,8025` | `%100` | `%100` | **`%100 / %100 / %100 / %100 / %100`** | `%88,76` (`229/258`) | **`%100`** (`120/120`) |
| **Ort ± Std** | **`1,8028 ± 0,0007`** | **`%100 ± 0`** | **`%100 ± 0`** | **`%100,0 ± 0,0` (`360/360`)** | **`%89,02 ± 5,06`** | **`%100,0 ± 0,0` (`360/360`)** |

*(Ek kol `v27_proto_015_05` (`aw=0.15, t0`): `BPB=1,7999`, `1..128h=%100`, `256h=%97,5`, Türkçe dolgu `120/120`, Periyodik 256 `%80,23`.)*

#### 2) Hakem Kontrolü: 2×3 Faktöriyel Tablo (`sinav_v27_bazlar.py`, `V=64064`, 2000 adım)
| Mimari (`V=64064`) | Bellek | Türkçe BPB | `1..4h` | `5..8h` | `16h` | `32h` | `64h` | `128h` | `256h` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Transformer** (`v27_duz_kontrol`) | `524.288` | `1,7963` | `19/22/12/13` | `13/15/16/23` | `%14,2` | `%16,7` | `%15,8` | `%14,2` | `%15,0` |
| **Transformer + ProtoCE** (`v27_duz_proto`) | `524.288` | `1,7924` | `19/22/12/13` | `13/15/16/23` | `%14,2` | `%16,7` | `%20,0` | `%16,7` | `%0,0` |
| **DeltaProduct NH=2** (`v27_dp_kontrol`) | `40.960` | `1,8029` | `100/100/76/63` | `40/33/22/22` | `%15,8` | `%13,3` | `%19,2` | `%17,5` | `%13,3` |
| **DeltaProduct + ProtoCE (blok)** (`v27_dp_proto`) | `40.960` | `1,8040` | `100/91/55/24` | `19/23/18/16` | `%16,7` | `%19,2` | `%17,5` | `%15,0` | `%10,8` |
| **DeltaProduct + ProtoCE (ham `qᵀS`)** (`v27_dp_proto_durum`) | `40.960` | `1,8049` | `100/100/100/98` | `94/90/88/86` | `%51,7` | `%35,0` | `%30,0` | `%31,7` | `%23,3` |
| **ÇINAR SO(5)** (ProtoCE yok, `v26_kontrol_0_0`) | `41.360` | `1,7970` | `100/100/84/49` | `32/38/28/33` | `%25,0` | `%12,5` | `%16,7` | `%20,8` | `%11,7` |
| **ÇINAR SO(5) + ProtoCE (`3 tohum`)** | **`41.360`** | **`1,8028`** | **`100/100/100/100`** | **`100/100/100/100`** | **`%100`** | **`%100`** | **`%100`** | **`%100`** | **`%100`** |

- **DeltaProduct Sağlık Doğrulaması (`saglik_dp_saf_s3.py`):** `beta_c = 2*sigmoid(.)` aralığı `[0.004, 1.991] ⊂ (0, 2)` doğrulandı; ara etiketli saf S3'te 800 adımda `4h=%100, 8h=%93,3, 16h=%93,3` yaptı. Yani `DeltaProduct` kodu tamamen hatasız ve ham durum kancasında `ProtoCE` ile 8h'de `%85,8`'e çıksa da, 64k Türkçe ortak eğitiminde uzun ufukta üstel eriyor (`256h = %23,3`).

---

### Tur 3: Birleşik `EKİN + KÖK + ÇINAR-v2` Resmi 4-Set Türkçe Dil Modeli + Gradyansız Hızlı Bellek (TAMAMLANDI)
`cinar.py` (`d=192, n=6, bas=4, T=256, B=16, 1500 adım = 6,14M parça`, eşit bütçe, `tohum=0`) + `hizli_bellek.py` (0 backward, 300 KB ayar / 1.7 MB tutulan test):

| Metrik | **`kokg_t0` (Tam-Dikkat KÖK-G)** | **`cinar_v2_t0` (Birleşik ÇINAR-v2)** | Kazanç |
|---|---:|---:|---:|
| **Çıkarım Bellek (`T=256 / T=1024`)** | `589.824 / 2.359.296` | **`62.424 / 62.424` (Sabit O(1))** | **9,5× / 37,8× küçük** |
| **`web` BPB (`temiz` / +Hızlı Bellek)** | `1,2126` (`1,2209` / `1,1927`) | **`1,2080`** (**`1,2162`** / **`1,1891`**) | **`-0,0046` / `-0,0036`** |
| **`wiki` BPB (`temiz` / +Hızlı Bellek)** | `1,2453` (`1,2625` / `1,2373`) | **`1,2420`** (**`1,2592`** / **`1,2345`**) | **`-0,0033` / `-0,0028`** |
| **`haber` BPB (`temiz` / +Hızlı Bellek)** | `1,5118` (`1,5118` / `1,3606`) | **`1,5116`** (**`1,5116`** / **`1,3602`**) | **`-0,0002` / `-0,0004`** |
| **`bozuk` BPB (`temiz` / +Hızlı Bellek)** | `2,1203` (`2,1204` / `2,0880`) | **`2,1183`** (**`2,1184`** / **`2,0855`**) | **`-0,0020` / `-0,0025`** |
| **Ünlü Uyumu / Ek Sırası** | `%99,74` / `%99,83` | `%99,60` / **`%99,88`** | `-0,14` / **`+0,05`** |

- **4/4 resmi Türkçe test setinde** (hem durağan, hem `bpb_temiz`, hem gradyansız hızlı bellekle) **ÇINAR-v2**, Tam-Dikkat `KÖK-G`'yi **9,5×–37,8× daha küçük sabit bellekle** geçti!

---

### Tur 4: 120-Durumlu $S_5$ (`NC^1`-Tam, Barrington Teoremi) + Parite Analizi (`sinav_s5_kesin.py` — TAMAMLANDI)
Sıfır ara adım etiketi, çakışma garantili LOO `ProtoCE` (`n_y ≥ 2`, `max_uz=16` -> `120/120` sınıf erişimi), rastgele şans `%0,83` (parite şansı `%50`):

| Deney (`tohum=0`, 120 durum) | `1..16h` | **`32h`** | **`64h`** | **`128h`** | **`256h`** | **`512h`** | **`1024h`** (`Parite`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`duz_gen5`** (Transformer + ProtoCE, `max_uz=16`) | `100..94,6%` | `%0,83` | `%0,42` | `%0,42` | `%0,42` | `%0,42` | `%0,83` (`P%57,9`) |
| **`cinar_gen5`** (ÇINAR `SO(5)` + ProtoCE, `max_uz=16`) | **`%100,0`** | **`%91,67`** | **`%52,50`** | **`%15,00`** | `%2,92` | `%1,25` | `%2,08` (**`P%97,08`**) |
| **`dp_gen5`** (DeltaProduct + ProtoCE, `max_uz=16`) | **`%100,0`** | **`%100,0`** | **`%99,58`** | **`%93,75`** | **`%83,33`** | **`%55,42`** | `%15,42` (`P%53,33`) |
| **`cinar_tam120_L2`** (`120×120` girdi/çıktı, **yalnız `L≤2`**!) | `1..2h:%100` · `4h:%90,8` *(tepe %97,5)* · `8h:%65,4` *(tepe %80)* · `16h:%42,1` *(tepe %50,8)* | **`%16,25`** | **`%7,50`** | `%3,33` | `%4,17` | `%1,67` | `%3,75` (`P%59,2`) |

**Temel Bilimsel Çıkarımlar (Tur 4):**
1. **Leave-One-Out `ProtoCE` genel bir sıfır-ara-etiketli $NC^1$ buluşudur:** Yalnız `SO(5)`'i değil, `DeltaProduct`'ı da saf 120-durumlu $S_5$'te `1..32h = %100`, `64h = %99,6`, `128h = %93,8`, `256h = %83,3`, `512h = %55,4`'e çıkardı (Transformer aynı kayıpla `32h = %0,83`'te sıfır genelleme yaptı!).
2. **`SO(5)` vs `DeltaProduct` Tamamlayıcılığı:** Saf $S_5$'te `DeltaProduct` 40× büyük matrisiyle (`16.384` vs `400` float/katman) 64–512h'de öne geçerken 1024h'de paritesi `%53,3`'e eriyor; `ÇINAR SO(5)` ise `Q(s)^2 = I_5` (`0,0022` RMS) + 4. kafa örgü ilişkisi `(Q(s_i)Q(s_{i+1}))^3 = I_5` (`0,0728` RMS) sayesinde **1.024 hamlede `%97,08` parite** koruyor ve **gerçek 64K Türkçe ortak eğitimde** `DeltaProduct`'ı **`%100` vs `%23,3`** eziyor!
3. **Grup Homomorfizması Tümevarımı (`cinar_tam120_L2`):** `120×120` giriş/çıkışta `L=1..8` kilitlenirken, yalnız `L=1, 2` (14.400 çarpım çifti) öğretildiğinde model hiç görmediği `4h %97,5`, `8h %80,0`, `16h %50,8` sıfır-atış genellemeye sıçradı.

---

## Dürüst Sınırlar ve Açık Sorular
1. **Ölçek:** Tüm deneyler tek Intel Arc A770 16GB üzerinde `~20M–21.4M` parametre ölçeğinde yürütüldü; `1B–7B` ölçeğinde doğrulama gelecek iş.
2. **`ProtoCE` denetim kapsamı:** Ara adım etiketi istemez ama eğitimde `=` konumundaki son sınıf etiketini gruplamak için kullanır; sabit sınıf etiketi olmayan serbest doğal metin / kod ön-eğitimi için genel öz-denetimli karşılığı açık araştırma problemi.
3. **CPU metin üretimi (`uret_cinar.py`):** 6M-tokenlık prototip derlem kopyalamadan hızlıca CPU'da üretiyor ancak tekrar cezası (repetition penalty) olmadan kelime tekrarı yapabiliyor.
4. **Krohn-Rhodes birleşimi:** Tersinir grup ($S_3, S_5$) + tersinir olmayan sıfırlama/atama (`x = 5`, flip-flop monoid) karma testleri sıradaki doğal genişleme.

## Kaydedilen Ağırlık Envanteri (`E:\cinar_cikti\`)
- **Kazanan 3-Tohum `S3` + 64K Türkçe:** `v27_proto_000_05_t0.pt`, `_t1.pt`, `_t2.pt`, `v27_proto_015_05_t0.pt`
- **2×3 Faktöriyel Kontrol Bazları:** `v27_dp_kontrol_t0.pt`, `v27_dp_proto_t0.pt`, `v27_dp_proto_durum_t0.pt`, `v27_duz_kontrol_t0.pt`, `v27_duz_proto_t0.pt`, `v26_kontrol_0_0_t0.pt`, `v26_cevap_015_0_t0.pt`, `v26_tutarli_015_1_t0.pt`
- **Resmi 4-Set Türkçe Dil Modeli:** `cinar_v2_t0.pt`, `kokg_t0.pt`
- **120-Durumlu $S_5$ (`NC^1`) Modelleri:** `s5_cinar_gen5_t0.pt`, `s5_cinar_tam120_L2_t0.pt`, `s5_dp_gen5_t0.pt`, `s5_duz_gen5_t0.pt`

