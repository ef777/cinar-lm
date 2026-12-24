![ÇINAR · Bakır gövdeli, turkuaz yapraklı çınar ağacı](assets/cinar.png)

# ÇINAR v4 · Çok-Cebirli Geometrik Bellek, Paralel Yığın ve Gizli Yineleme Mimarisi

[Türkçe Makale · 10 Sayfa (PDF)](docs/CINAR_Teknik_Rapor_TR.pdf) · [English Paper · 10 Pages (PDF)](docs/CINAR_Technical_Report_EN.pdf) · [v4 Ana Sentez](research/v4/V4_MASTER_SUMMARY.md) · [v4-LM & Kod Raporu](research/v4/V4_LM_INTEGRATION_REPORT.md) · [English Overview](#en) · [Ölçümler & Tablolar](#results) · [Tarihsel Yolculuk (v1 → v4)](#journey) · [Ağırlıklar (52 Dosya)](docs/WEIGHTS.md)

---

<a id="tr"></a>

## ÇINAR v4 Nasıl Bir Mimari? · Dış Araçsız, Doğrudan Sinir Katmanlarında Çok-Cebirli Muhakeme

Standart Transformer'lar tek bir mekanizmaya — bağlam uzunluğuyla doğrusal şişen $O(T)$ dikkat (KV-önbellek) — yaslanır. Bu yapı metin işlemede çok güçlüdür ama iki temel duvara çarpar: **sabit derinlikte durum takibi çöküşü ($\mathsf{TC}^0$ vs. $\mathsf{NC}^1$)** ve **uzun bağlamda bellek patlaması**.

Tek bir tüketici ekran kartı (**Intel Arc A770 16 GB**) üzerinde sıfırdan geliştirilen **ÇINAR v4**, dış Python yorumlayıcı ya da sembolik araç çağırmadan **her hesaplama türünün gerektirdiği cebirsel yapıyı doğrudan dil modelinin öğrenilebilir sinir ağı katmanlarına** yerleştiren **çok-cebirli (multi-algebraic) hibrit bir mimaridir**:

```text
Girdi Tokenları (V = 64.064 Türkçe + Kod)
   │
   ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  ÇINAR v4 Gövdesi (`CinarV4LM`, 22M Prototip ↔ 160,5M Türkçe & Kod Modeli)  │
│                                                                              │
│  1. Tersinir Geometrik Bellek (V3.2): Anchored / Polar HP-SO(m) (det = +1)  │
│     └─ S3/S5/S6/S7 simetrik grupları · izometrik O(log₂ T) paralel tarama   │
│                                                                              │
│  2. Tersinmez Monoid + Slot Yönlendirici (P1 · MonoidSlotCore):              │
│     └─ Sütun-stokastik monoid S_m + K=8 değer yuvası (O(log₂ T) afin tarama) │
│     └─ Değişken atama, kopyalama, üzerine yazma, sıfırlama                   │
│                                                                              │
│  3. Kesin O(log₂ T) 2-Geçişli Paralel Türevlenebilir Yığın (P3 · SoftStack): │
│     └─ A_t = p0 I + p1 S↓ + p2 S↑ + p3 (I - e0 e0ᵀ) -> 5,83× XPU hızlanması! │
│     └─ İç içe parantez, Boolean/aritmetik önceliği ve kod blokları (1,15 KB) │
│                                                                              │
│  4. Dar-Pencere SWAX (W=64) + 4-Kafalı Seyrek Hipokamp + İkili İçerik Kapısı │
│     └─ Doğal Türkçe dil modelleme kalitesini korur (adım-0 0,0000 BPB kaybı) │
│                                                                              │
│  5. Ağırlık-Paylaşımlı Gizli Düşünme Bloğu (P5 · LatentRecurrentRefiner):    │
│     └─ h_{k+1} = h_k + gate(h_k,x0) * SwiGLU(Norm(h_k) + W_inj x0)           │
│     └─ Sıfır CoT tokenıyla çıkarımda ayarlanabilir derinlik k ∈ {0,1,2,4,8}  │
└──────────────────────────────────────────────────────────────────────────────┘
   │  (+ Bağımsız doğrulanmış sürekli fizik/geometri çekirdekleri:
   │     P2 Bilineer Lie-Exp SO(3)/SE(3) · P6 Symplectic Leapfrog CinarSympNet)
   ▼
Logitler / Doğrudan Türkçe Yanıt / Çalışan Python Kodu (6,3 GB Peak VRAM)
```

### ÇINAR v4'te Neleri Başardık? (v3.2 → v4 Atılımları)

1. **Doğrudan 160,5M Türkçe Dil Modeline Cerrahi Entegrasyon (`cinar_150m_v4_sft.pt`, `6,3 GB` VRAM):**
   - Korunan `V3.2-150M` ağırlıkları `unexpected=0` ile **1'e-1 aktarıldı** (`adım-0 val_BPB = 1,6445 == 1,6445`).
   - **Temiz Türkçe `val_BPB` gerilemek yerine `-0,0511` BPB iyileşti (`1,6445 → 1,5934`)** — üstelik Faz 1'de V3.2 gövdesi `%100` dondurulmuşken bile `1,6011`'e düştü!
   - 6-alan doğal Türkçe muhakeme (`permütasyon, değişken, aritmetik, Boolean, 2B/3B geometri, graf`): V3.2'nin `IID %0,48 / OOD %0,0` skorundan **`IID %38,89` / `OOD %30,00`** seviyesine sıçradı (`nl_bool OOD = %76,7`, kenar-kısayolsuz `nl_graph OOD = %56,7`).
   - **Test-Zamanı Gizli Düşünme (`k_think`):** Sıfır CoT tokenıyla **`k=0: %4,67` → `k=1..4: %30,67` (`+26,0` puan!)**.
2. **Dış Araçsız Python Kod Yürütme, Kod Üretme, Algoritma Geliştirme ve Hata Düzeltme (`cinar_150m_v4_code.pt`, `6,2 GB` VRAM):**
   - Yalıtılmış deterministik birim-test doğrulayıcısıyla (`verify_python_function`, yalnız değerlendirmede!) **4-alan Kod IID `%82,5`** (`code_gen = %100,0`, `code_algo = %100,0`, `code_fix = %100,0`, tek-geçiş `code_exec = %30,0`) ve görülmemiş ad/sabit/döngü uzunluklarında **katı Kod OOD `%25,0`** (`35 / 30 / 25 / 10%`) — korunan `V3.2-150M` bazı `%0,0 / %0,0`!
   - Temiz Türkçe `val_BPB = 1,6083` (hâlâ V3.2'den iyi!), V3.2 `3-nesne 16h` `%10,0 → %26,7` (**`2,7×`**), `5-nesne 4h` `%58,3 → %66,7` (`parite %100`).
3. **Kesin $O(\log_2 T)$ Paralel Türevlenebilir Yığın (`5,83×` XPU Hızlanması) + Küçük LM Ablasyonu (`22M`):**
   - Yığın push/pop/update geçişini kesin $K\times K$ kaydırma-matris afin yarıgrubuna çevirip `parallel_affine_scan` ile çözerek A770 XPU hızını **`1.491 → 8.697 tok/s`** yaptık.
   - Eşit bütçeli 22M Türkçe LM ablasyonunda **`cinar_v4_full`**, **`5,28×` daha az durum belleğiyle** (`595 KB` = `201 KB` sabit + `1,15 KB` yığın + `393 KB` SWA KV vs. Transformer `3,15 MB`) hem Türkçe `val_BPB`'de (`2,0362` vs. `2,0404`) hem OOD muhakemede (**`%22,50` vs. `%17,08`**, görülmemiş değişken `nl_vars OOD = %30,0` vs. V3.2 `%12,5`) birinci oldu.
4. **P1–P6 Çok-Cebirli Temel Çekirdekler & Görev-ID'siz `P4-v2` Birleşik Çekirdek (`39/39` Birim Test PASS):**
   - **P1 (`T5` & `SlotMonoidRouter`):** 3.125-durumlu tersinmez $T_5$'te `800 B` bellekle `L≤16 → 2.048h (128×)` `s0=%95,9`, `s1=%93,6` (`DeltaProduct %2,15`, `Transformer %0`); `SlotMonoidRouter` (`9,5K` param) 6 OOD değişken rejiminde **3/3 tohum `%100,00 ± 0,00`** (`GRU %0`).
   - **P2 (`SO(3)` & `SE(3)`):** Sıfır Rodrigues formülüyle **`144 B` `SO(3)`** 3/3 tohumda `L256=0,205°`, **`L4096=0,866°`** (`GRU 49,7°`, `Transformer 134,7°`); `SE(3)` (`192 B`) `L1024=1,12° / tr 0,322`.
   - **P3 (`SoftStack`):** Saf öğrenilen yığınla `Dyck-2 d64=%99,80` (`9,5 KB`; `GRU %50`), `Boolean d64=%90,62`; açıkça bildirilen `HardStackPrior` ile `Mod-7 d64=%95,51`.
   - **P4-v2 (Görev-ID'siz `%98,14` Ortak Çekirdek):** İçerik-kapılı paralel `HP-SO(6) + Monoid` ile `cos(g_S5, g_T4) ≈ 0`; **`S5(256)=%98,44`**, **`SO3(256)=0,266°`**, **`Dyck(32)=%100,0`**, eğitimde HİÇ görülmemiş bileşimlerde **`Comp1 (Dyck16→SO3-64) = %100,0 (0,000°)`** ve **`Comp2 (T4-64→S5-64) = %96,88`** (`UnifiedGRU %48,1 / %8,6`).
   - **P5 (Gizli Yineleme):** 3/3 tohumda `OOD N=48, d=24` graf erişilebilirliğinde **`k=1..16: %50,0` → `k=32..128: %100,00 ± 0,00` (`+50` puan)** (`2,3×` büyük Transformer: `%75,8`).
   - **P6 (Fizik · `CinarSympNet`):** Sıfır `sin/cos` formülüyle doğrusal-olmayan sarkaçta `T=1.000` enerji hatası **`0,00624`** (`HNN-RK4`'ten `4,5×`, `MLP`'den **`125×`**, `PureSO2`'dan **`168×`** iyi).

![ÇINAR-150M vs Qwen2.5-3B ve TÜBİTAK Bilge-9B · Sıfır-CoT Doğal Türkçe 5-Bardak ve Yazmaç Kıyaslaması](assets/card_1_bilge_qwen_150m.png)

---

<a id="results"></a>

## Güncel Ölçümler ve Detaylı Tablolar (`v4.0` + Korunan `v2.7–v3.2` Bulguları)

### 1 · ÇINAR v4 Çok-Cebirli Temel Çekirdekleri (`P1 → P6`, `39/39` Birim Test PASS)

| Aşama | Matematiksel Yapı | ÇINAR v4 Çekirdeği & Durum Belleği | Doğrulanmış OOD Sonucu | Eşit/Büyük Bazlar | Rapor |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **P1a** | Tersinmez monoid $T_5$ (`3.125` durum) | Sütun-Stokastik $\mathcal{S}_m$ (`800 B`) | `2.048h`: `s0=%95,9`, `s1=%93,6`, `s2=%42,6` (ort. `%77,3`) | `DP`: `%2,15` · `GRU`: `%2,15` · `TF`: `%0,0` | [P1](research/v4/P1_REPORT.md) |
| **P1b** | Değişken Atama / Kopya / Takas OOD | `SlotMonoidRouter` (`9,5K` param) | **3/3 tohum 6 OOD rejim: `%100,00 ± 0,00`** | `GRU` (`20×`): Değer `%0,0`, Yazmaç `%1,56` | [P1](research/v4/P1_REPORT.md) |
| **P2a** | Sürekli 3B dönme $SO(3)$ *(0 Rodrigues)* | Sıfır-Sapmalı Bilineer Lie-Exp (`144 B`) | **3/3 tohum `L256=0,205°` · `L4096=0,866°`** | `GRU`: `49,7°` · `DP`: `130°` · `TF`: `134,7°` | [P2](research/v4/P2_REPORT.md) |
| **P2b** | 3B Katı Cisim $SE(3) = SO(3)\ltimes\mathbb{R}^3$ | Homojen Yarı-Direkt Tarama (`192 B`) | `L256: 0,535°/0,080` · **`L1024: 1,12°/0,322`** | `SO(4)`: `86,3°/7,25` · `GRU`: `132°/10,9` | [P2](research/v4/P2_REPORT.md) |
| **P3** | Hiyerarşik Bellek (`Dyck-2`, `Bool`, `Mod-7`) | Entropi `SoftStack` (`9,5 KB`) + açık `HardPrior` | Saf: `Dyck d64=%99,8`, `Bool=%90,6` · HardP: `Mod-7=%95,5` | `GRU`: `Dyck %50,0`, `Mod-7 %20,3` | [P3](research/v4/P3_REPORT.md) |
| **P4-v2** | 4-Alan Ortak + 2 Görülmemiş Bileşim | İçerik-Kapılı `CinarUnifiedV2` (`%98,1` ortak, **notid**) | **`S5 %98,4` · `SO3 0,266°` · `Dyck %100` · `Comp1 %100` · `Comp2 %96,9`** | `UnifiedGRU`: `S5 %0,4`, `Comp1 %48,1`, `Comp2 %8,6` | [P4](research/v4/P4_REPORT.md) |
| **P5** | Test-Zamanı Gizli Yineleme (`k=1..128`) | Tropikal Max-Pool `CinarRecurrentReasoner` | **3/3 tohum `OOD N48 d24`: `50% → 100,00 ± 0,00%`** | `FixedDepthTF` (`2,3×`): `%75,78` | [P5](research/v4/P5_REPORT.md) |
| **P6** | Doğrusal-Olmayan Sarkaç *(0 `sin/cos`)* | `CinarSympNet` (Symplectic Leapfrog) | **3/3 tohum `T=1.000`: `dE = 0,00624`** (`OOD dt2×: 0,054`) | `HNN-RK4`: `4,5×` · `MLP`: `125×` · `SO2`: `168×` | [P6](research/v4/P6_PHYSICS_REPORT.md) |

### 2 · Küçük Dil Modeli Kontrollü Ablasyonları (`21–23M`, `V=64.064`, Eşit `3,69M` Token, A770 XPU)

| Varyant (`d=256, n=6`, `L=256` bellek) | Param (`+v4`) | Sabit Çekirdek | Dinamik Yığın | Dikkat KV | Peak VRAM | Hız (`tok/s`) | **Türkçe `val_BPB` ↓** | **IID Ort ↑** | **`nl_vars` OOD ↑** | **OOD Ort ↑** |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| [`transformer`](results/v4/v4_lm_small/small_lm_transformer_s0.json) | 21,22M (`0`) | 0 B | 0 B | 3.145.728 B | 2.934 MB | 12.971 | 2,0404 | %50,4 | %17,5 | %17,08 |
| [`cinar_v32`](results/v4/v4_lm_small/small_lm_cinar_v32_s0.json) | 21,95M (`0`) | 199.360 B | 0 B | 393.216 B | 3.261 MB | 6.665 | **2,0282** | %50,8 | %12,5 | %20,83 |
| [`cinar_v4_monslot`](results/v4/v4_lm_small/small_lm_cinar_v4_monslot_s0.json) | 22,21M (`+261K`) | 201.024 B | 0 B | 393.216 B | 3.343 MB | 6.292 | **2,0285** | %50,8 | **%22,5** (`+10`) | %20,83 |
| [**`cinar_v4_full`**](results/v4/v4_lm_small/small_lm_cinar_v4_full_s0.json) | 22,90M (`+943K`) | 201.024 B | **1.152 B** | 393.216 B | 3.482 MB | 6.207 | **2,0362** | **%51,7** | **%30,0** (`+17,5`) | **%22,50** (`+5,4`) |

### 3 · 150M Cerrahi Ölçekleme (`160,5M`) — Doğal Dil Muhakemesi ve Kod Görevleri (Sıfır Dış Araç!)

| Metrik (`V=64.064`, A770 XPU `bf16`, `L=256`) | **V3.2-150M (Korunan Baz)** | [**ÇINAR v4-150M-SFT**](results/v4/v4_lm_150m/cinar_150m_v4_eval.json) | [**ÇINAR v4-150M-Code**](results/v4/v4_lm_code/cinar_150m_v4_code_eval.json) |
| :--- | :---: | :---: | :---: |
| **Temiz Türkçe `val_BPB` ↓** | `1,6445` | **`1,5934` (`-0,0511`↓)** | **`1,6083` (`-0,0362`↓)** |
| **6-Alan NL Muhakeme (IID / OOD %)** | `%0,48 / %0,00` | **`%38,89 / %30,00`** (`bool OOD %76,7`) | `— / %23,33` |
| **Test-Zamanı Gizli Düşünme (`k_think` OOD)** | *—* | **`k=0: %4,67` → `k=1..4: %30,67` (`+26,0`!)** | *—* |
| **Kod Yürütme `code_exec` (IID / OOD %, sıfır-CoT)** | `%0,0 / %0,0` | *—* | **`%30,0 / %10,0`** |
| **Kod Üretme `code_gen` `pass@1` (IID / OOD %)** | `%0,0 / %0,0` | *—* | **`%100,0 / %35,0`** |
| **Algoritma `code_algo` `pass@1` (IID / OOD %)** | `%0,0 / %0,0` | *—* | **`%100,0 / %30,0`** |
| **Hata Düzeltme `code_fix` `pass@1` (IID / OOD %)** | `%0,0 / %0,0` | *—* | **`%100,0 / %25,0`** |
| **V3.2 Regresyon (`5N-4h` / `5N-parite` / `3N-16h`)** | `%95,8 / %100 / %10,0` | `%58,3 / %100 / %20,0` | **`%66,7 / %100 / %26,7` (`2,7×`!)** |
| **Ayrık Bellek (`Sabit / Dinamik Yığın / SWA KV`)** | `388 KB / 0 B / 2,56 MB` | **`400 KB / 1,15 KB / 2,56 MB`** | **`400 KB / 1,15 KB / 2,56 MB`** |
| **Peak VRAM / Parametre** | `~6,1 GB / 152,2M` | **`6,31 GB / 160,51M` (`+8,34M v4`)** | **`6,20 GB / 160,51M`** |

### 4 · Korunan `v3.1 / v3.2` 150M 6-Model Kıyaslaması (`150M` Eşit Bütçe + `3B` & `9B` Devler)

![ÇINAR-150M vs Eşit Bütçeli Transformer-150M ve DeltaProduct-150M · Temiz Türkçe Val BPB Eğrisi ve 111× Küçük Bellek](assets/card_2_scaling_150m_bpb.png)

| Doğal Türkçe (Sıfır-CoT, `%`) | Şans | **`ÇINAR v3.2`** (`152M`) | **`ÇINAR v1/v2`** (`152M`) | `DP-150M` (`145M`) | `TR-150M` (`154M`) | `Qwen-3B` (**20×**) | `Bilge-9B` (**60×**) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Türkçe Val BPB ↓ / SFT ↓** | — | **`1,408 / 4,946`** | **`1,402`** `/ 4,948` | `1,476 / 5,393` | `1,465 / 5,372` | — | — |
| **5-Nesne `1h / 2h / 4h / 8h`** | `0,8` | `100/100/`**`95,8`**`/25` | `100/100/79/21` | **`100/100/100/100`** | `100/100/95,8/50` | `0/0/0/0` | `19/0/0/0` |
| **Yazmaç `3-adım` / `OOD 8h`** | `25` | `40,0 / 20` | **`90,0`** *(v1)* `/ 25` | `25,0 / 20` | `30,0 / 20` | `25,0 /` **`30`** | `5,0 / 10` |
| **Aritmetik `2-adım` / `OOD 4h`** | `25` | **`55,0 / 30,0`** | `30 / 25` | `25 / 10` | `25 / 20` | **`70`** `/ 15` | `45 / 5` |
| **Kıyas / Sıralama (`3k / OOD5`)** | `50 / 33` | **`75,0` / `62,5 (30)`** | `62,5 / 54,2 (20)` | `56,2 / 62,5 (25)` | `62,5 / 54,2 (25)` | **`93,8` / `79,2 (90)`** | `87,5 / 66,7 (50)` |

### 5 · Sembolik Uzun Ufuk: `S3` (`256h %100`), `S5` (`8.192h`), `S6` (`720` Durum), `S7` (`5.040` Durum) & Krohn–Rhodes

![S5 (120), S6 (720) ve S7 (5.040 Durum) · ÇINAR Anchored/Polar HP-SO(n+1) vs DeltaProduct](assets/card_4_s5_1024_parite.png)

| Grup & Model (`0` gömülü kural, `O(log₂ T)` vs `O(T)`) | Bellek | `16h` | `64h` | `256h` | `512h` | **`1.024h`** | **`2.048h`** | **`4.096h / 8.192h`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`S3` + 64K TR · ÇINAR + ProtoCE / Etiketsiz SSL (`H<1,95`)** | `41K` | `100` | `100` | **`100,0`** | `512/512` *(CPU)* | — | — | — |
| **`S5` (`120` durum) ÇINAR `HP-SO(6) k=1` (3 tohum ort.)** | **`576` (`14×↓`)** | **`100`** | **`99,0`** | **`94,7`** | **`95,8`** | **`95,41`** | **`96,11`** | **`100,0 / 98,44`** *(CPU t0)* |
| `S5` DeltaProduct + ProtoCE | `8.192` | `100` | `99,6` | `83,3` | `55,4` | `15,42` *(P:53)* | — | — |
| **`S6` (`720` durum) ÇINAR `Anchored HP-SO(7)` (2 tohum ort.)** | **`784` (`42×↓`)** | **`100`** | **`99,8`** | **`99,8`** | **`100,0`** | **`95,63`** *(P:100)* | **`77,29`** *(P:99,8)* | — |
| `S6` DeltaProduct + ProtoCE | `32.768` | `100` | `97,9` | `88,8` | `63,8` | `25,42` *(P:48,8)* | `10,42` *(P:52,9)* | — |
| **`S7` (`5.040` durum) ÇINAR `Polar HP-SO(8)` (2 tohum ort.)** | **`1.024` (`32×↓`)** | **`100`** | **`92,5`** | **`89,2`** | **`88,8`** | `74,4` *(**P:86,1**)* | **`43,54`** *(P:73,8)* | **`8,59`** *(P:66,4, CPU t0)* |
| `S7` DeltaProduct + ProtoCE | `32.768` | `100` | `92,1` | `87,1` | `89,6` | `77,1` *(P:83,8)* | `35,00` *(P:59,6)* | `1,56` *(P:50,8, CPU)* |

> **Dürüst Sınırlar (Şeffaflık Notu):**
> 1. `160,5M` ÇINAR v4 toplam ~`40M` tokenla eğitilmiş bir araştırma prototipidir; genel-amaçlı açık-uçlu sohbet ve SWE-bench/HumanEval düzeyinde yazılım geliştirme için `100M–1B+` token ön-eğitim gerekir.
> 2. Kod OOD testinde (`%25,0` katı `pass@1`) model çoğu örnekte doğru algoritma gövdesini ve görülmemiş sabitleri üretmesine rağmen görülmemiş fonksiyon adı yerine eğitimdeki `def coz(...)` adını yazarak `missing_fn` hatası almıştır.
> 3. `P3 Mod-7` (`%95,5`) açıkça bildirilen `HardStackPrior` önseliyle elde edilmiştir; `P4-v2` yığın bileşeninde tohum-1 `%49,6`'ya takılmıştır (`1/2` tohum `%100`); `5`-tohum finalleri, `T6` yüksek-rank ve `P6` cebir/PySR kolları `NOT RUN`'dır.

---

<a id="en"></a>

## English Overview · ÇINAR v4: Multi-Algebraic Geometric Memory, Parallel Soft Stacks & Latent Refinement

Built from scratch on a **single consumer GPU (Intel Arc A770 16GB)**, **ÇINAR v4** evolves constant-memory geometric state tracking (`v1–v3.2`) into a **multi-algebraic language and reasoning architecture** where every mathematical core operates **directly as a learnable neural layer inside the residual stream (zero external tools)**:

- **Six Proven Core Families (`P1–P6`, `39/39` unit tests PASS):**
  - **P1 (Irreversible Monoid & Variable Routing):** Column-Stochastic Monoid $\mathcal{S}_m$ (`800 B` state) hits `95.9% / 93.6%` at `2,048` steps (`128×` train length) on 3,125-state $T_5$ (`DeltaProduct 2.15%`, `Transformer 0.0%`); `SlotMonoidRouter` (`9.5K` params) achieves **`100.00 ± 0.00%` across 3/3 seeds** on all 6 OOD variable/value regimes (`GRU 0.0%`).
  - **P2 (Continuous 3D Lie Geometry, zero Rodrigues):** Bilinear Lie-Exp `SO(3)` (`144 B`) hits **`0.205°` at `L=256`** and **`0.866°` at `L=4,096`** over 3/3 seeds (`GRU 49.7°`, `Transformer 134.7°`); homogeneous `SE(3)` (`192 B`) hits `1.12° / tr 0.322` at `L=1,024`.
  - **P3 (Hierarchical Memory):** Entropy-sharpened learned `CinarSoftStack` reaches **`99.80%` on `Dyck-2 d64`** (`9.5 KB`) and `90.62%` on `Boolean d64` (`GRU 50%`); explicitly-disclosed `HardStackPrior` reaches `95.51%` on `Mod-7 d64`.
  - **P4-v2 (Task-ID-Free Unified Core, `98.14%` Shared):** Content-gated parallel `Anchored HP-SO(6) + Monoid` orthogonalizes shared gradients (`cos ≈ 0`), reaching **`S5(256)=98.44%`**, **`SO3(256)=0.266°`**, **`Dyck(32)=100.0%`**, and zero-shot unseen cross-domain compositions **`Comp1=100.0% (0.000°)`** and **`Comp2=96.88%`** (`UnifiedGRU 48.1% / 8.6%`).
  - **P5 (Latent Recurrent Depth):** Tropical Max-Pool `CinarRecurrentReasoner` climbs **`50.0% → 100.00 ± 0.00%` (`+50 pts`, 3/3 seeds)** on `OOD N=48, d=24` (`2.3×` deeper Transformer: `75.8%`).
  - **P6 (Physics / Symplectic):** Formula-free `CinarSympNet` achieves **`dE=0.00624`** over `T=1,000` nonlinear pendulum steps (`4.5×` better than `HNN-RK4`, **`125×`** better than `MLP`).
- **Direct LM & Code Integration (`CinarV4LM`, `22M` Ablations → `160.5M` Surgical Grafting):**
  - **Exact $O(\log_2 T)$ Two-Pass Parallel Shift-Matrix Soft Stack:** Casting differentiable stack push/pop/update into an exact $K\times K$ affine scan boosted A770 XPU throughput **`5.83×` (`1,491 → 8,697 tok/s`)** using only **`1,152 B`** dynamic stack memory.
  - **22M Equal-Budget Turkish Ablations (`3.69M` tokens):** `cinar_v4_full` (`595 KB` total state vs. Transformer's `3.15 MB` — **`5.28×` smaller**) leads on clean Turkish BPB (`2.0362` vs. `2.0404`), IID (`51.7%`), overall OOD (`22.50%` vs. `17.08%`), and unseen-variable OOD (`30.0%` vs. V3.2 `12.5%`).
  - **160.5M `ÇINAR v4-LM` & `v4-Code` (`6.3 GB` VRAM, zero V3.2 weight overwrites):** 1-to-1 surgical grafting (`unexpected=0`, step-0 BPB `1.6445 == 1.6445`) **improves clean Turkish BPB to `1.5934` (`-0.0511`)**, unlocks **`+26.0` pts** from latent thinking (`k_think 0→1: 4.7%→30.7%`), lifts 6-domain NL reasoning from `0.48% / 0.0%` to **`38.9% IID / 30.0% OOD`**, and achieves **`82.5% IID` (`100%` gen/algo/fix, `30%` zero-CoT exec) / `25.0%` strict OOD `pass@1`** on unit-test-verified Python coding (`V3.2-150M: 0.0%`) while preserving `val_BPB = 1.6083` and boosting `3-obj 16h` `2.7×` (`10% → 26.7%`).

---

<a id="journey"></a>

## Neler Yaptık? · Tarihsel Araştırma Yolculuğu (`v1 → v4.0`)

1. **`v1` (Seri Korteks→Hipokamp):** `S3 64h %80,1`, `MQAR kv64 %96,8`.
2. **`v2.1 → v2.4` (Tam-Matris `SO(5)` + İkili İçerik Kapısı):** Doğal Türkçeye sızan Haar gürültüsü ve gizli `durum_ek` gradyan sızıntısı (`0,00e+00`) kapatıldı.
3. **`v2.5 → v2.7` (Çöküşsüz LOO `ProtoCE`):** Gerçek 64K Türkçe + `S3` 3 tohumda `1..256h %100` (`360/360`), CPU `512/512`.
4. **`v3.0` (Krohn–Rhodes & %100 Etiketsiz `SSL-ProtoCE`):** Tersinmez `SET+IF` program izlemede `%50,4` (`2,3×` DP); entropi-kapılı `SSL-ProtoCE (H<1,95)` ile görev işaretsiz `256h %100`.
5. **`v3.1` (`151,85M` 6-Model Kıyaslaması):** Eşit `34,41M` tokenda hem `Transformer-150M` (`-0,063 BPB`, `111×` küçük bellek) hem `DeltaProduct-150M` (`-0,074 BPB`) geçildi; 5-nesne & yazmaçta `20× Qwen-3B` ve `60× Bilge-9B` geride bırakıldı.
6. **`v3.2` (`Anchored/Polar HP-SO(n+1)` + Kafa-Başına `ProtoCE`):** `S5` `4.096h %100 / 8.192h %98,44`, `S6` (`720` durum) `1.024h %95,63`, `S7` (`5.040` durum) `32×` küçük bellekle `DeltaProduct` üstü; `ÇINAR-150M v3.2` rekor `SFT 4,9465` ve 5-nesne `4h %95,8`.
7. **`v4.0` (Çok-Cebirli Çekirdekler `P1–P6` + Görev-ID'siz `P4-v2` + 160,5M Doğrudan LM & Kod Entegrasyonu):** Tekil permütasyon grubundan 6 cebirsel aileye (`T5`, `SlotMonoidRouter`, `SO(3)/SE(3)`, `SoftStack`, `RecurrentRefiner`, `SympNet`) ve doğrudan sinir katmanı olarak 160,5M Türkçe Dil & Python Kod modeline (`val_BPB 1,5934`, `Kod IID %82,5 / OOD %25,0`, `5,83×` paralel yığın hızlanması) geçildi.

---

## Kod, Doğrulama ve 52 Yayınlanmış Ağırlık / Code, Verification & 52 Checkpoints

[Çalıştırma Kılavuzu](docs/RUNNING.md) · [**v4.0 LM & Code (6 Ağırlık)**](https://github.com/ef777/cinar-lm/releases/tag/v4.0-lm-code) · [v3.2 Geometri (6 Ağırlık)](https://github.com/ef777/cinar-lm/releases/tag/v3.2-geometri) · [v3.1 Akıl 150M (4 Ağırlık)](https://github.com/ef777/cinar-lm/releases/tag/v3.1-akil) · [v3.0 Uzantılar (14 Ağırlık)](https://github.com/ef777/cinar-lm/releases/tag/v3.0-extensions) · [v2.7 Final (22 Ağırlık)](https://github.com/ef777/cinar-lm/releases/tag/v2.7-final) · [v4 SHA-256](results/weights_v4_sha256.txt)

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v    # 39/39 unit tests PASS
python verify_weights.py

# ÇINAR v4-LM ağırlıklarını indirip inceleme:
gh release download v4.0-lm-code -p cinar_150m_v4_code.pt -D checkpoints
gh release download v4.0-lm-code -p cinar_150m_v4_sft.pt -D checkpoints

# ÇINAR v4 çekirdek ve LM/Kod eğitimlerini yeniden üretme:
python research/v4/p4_unified/p4_v2_gated.py --d 128 --steps 2400 --seed 1
python research/v4/v4_lm/train_small_lm.py --variant cinar_v4_full --device xpu
python research/v4/v4_lm/train_150m_v4.py --device xpu
python research/v4/v4_lm/train_150m_v4_code.py --device xpu
```

[v4-LM Modülleri](research/v4/v4_lm/modules.py) · [v4 NL Görevleri](research/v4/v4_lm/nl_tasks.py) · [v4 Kod Görevleri](research/v4/v4_lm/code_tasks.py) · [P1 Monoid/Slot](research/v4/p1_monoid/) · [P2 SO(3)/SE(3)](research/v4/p2_geometry/) · [P3 SoftStack](research/v4/p3_hierarchy/) · [P4-v2 Ortak](research/v4/p4_unified/p4_v2_gated.py) · [P5 Yineleme](research/v4/p5_latent/) · [P6 SympNet](research/v4/p6_physics/) · [V3.2 Geometri](sinav_s5_s6_geometri.py) · [150M Sohbet](cinar_sohbet.py)
