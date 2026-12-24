# ÇINAR v4 — Genel Muhakemeye Geçiş ve 150M Dil Modeli Entegrasyonu: Ana Araştırma Sentez Raporu (`P1 → P6 + v4-LM + Code`)

> **Araştırma Sözleşmesi:** `E:\download\CINAR_V4_RESEARCH_AGENT.md` (Bölüm 0–10) + v4 Dil Modeli & Kod Entegrasyon Aşaması  
> **Dal:** `research/v4` (`main` @ `6a775ec` ve tüm 50 önceki ağırlık 0 bayt değiştirilerek korundu)  
> **Donanım:** Tek `Intel(R) Arc(TM) A770 Graphics` (16 GB VRAM, PyTorch `2.15.0+xpu`) + CPU fallback'leri açıkça belgeli  
> **Doğrulama:** Depo genelinde **39/39 birim testi PASS** (`python -m unittest discover -s tests`) — bağımsız deterministik referans çözücüler + yalıtılmış Python birim-test doğrulayıcısı (yalnız değerlendirmede, sıfır dış araç!).

---

## 1. Yönetici Özeti — ÇINAR v3.2'den ÇINAR v4 Çok-Cebirli Dil Modeline

ÇINAR v3.2, `5.040`-durumlu $\mathsf{NC}^1$-tam $S_7$ permütasyon grubunu `4 KB` sabit bellekle çözerek ortogonal geometrik durum takibinin sınırını belirlemişti. **ÇINAR v4** bu tekil grup başarısını **altı yeni matematiksel hesaplama ailesine (`P1–P6`)** genişletmiş, görev-ID'siz tek ortak çekirdekte çok-görevli girişimi çözmüş (`P4-v2`) ve keşfedilen tüm çekirdekleri **dış araç olmadan doğrudan 160,5M Türkçe dil modelinin sinir katmanlarına** entegre etmiştir:

| Aşama | Hedef Matematiksel / Dil Yapısı | Keşfedilen Çekirdek / Yöntem | Ana Doğrulanmış Sonuç (OOD) | Eşit/Büyük Baz Karşılaştırması | Aşama Raporu |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **P1a** | Tersinir olmayan monoid $T_5$ (`3.125` durum) | **Sütun-Stokastik Yarıgrup $\mathcal{S}_m$** + CE-kapılı eşdeğerlik + entropi | **`800 B`, `L≤16 → 2.048h (128×)`:** `s0=%95,9`, `s1=%93,6`, `s2=%42,6` (3-tohum `%77,3 ± 30,1`) | `DeltaProduct` (`82×`): `%2,15` \| `GRU`: `%2,15` \| `Transformer`: `%0,00` | [P1_REPORT.md](P1_REPORT.md) |
| **P1b** | Değişken Atama / Kopyala / Takas / Sıfırla OOD | **`SlotMonoidRouter`** (değerden bağımsız $O(\log_2 T)$ paralel afin tarama) | **3/3 tohum (`4.608/4.608`):** **`%100,00 ± 0,00`** tüm 6 OOD rejimde (görülmemiş değer & yazmaç) | `BaselineGRU` (`20×`): Görülmemiş Değer **`%0,00`**, Yazmaç **`%1,56`** | [P1_REPORT.md](P1_REPORT.md) |
| **P2a** | Sürekli 3B Lie Grubu $SO(3)$ *(sıfır Rodrigues!)* | **Sıfır-Sapmalı Bilineer Lie Üreteci** + `matrix_exp` + **Geodesic ProtoCE** | **`1.336` param, `144 B`, 3/3 tohum:** **`L256=0,205±0,041°`**, **`L1024=0,408°`**, **`L4096=0,866°`**, `UnseenAng=1,22°` | `GRU` (`177×`): `49,7°` \| `DeltaProduct`: `130,0°` \| `Transformer`: `134,7°` | [P2_REPORT.md](P2_REPORT.md) |
| **P2b** | 3B Katı Cisim Hareketi $SE(3) = SO(3)\ltimes\mathbb{R}^3$ | **Homojen Yarı-Direkt Çarpım Paralel Tarama (`cinar_se3`)** | **`3.260` param, `192 B`:** `L256: 0,535° / tr 0,080` \| **`L1024 (64×): 1,120° / tr 0,322`** | `pure_so4`: `86,3° / 7,25` \| `GRU` (`19×`): `132,3° / 10,92` | [P2_REPORT.md](P2_REPORT.md) |
| **P3** | Hiyerarşik Bağlamdan-Bağımsız Bellek (`d≤4 → d=64`) | **Entropi-Keskinleştirilmiş Türevlenebilir Yığın** + açık `HardStackPrior` üst ref | **Sıfır kural:** `Dyck-2 d64=%99,80` (`9,5 KB`), `Boolean d64=%90,62` \| **HardPrior:** `Mod-7 d64=%95,51` | `GRU`: `Dyck %50,0`, `Mod-7 %20,3` \| `Transformer`: `Dyck %49,0`, `Mod-7 %19,1` | [P3_REPORT.md](P3_REPORT.md) |
| **P4-v2** | Tek Ağırlık Seti 4-Alan + Görülmemiş Bileşimler | **İçerik-Kapılı `CinarUnifiedV2`** (görev-ID = **Hayır**, `%98,14` ortak) | **`s0`: `Dyck(32)=%100`, `Comp1=%100 (0,000°)`, `Comp2=%91,0`, `S5(256)=%87,1` \| `s1`: `S5(256)=%98,44`, `SO3=0,266°`, `Comp2=%96,88`** | `UnifiedGRU`: `S5 %0,4`, `SO3 132,8°`, `Dyck %50`, `Comp1 %48,1`, `Comp2 %8,6` | [P4_REPORT.md](P4_REPORT.md) |
| **P5** | Gizli Uzayda Tekrarlayan Derinlik ($h_{k+1}=F_\theta$) | **Tropikal Max-Pool Tekrarlayan Blok** + 2-adımlı sabit-nokta tutarlılığı | **3/3 tohum (`OOD N=48, d=24`):** **`k=1..16: %50,0` → `k=32..128: %100,00 ± 0,00` (`+50,0` puan)** | `FixedDepthTransformer` (`2,3×`): **`%75,78`** (`-24,2` puan geride) | [P5_REPORT.md](P5_REPORT.md) |
| **P6** | Fizik — Doğrusal-Olmayan Sarkaç (Hamiltonyen) | **`CinarSympNet`** (Symplectic Leapfrog, sıfır `sin/cos`!) | **3/3 tohum (`T=1.000`):** **`dE = 0,00624 ± 0,00102`**, faz `0,456°` \| `OOD dt=2×: dE=0,0535` | `HNN-RK4`: `0,0279` (`4,5×`) \| `MLP`: `0,782` (`125×`) \| `PureSO2`: `1,046` (`168×`) | [P6_PHYSICS_REPORT.md](P6_PHYSICS_REPORT.md) |
| **v4-LM (22M)** | Küçük Türkçe LM Ablasyonu (`V=64.064`, `3,69M` tok) | **`CinarV4LM`** (`MonoidSlot` + $O(\log_2 T)$ **Paralel SoftStack `5,83×`↑** + `Refiner`) | **`val_BPB=2,0362`**, **`OOD=%22,50`**, **`nl_vars OOD=%30,0`** (`595 KB` toplam durum, `1,15 KB` yığın) | `Transformer` (`3,15 MB` KV, `5,28×` bellek): `BPB 2,0404`, `OOD %17,08` | [V4_LM_INTEGRATION_REPORT.md](V4_LM_INTEGRATION_REPORT.md) |
| **v4-LM (150M)** | Cerrahi 150M Türkçe LM + 6-Alan NL Muhakeme | **`cinar_150m_v4_sft.pt`** (`160,5M`, `+8,34M v4`, `6,3 GB` VRAM) | **`val_BPB=1,5934`** (`-0,0511`↓), **`NL IID=%38,9 / OOD=%30,0`**, **`k_think 0→1: %4,7→%30,7`** | Korunan `V3.2-150M`: `BPB 1,6445`, `NL IID %0,48 / OOD %0,0` | [V4_LM_INTEGRATION_REPORT.md](V4_LM_INTEGRATION_REPORT.md) |
| **v4-Code (150M)** | Kod Yürütme, Üretme, Algoritma & Hata Düzeltme | **`cinar_150m_v4_code.pt`** (`160,5M`, `6,2 GB` VRAM, sıfır dış araç) | **`val_BPB=1,6083`**, **Kod IID `%82,5`** (`gen/algo/fix %100`, `exec %30`), **Kod OOD `%25,0`** (`35/30/25/10%`), `3N k16 %26,7` (`2,7×` V3.2) | Korunan `V3.2-150M`: Kod IID **`%0,0`** / Kod OOD **`%0,0`** | [V4_LM_INTEGRATION_REPORT.md](V4_LM_INTEGRATION_REPORT.md) |

---

## 2. Çapraz-Aşama Birleştirici Teori

1. **Geometrik Yapı Uyumu (Representation–Algebra Matching):** Tersinir permütasyonlar ($S_n \to SO(m)$), tersinir olmayan dönüşümler ($T_n \to \mathcal{S}_m$ sütun-stokastik), sürekli 3B dönme ($SO(3) \to \exp(\mathfrak{so}(3))$, Kıllı Küre engeli), katı cisim ($SE(3) \to SO(3)\ltimes\mathbb{R}^3$), hiyerarşik ağaçlar ($O(D)$ yığın — LM içinde kesin $O(\log_2 T)$ paralel afin kaydırma taraması!), Hamiltonyen fizik (Symplectic Leapfrog) ve graf planlama (Tropikal `max` yineleme).
2. **Entropi-Keskinleştirilmiş Simpleks Uç Noktaları:** CE-öz-kapılı entropi keskinleştirmesi hem $T_5$ sütunlarında (`2.048h`) hem `Dyck-2` türevlenebilir yığınında (`d=64 %99,8`) difüzyonu yok eder.
3. **Sıfır-Regresyonlu İçerik-Kapılı Çok-Cebirli Birleşim:** Görev-ID olmadan paralel kanalların içerik kapılarıyla ayrılması `P4-v2`'de `cos(g_S5, g_T4) ≈ 0` dik gradyanları, 150M LM'de ise **sıfır adım-0 BPB bozulması (`1,6445 == 1,6445`) ve sonunda `-0,0511` BPB kazancı** sağlamıştır.

---

## 3. Dürüst Sınırlamalar ve `NOT RUN` Envanteri (Bölüm 9 Uyumu)

- **Tohum Bütçesi:** P1, P2, P5, P6 `3` tohumla doğrulandı (`5` tohum finali henüz koşulmadı); P4-v2 `2` tohum (yığın `s1`'de `%49,6` tohum duyarlılığı gösterdi); küçük LM ve 150M tek tohumdur.
- **P1/P3/P6 `NOT RUN` / Sınırlar:** `T6` (`46.656` durum) yüksek-rank genellemede çözülmedi; `Mod-7` `%95,5` sonucu açıkça bildirilen `HardStackPrior` ile alındı; P6'nın opsiyonel cebir (SymPy), Öklid teorem ispatı ve PySR sembolik keşif kolları sözleşme gereği seçilmedi (`NOT RUN`).
- **150M LM & Kod Sınırları:** `5-nesne (4h)` skoru V3.2'nin `%95,8`'inden `v4-sft`'de `%58,3`'e gerileyip `v4-code`'daki hedefli tekrar oynatımla `%66,7`'ye toparlandı (`parite %100`, `3-nesne k16 %10 → %26,7`). OOD kod testlerinde (`%25,0` katı pass@1) model algoritma gövdesini doğru üretse de görülmemiş fonksiyon adlarında sıkça `def coz(...)` üretmesi (`missing_fn`) ana hata kaynağıdır; genel-amaçlı açık-uçlu kodlama için çok daha büyük (`100M–1B+` token) ön-eğitim gerekir.
