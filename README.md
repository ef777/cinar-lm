![ÇINAR · Bakır gövdeli, turkuaz yapraklı çınar ağacı](assets/cinar.png)

# ÇINAR v5.2 · Dil Modelinin İçinde Öğrenilmiş Bir Sinirsel İşlemci

**Tek bir tüketici ekran kartında (Intel Arc A770 16 GB) sıfırdan geliştirilen, Transformer'a alternatif geometrik/cebirsel durum bellekli Türkçe dil modeli ailesi — V5.2'de 161M modelin içine takılan, metinden kendi komutlarını çıkararak hesap yapan öğrenilmiş bir işlemci.**

📄 **[V5.2 Raporu (PDF, TR)](docs/v5_2/CINAR_V5.2_Rapor_TR.pdf)** · **[V5.2 Report (PDF, EN)](docs/v5_2/CINAR_V5.2_Report_EN.pdf)** · [Canlı durum](research/v5_2/CURRENT_STATE.md) · [V5.2 Final](research/v5_2/V5.2_FINAL.md) · [V5 Ana Özet](research/v5/V5_MASTER_SUMMARY.md) · [English](#en52) · [Tarihçe](#tarihce) · [Çalıştırma](#calistirma)

> Bu dal: **`research/v5.2`**. `main`, `research/v4`, `research/v5` dalları ve `v2.7–v5` ağırlıkları değiştirilmedi. Bu bir **araştırma prototipidir**; genel amaçlı sohbet modeli değildir. Görevler sentetik/parametriktir; HumanEval/GSM8K gibi genel benchmark iddiası yoktur. Başarısız ön kayıtlı deneyler silinmeden raporlanır.

---

## 0 · V5.2 Tek Bakışta

ÇINAR V5.2, donmuş 161M Türkçe dil modelinin içine **2.813 parametrelik öğrenilmiş bir işlemci** takar. Model metni okurken işlemciye kendi komutlarını gönderir (`SET`, `COPY`, `SWAP`, `ADD`, `IF` …); işlemci sabit boyutlu yazmaç durumunda hesabı yürütür; **cevap yine dil modelinin kendi çıkış başından** üretilir. Çıkarımda harici Python, ayrıştırıcı, sembolik çözücü veya oracle **yoktur**.

| Soru | Cevap (test kümesi) | Kanıt |
|---|---|---|
| 161M LM işlemciyi kayıpsız sürebiliyor mu? | **Evet.** Köprü, doğru komutlarla elde edilen tavana eşit: IID Py/TR `97,8 / 97,4`, 4× uzun `92,8 / 95,1`, 8× uzun `86,6 / 85,7`, sayılar `96,7 / 96,9`. Rastgele işlemci `5,5 / 7,0`, işlemcisiz `24,6 / 20,2`. (3 tohum) | [V5.2a+](results/v5_2/v52a_plus/SUMMARY.md) |
| **Doğal Türkçe** sorularda işe yarıyor mu? | **Büyük adım.** *"Değişkenler: p=3, q=7 … takas(p, s); r = q … Son durumda s kaçtır?"* — görülmemiş adlar + 2–3× uzun: yalnız LM `20,5` → P8b `28,1` → sembol tablosu `57,4` → **ad-sırası işaretçisi `88,7`** (tohum 0; 3 tohum sürüyor). Tavan `99,2`. | [P8b raporu](research/v5_2/p8_integrated/REPORT_P8b.md) |
| Dil modeli bozuluyor mu? | **Hayır.** Köprü açıkken Türkçe BPB `1,6034` (taban `1,6034`); kanıt kapısıyla program olmayan 5 NL alanında sonuç birebir aynı. | [V5.2a](research/v5_2/V5.2a_REPORT.md) · [P8a](research/v5_2/p8_integrated/REPORT_P8a.md) |
| Bellek sabit mi? | **Evet.** Kesin akış motoruyla `L=1.024 → 65.536` token tepe VRAM **353,0 MB** sabit; KV dışı durum `418.604 B` (< 500 KB). V5-F akış motorundaki durum taşıma hatası bulundu ve düzeltildi. | [P9](research/v5_2/p9_stream/REPORT_P9.md) |
| Matematik duvarı? | **Kırıldı.** Doğrusal denklemde büyük katsayılar `%3–8` → **`%99,0`**; polinomda görülmemiş ifade yapıları `%100` (kontrol `52`). | [P7](research/v5_2/p7_math/REPORT.md) |
| Döngüler? | Öğrenilmiş program sayacı (104 parametre): ≤8 yinelemeyle eğitim → 63 yineleme, iç içe döngü `%100`; V4 `code_exec` doğru komutlarla IID+OOD `%100`. | [P3a](research/v5_2/p3_program/REPORT.md) · [P3c-a](research/v5_2/p3c/REPORT_a.md) |

![Doğal Türkçe değişken soruları — resmî OOD](docs/v5_2/fig/nlvars_ladder_tr.png)

**Demo** (CPU, gerçek çıktı): *"Değişkenler: p=3, q=7, r=1, s=9. İşlemler: takas(p, s); r = q; q = (q + 2) mod 10; s = r; takas(q, r); p = 4; s = (s - 1) mod 10; takas(p, q); r = p. Son durumda s kaçtır?"* → **yalnız LM: `3` (yanlış)** · **LM + işlemci: `6` (doğru)**; işlemcinin metinden kendi çıkardığı 14 komutun hepsi doğru.

```powershell
E:\code\turkce_llm\.venv\Scripts\python.exe research/v5_2/demo/demo_cinar.py --model PN:p8b_bridge_st_s0 --soru "..."
```

**Başarısız / açık kalanlar (dürüst tablo):** ön kayıtlı V5.2a (A1/A4) ve V5.2a+ C1 FAIL; P8b ve Ek 1 FAIL; bileşim (P5, C4 `%27,8`) ve öz-denetim (P6 G6-2) çözülemedi, çizgiler kapatıldı; çekirdek eğitimi başlatmaya hassas (kusursuz başlatma 4/15 → doğrula-ve-dondur protokolü); eğitimde token düzeyinde komut etiketleri (ağır gözetim; P4 sınayacak); XPU'da adım adım üretim yavaş (≈4–6 tok/s). Ortak eğitim (Faz B), P3b, P3c-b, V5.2b ve P4 GPU kuyruğunda. **V6 / 500M eğitimi başlatılmadı.**

<a id="en52"></a>

### V5.2 in English

ÇINAR V5.2 plugs a **2,813-parameter learned processor** into a frozen 161M Turkish language model trained from scratch on one Intel Arc A770. While reading text the model emits its own instructions (`SET`, `COPY`, `SWAP`, `ADD`, `IF`, …); the processor executes them in a fixed-size register state; the answer is produced by the LM's own output head — no external Python, parser, solver or oracle at inference.

* **Program language (test, 3 seeds):** the bridge equals the oracle-packet ceiling — IID Py/TR 97.8/97.4, 4× length 92.8/95.1, 8× length 86.6/85.7, numbers 96.7/96.9; random processor 5.5/7.0.
* **Natural Turkish variable questions** (unseen names + 2–3× longer, test n=512): LM only 20.5 → P8b 28.1 → symbol table 57.4 → **name-rank pointer 88.7** (seed 0; 3 seeds running); ceiling 99.2.
* **LM preserved:** Turkish BPB 1.6034 with the bridge on (base 1.6034); with the evidence gate, non-program questions are unchanged.
* **Constant memory:** exact streaming engine, peak VRAM flat at 353.0 MB from 1,024 to 65,536 tokens; non-KV state 418,604 B.
* **Failures kept:** pre-registered V5.2a/V5.2a+ C1/P8b/Ext. 1 FAIL; composition and self-checking unsolved; heavy token-level supervision; slow XPU decoding. V6/500M not started.

Full bilingual reports: **[PDF TR](docs/v5_2/CINAR_V5.2_Rapor_TR.pdf)** · **[PDF EN](docs/v5_2/CINAR_V5.2_Report_EN.pdf)** · Markdown: [TR](docs/v5_2/RAPOR_V5.2_TR.md) · [EN](docs/v5_2/REPORT_V5.2_EN.md). All headline numbers are generated from raw JSON (`docs/v5_2/build_v52_report.py`).

---

# V5 dönemi (2026-12-25'e kadar)

## 1 · Tek Bakışta

ÇINAR'ın temel fikri: bir dil modeli, bağlam uzadıkça şişen KV önbelleğine yaslanmak yerine **sabit boyutlu, matematiksel yapısı olan bir iç durum** taşıyabilir. Permütasyon takibi için $SO(n)$ dönmeleri, değişken atama için monoid/slot, iç içe yapı için yığın, uzun muhakeme için tekrarlı (recurrent) iyileştirme… V5'in sorusu şuydu:

> *Bu cebirsel çekirdekler harici araç (Python yorumlayıcı, SymPy) olmadan, sinir ağının içinde **gerçek hesaplama** yapabilir mi, uzun ve görülmemiş problemlere genelleyebilir mi, ve bunu düşük bellekle tek bir dil modelinde birleştirebilir miyiz?*

**Kısa cevap (V5 sonunda):**

| Soru | Cevap | Kanıt |
|---|---|---|
| Sinir ağı içinde öğrenilmiş bir "işlemci" mümkün mü? | **Evet (küçük ölçekte).** `2.813` parametrelik çekirdek, ara adım gözetimi olmadan, eğitimdekinin 16 katı uzun programlarda `%77` doğru. | [V5-A](research/v5/v5a_execution/REPORT.md) |
| Ham Python / Türkçe metinden bu çekirdeğe ulaşılabilir mi? | **Evet (sentetik dilde).** Aynı ağırlıklarla Python `%98` / Türkçe `%99` IID; eşit-veri Transformer `%15`. | [V5-A](research/v5/v5a_execution/REPORT.md#3-çok-biçimli-ham-metin-yürütme-ham-python--ham-türkçe-a770-xpu) |
| Zor problemde "daha çok düşünmek" işe yarıyor mu? | **Evet.** Eğitimde görülmemiş derinlikte `k=1: %0` → `k=16: %99.6` (3 tohum). | [V5-C](research/v5/v5c_adaptive/REPORT.md) |
| Bellek bağlamla sabit kalıyor mu? | **Evet.** 161M model `L=1.024 → 65.536` tokenda **sabit 340,5 MB** VRAM. | [Bölüm 8](research/v5/v5f_lm/REPORT.md) |
| Hepsi tek 160M dil modelinde birleşti mi? | **Kısmen.** Türkçe kalite korundu, NL muhakeme ve `k`-ölçekleme iyileşti; **ama LM içinde kod yürütme hâlâ zayıf**. | [V5-F](research/v5/v5f_lm/REPORT.md) |

---

## 2 · Mimari

```text
Girdi tokenları (ekintok, V = 64.064: Türkçe + kod)
   │
   ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ CinarV5LM  (161,3M param · V3.2 ve V4 ağırlıklarının birebir üst kümesi) │
│                                                                          │
│  [V3.2] Anchored HP-SO(6) geometrik bellek (det=+1) + seyrek Hipokamp    │
│  [V3.2] Dar pencereli dikkat SWA (W=64)  → çıkarımda halka tamponu       │
│  [V4]   MonoidSlotCore   : sütun-stokastik monoid + 8 değer yuvası       │
│  [V5-A] NeuralExecLayer  : 4 yazmaç × 6 bit öğrenilmiş ikili durum (224B)│
│  [V4]   SoftStack        : O(log T) paralel türevlenebilir yığın         │
│  [V5-C] AdaptiveLatentRefiner : ağırlık paylaşımlı gizli düşünme,        │
│         k ∈ {0,1,2,4,…} + sabit-nokta erken durma (oracle yok)           │
└──────────────────────────────────────────────────────────────────────────┘
   │   Çıkarım: stream_forward() → sabit boyutlu önbellek, (L×L) maske yok
   ▼
Türkçe yanıt / Python kodu
```

Bağımsız olarak doğrulanan ama **henüz LM'e bağlanmamış** çekirdekler:

- **V5-A `CinarTensorAutomatonCPU`** — her bit-düzeyi aritmetik/karşılaştırma/kontrol adımını simpleks tensör çarpımı üzerinde doğrusal dönüşüm olarak öğrenen işlemci (`2.813` param, `320 B` durum). Tüm geçiş matrisleri rastgele başlatılıp öğrenilir; yapısal önsel olarak 6-bit ikili gösterim ve LSB→MSB tarama yönü kullanılır (açıkça belgelendi).
- **V5-B** görev-ID'siz seyrek operatör yönlendirici (gerçek top-1 dağıtım).
- **V5-C** girdi-çapalı tekrarlı graf muhakemecisi + öğrenilmiş/parametresiz durma.
- **V5-D** Semantic ProtoCE ile cebirsel denklik.
- **V5-E** $S^1$-periyodik SympNet, merkezi-kuvvet Kepler integratörü, $SO(3)$ Lie-Poisson Cayley integratörü.

---

<a id="sonuclar"></a>

## 3 · V5 Sonuçları (Ham JSON'lardan, Intel Arc A770 XPU)

Her aşamanın `DESIGN.md` (ön kayıtlı hipotez/kapılar) ve `REPORT.md` dosyası vardır. Ham sonuçlar: [`results/v5/`](results/v5/).

### 3.1 · Karne

| Aşama | Konu | Durum |
|---|---|---|
| V4 kapanışı | V4 sonuçlarının ham JSON'dan doğrulanması, `nl_graph` kısayol düzeltmesi | **PASS** |
| Bölüm 8 | Gerçek sabit bellekli akış (`L` → 65.536) | **PASS** |
| V5-A | Sinirsel yürütme (öğrenilmiş işlemci) | **PASS** (küçük ölçek, tek ISA) |
| V5-B | Bileşimsel operatör yönlendirme (`C4 ≥ %80` kapısı) | **PARTIAL** — kapı geçilmedi |
| V5-C | Adaptif gizli düşünme ve durma | **PASS** |
| V5-D | Matematik + Semantic ProtoCE | **PARTIAL** |
| V5-E | Fizik, korunum yasaları | **PASS** (bağımsız çekirdek) |
| V5-F | 22M ablasyon → 161M tek LM | **PARTIAL** — LM içi kod yürütme başarısız |
| 300M+ | Ölçekleme | **NOT RUN** (sözleşme gereği, 160M kapıları geçilmeden) |

### 3.2 · V5-A · Sinirsel Yürütme

Görev: sabit genişlikli $\mathbb{Z}_{64}$ yazmaç programları (`SET, COPY, SWAP, ADD, SUB, ADDI, IF_GT/IF_EQ/ELSE/ENDIF`). Eğitim: 4 yazmaç, 4–16 komut, değerler `0..15`. OOD: uzunluk ×16, yazmaç ×4–8, değer `16..63`, görülmemiş iç içe yapılar. Rejim başına `n = 512`.

| Model | Param | Durum | IID | L64 | L256 | R16 | NUM | STR | CMB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cinar_tensor_cpu_core`, **sadece son cevap gözetimi** (s0) | 2.813 | 320 B | **98,8** | **85,6** | **77,3** | 97,5 | 93,0 | 80,1 | 58,6 |
| `cinar_tensor_cpu_core`, iz gözetimi, **3 tohum ort.** | 2.813 | 320 B | 98,2 | 79,2 ± 3,3 | 70,3 ± 3,0 | 97,5 | 98,2 | 78,8 ± 13,1 | 67,5 ± 14,3 |

- `0..63 × 0..63` tam tarama (yalnız `0..15` ile eğitilmiş): `ADD`, `SUB`, `ADDI` **4.096 / 4.096**. `R=32`: `128/128`. `L=1.024`: `%53,1` (`n=32`).
- **Eşit koşullu kıyas** (MUL/MOD içeren tam ISA, `mm=1`, tek tohum): `cinar_tensor_cpu` (25,4K param) `IID %74,2 / CMB %48,8` · `transformer` (299,5K) `IID %16,8 / CMB %0,8` · `gru` (236,7K) `%17,8 / %1,6` · V4 `monoid_slot` `%16,0 / %1,9`. Yukarıdaki `mm=0` çekirdek için eşit-ISA Transformer kontrolü **koşulmadı**.

**Ham metinden yürütme** (aynı ağırlıklar Python ve Türkçe okur; eğitimde komut-hizalama kaybı var, **çıkarımda ayrıştırıcı ve Python yok**; `n=256`):

| Model | Param | Py IID | Py L32 | Py iç içe | TR IID | TR L32 | TR iç içe | Py/TR yeni sayı |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cinar_exec_lm` (hizalamalı) | 290.857 | **98,1** | **88,7** | **80,9** | **98,8** | **87,9** | **79,3** | 3,9 / 5,5 |
| `transformer_raw` | 548.928 | 15,6 | 7,8 | 5,1 | 14,5 | 7,8 | 6,6 | 1,2 / 2,0 |
| `cinar_exec_lm` hizalamasız (başarısız) | 290.857 | 15,2 | — | — | — | — | — | — |

### 3.3 · V5-C · Adaptif Gizli Düşünme

En kısa yol parite/erişilebilirlik. Eğitim: graf mesafesi `d ≤ 4`. Test: `d = 6–10` ve `d = 12–16` (görülmemiş derinlik). `n = 512`.

| | `k=1` | `k=8` | `k=16` | `k=64` | Öğrenilmiş durma (`ACT`) | Parametresiz durma |
|---|---:|---:|---:|---:|---|---|
| Sabit derinlik kontrolü (326K param, `L=4`) | — | — | — | — | `d12–16`: **%0,0** | — |
| ÇINAR adaptif (95K), `d6–10`, 3 tohum ort. | 2,6 | 59,9 | **95,4** | 94,8 | s1/s2: `%100 @ 7,97 adım` · s0: `%22,7` | `%95,5 @ 11,6 adım` |
| ÇINAR adaptif (95K), `d12–16`, 3 tohum ort. | 0,0 | 0,0 | **99,6** | 95,6 | s1/s2: `%100 @ 13,54 adım` · s0: `%0,0` | `%96,1 @ 16,7 adım` |

- Kolay problemlerde (`d ≤ 2`) model ortalama **1,51 adımda** durur; zor problemlerde adım sayısı mesafeyle birlikte büyür. Durma kafası eğitimde mesafeden türetilmiş hedeflerle eğitildi; **çıkarımda hiçbir etiket kullanılmaz**.
- Kısıt yayılımında (`constraint_prop`): `d6–10` `k=1 %43,6` → `ACT %70,7` (sabit-derinlik kontrolü `%54,1`).

### 3.4 · Bölüm 8 · Sabit Bellekli Akış (161,3M, `bf16`, `batch=1`)

| Bağlam `L` | Durum belleği | Prefill | Decode | **Peak VRAM** |
|---:|---:|---:|---:|---:|
| 1.024 | 2,96 MB | 854 tok/s | 6,2 tok/s | 340,5 MB |
| 4.096 | 2,96 MB | 877 tok/s | 6,2 tok/s | 340,5 MB |
| 16.384 | 2,96 MB | 948 tok/s | 6,4 tok/s | 340,5 MB |
| **65.536** | **2,96 MB** | **941 tok/s** | **6,2 tok/s** | **340,5 MB** |

Durum dağılımı (`L=256`): sabit çekirdek `400 KB` (hedef ≤ 500 KB) · yığın `1,15 KB` · yürütme `224 B` · SWA KV `2,56 MB`; V4'e oranı `0,999×` (hedef ≤ 1,25×). Not: decode hızı düşük (Python döngülü prototip); eşit boyutlu Transformer'ın akış ölçümü tamamlanamadı (bkz. sınırlar).

### 3.5 · V5-F · 22M Ablasyon ve 161M Entegrasyon

**22M, eşit bütçe (1.000 adım, tek tohum):**

| Varyant | Durum (`L=256`) | Türkçe BPB ↓ | NL IID | NL OOD | `code_exec` IID / OOD |
|---|---:|---:|---:|---:|---:|
| Transformer | 3.072 KB | 2,0578 | 39,3 | 18,7 | 35,0 / **17,5** |
| ÇINAR v4 | 581 KB | 2,0527 | 39,3 | 26,0 | 35,0 / 10,0 |
| **ÇINAR v5-exec** | 582 KB | **2,0513** | 34,7 | **26,7** | **37,5** / 12,5 |
| ÇINAR v5-full (+router +ACT) | 582 KB | 2,0544 | 34,7 | 25,3 | 37,5 / 7,5 |

Router ve çevrimiçi ACT bu ölçekte fayda göstermediği için 161M modele **yalnızca `NeuralExecLayer` + `AdaptiveLatentRefiner`** eklendi.

**161,3M (`cinar_160m_v5.pt`, V4-Code'dan 800 adım, ~1 saat, 6,5 GB VRAM):**

| Metrik | V3.2-152M | V4-SFT | V4-Code | **V5-161M** |
|---|---:|---:|---:|---:|
| Türkçe `val_BPB` ↓ | 1,6445 | 1,5934 | 1,6033 | **1,6034** (adım-0: 1,6033) |
| 6-alan NL OOD (`n=25`/alan) | 0,0 | 30,0 | 23,3 | **32,0** |
| `k_think` eğrisi (NL OOD, `n=15`/alan) | — | 4,7 / 30,7 / 30,7 (`k=0/1/4`) | — | **1,1 / 28,9 / 32,2 / 34,4** (`k=0/1/2/4`) |
| V3.2 5-nesne 4 hamle | 95,8 | 58,3 | 66,7 | **79,2** (parite %100) |
| V3.2 3-nesne 16 hamle | 10,0 | 20,0 | 26,7 | **30,0** |
| V3.2 yazmaç | 40,0 | 20,0 | 20,0 | 25,0 |
| Kod üretme / algoritma / düzeltme IID | 0 | — | 100 / 100 / 100 | 100 / 100 / 75 |
| **Kod yürütme IID / OOD** | 0 / 0 | — | 30,0 / 10,0 | **25,0 / 4,2** ↓ |

### 3.6 · Diğer Aşamalar (özet)

- **V5-B (PARTIAL):** Yönlendirici görev etiketi verilmeden çapraz-alan tokenlarının `%100`'ünü aynı uzmana atadı; o uzman kapatılınca 4-operatörlü OOD `-12,5` puan düştü; gerçek top-1 dağıtım yoğun versiyondan `1,21×` hızlı. Ama en iyi 4-operatörlü OOD **`%32,4`** (Transformer `%29,9`); hedef `%80`. 3 farklı tasarım denendi, hepsi kayıtlı.
- **V5-D (PARTIAL):** ProtoCE görülmemiş değişken adlarında `+7` puan verdi (`%41,6` vs `%34,6`). Polinom denkliği ikili bir görevdir ve tüm modeller `%50–66` bandında (şansa yakın) kaldı; büyük katsayılarda tüm modeller `%3–8`.
- **V5-E (PASS, bağımsız çekirdek):** 500 adımlık uzun ufukta Kepler açısal momentum sapması `≈ 0` (MLP: `33,5`), enerji sapması MLP'den `~5.800×` küçük; $SO(3)$ katı cisimde $\|L\|$ makine hassasiyetinde korunur, kinetik enerji sapması OOD'de `10,9×` küçük; $S^1$ sarkaç yüksek genlik OOD hatası `2×` küçük.

---

<a id="sinirlar"></a>

## 4 · Dürüst Sınırlar

1. **LM içinde kod yürütme başarısız:** 161M modelde `code_exec` OOD `%4,2` (V4-Code `%10`'dan da kötü). Bağımsız V5-A çekirdeğinin başarısı LM'e taşınamadı; büyük olasılıkla LM içindeki katmanın basit köşegen taraması ve hizalama kaybı olmamasından (V5-A'da hizalamasız deneme de `%15`'te kalmıştı).
2. **Küçük değerlendirme örneklemleri:** 161M sonuçları `n = 15–30` / alan; birkaç puanlık farklar istatistiksel olarak güvenilir değildir. Çoğu pilot tek tohumdur (V5-A çekirdeği ve V5-C hariç, onlar 3 tohum).
3. **Sentetik görevler:** V5-A/C/D/E kontrollü sentetik problemlerdir; HumanEval, GSM8K, MATH gibi genel başarı iddiası yoktur.
4. **Kıyas koşulları:** V5-A'nın en iyi çekirdeği daha kolay ISA'da (`mm=0`) koşuldu; Transformer kontrolleri tam ISA'dadır. Ham metin yürütmede görülmemiş sayı dizgeleri (`"16".."63"`) `%4–5`'te kaldı (kelime düzeyi sayı kodlaması).
5. **V5-E:** Katı cisim deneyinde `plain_sympnet` 3 boyutlu durum nedeniyle MLP'ye düşer; o satır ayrı bir ablasyon değildir. Fizik çekirdekleri LM'e bağlı değildir.
6. **Akış ölçümü:** Eşit boyutlu Transformer'ın 65K akış ölçümü A770 sürücü hatasıyla düştü ve yeniden koşulmadı; karşılaştırmalı bellek tablosu bu yüzden eksik. ÇINAR decode hızı (~6 tok/s) şu an pratik değildir.
7. **Düzeltme kaydı:** V5-A raporunun ilk sürümünde kontrol modellerinin uzunluk-OOD sütunları ham JSON ile uyuşmuyordu; 2026-12-25'te düzeltildi.

---

<a id="en"></a>

## 5 · English Summary

**ÇINAR** is a from-scratch research family of Turkish language models built on a single Intel Arc A770 (16 GB). Instead of a growing KV cache, it carries a **fixed-size, mathematically structured state** (SO(n) rotations, monoids/slots, soft stacks, recurrent refinement). **V5** asked whether such cores can perform *real computation inside the network*, generalize to longer/unseen problems, and be merged into one low-memory LM.

- **V5-A (PASS, small scale):** a 2,813-parameter learned bit-level processor (320 B state, randomly initialized transition tensors) reaches 98.8% IID / 85.6% at 4× length / 77.3% at 16× length with **final-answer-only supervision**, and 4,096/4,096 on exhaustive 6-bit ADD/SUB/ADDI after training on 4-bit values. Reading raw Python *and* raw Turkish with the same weights (alignment loss in training, no parser at inference): 98% IID, ~88% at 2× length vs. 15% for a larger Transformer. Caveat: best core ran on an easier ISA than the Transformer baselines.
- **V5-C (PASS, 3 seeds):** an input-anchored recurrent reasoner trained on depth ≤ 4 reaches **99.6%** at depth 12–16 with k=16 (k=1: 0%; fixed-depth 326K control: 0%), with learned halting using ~1.5 steps on easy and ~13.5 on hard inputs (2/3 seeds) and parameter-free fixed-point halting at 96%.
- **Section 8 (PASS):** the 161M model streams **1K → 65,536 tokens at a flat 340.5 MB peak VRAM** (2.96 MB state, 400 KB fixed core). Decode is slow (~6 tok/s prototype).
- **V5-F (PARTIAL):** the 161M LM keeps Turkish BPB (1.6034 vs 1.6033), improves 6-domain NL OOD (32.0% vs 23.3%) and breaks V4's `k_think` plateau (28.9 → 34.4%), recovers 5-object tracking (79.2% vs 66.7%) — but **in-LM code execution got worse (OOD 4.2%)**. Evaluation sets are small (n = 15–30 per domain).
- **V5-B / V5-D (PARTIAL), V5-E (PASS as standalone cores).** All failures and archived intermediate attempts are kept in `results/v5/`.

---

<a id="tarihce"></a>

## 6 · Tarihçe (v1 → v5)

| Sürüm | Ne yapıldı | Öne çıkan sonuç |
|---|---|---|
| v1 | Seri Korteks → Hipokamp bellek | `S3 64h %80,1`, MQAR `%96,8` |
| v2.1–2.7 | Tam matris `SO(5)`, ikili içerik kapısı, çöküşsüz ProtoCE | Gerçek Türkçe + `S3` 1–256 hamle `%100` (3 tohum) |
| v3.0 | Krohn–Rhodes, etiketsiz SSL-ProtoCE | Tersinmez program izlemede DeltaProduct'ın 2,3 katı |
| v3.1 | 150M, 6 model kıyas | Eşit tokenda Transformer-150M ve DeltaProduct-150M'den daha iyi BPB, 111× küçük durum |
| v3.2 | Anchored/Polar HP-SO(n+1) | `S5 4.096h %100`, `S6 1.024h %95,6`, 150M 5-nesne 4h `%95,8` |
| v4 | P1–P6 çok-cebirli çekirdekler, 160,5M LM + kod | BPB 1,5934, NL OOD %30, Kod IID %82,5 · [rapor](research/v4/V4_MASTER_SUMMARY.md) |
| v5 | Sinirsel yürütme, adaptif düşünme, sabit bellekli akış, 161M entegrasyon | [ana özet](research/v5/V5_MASTER_SUMMARY.md) |
| **v5.2** | 161M LM içine öğrenilmiş işlemci köprüsü, sembol tablosu, kesin akış motoru, döngü/matematik fazları | Bu sayfa §0 · [PDF TR](docs/v5_2/CINAR_V5.2_Rapor_TR.pdf) · [PDF EN](docs/v5_2/CINAR_V5.2_Report_EN.pdf) |

v3.x ve v4 ayrıntılı tabloları (Qwen-3B / Bilge-9B kıyasları, S5/S6/S7 uzun ufuk) için: [v4 README (research/v4 dalı)](https://github.com/ef777/cinar-lm/tree/research/v4) · [Teknik Rapor TR (PDF, v4)](docs/CINAR_Teknik_Rapor_TR.pdf) · [Technical Report EN (PDF, v4)](docs/CINAR_Technical_Report_EN.pdf).

![ÇINAR-150M vs Qwen2.5-3B ve Bilge-9B · Sıfır-CoT 5-Bardak ve Yazmaç (v3.x sonucu)](assets/card_1_bilge_qwen_150m.png)

---

<a id="calistirma"></a>

## 7 · Kod, Testler ve Ağırlıklar

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v          # 121/121 test PASS (V5.2 dahil; 2026-12-26)

# Bölüm 8: sabit bellekli akış (L = 256 .. 65.536)
python research/v5/v5f_lm/streaming_bench.py

# V5-A: öğrenilmiş işlemci (son-cevap gözetimi) ve ham Python/Türkçe yürütme
python research/v5/v5a_execution/train_pilot.py --model cinar_tensor_cpu_core --sup_mode final --include_mul_mod 0 --steps 2400 --lr 1.5e-2 --wd 0.0 --seed 0 --device cpu
python research/v5/v5a_execution/multiformat_exec.py --model cinar_exec_lm --init_cpu <cekirdek.pt> --parse_w 1.0 --steps 1200 --device xpu

# V5-C: adaptif düşünme (tohum 0/1/2)
python research/v5/v5c_adaptive/train_v5c.py --task shortest_path --model cinar_adaptive --steps 1500 --seed 1 --device xpu

# V5-E: fizik
python research/v5/v5e_physics/physics_pilot.py --system kepler_2body --model cinar_geo_sympnet --device xpu

# V5-F: 22M ablasyon ve 161M entegrasyon (V4-Code ağırlığı gerekir)
python research/v5/v5f_lm/train_v5f_small.py --variant cinar_v5_exec --device xpu
python research/v5/v5f_lm/train_v5f_160m.py --warmup_steps 150 --joint_steps 650 --device xpu
```

**Ağırlıklar**

- **V5 (19 ağırlık + SHA-256 manifesti):** [**v5.0-research**](https://github.com/ef777/cinar-lm/releases/tag/v5.0-research) (`cinar_160m_v5.pt` SHA-256 `006c9d0384b45fcb4e1a44bf00ff61359883496f6499f22983348df55e690938` + 18 `v5a_*.pt` çekirdek ağırlığı · [weights_v5_sha256.txt](results/weights_v5_sha256.txt)).
- Önceki sürümler (52 ağırlık): [v4.0-lm-code](https://github.com/ef777/cinar-lm/releases/tag/v4.0-lm-code) · [v3.2-geometri](https://github.com/ef777/cinar-lm/releases/tag/v3.2-geometri) · [v3.1-akil](https://github.com/ef777/cinar-lm/releases/tag/v3.1-akil) · [v3.0-extensions](https://github.com/ef777/cinar-lm/releases/tag/v3.0-extensions) · [v2.7-final](https://github.com/ef777/cinar-lm/releases/tag/v2.7-final) · [docs/WEIGHTS.md](docs/WEIGHTS.md)

**Kod haritası:** [`research/v5/v5a_execution`](research/v5/v5a_execution/) · [`v5b_routing`](research/v5/v5b_routing/) · [`v5c_adaptive`](research/v5/v5c_adaptive/) · [`v5d_math`](research/v5/v5d_math/) · [`v5e_physics`](research/v5/v5e_physics/) · [`v5f_lm`](research/v5/v5f_lm/) · [V4 modülleri](research/v4/v4_lm/modules.py) · [V3.2 geometri](sinav_s5_s6_geometri.py)

**Donanım notu:** Tüm LM ve orta ölçekli deneyler Intel Arc A770 (PyTorch XPU) üzerinde koşuldu. Bu kartta `nn.TransformerEncoder`, çok indeksli `einsum`, geri yayılımda boolean/fancy indeksleme ve `.nonzero()` sürücü hatası verdiği için kodda `gather`/`index_select`/maskeli çarpım tercih edilmiştir. V5-A çekirdek pilotları CPU'da koşuldu.
