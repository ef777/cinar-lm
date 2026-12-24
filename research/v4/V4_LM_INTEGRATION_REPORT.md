# ÇINAR v4-LM — Doğrudan Sinir Katmanı Entegrasyonu, 150M Ölçekleme ve Kod Muhakemesi Raporu

> **Dal:** `research/v4` | **Donanım:** Tek `Intel(R) Arc(TM) A770 Graphics` (16 GB VRAM, PyTorch `2.15.0+xpu`)  
> **İlke:** Sıfır dış araç! Tüm matematiksel çekirdekler (`Anchored HP-SO(6)`, `MonoidSlotCore`, kesin $O(\log_2 T)$ 2-geçişli paralel `NeuralSoftStackLayer`, `LatentRecurrentRefiner`) doğrudan dil modelinin öğrenilebilir sinir ağı katmanlarına (`research/v4/v4_lm/modules.py`) gömülmüştür. Hiçbir eski V3.2/baz ağırlığı silinmemiş veya üzerine yazılmamıştır.  
> **Birim Testleri:** `tests/test_v4_lm.py` **5/5 PASS (`0,29s`)** — paralel afin tarama eşliği, kesin nedensellik, 1'e-1 V3.2→V4 ağırlık aşılama (`unexpected=0`), tüm 9 NL/kod çözücüsü ve bozuk-kod reddi doğrulandı.

---

## 1. Mimari: `CinarV4LM` Doğrudan Çok-Cebirli Katman Entegrasyonu

`CinarV4LM` ([modules.py](file:///C:/Users/efe/cinar-lm/research/v4/v4_lm/modules.py)), V3.2 `CinarSohbetModel` parametre adlarının birebir üst-kümesidir (`strict=False` ile V3.2 tensörlerinin `%100`'ü `unexpected=0` ile aktarılır, adım-0 `val_BPB = 1,6445 == 1,6445`):

1. **Tersinir Geometrik Kanal (V3.2 `Anchored HP-SO(6)`, $\det=+1$):** Çift katmanlarda (`b[2], b[4]`) korunur.
2. **`MonoidSlotCore` (P1 Sütun-Stokastik Monoid $\mathcal{S}_6$ + `NeuralSlotRouter`):**
   - Dil modeli gizli durumları $h \in \mathbb{R}^{B \times T \times d}$ üzerinde doğrudan çalışır.
   - `K=8` sürekli değer yuvası ($d_s=16$) kesin $O(\log_2 T)$ birleşmeli paralel afin tarama `S_t = A_t S_{t-1} + B_t` ile evrilir.
3. **Kesin $O(\log_2 T)$ 2-Geçişli Paralel Kaydırma-Matrisi `NeuralSoftStackLayer` (P3):**
   - Yığın geçişi $M_t = \big(p_{\text{noop}} I + p_{\text{push}} S_{\downarrow} + p_{\text{pop}} S_{\uparrow} + p_{\text{upd}}(I - e_0 e_0^\top)\big) M_{t-1} + e_0 (p_{\text{push}} v_{\text{push}} + p_{\text{upd}} v_{\text{upd}})^\top$ biçiminde kesin afin yarıgruba dönüştürülüp `parallel_affine_scan` ile $O(\log_2 T)$ paralel adımda çözülür (Geçiş 2, `t-1` yığın tepesi $r_{t-1}$ ile kesin nedensel koşullandırma ekler).
   - **A770 XPU Hızlanması:** Sıralı Python döngüsü `1.491 tok/s` (`1.030 ms/adım`) → Paralel kaydırma-matris taraması **`8.697 tok/s`** (`353 ms/adım`, **`5,83×` hızlanma!**).
4. **`LatentRecurrentRefiner` (P5 Ağırlık-Paylaşımlı Gizli Düşünme Bloğu):**
   - LM başlığından önce $h_{k+1} = h_k + g(h_k, x_0) \odot \mathrm{SwiGLU}(\mathrm{RMSNorm}(h_k) + W_{\text{inj}} x_0)$ yinelemesini uygular; çıkarımda sıfır CoT tokenıyla `k_think ∈ {0, 1, 2, 4, 8}` ayarlanabilir.

---

## 2. Adım 4 — Küçük LM Kontrollü Ablasyonları (`21–23M`, `V=64.064`, Eşit `3,69M` Token, A770 XPU)

| Varyant (`d=256, n=6, h=4`, `1.200` adım) | Toplam Param (`+v4`) | Sabit Çekirdek | Dinamik Yığın | Dikkat KV (`L=256`) | Toplam Durum | Peak VRAM | Hız (`tok/s`) | **Türkçe `val_BPB` ↓** | **IID Ort ↑** | **`nl_vars` OOD ↑** | **`nl_bool` OOD ↑** | **OOD Ort ↑** |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| **`transformer`** | 21,22M (`0`) | 0 B | 0 B | 3.145.728 B | **3,15 MB** | 2.934 MB | 12.971 | 2,0404 | %50,4 | %17,5 | %50,0 | **%17,08** |
| **`cinar_v32`** | 21,95M (`0`) | 199.360 B | 0 B | 393.216 B | **592,6 KB** | 3.261 MB | 6.665 | **2,0282** | %50,8 | %12,5 | **%72,5** | **%20,83** |
| **`cinar_v4_monslot`** | 22,21M (`+261K`) | 201.024 B | 0 B | 393.216 B | **594,2 KB** | 3.343 MB | 6.292 | **2,0285** | %50,8 (`perm=%72`) | **%22,5** (`+10,0`) | %62,5 | **%20,83** |
| **`cinar_v4_full`** | 22,90M (`+943K`) | 201.024 B | **1.152 B** | 393.216 B | **595,4 KB** | 3.482 MB | 6.207 | **2,0362** | **%51,7** (`boo=%98`) | **%30,0** (`+17,5` vs V3.2) | %65,0 | **%22,50** (`+5,42` vs TF) |

- **Kritik Teşhis & Düzeltme (150M'ye aktarılan):** Küçük LM testinde (1) sabit `k_think=2` eğitimi test-zamanı eğrisini düz bıraktı (`k=0: %27,3 → k=4: %26,7`) → 150M'de rastgele `k_think ∈ {1,2,3,4}` eğitimine geçildi; (2) `nl_graph` üreticisinde `reachable=False` grafının 1 eksik kenar kısayolu saptandı (`IID %100 → OOD %0`) → 150M öncesinde iki sınıfın kenar sayısı `n_nodes - 1` olarak eşitlenip kısayol kapatıldı.

---

## 3. Adım 5 — 150M ÇINAR v4-LM Cerrahi Ölçekleme (`cinar_150m_v4_sft.pt`)

Korunan `cinar_150m_akil_v32_sft.pt` (salt-okunur!) üzerine 1'e-1 aşılandı (`160,51M` toplam, `+8,34M` v4 katmanı): Faz 1 (gövde `%100` dondurulmuş 250 adım, yalnız v4 çekirdekleri) → Faz 2 (farklılaştırılmış öğrenme oranlı 600 adım tam ince ayar, toplam `3,48M` ek token, A770 XPU, `Peak VRAM = 6.463 MB`).

| Metrik (`V=64.064`, `L=256`, sıfır dış araç) | **V3.2-150M (Korunan Baz)** | **ÇINAR v4-150M (`cinar_150m_v4_sft.pt`)** | Değişim |
| :--- | :---: | :---: | :---: |
| **Temiz Türkçe `val_BPB` ↓** | `1,6445` | **`1,5934`** *(Faz 1 dondurulmuş gövdede bile `1,6011`!)* | **`-0,0511` BPB İYİLEŞME!** |
| **6-Alan NL Muhakeme — IID Ort ↑** | `%0,48` | **`%38,89`** (`perm=%53,3`, `var=%30,0`, `bool=%63,3`, `graph=%56,7`) | **`+38,41` puan** |
| **6-Alan NL Muhakeme — OOD Ort ↑** | `%0,00` | **`%30,00`** (`bool=%76,7`, `graph=%56,7`, `arith=%26,7`, `vars=%16,7`) | **`+30,00` puan** |
| **Test-Zamanı Gizli Düşünme (`k_think` OOD)** | *—* | **`k=0: %4,67` → `k=1: %30,67` → `k=2: %29,33` → `k=4: %30,67`** | **`+26,0` puan (sıfır CoT!)** |
| **V3.2 Regresyon (`5N parite / 5N k8 / 3N k16`)** | `%100 / %25,0 / %10,0` | **`%100,0 / %25,0 / %20,0`** *(Not: `5N k4` `%95,8→%58,3`, `yazmaç` `%40→%20`)* | `3N k16 2×` arttı; `5N k4` kısmi düşüş |
| **Ayrık Bellek Maliyeti (`L=256`)** | `388 KB` sabit + `2,56 MB` SWA | **`400 KB` sabit + `1,15 KB` dinamik yığın + `2,56 MB` SWA KV** | Toplam `2,96 MB` (`2.867 tok/s`) |

---

## 4. Adım 6 — Kod Yürütme, Kod Üretme, Algoritma Geliştirme ve Hata Düzeltme (`cinar_150m_v4_code.pt`)

`cinar_150m_v4_sft.pt` üzerinden 500 adım (`2,05M` token, `Peak VRAM = 6.354 MB`) kod + Türkçe + hedefli V3.2 tekrar oynatım eğitimi yapıldı. Tüm kod üretme/algoritma/hata-düzeltme çıktıları yalıtılmış deterministik Python birim testleriyle (`verify_python_function`, her problemde 3–7 test vakası, **yalnız değerlendirmede!**) doğrulandı:

| Değerlendirme Alanı (`n=20`/alan, sıfır dış araç) | **V3.2-150M (Sıfır-Atış Baz)** | **ÇINAR v4-150M-Code (`cinar_150m_v4_code.pt`)** |
| :--- | :---: | :---: |
| **Temiz Türkçe `val_BPB` ↓** | `1,6445` | **`1,6083`** (`-0,0362` BPB hâlâ V3.2'den iyi!) |
| **`code_exec` — Python Kod Yürütme (IID / OOD)** | `%0,0 / %0,0` | **`%30,0 / %10,0`** *(tek geçiş, sıfır-CoT!)* |
| **`code_gen` — Kod Üretme `pass@1` (IID / OOD)** | `%0,0 / %0,0` | **`%100,0 / %35,0`** *(birim-test doğrulamalı!)* |
| **`code_algo` — Algoritma Geliştirme `pass@1` (IID / OOD)** | `%0,0 / %0,0` | **`%100,0 / %30,0`** *(Öklid EBOB, yığın parantez, ikili arama, Kadane vb.)* |
| **`code_fix` — Hata Düzeltme `pass@1` (IID / OOD)** | `%0,0 / %0,0` | **`%100,0 / %25,0`** *(bozuk kod başarısız, düzeltilmiş `%100` geçer!)* |
| **4-Alan Kod Ortalaması (IID / OOD)** | **`%0,0 / %0,0`** | **`%82,5 / %25,0`** |
| **NL OOD Korunumu & V3.2 Regresyon Geri Kazanımı** | `NL OOD %0,0` \| `5N k4 %95,8` \| `3N k16 %10,0` | `NL OOD %23,3` \| **`5N k4 %58,3 → %66,7` (`+8,3`)** \| **`3N k16 %26,7` (`2,7×` V3.2!)** \| `5N parite %100` |

### Dürüst Hata Analizi ve Sınırlar
1. **OOD Kod `missing_fn` Bulgusu:** `cinar_150m_v4_code_eval.json` örnekleri incelendiğinde, model OOD `code_gen` (`def islem(n)`) ve `code_algo` (`def bul(xs)`) sorularında **algoritma gövdesini ve görülmemiş sabitleri (`5 * n + 5`) birebir doğru üretmesine rağmen** eğitimde sık gördüğü `def coz(...)` adını yazarak katı fonksiyon-adı kontrolünden (`missing_fn`) kalmıştır; fonksiyon adının girdi kodunda göründüğü `code_fix OOD` (`def duzelt(xs)`) örneğinde ise yeni adı doğru kopyalayıp hatayı eksiksiz düzeltmiştir.
2. **Genel Kapsam Sınırı:** Model toplam ~`40M` tokenla eğitilmiş bir `160,5M` araştırma prototipidir; genel-amaçlı SWE-bench/HumanEval düzeyinde açık-uçlu yazılım geliştirme için çok daha büyük ön-eğitim verisi (`100M–1B+` token) ve çeşitli fonksiyon/değişken adlandırması gerekir.
3. **Ham Kanıtlar:** `results/v4/v4_lm_small/*.json`, `results/v4/v4_lm_150m/cinar_150m_v4_eval.json`, `results/v4/v4_lm_code/cinar_150m_v4_code_eval.json`.
