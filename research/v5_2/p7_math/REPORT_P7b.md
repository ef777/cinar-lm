# ÇINAR V5.2 — P7b RAPORU: polinom eşdeğerliği (V5-D `poly_equiv`) → donmuş sinirsel bilgisayar

**Ön kayıt:** `research/v5_2/p7_math/DESIGN_P7b.md` (+ Ek 1, tohum 0–1 testinden SONRA) · **Ham sonuçlar:** `results/v5_2/p7_math/p7b_*_s{0,1,2}.json`,
V5-D yeniden koşuları `v5d_rerun/v5d_poly_equiv_*` · **Tablo:** `SUMMARY_P7b.md` (`summarize_p7b.py`) · **Donanım:** CPU · **Durum:**
ön kayıtlı karar **FAIL** (G7b-1 ve G7b-2 FAIL, G7b-3 PASS). Ek 1 (kapsam kolu) koşuyor.

## 1. Kurulum
İki ifade aynı ikinci derece polinom mu (yakın-hata negatifleri: tek katsayı ±1/±2; şans %50). Test = V5-D test kümeleri (n=512/rejim).
P7a iterasyon 2 mimarisi değiştirilmeden: karakter ayrıştırıcı → (E1 − E2) katsayılarını yazmaçlarda biriktiren ISA-8 programı → donmuş
P3c-a bilgisayarı; sabit 8 komutluk kuyruk "üç katsayı da sıfır mı" (yapısal önsel). Eğitim: V5-D `train` (2 terim, yalnız E1'de dağıtma).

## 2. Sonuçlar (TEST, 3 tohum ortalaması ± std)
| kol | iid | ood_sym | ood_coeff | ood_tree | zincir iid / coeff / tree |
|---|---|---|---|---|---|
| **`alg`** | **100,00** | 61,26 ± 2,87 | **99,54 ± 0,51** | 47,85 ± 0 | 100 / 97,4 / 0 |
| `noproc` | 62,24 | 64,71 | 54,10 | 51,30 | — |
| `noproc_aux` (aynı ayrıştırma etiketleri) | 55,47 | 55,92 | 51,04 | 50,91 | 100 / 80,9 / 0 |
| V5-D `cinar_semantic_proto` (yeniden) | 63,34 | 64,26 | 55,08 | 50,72 | — |
| V5-D `cinar_ce_only` | 67,71 | 66,99 | 57,23 | 50,52 | — |
| V5-D `transformer_math` | 57,03 | 59,77 | 51,76 | 47,85 | — |
| _oracle-program tavanı_ | 100 | 100 | 100 | 100 | |

Test ∩ eğitim: iid 5–11/512, OOD 0.

## 3. Kapılar (ön kayıtlı)
* G7b-1 ood_coeff 99,54 (≥ 90) **ve** ood_tree 47,85 (≥ 80) → **FAIL**.
* G7b-2 − en iyi kontrol: ood_coeff **+42,3** ama ood_tree −3,5 (ikisi de ≥ 25 olmalı) → **FAIL**.
* G7b-3 iid 100 → PASS. **Karar: FAIL.**

## 4. Okuma
* **Büyük katsayı duvarı polinomda da aşıldı:** ood_coeff %99,5, V5-D modelleri %51–57 (şansa yakın). `noproc_aux` ayrıştırma
  zincirini %81 doğru öğreniyor ama cevabı %51'de bırakıyor — P7a'daki gibi duvar ayrıştırmada değil, sürekli uzayda aritmetikte.
* **Sözdizimi genellemesi yok:** ood_tree'de `alg` 3 tohumda da tam %47,85 = "her zaman eşit değil" (zincir %0). Eğitimde E2'de hiç
  dağıtma ve hiç 4–5 terim yok (DESIGN §2'de önceden not edildi). Ayrıştırıcı görmediği yapıyı derleyemiyor; işlemci yanlış programı
  doğru yürütüyor. Ek 1 bunu ayrı ölçer (P7a'da aynı kapsam kolu ood_tree'yi %100'e taşımıştı).
* `ood_sym` %61 (kontroller %56–67): görülmemiş harflerin gömmeleri eğitilmemiş; çözülmedi.

## 5. Sınırlar
Sentetik; çözüm şeması (fark katsayılarının sıfır testi) yapısal önseldir; token-düzeyi ayrıştırma etiketleri ağır gözetimdir; 8 bit.
Çıkarımda derleyici / sembolik çözücü yok.
