# ÇINAR V5.2 — P7a RAPORU: V5-D "büyük katsayı duvarı" — doğrusal denklem → donmuş sinirsel bilgisayar

**Ön kayıt:** `research/v5_2/p7_math/DESIGN.md` (+ Ek 1 = iterasyon 2, iterasyon 1 tohum 0 testinden SONRA yazıldı) · **Ham sonuçlar:**
`results/v5_2/p7_math/p7a_*_s{0,1,2}.json`, V5-D yeniden koşuları `v5d_rerun/`; tablo `SUMMARY.md` (`summarize_p7.py`, elle kopya yok) ·
**Donanım:** CPU (boşta öncelik, 2 iş parçacığı), koşu başına ~4–9 dk · **Durum:** iterasyon 1 (ön kayıtlı) **PARTIAL**; iterasyon 2 **PASS**;
ikincil G7-4 her iki iterasyonda **PASS**

## 1. Soru
V5-D `linear_eq`te sürekli modeller (GRU + ProtoCE, Transformer) `ood_coeff`te %3–8'de kaldı. H-P7a: katsayılar metinden öğrenilen bir
ayrıştırıcıyla P3c-a'nın DONMUŞ sinirsel bilgisayarına (ISA-8; öğrenilmiş ALU / karşılaştırıcı / program sayacı) program olarak yazılırsa,
aynı eğitim verisiyle genellenir. Görev ve test kümeleri V5-D'den **değiştirilmeden** (aynı üretici, aynı test tohumları, n=512/rejim).

## 2. Sonuçlar (TEST, 3 tohum ortalaması ± std)
| kol | param | iid | ood_sym | **ood_coeff** | **ood_tree** | zincir doğruluğu iid / coeff / tree |
|---|---|---|---|---|---|---|
| **`alg` iterasyon 1** (ön kayıtlı) | 254.688 | 100 | 38,2 ± 11,8 | **73,4 ± 1,1** | 5,9 | 100 / 73,6 / 0 |
| **`alg` iterasyon 2** (Ek 1) | 380.594 | 100 | 34,6 ± 8,4 | **99,02 ± 0** | 5,6 | 100 / 100 / 0 |
| `noproc` (aynı gövde, sınıf başı) | 254.688 | 67,1 | 48,2 | 4,8 | 7,6 | — |
| `noproc_aux` (+ aynı ayrıştırma etiketleri) it1 / it2 | 254.688 / 380.594 | 67,3 / 60,7 | 43,3 / 39,5 | 7,0 / 6,1 | 6,0 / 6,6 | 99,8 / 72,3 / 0 · 99,7 / 93,7 / 0 |
| V5-D `cinar_semantic_proto` (yeniden, 3 tohum) | 145.763 | 60,1 | 35,4 | 5,3 | 6,5 | — |
| V5-D `cinar_ce_only` | 145.763 | 58,8 | 31,5 | 5,6 | 6,3 | — |
| V5-D `transformer_math` | 125.315 | 65,6 | 44,9 | 7,7 | 5,9 | — |
| _oracle-program → aynı çekirdek (tavan)_ | | 100 | 100 | 99,02 | 100 | |
| **İkincil (eğitimde 2–3 terim + dağıtma):** `alg_cov` it1 / it2 | | 100 / 100 | 42,2 / 35,6 | 95,8 / **99,02** | **99,9 / 100** | 100 / 96,7 / 99,8 · 100 / 100 / 100 |
| `noproc_cov` / `noproc_aux_cov` it1 / `noproc_aux_cov` it2 | | 58,9 / 63,6 / 48,4 | 43,6 / 39,5 / 35,8 | 6,4 / 9,0 / 6,6 | 13,5 / 16,0 / 15,0 | — / 91,6–94,9 / 94,9–97,1 |

Sızıntı: OOD kümelerinde test ∩ eğitim = 0; `iid` test denklemlerinin 411–436/512'si eğitimde de üretildi (kısa denklem uzayı küçük) —
iid, tüm kollar için büyük ölçüde ezberdir; iddialar OOD rejimlerine dayanır. 8 bit taşma: test ood_coeff 5/512 → tavan %99,02.

## 3. Kapılar
* **İterasyon 1 (ön kayıtlı):** G7-1 ood_coeff 73,37 ≥ 80 → **FAIL**; G7-2 − en iyi kontrol (V5-D transformer 7,68) = **+65,69** ≥ 30 → PASS;
  G7-3 iid 100 → PASS → **PARTIAL**.
* **İterasyon 2 (Ek 1):** G7-1 **99,02** → PASS; G7-2 **+91,34** → PASS; G7-3 100 → PASS → **PASS**.
* **İkincil G7-4:** it1 alg_cov ood_tree 99,93, kontrolden +83,98 → PASS; it2 100,00, +85,02 → PASS.

## 4. Yorum
* **V5-D teşhisi doğrulandı:** aynı veriyle eğitilen, aynı ayrıştırma etiketlerini %94–97 doğru öğrenen (`noproc_aux_cov` zincir
  doğruluğu) sürekli kontroller cevabı %6–16'da bırakıyor; aynı ayrıştırmayı kesin sinirsel bilgisayarda yürüten kol %99–100. Duvar
  ayrıştırmada değil, katsayı aritmetiğinin sürekli uzayda yapılmasındaydı.
* **İterasyon 1'in kaybı tamamen ayrıştırıcıdaydı** (sembolik yürütme tanısı = sinirsel yürütme): konuma bağlı işaret kısa yolu ve
  "iki basamaklı sayı 1–3 ile başlar" ezberi. İşaretli okuyucu + ayrı sayı okuryazarlığı verisiyle zincir doğruluğu %100'e çıktı.
* **Sözdizimi kapsamı gerekli:** ana kolda parantez eğitimde hiç yok → ood_tree %6 (beklenen; DESIGN §6). Sözdizimi görülünce
  (yalnız 2–3 terim) 4–5 terimli iç içe dağıtmalı denklemler %100.
* **`ood_sym` çözülmedi** (%35–42): görülmemiş harflerin gömmeleri eğitilmemiş; bu tasarımın hedefi değildi. V5-D kontrolleri %31–48.

## 5. Sınırlar (açıkça)
Sentetik; MATH/GSM8K iddiası yok. **Çözüm yöntemi verilir:** 21 komutluk sabit kuyruk (A=0 durumları, işaret normalizasyonu, tekrarlı
çıkarma ile bölme) yapısal önseldir; model cebiri keşfetmez. Öğrenilen: metinden hangi katsayının hangi yazmaca hangi işaretle gideceği
(ayrıştırıcı) ve yürütme çekirdeği (P3c-a'da öğrenildi, burada donmuş). Horner okuyucu (iterasyon 2'de işaretli) yapısal önseldir.
Token-düzeyi ayrıştırma etiketleri ağır gözetimdir (P4). İterasyon 2 sonuçlar görüldükten sonra tanımlandı; kapılar değişmedi.
8 bit aralık (|değer| ≤ 127). Çıkarımda derleyici / sembolik çözücü / Python YOK (sembolik yürütme yalnız tanı sütununda).

## 6. Kısa Türkçe özet (§15)
**Ölçülen:** V5-D linear_eq dört rejimi, eşit veri kontrolleri ve V5-D modellerinin 3 tohumlu yeniden koşusu. **Değişen:** iterasyon 2'de
işaretli okuyucu, E=8, ayrı okuryazarlık verisi. **Başarısız:** iterasyon 1 G7-1 (73,4); ood_sym; ana kolda ood_tree (sözdizimi yok).
**Sonraki:** P7b (poly_equiv, ön kayıt `DESIGN_P7b.md`, CPU'da koşuyor). **Kaynak:** CPU 39 koşu × ~4–9 dk (3'erli paralel, toplam
~70 dk); GPU yok.
