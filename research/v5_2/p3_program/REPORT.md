# ÇINAR V5.2 — P3a RAPORU: öğrenilmiş program sayacı ile döngü yürütme (çekirdek pilotu)

**Ön kayıt:** `research/v5_2/p3_program/DESIGN.md` (+ Ek 1, Ek 2 — ikisi de ana koşulardan ÖNCE) · **Ham sonuçlar:**
`results/v5_2/p3_program/p3_{pc,final_only,pc_table,gru,nopc}_s*.json`; tablolar `SUMMARY.md` (`summarize_p3.py`, elle kopya yok) ·
**Donanım:** CPU (boşta öncelik, 1–2 iş parçacığı) · **Durum: PASS** (L1–L5, 3 tohum, kilitli test tohumu 8.700.000)

## 1. Soru
Token-senkron çekirdek her satırı bir kez yürütür; döngü (satır ≠ adım) çözülemez. H-P3: döngü = koşullu blok + çerçeveye bağlı geri
kenar; çekirdeğe program belleği + simpleks program sayacı (PC) + çerçevelere adres/döngü biti eklenir; PC'nin eylemi (ilerle / tepe
çerçeve adresine atla) **öğrenilmiş 104 parametrelik** bir otomattır (Walsh açılımı `W₀[op] + W_e·e + W_l·l + W_el·e·l`).

## 2. Sonuçlar (TEST, n=256/rejim, 3 tohum; eğitim: yineleme 1–8, derinlik 1, döngü dal içinde değil)
| varyant | param | iid | it16 | it32 | **it63** | zero | nested | nested_long | loop_in_if | seq2 | noloop |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **`pc`** (öğretmen zorlamalı PC gözetimi) | 104 | 100 | 100 | 100 | **100** | 100 | 100 | 100 | 100 | 100 | 100 |
| **`final_only`** (PC etiketi YOK) | 104 | 100 | 100 | 100 | **100** | 100 | 100 | 100 | 100 | 100 | 100 |
| `pc_table` (iterasyon-1 tablosu) | 104 | 100 | 100 | 100 | 100 | 100 | 97,9 | 95,1 | 100 | 100 | 100 |
| `gru` (d=96, düşünme adımlı) | 92.864 | 17,6 | 20,3 | 18,4 | 20,7 | 91,0 | 2,3 | 5,1 | 58,6 | 23,4 | 10,9 |
| `nopc` (tek geçiş, 1 tohum) | 104 | 18,0 | 7,4 | 8,2 | 11,3 | 100 | 41,8 | 30,5 | 53,5 | 23,8 | 100 |

Tüm `pc`/`final_only` hücrelerinde std 0 ve durma %100 (S = 2·oracle_adım + 32 içinde DUR). `pc_table` `loop_in_if` durması 85,0 ± 25,9.
Sızıntı (test ∩ örneklenmiş eğitim): 0. Program çekirdeği durumu (fp32): 3.220 B.

## 3. Kapılar
L1 iid 100 (≥99), noloop 100 ✓ · L2 it16/it32/it63 100 (≥95) ✓ · L3 zero/nested/nested_long/loop_in_if/seq2 100 (≥95) ✓ ·
L4 durma 100 (≥99) ✓ · L5 it32: pc − nopc **+91,8** (≥50), pc − gru **+81,6** (≥30) ✓ → **PASS**.

## 4. Yorum
* 8 yinelemeyle eğitilen 104 parametre **63 yinelemeye**, iç içe döngülere (dış×iç 5..8×5..8) ve dal içindeki döngülere %100 genelleniyor.
* **PC gözetimi gerekmiyor:** yalnız son yazmaç değerinden öğrenen `final_only` da her rejimde %100 (gözetim azaltma — P4 için olumlu
  işaret, ama burada paketler hâlâ oracle).
* Walsh açılımı (etkileşim terimleri sıfırdan başlar) tabloya göre iç içe döngülerde daha sağlam (tablo: nested 97,9 / nested_long 95,1).
* Eşit veri GRU (893× parametre) ve tek geçiş çekirdek döngü sayısına genellemiyor.

## 5. Sınırlar ve yapısal önseller (açıkça)
Kaydır(+1) matrisi; itmede adres/döngü bitinin çerçeveye yazılması; atlama hedefinin tepe çerçeve adresi olması; DUR soğurucu yuvası;
PC yeniden normalleştirme + γ=2 keskinleştirme (Ek 1); sınırlı bellek N=48 ve iç adım sınırı S. Paketler **oracle** (ISA programı
verilir; metinden ayrıştırma P3b/P3c-b'de). Değerler Z_64 (6 bit; 8 bit ISA-8 sürümü P3c-a'da, PASS). Ek 2'deki öğretmen zorlaması ve
Walsh parametrelemesi duman koşularından sonra ama ana koşulardan ÖNCE kararlaştırıldı; duman koşularının gördüğü test tohumu "yanmış"
sayılıp yeni kilitli test tohumu kullanıldı.

## 6. Kısa Türkçe özet (§15)
**Ölçülen:** öğrenilmiş PC'nin döngü sayısı/iç içelik/dal içi döngüye genellemesi. **Değişen:** Ek 1 (PC keskinleştirme, sorgu yazmacı),
Ek 2 (öğretmen zorlaması, Walsh). **Başarısız:** yok (tablo ablasyonu iç içe döngüde %95–98). **Sonraki:** P3b (161M + döngülü metin) ve
P3c-b (161M + V4 code_exec) GPU kuyruğunda. **Kaynak:** CPU; `pc` ~2.600 s, `final_only` ~2.100 s, `pc_table` ~4.500 s, `gru` ~230 s
koşu başına (paralel); GPU yok.
