# ÇINAR V5.2 — P5 RAPORU: heterojen operatör bileşimi (kontrollü cebirsel eylemler)

**Ön kayıt:** `research/v5_2/p5_compose/DESIGN.md` (koşulardan önce; modelsiz tanımlanabilirlik analizi dahil) · **Ham sonuçlar:**
`results/v5_2/p5_compose/p5_{model}_s{0,1,2}.json`, `ident_p5.json`; tablolar `SUMMARY.md` (`summarize_p5.py`, elle kopya yok) ·
**Donanım:** CPU, 1 iş parçacığı, koşu başına ~2–3 dk (8 model × 3 tohum) · **Durum: FAIL** (G5-1..G5-4 hepsi FAIL)

## 1. Soru
V5-B'de C4 (dört aile bileşimi) en iyi %32,4'te kaldı. H-P5: çapraz-alan işlemi ayrı genel uzman değil, **hedef dilimin kendi grup
eylemi**dir; parametreleri diğer dilimlerden öğrenilen kontrol okumasıyla modüle edilir → görülmemiş (kontrol, hedef) bileşimlerine
genelleme. Önceden yazılan analiz: C4 ≥ %80 katı tanımlanabilirliğin ötesinde (eğitimden belirlenen pay: ezber %54,7, eşdeğişimli %73,8).

## 2. Sonuçlar (TEST, n=512/rejim, 3 tohum ortalaması; eğitim ≤ 2 aile)
| model | param | iid | single_long | comp3 | **comp4** | comp8 | comp16 | walk4 | walk8 |
|---|---|---|---|---|---|---|---|---|---|
| **`ctrl_dense`** (H-P5, doğrulamayla seçildi) | 31.179 | 92,6 | 60,4 | 51,5 | **27,8** | 25,6 | 21,2 | 32,1 | 25,1 |
| `ctrl_sparse` (H-P5 top-1) | 31.179 | 85,8 | 31,3 | 35,7 | 23,8 | 23,6 | 19,8 | 31,5 | 22,9 |
| `ctrl_self_dense` (kontrol = kendi dilimi) | 32.203 | 83,3 | 32,9 | 45,7 | 24,7 | 19,6 | 20,6 | 26,8 | 21,6 |
| `ctrl_none_dense` (kontrol yok) | 31.179 | 90,1 | 51,4 | 47,5 | **32,7** | 27,8 | 22,1 | 35,4 | 24,8 |
| **`v5b_dense`** (en iyi kontrol, doğrulamayla) | 63.897 | 87,2 | 42,5 | 41,2 | **32,6** | 22,1 | 21,7 | 38,7 | 27,7 |
| `v5b_sparse` | 63.897 | 75,3 | 29,0 | 29,0 | 26,2 | 19,6 | 18,5 | 32,2 | 23,8 |
| `ffn_moe` | 55.460 | 95,2 | 70,9 | 16,9 | 24,7 | 15,1 | 16,6 | 23,4 | 18,8 |
| `transformer` (eşit bütçe üstü) | 118.416 | 96,2 | 16,3 | 50,4 | 26,1 | 18,2 | 16,9 | 29,0 | 18,1 |
| _tanımlanabilirlik sınırı (ezber / eşdeğişimli)_ | | 100 / 100 | 100 / 100 | 100 / 100 | 54,7 / 73,8 | 36,9 / 53,1 | 15,4 / 20,5 | 52,3 / 64,7 | 21,5 / 25,8 |

## 3. Kapılar
* G5-1 C4 27,80 ≥ 80 → **FAIL** · G5-2 `ctrl_dense` − `v5b_dense` = **−4,75** (≥ 15) → **FAIL** · G5-3 ctrl_dense − ctrl_self_dense = +3,13
  (≥ 10) → **FAIL** · G5-4 uzman ablasyonu C4 düşüşü (tohum ort.) −3,0 / +2,5 / +9,4 (her biri ≥ 10) → **FAIL** → **Karar: FAIL**.

## 4. Teşhis
* **Kontrol mekanizması zarar vermiyor ama yardım da etmiyor:** kontrolsüz aynı mimari (`ctrl_none_dense`) C4'te kontrollü sürümden
  4,9 puan iyi. Kontrol kapıları L1 cezasıyla küçük kaldı (eğitimde ortalama kapı ~0,03).
* **Durum temsili OOD'da çöküyor:** doğrusal prob, iid'de permütasyon faktörünü %87, yüzü %86, değeri %94 kodluyor; C4'te bu oranlar
  %6 / %27 / %22'ye düşüyor (`ctrl_dense`). Hata yalnız okumada değil, durumun kendisinin eğitim manifoldundan çıkmasında.
* **Uzman ablasyonu nedensel değil:** ilk uzmanı kapatmak C4'ü 3 puan ARTIRIYOR. Uzmanlar C4'te gerçek hesabı taşımıyor.
* Hiçbir model eşdeğişimli tanımlanabilirlik sınırına (73,8) yaklaşmadı; en iyiler ezber sınırının da (54,7) çok altında (~33).

## 5. §15 kapanışı ve alternatifler
C4 hattında dört anlamlı yaklaşım denendi (V5-B'nin üç iterasyonu + P5). Çizgi kapatıldı. Önerilen alternatif (koşulmadı, ayrı ön
kayıt gerekir): **ayrık simpleks faktör durumu + öğrenilmiş geçiş tensörleri** (V5-A/P3 reçetesi). Durum perm (24) × yüz (6) ×
değer (16) simpleksinde tutulur, her işlem bir öğrenilmiş geçiş tensörüdür. P3a/P2-W'de ayrık durumlu otomatlar uzunluk/derinlik
OOD'da %100 genellemişti. Burada temsil çöküşü (§4) sürekli durumun sorunudur. Uyarı: tanımlanabilirlik sınırı mimariden bağımsızdır;
görülmemiş (kontrol, hedef) X-op'ları için ek yapısal önsel olmadan C4 ≥ %80 mümkün değildir. Bu önsel açıkça belgelenmelidir.

## 6. Kısa Türkçe özet (§15)
**Ölçülen:** C4/C8/C16 ve yeni bağımlılık yürüyüşleri (walk4/8), nedensel ablasyon, prob, süre. **Değişen:** genel çapraz uzman →
kontrollü hedef eylemi. **Başarısız:** tüm kapılar; kontrollü eylem kontrolsüz sürümden de kötü. **Sonraki:** C4 çizgisi kapalı;
ayrık faktör durumu ayrı ön kayıtla önerilir. **Kaynak:** CPU 24 koşu × ~2,5 dk (6'şar paralel, toplam ~11 dk); GPU yok.
