# ÇINAR V5.2 — P1 RAPORU: öğrenilmiş hiyerarşik sözdizimi (girinti sayacı) pilotu

**Ön kayıt:** `research/v5_2/p1_syntax/DESIGN.md` (Ek 1: softstack tek tohum; Ek 2: v2 iterasyonu) · **Ham sonuçlar (tümü 3 tohum, `softstack` 1):**
`results/v5_2/p1_syntax/p1_*_s*.json`; tüm tablolar `results/v5_2/p1_syntax/SUMMARY.md` (`summarize_p1.py`, elle kopya yok) ·
**Donanım:** CPU (boşta öncelik), koşu başına ~1–2 saat · **Durum:** ön kayıtlı `counter` **FAIL**; iterasyon 2: `counter2` **PARTIAL**,
`counter2_ctx` **PASS** (3 tohum, tüm rejimler ≥ %96)

## 1. Soru
V5.2a'da Python `struct` hatalarının kaynağı: çift girinti azalmasında ikinci `ENDIF` kaçıyor; ekintok derinlik-3+ girinti
token'ını hiç görmüyor. H-P1: girinti bileşimsel birimlerle temsil edilirse (tokenizer işlemi, açıkça raporlanır) Z_D üzerinde
öğrenilmiş iki ötelemeli sayaç + öteleme-eşdeğişimli fark okuması, eğitimde görülmeyen blok uzunluklarına (5–32) ve derinliklere
(3–8) geneller; düz SWA, geniş veri kapsamlı düz SWA ve V4 SoftStack genellemez.

## 2. Sonuçlar (TEST, n=256/rejim, `seg_exact` = programın tüm token'larında op + sayım doğru)
Rakamlar `SUMMARY.md`'den (3 tohum ortalaması ± std; tohum sayısı tabloda). Eğitim: derinlik 1–2, blok 1–4.

| varyant | iid | long_block (5–32) | deep (3–8) | deep_long | ladder | cascade (tek token'da 3–8 kapanış) |
|---|---|---|---|---|---|---|
| `flat` (düz SWA) | 100 | 100 | **0** | 0 | 0 | 0 |
| `flat_cov` (eğitim derinlik ≤3, blok ≤8) | 100 | 100 | 18,6 | 19,1 | 26,0 | 18,1 |
| `softstack` (V4, 1 tohum) | 100 | 100 | 0 | 0 | 0 | 0 |
| `counter` (ön kayıtlı, v1) | **0** | 0 | 0 | 0 | 0 | 0 |
| `counter_ctx` (v1) | 100 | 100 | 1,2 | 0 | 2,9 | 4,3 |
| **`counter2`** (v2, 3 tohum) | **100** | **100** | **95,3 ± 8,1** | **98,8 ± 2,0** | **88,9 ± 19,2** | **83,3 ± 28,9** |
| **`counter2_ctx`** (v2, 3 tohum) | **100** | **100** | **96,0 ± 3,8** | **97,4 ± 2,4** | **98,4 ± 1,6** | **96,1 ± 3,1** |
| `rule` (eğitimsiz elle kural, üst sınır) | 100 | 100 | 100 | 100 | 100 | 100 |

Gerçek sayım değerine göre: `counter2` ve `counter2_ctx` n = 1..7 kapanışın **hepsinde %100**; `flat` n ≥ 3'te %0, `flat_cov`
n ≥ 4'te (eğitim kapsamı dışı) %0. Sızıntı (test programı eğitimde): tüm rejimlerde 0.

## 3. Kapılar
* Ön kayıtlı `counter` (v1): K1 iid **0** → **FAIL**. Teşhis (Ek 2): yapıcı kontrolde aynı mekanizma elle ayarlanınca 6 rejimin
  hepsinde 32/32 → matematik doğru, **optimizasyon** başarısız (yerel denetleyici sayaçları öğrenemedi); `counter_ctx` ise +1/+2
  ötelemesiyle sayaçları atlayan kısa yol buldu (iid %100, derinlikte %0).
* İterasyon 2 `counter2` (sayaçlara YALNIZ eğitimde ara gözetim: c = satır başından beri girinti birimi, p = önceki satırın
  girintisi; pozitif öteleme kaldırıldı): K1 100 ✓; K2 long_block 100 ✓, deep 95,3 ✓, deep_long 98,8 ✓, **ladder 88,9 ✗,
  cascade 83,3 ✗**; K3 deep: counter2 − flat = +95,3, counter2 − flat_cov = +76,6 ✓ → **PARTIAL**.
* `counter2_ctx` (eylem başları gövde bağlamını da görür; 3 tohum): K1 100, K2 her rejim ≥ 96,0, K3 +95,8 / +77,2 → **PASS**
  (iterasyon 2; tohum 1 ilk koşusu sistem commit belleği tükenince OOM ile çöktü — log `counter2_ctx_s1_OOM_crash.log` — ve aynı
  ayarla yeniden koşuldu). ENDIF olay precision/recall tüm rejimlerde 100 / 100.

## 4. Yorum
* **Veri kapsamı çözüm değil:** düz SWA'ya derinlik 3 ve blok 8'e kadar veri vermek (`flat_cov`) derinlik 4–8'i kurtarmıyor
  (sayım n ≥ 4'te %0). Genelleme, sayım yapısının mimaride olmasından geliyor.
* **V4 SoftStack (tek tohum) burada genellemedi** (%0); aynı yığın matematiği bu görevde sayaç kadar işe yaramadı.
* **Mekanizma tek başına yetmiyor:** ön kayıtlı v1 hem yerel hem bağlamsal denetleyicide başarısız oldu; ara sayaç gözetimi (yalnız
  eğitimde) gerekiyor. Bu, P4 (gözetim azaltma) için açık bir soru olarak kalır.
* `counter2`'nin tohum varyansı yüksek (ladder ± 19, cascade ± 29); `counter2_ctx` kararlı (std ≤ 3,8) — V5.2b bu reçeteyi kullanır.

## 5. Sınırlar
Yalnız Python girintisi; Türkçe açık `BİTİR` ile V5.2a'da zaten %100. Girinti birimlerine bölme bir tokenizer işlemidir. Fark okuma
cebiri (Z_D ötelemeleri) elle seçilmiş yapısal önseldir; hangi token'ın sıfırladığı/artırdığı/mandalladığı öğrenilir. Bu pilot
yalnız segmentasyonu ölçer; yürütme ve 161M entegrasyonu (V5.2b) ayrıdır.

## 6. Açık kalanlar
* Yok (tüm kollar 3 tohum; `softstack` ön kayıt Ek 1 gereği 1 tohum).

## 7. Kısa Türkçe özet (§15)
**Ölçülen:** öğrenilmiş girinti sayacının görülmemiş derinlik/blok/kapanış sayısına genellemesi. **Değişen:** v2'de sayaç ara
gözetimi + öteleme kümesi. **Başarısız:** ön kayıtlı v1 (0), SoftStack (0), düz SWA (derinlikte 0). **Sonraki:** `counter2_ctx`
reçetesi V5.2b'de 161M gövdeye takılı (GPU kuyruğunda); ara sayaç gözetimini azaltmak açık soru. **Kaynak:** CPU, ~20 koşu × 1–2 saat (paralel), GPU yok.
