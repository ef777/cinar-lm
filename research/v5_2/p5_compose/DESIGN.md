# ÇINAR V5.2 — P5: heterojen operatör bileşimi — ÖN KAYIT

_Yazıldı: 2026-12-26 ~10:40 (TSİ), ana koşulardan ÖNCE. Yalnız duman koşuları (20 adım; sayılar kullanılmadı, silindi) ve
modelsiz tanımlanabilirlik analizi (`ident_p5.py`, yalnız veri üreteci) yapıldı. Değişiklikler tarihli "Ek" olur._

## 1. Bağlam
V5-B (PARTIAL): görev kimliksiz 4 uzman (SO(16) perm, SO(8) geom, (S¹)⁴ aritmetik, GENEL çapraz-alan MLP) C4'te en iyi %32,4;
Transformer %29,9. Ajan belgesi P5 hedefi C4 ≥ %80, kontroller: dense soft, sparse top-k, FFN-MoE, eşit bütçeli Transformer;
eğitimde ≤ 2 aile, test 3/4/8 (+16); görülmemiş sıra ve bağımlılık grafikleri; uzman başına nedensel ablasyon; gerçek süre ve aktif
hesap; ortak temsilin bilgi kaybı ve uzman çökmesi.

## 2. Ön analiz — tanımlanabilirlik (MODEL YOK; `results/v5_2/p5_compose/ident_p5.json`)
Eğitim dağılımında (≤ 2 aile) dört X-op toplam yalnız 96 (kontrol, hedef) bileşiminde görülür. Test cevabının eğitimden
**belirlenmiş** olduğu dizi oranı:

| rejim | tablo/ezber (`lookup`) | H-P5 eşdeğişimli (`equiv`) |
|---|---|---|
| iid, single_long, comp3 | 100 | 100 |
| **comp4** | **54,69** | **73,83** |
| comp8 | 36,91 | 53,12 |
| comp16 | 15,43 | 20,51 |
| walk4 (yeni) | 52,34 | 64,65 |
| walk8 (yeni) | 21,48 | 25,78 |

Sonuç (önceden): ezber öğrenici C4'te ~%55 + şans ile sınırlıdır; aritmetik hedefli X-op'ları öteleme eşdeğişimiyle genelleyen bir
model bile katı olarak ~%74 + şans ile sınırlıdır. **C4 ≥ %80 katı tanımlanabilirliğin ötesindedir**: ancak kontrol okumasının
sıkıştırılmış kod öğrenmesi (ör. tüm çift değerler → aynı kontrol) veya geometrik eylemin görülmemiş yüzlere doğru genellemesi ile mümkündür.

## 3. Hipotez H-P5 (kontrollü cebirsel eylemler)
Çapraz-alan işlemleri ayrı bir genel uzman DEĞİL, **hedef dilimin kendi grup eylemi**dir; eylemin parametreleri token gömmesi +
DİĞER dilimlerden öğrenilen kontrol okumasının fonksiyonudur (kontrol ≠ hedef): `x'_e = x_t + g_e(x_t)·C_e(S_{−e})`,
`S_e ← Expert_e(S_e; x'_e)`. Hedef eylem hedef durumdan bağımsız olduğundan (dönme/öteleme), görülmemiş (kontrol, hedef)
bileşimlerine genelleme beklenir. `g_e` için L1 cezası 0,05 (en kısa tanım önseli). V5-B uzmanları ve okuma değiştirilmeden kullanılır;
tek yapısal değişiklik genel çapraz uzmanın kaldırılması + kontrollü parametre modülasyonu. Parametre: 31.179 (V5-B 63.897,
Transformer 118.416) — bütçe kontrollerden küçük.

## 4. Kurulum
CPU, 2.000 adım, B=128, AdamW lr 4e-3 kosinüs (V5-B ile aynı), eğitim tohumları 61M+ (V5-B'den ayrık), doğrulama 9,1M+,
test 9,2M+, n_val=256, n_test=512 / rejim. Rejimler: V5-B'nin 6'sı + `ood_walk4/8` (ARITH merkezli rastgele bağımlılık
yürüyüşü: görülmemiş sıra/grafik, 4/8 X geçişi). 3 tohum.

**Kollar:** `transformer`, `ffn_moe`, `v5b_dense`, `v5b_sparse` (kontroller, V5-B kodu); `ctrl_dense`, `ctrl_sparse` (H-P5);
`ctrl_self_dense` (ablasyon: kontrol hedef dahil tüm durumdan → eşdeğişim kırılabilir); `ctrl_none_dense` (ablasyon: kontrol yok).

## 5. Ön kayıtlı kapılar (test, 3 tohum ortalaması)
* Seçim (doğrulamadan): H-P5 kolu = {ctrl_dense, ctrl_sparse} içinden val C4 en yüksek; en iyi kontrol = {transformer, ffn_moe,
  v5b_dense, v5b_sparse} içinden val C4 en yüksek.
* **G5-1** (ajan hedefi) H-P5 kolu C4 ≥ %80. _Ön analiz bunun katı tanımlanabilirliğin ötesinde olduğunu söylüyor._
* **G5-2** H-P5 kolu C4 − en iyi kontrol C4 ≥ 15 puan.
* **G5-3** (mekanizma) `ctrl_dense` − `ctrl_self_dense` C4 ≥ 10 puan.
* **G5-4** (nedensellik) H-P5 kolunda her uzmanın ablasyonu C4'ü ≥ 10 puan düşürür.
* Raporlanır: tüm rejimler ve tanımlanabilirlik sınırlarına oranı, walk4/8, single_long gerilemesi, uzman kullanımı/çökme
  (C4 yönlendirici karışıklığı), doğrusal prob ile faktör bilgisi (iid / C4 / walk4), gerçek süre (ms) ve uzman çağrısı/token.
* Karar: G5-1 + G5-2 + G5-4 → PASS; G5-2 (G5-1 olmadan) → PARTIAL; aksi FAIL.

## 6. Önceden bilinen sınırlar
Uzman türleri (SO(m), çember) ve dilim boyutları V5-B'den gelen yapısal önseldir; aile sayısı (3 dilim) bilinir varsayılır.
Kontrol "diğer dilimlerden" okunur: bu, kontrol-hedef ayrımı önselidir ve açıkça belgelenir. Sentetik görev; genel akıl yürütme iddiası yok.
