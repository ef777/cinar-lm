# ÇINAR V5.2 — P2-R: çekirdek eğitiminde "yeniden başlat + doğrulamayla seç" PROTOKOLÜ — ÖN KAYIT

_Yazıldı: 2026-12-26 ~14:55, koşulardan ÖNCE. Mekanizma hipotezi DEĞİL (P2 çizgisi H1–H4 ile §15 gereği kapalı); ölçülen şey bir
**eğitim protokolünün** tekrarlanabilirliği. V6 asgari koşulu "bağımsız testte tekrarlanabilir yürütme" için kanıt._

## 1. Bilinen (öncesi)
`cf` tarifesi (W_cmp + cf_stack rastgele yeniden başlatma, 3000 adım, lr 5e-3, inv_t 1,5→12) ile 6 başlatmanın 2'si kusursuz
(0..63 kapsamlı karşılaştırmada 0 hata). V5.2a+ protokolü (tohum başına en çok 3 başlatma, ölçüt 0..15 kapsamlı 0 hata) 3 tohumun
2'sinde C1'i geçti (s1: 3 başlatmanın hiçbiri ölçütü sağlamadı). Gözlenen başarısızlıklar yapısal: eşitlik köşegeni (IF_EQ 64/4096
yanlış) veya IF_GT köşegeni.

## 2. Protokol (değişmeden uygulanır)
Yeni meta-tohumlar **10, 11, 12** (veri örneklemesi `--seed`, init üreteci 4242+seed+1000·r; önceki koşularla çakışmaz). Her meta-tohum
için r = 0, 1, …, 5 (en çok **R = 6**) sırayla `train_core_v52.py --reinit cf --train_only W_cmp,cf_stack --steps 3000 --lr 5e-3
--inv_t_lo 1.5` (önceki `cf` ile birebir aynı), etiket `_pr_r{r}`. **Seçim ölçütü (yalnız eğitim-içi doğrulama):** en iyi
checkpoint'te 0..15 kapsamlı karşılaştırma 0 hata; sağlanan ilk başlatmada durulur. Hiçbiri sağlamazsa doğrulama skoru en iyi
olan seçilir.

## 3. Kapılar (seçilen çekirdek, meta-tohum başına)
* **R1 (birincil):** 0..63 kapsamlı karşılaştırma (IF_GT + IF_EQ, 2×4.096 çift) **0 hata** — 3/3 meta-tohumda.
* **R2:** test programları (`eval_p2.py`, oracle paket, snap kapalı) rand L128 ≥ %95 ve P1 deep ≥ %95 — 3/3.
* Karar: R1 ve R2 → **PASS**; R1 2/3 → **PARTIAL**; aksi **FAIL**.
* Betimsel: başlatma başına başarı oranı (bu 6–18 koşu + önceki 6), gereken ortalama başlatma sayısı, CPU süresi.

## 4. Kaynak
CPU, boşta öncelik, maske 0xFFC, koşu başına 2 iş parçacığı (~15–20 dk); 3 meta-tohum paralel; en kötü durum 6 koşu × 20 dk ≈ 2 sa.
