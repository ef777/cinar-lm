# ÇINAR V5.2 — P2 İşlemci Kararlılığı: ÖN KAYIT (V5.2b çekirdeği)

_Yazıldı: 2026-12-26 ~06:45 TSİ, P2 H4 eğitimlerinden ÖNCE. Sonuçlara bakılarak değiştirilmez; değişiklikler tarihli "Ek" olarak eklenir._

## 0. Önceki keşif bulguları (ön kayıt dışı, DOĞRULAMA kümeleri; hepsi raporlanır)
* V5-A çekirdeği: aritmetik 0..63 kusursuz; öğrenilmiş karşılaştırıcı kusurlu (IF_EQ a==b 64/64 yanlış), kontrol yığını kanonik değil.
* Çekirdek v2 (V5.2a+): karşılaştırıcı + kontrol yığını yeniden öğrenildi (3000 adım, tavlama 1,5→12, iz gözetimi). Başlatmaya bağlı
  yerel minimum ("IF_EQ hiç doğru değil"); tohum başına 3 yeniden başlatmada 2/3 tohum kusursuz (`core_select.json`).
* V5.2b aday çekirdeği = **VE-monoidi yığın** (`exec = Π_frames σ(it·exec_head(frame))`) + **yerel çerçeveler** (eylem ve itilen ilk durum
  ebeveyni okumaz) + eşitlik-dengeli müfredat (%50). Tohum 0 (`core_v2_v52b_cand_s0`): 0..63 kapsamlı 0 hata; doğrulamada rastgele
  L128/L256/L512/L1024 **%100**; P1 yuvalanmış derinlik 3–8 %98,4 (snap ile %100), `deep_long` %71,9 (snap ile %100), `cascade` %96,9 (snap %100).
  Tohum 1 ve 2 aynı eşitlik minimumunda (IF_EQ 64/4096 yanlış).
* Başlatma güvenilirliği için üç keşif hipotezi BAŞARISIZ: H1 eşitlik %50 (kısmi), H2 karşılaştırıcı bağlama `tie_cmp` (daha kötü, 1500. adımda durduruldu),
  H3 MSB→LSB tarama (0..63 genellemesini bozdu). Görev belgesi §15 ("üç anlamlı hipotez sonrası dur") gereği bu çizgi kapatıldı; H4 farklı
  bir mekanizmadır (gözetim sinyali), ayrı ön kayıtla denenir.

## 1. Hipotez H4
Eşitlik minimumu, karşılaştırıcı durumunun (3 durumlu tarama otomatonu) **anlamsal olarak serbest** olmasından ve IF_EQ için sabit bir duruma
çökmesinden kaynaklanır. IF adımlarında karşılaştırıcının son durumuna **ara-sonuç gözetimi** (etiket 0=EŞİT, 1=BÜYÜK, 2=KÜÇÜK; adım öncesi
yazmaçlardan, YALNIZ eğitim) eklemek, çöküşü engeller ve aday çekirdeği tohumdan bağımsız olarak kusursuz öğrenir.
* Bu etiket bir eğitim gözetimidir (iz gözetimi gibi); çıkarımda yoktur. Durum anlamını (durum 0 = EŞİT) sabitler — bu bir önseldir, raporlanır.
* Mimari değişmez (2.800 öğrenilmiş parametre; aritmetik tabloları V5-A'dan donmuş, karşılaştırıcı + kontrol yığını rastgele başlatılıp öğrenilir).

## 2. Koşular (CPU, 1 iş parçacığı/koşu, tohum 0/1/2, yeniden başlatma YOK)
`train_core_v52.py --steps 3000 --reinit cf --train_only W_cmp,cf_stack --inv_t_lo 1.5 --lr 5e-3 --eq_frac 0.5 --product_exec 1 --local_frames 1 --cmp_sup 1.0 --tag _p2h4`
Seçim: eğitim betiğinin kendi doğrulama ölçütüyle en iyi adım (değişmedi). Test kümeleri yalnız sonda, bir kez.

## 3. Ölçütler (test tohumları; oracle paketler; snap kapalı ve açık ayrı raporlanır)
* 0..63 kapsamlı IF_GT / IF_EQ (4096'şar).
* Rastgele programlar (V5.2a üreteci, 0..15, derinlik-1 dallı): L = 128, 256, 1024; test tohumu `6_900_000 + 9_973·L`, n=128.
* P1 test rejimleri (`deep`, `deep_long`, `ladder`, `cascade`; derinlik 3–8), n=256.
* Değişmezlik (invariance): ELSE/ENDIF/NOP paketlerinin kullanılmayan alanları (dst/src1/src2/imm) rastgele tek-sıcak değerlerle
  doldurulduğunda doğruluk değişimi (V5.2a test `iid` ve `struct`). Ölçülür, kapı değildir (yazma kapıları V5-A'dan donmuş).

## 4. Ön kayıtlı kapılar (3 tohum)
* **Q1 güvenilirlik:** 3 tohumun HER BİRİ 0..63 kapsamlıda 0 hata (IF_GT ve IF_EQ).
* **Q2 uzun program (snap kapalı, ortalama):** L128 ≥ %95 ve L1024 ≥ %85.
* **Q3 derinlik (snap açık, ortalama):** P1 `deep`, `ladder`, `cascade` her biri ≥ %95.
* Karar: Q1–Q3 → PASS (V5.2b çekirdeği = bu reçete; 161M entegrasyonu). Q1 FAIL ama Q2/Q3 tohum ortalamasında PASS → PARTIAL. Aksi FAIL.
* Snap (ayrıklaştırma) bir çıkarım-zamanı yansıtmasıdır (simpleks köşesine argmax); öğrenilmiş değildir, açıkça raporlanır.
