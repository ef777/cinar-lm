# ÇINAR V5.2 — P8b Ek 1: öğrenilen sabit bellekli SEMBOL TABLOSU ile doğal-dil `nl_vars` — ÖN KAYIT

_Yazıldı: 2026-12-26 ~16:10, Ek 1 eğitiminden ÖNCE. Bilinenler: P8b (ön kayıtlı) FAIL — tohum 0 test ood 28,12, oracle paketle 96,09;
teşhis (doğrulama): op %99,9, sabit %100, ama dst %79 / src1 %50 / q %80 (iid), tanım > 64 token uzaktayken dst/src1 %20–36
(`REPORT_P8b.md`). Ayrıca ekintok aynı adı bağlama göre farklı token yapıyor (' s', ', s', '(s', ' s.'). Duman testleri (2 adım, CPU)
yalnız çalışırlık içindir, çıktıları silindi. Bu, P8b'nin AYRI iterasyonudur; P8b kaydı değişmez._

## 1. Hipotez
H-P8b-E1: bağlama darboğazı, (i) ad kimliğinin token biçiminden bağımsız tanınması ve (ii) pencereden bağımsız, sabit bellekli bir
ad → yuva tablosu ile kalkar; aynı köprü doğal-dil değişken sorularında (görülmemiş adlar + 2–3 kat uzun) işlemciyi kullanır.

## 2. Mekanizma (`research/v5_2/p8_integrated/symtab.py`, `ParserS`)
* **Tek yapısal önsel — ad kimliği (sabit, öğrenilmez):** token'ın alfabetik içeriği 1–2 harfse (küçük harf) o dizgeye sabit rastgele
  birim vektör (64 boyut; 869 ad, 217 KB sabit tampon), aksi 0. Girdi kodlama önselidir (rakam bölme / Horner ile aynı tür).
* **Öğrenilen:** tanım kapısı p_t; önek-toplam (Poisson-binom) sayaç → yuva; yuvaya ad vektörü yazımı; alan başına (dst, src1, q)
  yerel işaretçi (son 16 token, içerik + göreli konum) → ad sorgusu → yuva eşleşmesi (öğrenilen sıcaklık); eski başlıkla öğrenilen
  karışım kapısı. Yuva j = yazmaç r_j (K = 6). 33.973 yeni parametre. Durum sabit: C (7), S (6×64), w (6), 15 token tampon.
* **Eğitim etiketi (yalnız eğitim):** tanım ad token'ı = tanım SET olayının 2 token öncesi (doğrulandı: 6.400 tanımın hepsi), BCE
  (pozitif ağırlık 10); diğer alanlar P8b ile aynı parse kaybı (karışım dağılımına CE). Programlar ve negatiflerde tanım etiketi 0.
* **Çıkarım:** harici Python / ayrıştırıcı / sembolik tablo YOK; akışta kesin (161M + ParserS: |Δlogit| ≤ 2,5e-5, C=1 ve 37).

## 3. Deney (P8b ile AYNI; tek fark `--symtab 1`)
`train_p8b.py --symtab 1 --tag _st`, 1.000 adım, aynı veri/tohumlar/lr (sembol tablosu lr_new 1e-3), aynı varyantlar: `bridge`,
`randproc` (aynı ParserS), `noproc_e2e` (AYRI ParserS kopyası, sembol tablosu dahil, cevap kaybı akar — eşit gözetim + eşit
mekanizma, yalnız yürütücü yok), `lm_only`, `v52p_zeroshot`, `bridge@oracle`. Test: `eval_p8b.py --tag _st` (n=512/rejim).

## 4. Kapılar (P8b'den AYNEN; TEST, 3 tohum ortalaması)
* **G8b-1:** bridge ood ≥ 80 ve ≥ lm_only + 30 ve ≥ noproc_e2e + 20.
* **G8b-2:** randproc ood ≤ bridge − 40.   **G8b-3:** bridge iid ≥ 95.
* **G8b-4:** program unutma (iid, len32, num_arith, num_held; Py+TR 8 hücre ort.): P8b-E1 − V5.2a+ ≥ −2.
* **G8b-5:** resmî NL_OOD diğer 5 alan (n=50/alan), köprü açık vs kapalı (P8b ile aynı ölçüt; kanıt kapısı KAPALI, min_events=0): her biri ≥ kapalı − 2 ve ort. ≥ kapalı − 1.
* Karar: hepsi → PASS; G8b-1 geçer, diğerlerinden biri düşer → PARTIAL; G8b-1 düşer → FAIL.
* **Erken durdurma kuralı (önceden):** tohum 0 TEST bridge ood < 40 ise G8b-1 belirlenmiş FAIL'dir; tohum 1–2 koşulmaz.
* İkincil (betimsel): doğrulama alan doğruluğu (dst, src1, q) ood'de; tanımdan > 64 token uzak olaylarda.

## 5. Kaynak
A770; tohum başına ~50 dk eğitim + değerlendirmeler; P9 XPU bittikten sonra, V5.2a kalanından önce (PAUSE_QUEUE).
