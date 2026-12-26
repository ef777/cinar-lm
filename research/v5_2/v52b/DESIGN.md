# ÇINAR V5.2b — Birleşik 161M sinirsel bilgisayar: ÖN KAYIT

_Yazıldı: 2026-12-26 ~07:15 TSİ, herhangi bir V5.2b eğitiminden ÖNCE. Sonuçlara bakılarak değiştirilmez; değişiklik tarihli "Ek" olur.
Başlatma koşulu: ön kayıtlı V5.2a / V5.2a+ GPU kuyruğu bittikten sonra (kullanıcı talimatı: önce mevcut işler)._

## 0. Gerekçe (bağımsız bileşen bulguları; ayrıntılar kendi raporlarında)
* V5.2a (FAIL, A1/A4): köprü kayıpsız (= tavan), ama donmuş V5-A çekirdeği ve sayı okuma kusurlu; Python iç içe sözdizimi kırık.
* V5.2a+ : Horner afin-monoid sayı okuyucu → 161M içinde görülmemiş sayılar doğrulamada %92–95 (test BEKLİYOR).
* P2 (keşif + H4 ön kaydı): VE-monoidi yığın + yerel çerçeveli çekirdek, başarılı başlatmada TEST'te L1024 %100, derinlik 3–8 %100;
  başlatma güvenilirliği ≈ 1/3 (Q1 FAIL).
* P1 pilot: bileşimsel girinti + IndentScan (öğrenilmiş Z_D sayaçları, ara gözetim) — doğrulamada derinlik 3–8 ve tek token'da 8 ENDIF %100
  (v2, tohum 0; 3 tohum/test sürüyor).

## 1. Soru
Bu üç mekanizma 161M Türkçe LM'nin gizli durumlarıyla **birlikte** çalışır mı: LM'nin kendi token çıktısı, eğitimde görülmemiş
derinliklerde (3–8), uzunluklarda (≤128 satır), tek token'da çoklu blok kapanışında ve görülmemiş sayılarda doğru cevabı üretir mi?

## 2. Mimari (çıkarım; etiketsiz)
* LM 161M **donmuş** (SHA kontrol). 14 özellik haritası.
* `ParserB` = V5.2a+ `ParserP` (SWA d=256 n=2 + Horner) + **IndentScan** (Z_16, öteleme {−2,−1,0}; eylem başları `[a_t, Wₑe_t, Wₑe_{t−1}]`,
  e = LM gömme katmanı, RMS-normlu; P1 v2 `counter2_ctx` reçetesi). Sayım başı: token başına "bu token'dan önce kapanan blok sayısı" (0..15).
* `BackEndB`: olay dizisi = her token t için önce `argmax cnt_t` adet ENDIF mikro-olayı (sabit paket: op=ENDIF, diğer alanlar 0 — çağrı kuralı),
  sonra token'ın kendi olayı (`p_NOP < 0,5`). **Öğrenilmiş olay döngüsü:** tek token birden çok çekirdek adımı tetikler.
* Çekirdek: P2 VE-monoidi + yerel çerçeve tasarımı, yığın kapasitesi 12 çerçeve (192 B); ağırlık **doğrulama ölçütüyle seçilmiş**
  `core_v2_p2h4_s0` (P2 doğrulamasında tüm rejimler %100, 0..63 kapsamlı 0 hata). Seçim kuralı ve başlatma başarı oranı raporlanır.
  Çıkarımda snap KAPALI (ön kayıt; snap ayrıca ablasyon olarak raporlanır).
* Okuma: ondalık çıkış kodlayıcısı + kapılı geç-füzyon (V5.2a+); cevap LM'nin kendi `cik` başından.

## 3. Eğitim (parse-only; çekirdek no_grad)
* Başlangıç: V5.2a+ `v52p_A_bridge_s{seed}` (parser+Horner+okuma) — yeni: `IndentScan`, `e_proj`.
* Veri: V5.2a eğitim akışı (rastgele, derinlik-1, L 4–16, 0..15) + `lit` %25 (yalnız SET, 16..63∖H) + **iç içe programlar %35**
  (P1 `train` rejimi: derinlik 1–2, blok 1–4, 0..15). Python girinti birimleriyle; Türkçe açık `BİTİR`.
* Kayıplar: V5.2a+ parse kaybı + sayım NLL (sayım>0 token'larında ağırlık 10) + sayaç ara gözetimi (c, p; ağırlık 1) + okuma/kapı.
* 1.200 adım, B=48, lr yeni 1e-3 / taban 2e-4, tohum 0/1/2. A770, tek iş.
* Varyantlar: `bridge`, `randproc` (aynı parser, rastgele çekirdek), `noproc` (çekirdeksiz; ayrı parser, cevap kaybı parser'a akar),
  `oracle` (değerlendirmede etiket paketleri + etiket sayımları = tavan).

## 4. Test rejimleri (test tohumları; n=256/rejim/biçim; `deep_long` ve `long_block` n=128)
V5.2a: `iid, len32, len64, len128, struct, num_arith, num_held` · P1: `long_block, deep, deep_long, ladder, cascade` ·
birleşik: `deep_held` (derinlik 3–8, sabitler yalnız H).
Not: Python metinleri bu fazda girinti birimleriyle tokenlanır (V5.2a'dan farklı tokenizasyon; V5.2a sayıları doğrudan kıyas değildir).

## 5. Ön kayıtlı kapılar (test, 3 tohum ortalaması, `gen`, Py ve TR ayrı ayrı)
* **R1 IID:** `iid` ≥ %97.
* **R2 Uzunluk:** `len128` ≥ %90.
* **R3 Derinlik/sözdizimi:** `deep`, `ladder`, `cascade` her biri ≥ %90; `struct` ≥ %90.
* **R4 Sayılar:** `num_arith` ≥ %90, `num_held` ≥ %85, `deep_held` ≥ %80.
* **R5 Ablasyon:** bridge − randproc ≥ 50 (iid); bridge − noproc ≥ 40 (`deep` ve `num_held`).
* **R6 LM korunur (1 tohum):** V5.2a A6 ölçütleri (BPB_kanonik ≤ taban + 0,005; NL_OOD, V3.2, kod, k-eğrisi ≥ taban − 3).
* **R7 Bellek:** sabit çekirdek (köprü dahil) < 500 KB.
* Karar: R1–R5 ve R7 → PASS (R6 ayrıca); R1–R2 PASS ve R3/R4'ten en az biri PASS → PARTIAL; aksi FAIL.

## Ek 1 — Çekirdek seçim kuralı (2026-12-26 ~07:20, seçim ölçümünden ÖNCE)
§2'deki "doğrulama ölçütüyle seçilmiş `core_v2_p2h4_s0`" ifadesi düzeltilir: p2h4 çekirdekleri o ana kadar yalnız P2 TEST
kümesinde ölçülmüştü (P2 raporu için). Test ile mimari/ağırlık seçimi yasak olduğundan seçim YENİDEN, yalnız doğrulamayla yapılır:
* Adaylar: `core_v2_p2h4_s{0,1,2}`, `core_v2_v52b_cand_s{0,1,2}` (hepsi VE-monoidi + yerel çerçeve).
* Ölçüt (DOĞRULAMA; snap kapalı; yığın 12): `eval_core_long.py` rand L128/256/512/1024 (n=64) ve `eval_core_p1.py`
  P1 val rejimleri (n=128) — 10 sayının ortalaması. Eşitlikte 0..63 kapsamlı karşılaştırıcı hata sayısı (eğitim betiği zaten
  hesaplar; bir mantık tablosudur, örneklem değil), sonra aday listesindeki sıra.
* Seçilen çekirdek V5.2b'nin TÜM tohumlarında kullanılır (çekirdek başlatma güvenilirliği P2'de ayrıca raporlandı; V5.2b'nin
  sorusu entegrasyondur). Çıktı: `results/v5_2/v52b/core_select_val.json`.
