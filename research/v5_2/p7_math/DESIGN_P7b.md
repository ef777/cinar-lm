# ÇINAR V5.2 — P7b: polinom eşdeğerliği (V5-D `poly_equiv`) → donmuş sinirsel bilgisayar — ÖN KAYIT

_Yazıldı: 2026-12-26 ~12:50, herhangi bir P7b EĞİTİMİNDEN ÖNCE (P7a iterasyon 1 sonuçları biliniyor, iterasyon 2 sonuçları henüz YOK).
Yapılanlar: derleyici doğrulaması (V5-D poly_equiv test/doğrulama/eğitim kümelerinin hepsinde sembolik yürütme = etiket, 0 hata),
20 adımlık duman koşuları (tohum 97; sonuçları silindi)._

## 1. Soru
V5-D `poly_equiv` (iki ifade aynı polinom mu; yakın-hata negatifleri: tek katsayı ±1/±2) — V5-D'de tüm modeller %50–66 (şans %50).
**H-P7b:** P7a mimarisi (karakter ayrıştırıcı → ISA-8 programı → donmuş P3c-a bilgisayarı) (E1 − E2) katsayılarını kesin biriktirip
sıfır testi yapınca, görülmemiş büyük katsayılara (`ood_coeff`) ve 4–5 terimli ağaçlara (`ood_tree`) genellenir.

## 2. Görev / veri (V5-D'den DEĞİŞTİRİLMEDEN)
Üretici `math_pilot._gen_poly_equiv_item`; 2 sınıf. **Test = V5-D poly_equiv test kümeleri** (`V5D_REGIMES` tohumları, n=512/rejim).
Doğrulama: yeni tohumlar (yalnız günlük, seçim YOK). Eğitim: V5-D `train`, 1.500 adım × B=128, tohum tabanı 78.000.000.
V5-D eğitiminde E1 her zaman bir dağıtma terimi içerir (E2 içermez); `ood_tree`de E2 de dağıtma + 4–5 terim.

## 3. Mimari (P7a iterasyon 2 ile aynı bileşenler; önceden seçildi)
Gövde (gömme + nedensel evrişim + 2×GRU, d=96), E=8 yuva, **işaretli Horner okuyucu** (yapısal; '|' ve girdi sonu '=' işareti sıfırlar),
**ayrı sayı okuryazarlığı verisi** (adım başına 32 dizi, yalnız okuyucu kaybı). Yazmaçlar r0=c2, r1=c1, r2=c0 (E1 − E2), r3=k, r4=m;
`c·v^2` komutu '^' karakterinde. **Sabit kuyruk (yapısal önsel, 8 komut):** çıktı r6 = [c2 = c1 = c0 = 0]. Yalnız-parse eğitimi;
çıkarımda derleyici/oracle/Python YOK.

## 4. Kollar (3 tohum)
`alg` · `noproc` (aynı gövde, 2 sınıflı baş) · `noproc_aux` (+ aynı yuva/okuyucu/okuryazarlık kayıpları) · V5-D yeniden koşu
(`cinar_semantic_proto`, `cinar_ce_only`, `transformer_math`, betik değiştirilmeden, CPU) · oracle-program tavanı.

## 5. Ön kayıtlı kapılar (TEST, 3 tohum ortalaması)
* **G7b-1:** `alg` ood_coeff ≥ 90 **ve** ood_tree ≥ 80.
* **G7b-2:** `alg` − en iyi kontrol (5 kontrol kolu) hem ood_coeff hem ood_tree'de ≥ 25 puan.
* **G7b-3:** `alg` iid ≥ 95.
* Karar: hepsi → PASS; G7b-2 yalnız → PARTIAL; aksi FAIL. `ood_sym` raporlanır (kapı yok; görülmemiş harf gömmeleri eğitilmemiş).
* Sınırlar: sentetik; çözüm şeması (sıfır testi) verilir; ağır token-düzeyi gözetim.
