# ÇINAR V5.2 — P7a: V5-D "büyük katsayı duvarı" — doğrusal denklem → donmuş sinirsel bilgisayar — ÖN KAYIT

_Yazıldı: 2026-12-26 ~12:20, herhangi bir P7a EĞİTİMİNDEN ÖNCE. Yapılanlar: derleyici doğrulaması (tüm V5-D test/doğrulama
kümelerinde sembolik yürütme = V5-D oracle, taşma hariç 0 hata), oracle-program → sinirsel çekirdek kontrolü (test iid/ood_coeff/
ood_tree ilk 128: 128/128), 20 adımlık duman koşusu (tohum 99, sonuçları silindi, karar için kullanılmadı). Değişiklikler tarihli "Ek" olur._

## 1. Soru (ajan belgesi P7 — "V5-D büyük katsayı başarısızlığını gizleme")
V5-D `linear_eq`te tüm modeller (sürekli GRU + ProtoCE, Transformer) `ood_coeff`te %3–8'de kaldı; teşhis: katsayı toplama/bölme
sürekli uzayda dışdeğerlenmiyor. **H-P7a:** katsayılar metinden öğrenilen bir ayrıştırıcıyla P3c-a'nın DONMUŞ sinirsel bilgisayarına
(ISA-8, öğrenilmiş ALU/karşılaştırıcı/PC) program olarak yazılırsa, aynı eğitim verisiyle `ood_coeff` (görülmemiş |A| 6–11, çözüm
−12..12, 3 basamaklı sabitler) genellenir; eşit veri/hesaplı kontroller genellemez.

## 2. Görev ve veri (V5-D'den DEĞİŞTİRİLMEDEN)
* Üretici `research/v5/v5d_math/math_pilot._gen_linear_eq_pair`; 35 sınıf (çözüm −16..16, ÇÖZÜM YOK, SONSUZ).
* **Test = V5-D'nin kendi test kümeleri** (`V5D_REGIMES` tohumları, 128'lik parçalar, n=512/rejim): `iid`, `ood_sym` (görülmemiş
  değişken harfleri), `ood_coeff`, `ood_tree` (taraf başına 4–5 terim + `k*(v±m)` dağıtma — V5-D eğitiminde parantez HİÇ yok).
* Doğrulama: yeni tohumlar (`p7_eq.VAL_SEEDS`), yalnız günlük; **model/ayar seçimi YOK** (son adım değerlendirilir).
* Eğitim: V5-D `train` rejimi, 1.500 adım × B=128 (V5-D ile aynı miktar), tohum tabanı 77.000.000 (V5-D'den ayrı).
* Test ∩ eğitim (ilk 1.500 adım) metin çakışması raporlanır (kısa iid denklemler tekrar edebilir).

## 3. Mimari ve arayüz (çıkarımda derleyici / sembolik çözücü / Python YOK)
* Girdi: V5-D karakter sözlüğü + girdi sonu işareti `|` (sözlükte zaten var).
* **Gövde** (tüm kollarda aynı): gömme (d=96) + nedensel derinlik-evrişimi (k=3) + 2 katman GRU + LayerNorm (~255K param).
* **`alg`**: karakter başına E=4 yuva {op, dst, src1, src2, döngü biti, imm kaynağı (okunan sayı / negatifi / sabit tablo), imm sabiti (256)}
  + Horner sayı okuyucu (eylem tut/sıfırla/sürdür + rakam; v ← 10v+d mod 256 — V5.2a+ ile aynı YAPISAL önsel). argmax yuvalar →
  program → **sabit çözüm kuyruğu** eklenir → `ProgramCore8` (P3c-a; W_pc/REM seçimi P3c-b ile aynı kural, `wpc8_select_val.json`)
  DUR'a kadar (≤512 iç adım) → r4 yazmacı = sınıf.
* **Yapısal önseller (açıkça):** (i) Horner okuyucu; (ii) **çözüm yöntemi verilir**: 21 komutluk sabit kuyruk (A=0 durumları, işaret
  normalizasyonu, tekrarlı çıkarma ile bölme) her programa aynen eklenir — model cebiri KEŞFETMEZ; öğrenilen: metinden hangi
  katsayının hangi yazmaca hangi işaretle gideceği (ayrıştırma) + yürütme çekirdeği (P3c-a'da öğrenildi, burada donmuş); (iii) 8 bit
  ikiye-tümleyen aralık: |B| > 127 olan örnekler sarar (test ood_coeff 5/512 → tavan %99,0).
* Eğitim: **yalnız-parse** (V5-G reçetesi; çekirdekten gradyan yok), olay ağırlığı 10, çağrı kuralı etiketleri. Etiketler YALNIZ
  eğitimde eğitim-zamanı derleyiciden (`p7_eq.compile_eq`).

## 4. Kollar (3 tohum: 0, 1, 2; aynı veri, aynı adım, AdamW lr 3e-3 kosinüs, wd 1e-4 — V5-D ile aynı)
| kol | açıklama |
|---|---|
| `alg` | H-P7a |
| `noproc` | aynı gövde + 35 sınıflı baş, cevap CE'si (eşit veri/hesap) |
| `noproc_aux` | `noproc` + `alg`'ın yuva/okuyucu etiket kayıpları (eşit gözetim) |
| V5-D yeniden koşu | `cinar_semantic_proto`, `cinar_ce_only`, `transformer_math` — V5-D betiği değiştirilmeden, CPU, 3 tohum |
| `oracle-program` | derleyici programı → aynı çekirdek (tavan; model değil) |
| İKİNCİL `*_cov` | `alg_cov`, `noproc_cov`, `noproc_aux_cov`: eğitimde taraf başına 2–3 terim + %35 dağıtma (`gen_cov`); yalnız ood_tree sorusu |

## 5. Ölçütler
Test doğruluğu (rejim başına), zincir doğruluğu (tüm yuvalar + okuyucu değerleri derleyiciyle birebir), sembolik-yürütme tanısı
(ayrıştırıcı programı Python'da yürütülür — YALNIZ hata ayrıştırması için, cevapta kullanılmaz), durma oranı, program > 64 yuva oranı,
taşma oranı, parametre sayısı, çekirdek durum baytı, süre.

## 6. Ön kayıtlı kapılar (TEST, 3 tohum ortalaması)
* **G7-1:** `alg` `ood_coeff` ≥ %80.
* **G7-2:** `alg` − en iyi kontrol (`noproc`, `noproc_aux`, üç V5-D modeli; her biri 3 tohum ort.) `ood_coeff`te ≥ 30 puan.
* **G7-3:** `alg` `iid` ≥ %95.
* Karar: G7-1..3 → **PASS**; yalnız G7-2 → **PARTIAL**; aksi **FAIL**.
* Raporlanır, kapı yok: `ood_sym` (görülmemiş harf gömmeleri eğitilmemiş — düşük olabilir), `ood_tree` (ana kolda sözdizimi hiç
  görülmedi — düşük beklenir).
* **İkincil (G7-4):** `alg_cov` `ood_tree` ≥ %80 ve `*_cov` kontrollerinden ≥ 30 puan üstün.

## 7. Bilinen sınırlar (şimdiden)
Sentetik; MATH/GSM8K iddiası yok. Çözüm yöntemi verilmiş program (yapısal); ağır token-düzeyi gözetim (P4 bunu ayrıca inceler).
Değişken adı genellemesi (`ood_sym`) bu tasarımın hedefi değil. Polinom/matris/trigonometri/diferansiyel (P7'nin geri kalanı) NOT RUN.

## Ek 1 (2026-12-26 ~12:20; iterasyon 1 tohum 0 TEST sonucu GÖRÜLDÜKTEN SONRA yazıldı → "iterasyon 2")
**İterasyon 1 (ön kayıtlı) değişmez ve olduğu gibi raporlanır** (tohum 0 test: iid 100, ood_coeff 71,9; kontroller 5–6).
**Teşhis (yalnız DOĞRULAMA, tohum 0, ood_coeff 125/512 zincir hatası):** (a) imm işareti (`isrc`) — iki basamaklı negatif x katsayısında
(`-12*a`) işaret ayraçtan 5 karakter geride; eğitimde x katsayıları tek basamaklı (işaret hep 4 geride) → konuma bağlı kısa yol;
(b) okuyucu eylemi — ilk rakamı 4–9 olan iki basamaklı sayılarda ("74") ikinci rakam "sürdür" yerine "sıfırla"; V5-D eğitiminde iki
basamaklı sayılar yalnız 1–3 ile başlar.
**İterasyon 2 değişiklikleri (yalnız bunlar):**
1. **İşaretli Horner okuyucu** (yapısal önsel): durum (v, s); eylemler {tut, '+'/'=' → s=+1,v=0, '−' → s=−1,v=0, ilk rakam v=s·d,
   sürdür v=10v+s·d (mod 256)}. imm kaynağı artık yalnız tarafa ve hedef yazmaca bağlı (A: sol +okunan / sağ −okunan; B: sol −okunan /
   sağ +okunan); katsayısız `x` için sabit tablo ±1 (işaret 2 karakter geride, eğitimde görülür).
2. Dağıtma: r3 = k (işaretli, +okunan), r2 = ∓m (tarafa göre), ayraçta işaretten bağımsız SABİT 8 komut (iki döngü: k>0 ve k<0) →
   **E = 8 yuva** (tüm kollarda).
3. **Sayı okuryazarlığı verisi** (aritmetik genelleme verisinden AYRI; V5.2a `lit` ile aynı ilke): her adımda 128 denkleme EK olarak
   32 okuryazarlık dizisi — 1–4 adet işaretli sayı (0..127, düzgün) + `|`; YALNIZ okuyucu kaybı (yuva kaybı maskeli, cevap yok).
   V5-D denklem verisi değişmez.
Kollar: `alg_it2`, `noproc_aux_it2` (aynı başlar/okuyucu/okuryazarlık; eşit gözetim), `alg_cov_it2`, `noproc_aux_cov_it2`; 3 tohum.
`noproc` ve V5-D kontrolleri değişmez (okuryazarlık verisini kullanacak başları yok). Kapılar G7-1..G7-4 AYNEN, "iterasyon 2" etiketiyle;
karar iterasyon 1 ve 2 için ayrı ayrı yazılır. §15 gereği bu çizgide en çok bir iterasyon daha yapılır.
