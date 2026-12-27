# ÇINAR V5.2 — P3c-b RAPORU: 161M LM içinde V4 `code_exec` (ham metin → sinirsel bilgisayar)

**Ön kayıt:** `research/v5_2/p3c/DESIGN_P3c_b.md` (2026-12-26, eğitimden önce) · **Ham sonuçlar:** `results/v5_2/p3c/p3c_b/p3c_b_s{0,1,2}.json`,
tam sızıntı indeksleri `results/v5_2/p3c/p3c_b/p3c_b_test_train_overlap_full.json` · **Ağırlıklar:** `E:\cinar_cikti\v5_2\p3c\p3c_b_s{0,1,2}.pt`
· **Donmuş parçalar:** LM SHA-256 `006c9d03…` (V5-F 161M, üç koşuda aynı), çekirdek `core_v2_p2h4_s0`, W_pc `pc8_s0`, REM `rem_v3_s0`
(doğrulama kuralıyla seçildi, `wpc8_select_val.json`) · **Donanım:** Intel Arc A770 XPU, tek iş; eğitim 3.040 / 3.432 / 3.186 s, değerlendirme ~8 dk/tohum
· **Durum: PARTIAL** (K1 PASS, K2 FAIL; K4, K5 PASS; 3 tohum)

## 1. Ne ölçüldü
Donmuş Türkçe dil modeli (161M) V4'ün kendi `code_exec` istemini okur ("Aşağıdaki Python kodunun çıktısı nedir? …"). Öğrenilen
ayrıştırıcı (`ParserC`, 2,73M parametre) metinden token başına ISA-8 komut yuvaları üretir. Bu yuvalar donmuş, öğrenilmiş program
çekirdeğinde (`ProgramCore8`, P3c-a) DUR'a kadar yürütülür. Sorgu yazmacının değeri kapılı enjeksiyonla LM'nin çıkış başına verilir ve
cevabı **LM kendisi üretir** (açgözlü, tam cevap + [SON]). Çıkarımda Python, derleyici, sembolik çözücü veya oracle yoktur. Derleyici
yalnız eğitim etiketi üretir.

Dört şablon ailesi (V4 üreticisi; OOD = daha uzun döngüler/listeler, daha çok deyim, **görülmemiş adlar** t/res/k/p/q/r):
F0 `for` + `if %` biriktirici · F1 sıralı durum güncellemesi + çoklu atama/takas + tek satır `if/else` · F2 liste süzme/toplama ·
F3 `while` sayacı.

## 2. Sonuçlar (TEST, aile başına n=256, 3 tohum ortalaması; tam cevap doğruluğu %)

| | F0 | F1 | F2 | F3 | **4 aile ort.** | tohumlar |
|---|---:|---:|---:|---:|---:|---|
| **OOD `bridge`** | 55,5 | 9,9 | 63,9 | 86,7 | **54,0 ± 5,2** | 59,7 / 49,4 / 52,9 |
| OOD `noproc` (eşit bütçeli kontrol) | 26,2 | 5,3 | 24,2 | 28,3 | 21,0 ± 1,2 | 19,6 / 21,6 / 21,8 |
| OOD `bridge@oracle` (tavan) | 94,8 | 96,5 | 93,5 | 87,9 | 93,2 | |
| OOD `lm_only` (V5-F LM tek başına) | 7,8 | 6,3 | 5,1 | 4,3 | 5,9 | |
| **IID `bridge`** | 95,3 | 22,5 | 91,7 | 100 | **77,4 ± 0,4** | 77,8 / 77,0 / 77,3 |
| IID `noproc` | 87,0 | 8,9 | 31,9 | 100 | 56,9 | |
| IID `bridge@oracle` | 99,9 | 94,8 | 97,0 | 100 | 97,9 | |
| IID `lm_only` | 12,1 | 9,4 | 11,7 | 19,1 | 13,1 | |

`noproc` aynı mimari, aynı veri ve aynı parametre sayısıyla (2.732.157) eğitildi; yalnız çekirdek yok.

## 3. Ön kayıtlı kapılar
| Kapı | Ölçüt | Sonuç | |
|---|---|---|---|
| **K1** | OOD ort. `bridge` ≥ 50 VE `bridge` − `noproc` ≥ 15 | 54,0 ve +33,0 (tohumlar +40,0 / +27,8 / +31,2) | **PASS** |
| **K2** | IID ort. `bridge` ≥ 90 | 77,4 | **FAIL** |
| K3 (raporlanır) | her aile OOD ≥ 50 | F0 55,5 · **F1 9,9** · F2 63,9 · F3 86,7 | 3/4 |
| **K4** | BPB (açık − kapalı) ≤ 0,005 ve kapı açık oranı ≤ %1 | +0,0001 / +0,0002 / +0,0001 (1,6034 → 1,6035); kapı açık ≤ %0,002 | **PASS** |
| **K5** | durma ≥ %99, taşma 0 | durma %100 (24/24 hücre), taşma 0 | **PASS** |

**Karar (ön kayıt §6): PARTIAL.** K1 tek başına geçer, K2 geçmez.

Tek tohum bazında K1'in %50 eşiği tohum 1'de geçilmiyor (49,4). Ön kayıtlı ölçüt 3 tohum ortalaması olduğu için karar değişmez,
ama sonuç eşiğe yakındır. Doğrulama kümesi (n=64) de aynı sırayı verdi: 57,4 / 48,4 / 50,4.

Karşılaştırma (kapı değil): aynı görevde V5-F 161M LM tek başına OOD **%5,9** (n=256; daha önce n=24 ile %4,17), V4-Code %10.
Köprü OOD'yi yaklaşık **9 katına** çıkarır.

## 4. Sızıntı (ön kayıt §5: test ∩ eğitim kod metni)
Eğitim betiği sızıntıyı yalnız **örnekleyerek** saydı (her 3. adım; `test_code_in_train_sampled`). Bu sayım gerçek çakışmayı ~2 kat
eksik gösterdi. Bu nedenle tam 2.000 adımlık eğitim akışı CPU'da yeniden üretildi (`p3c/leak_full_p3c_b.py`; LM gerekmedi). Tam çakışmalar şöyle:

| küme | s0 | s1 | s2 |
|---|---:|---:|---:|
| iid_f0 | 13 | 16 | 7 |
| iid_f3 | 92 | 80 | 23 |
| ood_f3 | 16 | 12 | 0 |
| diğer 5 küme (OOD F0/F1/F2 dahil) | 0 | 0 | 0 |

Sızıntının kaynağı F3'ün küçük program uzayıdır: IID x ∈ 6..15, OOD x ∈ 12..25, adım 2..4; x ∈ 12..15 iki kümede ortaktır.

**Sızıntısız alt küme:** Örnek başına doğruluk kaydedilmediği için tam sızıntısız doğruluk GPU'da yeniden değerlendirme ister ve bu
henüz koşulmadı. Bunun yerine kesin bir alt sınır hesaplandı: çakışan her örneğin doğru cevaplandığı en kötü durum, yani
(doğru − k)/(n − k). Bu sınırda:
* OOD `bridge` 3 tohum ortalaması **≥ 53,9**, `bridge` − `noproc` **≥ +32,6** → **K1 sızıntısız alt kümede de PASS.**
* IID `bridge` ≥ 77,3 → K2 yine FAIL.

Sonuç sızıntıya dayanmıyor. OOD F0, F1 ve F2'de hiç çakışma yok ve köprünün kontrol üstündeki farkı en çok bu ailelerde.

## 5. Teşhis: kayıp nerede?
* **Hesap değil, ayrıştırma.** Derleyici paketleriyle (`bridge@oracle`) aynı çekirdek ve aynı okuma katmanı OOD %93,2 veriyor.
  Köprünün kaybı paket üretiminde.
* **F1 ailesi (sıralı güncelleme + takas + tek satır if/else) ayrıştırılamıyor.** Yuva tam eşleşmesi IID %45, OOD %0,9. Yazmaç
  doğruluğu IID %44,9, OOD %12,8; oracle ile %94,8 / %96,5. K2'nin düşmesinin tek nedeni bu aile: diğer üç ailenin IID ortalaması
  %95,7. F1'de bir satır birden çok komuta açılıyor (`a, b = b, a` geçici yazmaçla 3 MOV; `if/else` iki dal). Token başına E=4
  yuva ve çapa eşlemesi bu yapıyı öğrenmekte zorlanıyor olabilir. Bu bir hipotez; test edilmedi.
* **F0 OOD tohuma duyarlı:** 77,7 / 38,3 / 50,4. Görülmemiş adlar (k, t, res) ve daha uzun `range` sınırları ayrıştırıcıda tohuma
  bağlı biçimde genelleşiyor. IID F0 kararlı: 98,4 / 88,3 / 99,2.
* **F3 OOD tavanı %87,9.** Oracle paketlerle yazmaç değeri %100 doğru, ama tam cevap %87,9. Kayıp değer → metin okuma/üretme
  aşamasında, hesapta değil. Köprü bu tavana ulaşıyor: 86,7.
* F2'de yuva tam eşleşmesi iki varyantta da aynı (%38,7), cevap doğruluğu ise %91,7. Yuva ölçütü cevapla ilgisiz yuvalarda da katı
  görünüyor. Bu ölçüt karar kapılarında kullanılmıyor.

## 6. Başarısız / eksik kalanlar (silinmedi)
* K2 FAIL (F1 ayrıştırma).
* Ön kayıttaki "çakışanlar çıkarılmış ikincil sonuç" yalnız örneklenmiş sayım olarak uygulanmıştı. Tam çakışma bu raporda CPU'da
  hesaplandı ve en kötü durum sınırı verildi; örnek başına sızıntısız doğruluk GPU'da yeniden değerlendirme bekliyor.
* CPU pilotu ve duman koşuları (`p3c_b_cpupilot_s0.json`, `p3c_b_smoke_s0.json`) yalnız akış denetimiydi; karar için kullanılmadı.

## 7. Sınırlar
* V4 `code_exec` 4 sabit şablon ailesidir; "genel Python" iddiası YOK.
* Token düzeyi mikro-işlem etiketleri ağır gözetimdir (yalnız eğitim; P4 bunun azaltılmasını ölçüyor).
* Yapısal önseller (ön kayıt §7): tokenizer kuralları, Horner afin monoidi, işaretli karşılaştırma MSB takası, ikili adres çözücü,
  program belleği + PC çerçeve adresleri, kalan otomatının ara gözetimi.
* 8-bit işaretli sözcük (Z_256); V4 cevapları bu aralıkta.

## 8. Kısa Türkçe özet (ajan belgesi §15)
**Ölçülen:** donmuş 161M LM'nin V4 `code_exec` istemini okuyup öğrenilmiş program çekirdeğini sürmesi ve cevabı kendisinin üretmesi.
**Sonuç:** OOD %54,0 (LM tek başına %5,9; eşit bütçeli işlemcisiz kontrol %21,0) → ajan belgesi P3 hedefi K1 karşılandı, sızıntısız
alt sınır 53,9. IID %77,4 < 90 → **PARTIAL**. **Başarısız:** F1 ailesinin ayrıştırılması (IID %22,5, OOD %9,9; oracle ile %95).
**Sonraki:** F1 için çok-komutlu satır ayrıştırma (P4'ten sonra, yeni ön kayıtla); sızıntısız örnek başına yeniden değerlendirme
(GPU, kısa). **Kaynak:** A770 ~2,7 saat eğitim + ~25 dk değerlendirme; CPU ~5 sn (sızıntı sayımı).
