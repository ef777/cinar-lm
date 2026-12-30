# ÇINAR V5.2b — RAPOR: Birleşik 161M sinirsel bilgisayar (Horner sayı okuma + IndentScan + VE-monoidi çekirdek)

**Ön kayıt:** `research/v5_2/v52b/DESIGN.md` (2026-12-26 ~07:15, eğitimden önce; Ek 1 çekirdek seçimi) · **Ham sonuçlar:**
`results/v5_2/v52b/v52b_s{0,1,2}_test.json`, `v52b_train_s{0,1,2}.json`, `SUMMARY.md` (otomatik), `v52b_memory.json`,
`results/v5_2/v52a/regress_V_s0.json` · **Ağırlıklar:** `E:\cinar_cikti\v5_2\v52b_{bridge,randproc,noproc}_s{0,1,2}.pt`
(+ ara kayıtlar `_st300/_st600/_st900`) · **Donmuş parçalar:** LM SHA-256 `006c9d03…` (V5-F 161M), çekirdek `core_v2_p2h4_s0`
(doğrulamayla seçildi, `core_select_val.json`) · **Donanım:** Intel Arc A770 XPU, tek iş; eğitim 11.073 / 6.460 / 7.017 s
· **Durum: FAIL** (ön kayıt §5: R1, R2 PASS; R3, R4, R5 FAIL; R7 PASS; R6 FAIL, §6)

## 1. Ne ölçüldü
Donmuş Türkçe dil modeli (161M) bir programı düz metin olarak okur: Python (girinti birimleriyle) veya Türkçe (açık `BİTİR`).
Öğrenilen ayrıştırıcı `ParserB` token başına komut paketleri ve "bu token'dan önce kaç blok kapandı" sayımını üretir.
Sayım, iki öğrenilmiş girinti sayacının (IndentScan; c = satırın girintisi, p = önceki satırın girintisi) farkından okunur.
Paketler ve sayımdan doğan ENDIF mikro-olayları donmuş VE-monoidi çekirdeğinde yürütülür. Cevabı LM kendi çıkış başından üretir.
Çıkarımda Python, sembolik çözücü veya oracle yoktur; etiketler yalnız eğitimde kullanılır.

Eğitim programları en fazla **2 derinlikte**, test rejimlerinden `deep`, `deep_long`, `ladder`, `cascade`, `deep_held` ise
**3–8 derinlikte**. Python'da girinti geri çekilince tek token'da birden çok blok kapanır. Türkçede her kapanış ayrı bir `BİTİR`'dir.

## 2. Sonuçlar (TEST, 3 tohum ortalaması ± örneklem std; tam cevap doğruluğu %, n=256/rejim/biçim, `len128`/`deep_long`/`long_block` n=128)

### Python
| varyant | iid | len128 | struct | num_arith | num_held | long_block | deep | deep_long | ladder | cascade | deep_held |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bridge@oracle (tavan) | 100,0 | 99,5 | 100,0 | 100,0 | 100,0 | 100,0 | 100,0 | 100,0 | 100,0 | 100,0 | 100,0 |
| **bridge** | **100,0** | **99,5** | **100,0** | **100,0** | **100,0** | **100,0** | 58,6 ± 34,5 | 55,5 ± 38,1 | 76,4 ± 21,8 | 62,9 ± 33,2 | 62,9 ± 31,9 |
| randproc | 11,2 | 15,1 | 5,9 | 7,2 | 6,8 | 19,3 | 55,1 | 38,0 | 68,6 | 62,9 | 62,5 |
| noproc | 10,3 | 10,9 | 6,2 | 6,6 | 2,9 | 17,2 | 54,2 | 35,9 | 68,5 | 63,0 | 59,2 |

### Türkçe
| varyant | iid | len128 | struct | num_arith | num_held | long_block | deep | deep_long | ladder | cascade | deep_held |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bridge@oracle (tavan) | 100,0 | 99,2 | 100,0 | 100,0 | 100,0 | 100,0 | 100,0 | 100,0 | 100,0 | 100,0 | 100,0 |
| **bridge** | **100,0** | **99,2** | **100,0** | **100,0** | **100,0** | **100,0** | **100,0** | **100,0** | **100,0** | **100,0** | **100,0** |
| randproc | 9,0 | 4,7 | 3,1 | 4,8 | 7,0 | 24,7 | 61,1 | 38,3 | 65,8 | 62,5 | 57,7 |
| noproc | 11,1 | 9,9 | 2,7 | 8,6 | 7,9 | 21,4 | 60,9 | 36,7 | 66,8 | 63,5 | 56,1 |

`len32`/`len64` her iki biçimde ve üç tohumda %100 (tam tablo `SUMMARY.md`). `randproc` ve `noproc` aynı veri ve bütçeyle eğitildi.

### Python derin rejimler, tohum başına (bridge `gen` / sayım doğruluğu `cnt`)
| rejim | tohum 0 | tohum 1 | tohum 2 |
|---|---|---|---|
| deep | 98,0 / 87,1 | 43,4 / 15,2 | 34,4 / 0,4 |
| deep_long | 98,4 / 97,7 | 42,2 / 21,9 | 25,8 / 0,0 |
| ladder | 99,6 / 70,3 | 73,4 / 26,9 | 56,2 / 0,0 |
| cascade | 100,0 / 51,6 | 52,7 / 21,5 | 35,9 / 0,0 |
| deep_held | 98,0 / 82,0 | 54,7 / 20,7 | 35,9 / 0,0 |

`cnt` = programın tüm token'larında sayım başının doğru olduğu örnek oranı. Tohum 0'da sayım hatası olan bazı programlar yine doğru
cevap veriyor (hata cevabı etkilemeyen yerde). Tohum 2'de köprü derin rejimlerde **işlemcisiz kontrolden bile kötü** (34,4'e karşı 54,3).

## 3. Ön kayıtlı kapılar (§5, 3 tohum ortalaması, Py ve TR ayrı)
| Kapı | Ölçüt | Python | Türkçe | Sonuç |
|---|---|---|---|---|
| **R1** | iid ≥ 97 | 100,0 | 100,0 | **PASS** |
| **R2** | len128 ≥ 90 | 99,5 | 99,2 | **PASS** |
| **R3** | deep, ladder, cascade, struct ≥ 90 | 58,6 / 76,4 / 62,9 / 100 | 100 / 100 / 100 / 100 | **FAIL** (Python) |
| **R4** | num_arith ≥ 90, num_held ≥ 85, deep_held ≥ 80 | 100 / 100 / **62,9** | 100 / 100 / 100 | **FAIL** (Python deep_held) |
| **R5** | bridge − randproc ≥ 50 (iid); bridge − noproc ≥ 40 (deep, num_held) | +88,8; **+4,4**; +97,1 | +91,0; **+39,1**; +92,1 | **FAIL** |
| **R6** | LM korunur (1 tohum; V5.2a A6 ölçütleri) | BPB +0,000 · NL −3,0 · k2 **−4,0** | (tek ölçüm) | **FAIL** (§6) |
| **R7** | sabit çekirdek (köprü dahil) < 500 KB | 409,5 KB | | **PASS** |

**Karar (ön kayıt §5): FAIL.** R1–R2 geçti, ama R3 ve R4'ün ikisi de geçmedi (PARTIAL için en az biri gerekiyordu).

Not (kapı tasarımı, hükmü değiştirmez): Türkçede köprü derin rejimlerde %100 alıyor, ama R5'in `deep − noproc ≥ 40` ölçütünü
0,9 puanla kaçırıyor, çünkü işlemcisiz kontrol bu rejimde %60,9 alıyor (derin programların çoğunda sorgulanan yazmaç iç bloklardan
etkilenmiyor). Yani bu eşik Türkçe için en fazla 39,1 puanlık bir farka izin veriyordu; ön kayıt yazılırken bu taban ölçülmemişti.

## 4. Ne çalıştı
* **Görülmemiş sayılar ve uzunluk tamamen çözüldü** (her iki biçim, üç tohum): `num_held` %100 (V5.2a'da A4 FAIL), `len128` %99,2–99,5,
  `struct` %100. İşlemcisiz kontrol bu rejimlerde %3–15'te kalıyor.
* **Türkçede derinlik 3–8 tamamen çözüldü:** 13 rejimin hepsinde üç tohumda %99,2–100, sayım ve bölütleme %100.
* **Bellek sabit:** çekirdek durumu T = 143…1.070 boyunca 576 B; köprü dahil sabit çekirdek 409,5 KB (R7).

## 5. Ne çalışmadı ve neden (teşhis; DOĞRULAMA kümesi, hükmü değiştirmez)
`research/v5_2/v52b/diag_count.py`, Python `deep` + `cascade` doğrulama (n=24/rejim/tohum), bridge varyantı.
Ham: `results/v5_2/v52b/diag_count_val_python.json` (ilk sürüm `_v1.json`).

| ölçüm | tohum 0 | tohum 1 | tohum 2 |
|---|---:|---:|---:|
| c sayacı doğruluğu, etiket ≥ 3 (eğitimde görülmemiş derinlik) | 100 | 100 | 100 |
| p sayacı doğruluğu, etiket ≥ 3 | 100 | 100 | 100 |
| girinti artışında "+1" eylemi, yeni derinlik ≥ 3 | 100 | 100 | 100 |
| sayım doğruluğu, gerçek kapanış ≥ 1 (deep / cascade) | 100 / 100 | 100 / 100 | 100 / 100 |
| **sayım doğruluğu, gerçek kapanış = 0** (deep / cascade) | **100,0 / 99,9** | **97,1 / 96,8** | **96,0 / 95,7** |

**Bulgu:** Sayaçlar ve gerçek kapanışlardaki sayım eğitimde görülmemiş derinliklerde de üç tohumda kusursuz. Hata tamamen
**yanlış kapanışlardan** geliyor: tohum 1 ve 2, kapanış olmayan token'ların %3–4'ünde "blok kapandı" diyor. Bir program ~480 token
olduğu için bu oran neredeyse her programa en az bir sahte ENDIF sokuyor; sahte ENDIF yığını bozduğu için köprü işlemcisiz
kontrolün bile altına düşebiliyor. Tohum 0 bu kapıyı kapalı tutmayı genelleyebilmiş, diğer ikisi genelleyememiş.

Yanlış kapanışların nerede çıktığı (kapanış olmayan token'larda tahmin > 0 oranı, %; deep / cascade; ham: `diag_count_val_python.json`):

| token türü, p − c | tohum 0 | tohum 1 | tohum 2 |
|---|---:|---:|---:|
| girinti birimi, p − c ≤ 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| girinti birimi, p − c = 1–2 | 0 / 0 | 0 / 0 | **12,3 / 11,1** |
| **girinti birimi, p − c ≥ 3** | 0 / 0 | **38,4 / 45,9** | **38,4 / 45,9** |
| girintiden sonraki ilk token | 0 / 0 | 0 / 0 | 0 / 0 |
| diğer, p − c ≥ 3 | 0,9 / 2,5 | 0 / 0 | 0,9 / 2,5 |
| diğer, p − c ≤ 2 | 0 / 0 | 0 / 0 | 0 / 0 |

Hatalar, daha az girintili bir satırın başındaki girinti token'larında yoğunlaşıyor; o anda önceki satırın girintisi (p) ile o ana kadar
okunan girinti (c) arasındaki fark büyük. Eğitimde (derinlik ≤ 2) girinti token'larında bu fark en çok 1.

**Mekanizma (aynı teşhis, eğitimde de görülen durum: girinti token'ı, p − c = 1):**

| | tohum 0 | tohum 1 | tohum 2 |
|---|---:|---:|---:|
| sayım kapısı kapalı (g < 0,5), deep / cascade | **100 / 100** | 75,8 / 78,2 | 75,8 / 78,2 |
| seçilen kaydırma | −1 | **−2** | **−1** |

Sayım = kapı × max(0, p − c + kaydırma). Bir girinti token'ında sıfır iki yoldan elde edilebilir: kapıyı kapatarak ya da kaydırmayla
farkı sıfırlayarak. Eğitimde ikisi de kusursuz uyuyor. Tohum 0 kapıyı her zaman kapatıyor; tohum 1 ve 2 kapıyı kısmen açık bırakıp
sıfırı kaydırmayla üretiyor. Kaydırma çözümü yalnız p − c ≤ |kaydırma| iken doğru: tohum 1'de (−2) p − c ≥ 3'te, tohum 2'de (−1)
p − c ≥ 2'de bozuluyor. Tablodaki hata deseni bu tahminle birebir örtüşüyor. Yani tohuma bağlı başarısızlık, eğitim verisinin
ayırt edemediği iki eşdeğer çözümden genellemeyen olanın seçilmesi.

## 6. LM korunur (R6, tohum 0, köprü açık)
Ham: `results/v5_2/v52a/regress_V_s0.json` (köprü AÇIK) ve eşleştirilmiş taban `regress_base.json`. V5.2a A6 ölçütleri.

| ölçüt | taban | V5.2b s0 | fark | eşik | |
|---|---:|---:|---:|---|---|
| BPB kanonik | 1,6034 | 1,6034 | 0,0000 | ≤ +0,005 | ✓ |
| NL_OOD ort. (6 alan) | 29,67 | 26,67 | −3,00 | ≥ −3 | ✓ (sınırda) |
| V3.2 (9 metrik ort.) | 46,57 | 46,57 | 0,00 | ≥ −3 | ✓ |
| kod IID / OOD | 75,0 / 18,75 | 78,1 / 17,7 | +3,1 / −1,0 | ≥ −3 | ✓ |
| k-eğrisi k0 / k1 / k2 / k4 | 2,7 / 30,7 / 32,0 / 31,3 | 3,3 / 30,0 / 28,0 / 30,0 | +0,7 / −0,7 / **−4,0** / −1,3 | her biri ≥ −3 | **✗ (k2)** |

**R6: FAIL** (k2 −4,0). Türkçe dil kalitesi birebir korunuyor (BPB değişmedi; Türkçe metinde kapı açık oranı 0).

Düşüşün kaynağı tek alan: `nl_vars` (doğal dilde değişken takibi, n=25) 28 → 14, k1/k2/k4'te 28/28/32 → 12/12/12; `nl_graph` 50 → 38.
Bu desen yeni değil: aynı `nl_vars` düşüşü V5.2a (A s0/s1: 14) ve V5.2a+ (P s0: 14) köprülerinde de var. P8a bunun nedenini
"yanlış işlemci etkinliği" olarak buldu (program olmayan sorularda boştaki işlemcinin okuması cevaba karışıyor) ve eğitimsiz bir
**kanıt kapısıyla** (`min_events=1`: işlemci en az bir komut yürütmediyse enjeksiyon yok) kapattı (`p8_integrated/REPORT_P8a.md`, PASS).
V5.2b arka ucunda bu kapı bağlı değildi (V5.2b ön kaydı P8a'dan önce yazıldı). Kapı artık V5.2b arka ucuna bir çıkarım bayrağı
olarak bağlandı (varsayılan kapalı; birim testi `test_evidence_gate_backendb`); kapı açık ölçüm raporlanacak, kapı değildir
(`DESIGN_it2.md` Ek 2, kuyrukta).

## 7. Sapmalar ve olaylar (hiçbiri silinmedi; günlük: `results/v5_2/v52b/logs/queue.txt`)
1. **Eğitim-içi doğrulama kapatıldı.** İlk koşuda üç tohum da st=300'deki eğitim-içi doğrulamada XPU segfault (rc=139) verdi ve ağırlık
   kaydedilmedi (`*_fail1058.log`). Doğrulama seçim için kullanılmıyordu; ön kayıtlı protokol son checkpoint'tir. Yerine her 300 adımda
   ara checkpoint + kaldığı adımdan devam (CPU'da kesintisiz koşuyla bit-bit aynı) eklendi; doğrulama eğrisi ara checkpoint'lerden ayrı
   süreçte ölçülecek (`run_v52b_val.sh`, kuyruğun sonunda).
2. **Bellek baskısı.** Claude Code arka plan kuyruklarını düşük bellekte iki kez sonlandırdı (B_s0 ~09:00, evalB_s0 ~14:20;
   `B_s0_killed_mem_0927.log`, `evalB_s0_killed_mem_1424.log`). Kök neden ölçüldü: XPU ayrımları süreç commit'ine bire bir yazılıyor ve
   değişken uzunluklu batch'lerde önbellekli ayırıcı parçalanıyor. Denenenler: bellek tavanı (`memory_fraction 0,65`: len128'de 4/4 çökme),
   `expandable_segments` (değerlendirmede çalıştı, eğitimde ilk adımda 4/4 `UR_RESULT_ERROR_UNKNOWN`, `B_s1*_expseg_fail1449.log`;
   B_s2 ~100. adımda durduruldu, `B_s2_stopped_1502.log`). **Çalışan çözüm:** her optimizer adımından ve her değerlendirme batch'inden
   sonra `torch.xpu.empty_cache()` (`research/v5_2/xpu_limit/sitecustomize.py`). Sayısal etkisi yok: tohum 1'in ilk adım kaybı ayarsız
   koşuyla birebir (parse 0,640). Tohum 0 eğitimi bu ayardan önce, tohum 1 ve 2 bu ayarla koştu.
3. **Tohum 0 değerlendirmesi** `expandable_segments` ile, tohum 1 ve 2 değerlendirmesi adım başı `empty_cache` ile koştu (rejim başına
   kısmi JSON; çöken rejim yeniden koşar).
4. Tohum 2 eğitiminin bir kısmında (~17:45–18:45) aynı GPU'da bir oyun çalıştı; adım süresi 5,4 → 6,3 s'ye çıktı. XPU eğitimi
   deterministik olmadığı için etkisi ayrıştırılamaz; bridge eğitim kaybı diğer tohumlarla aynı düzeyde (parse 0,0001), ve tohum 2'nin
   hata deseni tohum 1 ile aynı mekanizmadan (§5).

## 8. Sonuç
V5.2b'nin ön kayıtlı sorusu ("üç mekanizma 161M LM'nin içinde birlikte çalışır mı?") **Türkçe için evet, Python için hayır**.
Görülmemiş sayılar, 128 satırlık programlar ve Türkçede 3–8 derinlik üç tohumda tavanda. Python'da sayaçlar doğru genelliyor, ama
sayım kapısı görülmemiş derinlikte kapalı kalmayı tohumların yalnız birinde öğreniyor. Ön kayıtlı hüküm **FAIL**.

**Sonraki adım (ayrı ön kayıt gerektirir; bu raporun hükmünü değiştirmez):** **İterasyon 2** (`DESIGN_it2.md`, eğitimden önce yazıldı ve commit edildi, `b6be92d`): tek değişiklik, sayım kapısının mevcut sayım
etiketinden doğrudan gözetilmesi (`g → [sayım > 0]`, `--cnt_gate_w 1.0`). Bu, kaydırma kısa yolunu eler; yeni bilgi veya etiket eklemez,
çıkarımı değiştirmez. Birincil değerlendirme **yeni bağımsız `test2`** kümesinde (eski test görüldüğü için), ön kayıtlı ek kapılar:
I1 Python derin rejimler her tohumda ≥ %90, I2 doğrulamada yanlış kapanış < %0,5, I3 diğer rejimlerde gerileme yok. Kuyrukta P3b,
P4 ve doğrulama eğrisinden sonra koşar (`run_v52b_it2.sh`, ~8,5 sa).

Not: P3b ön kaydı başlangıç ağırlığı olarak bu raporun `v52b_bridge_s{seed}` ağırlıklarını kullanır (değiştirilmedi); Python iç içe
yapılarda aynı kısa yolu devralabilir. P3b raporunda bu, ayrıca incelenecek.

**Ek (2026-12-28):** Kullanıcı talimatıyla iterasyon 2, P3b'den önce koştu (`DESIGN_it2.md` Ek 1). Sonuç `REPORT_it2.md`: **FAIL**,
H-it2 desteklenmedi (I1 FAIL: Python deep 72,0 ± 0,5, üç tohum aynı çözüm; I2, I3 PASS; R6 PASS sınırda). Kapı gözetimi kısa yolu
eledi ama derin gerçek kapanışlarda kapı kapalı kaldı. P3b ön kayıtlı haliyle bu raporun ağırlıklarıyla koşuyor. Bu raporun hükmü değişmez.

## 9. Ek: doğrulama eğrisi (2026-12-30; yalnız izleme, hükmü değiştirmez)
Ara checkpoint'ler (300/600/900) ve son (1.200) doğrulama kümesinde, n=48/rejim, ayrı süreçte ölçüldü (`run_v52b_val.sh`).
Tablo: `results/v5_2/v52b/SUMMARY_val_curve.md` (otomatik, `summarize_val_curve.py`). Köprü cevap doğruluğu, tohum 0 / 1 / 2:

| adım | Python deep | Python cascade | Türkçe deep | iid (Py, TR) |
|---|---|---|---|---|
| 300 | 97,9 / **100,0** / 37,5 | 100,0 / **100,0** / 35,4 | 100,0 / 100,0 / 97,9 | 100 |
| 600 | 97,9 / 47,9 / 31,2 | 100,0 / 41,7 / 25,0 | 100 | 100 |
| 900, 1.200 | 97,9 / 47,9 / 31,2 | 100,0 / 41,7 / 25,0 | 100 | 100 |

* Kısa yol eğitimin başında oluşuyor: tohum 2'de 300. adımda zaten var; tohum 1'de 300. adımda Python derin rejimler %100,
  kısa yol 300–600 arasında yerleşiyor ve sonra hiç değişmiyor. Tohum 0 hiç düşmüyor.
* Erken durdurma tek başına çözüm değil (tohum 2), ama tohum 1 gösteriyor ki doğru çözüm eğitimde bir süre bulunuyor ve
  sonra kısa yol tarafından itiliyor. Bu, `REPORT_it2.md` teşhisiyle ("kısa yol daha kolay öğrenilen fonksiyon") tutarlı.
* İlk denemede tohum 1'in son checkpoint ölçümü ~19 dk sürdü (diğerleri 2–4 dk): aynı anda CPU'da birim testleri koşuyordu;
  sonuç tamam (rc=0).
