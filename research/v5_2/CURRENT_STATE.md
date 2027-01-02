# ÇINAR V5.2 — CURRENT_STATE (canlı durum belgesi)

_Son güncelleme: 2026-12-30 04:10 (TSİ). Rakamlar ham JSON'dan; bu belge özet ve yön gösterir, sonuç belgesi değildir._

## ŞU AN (2027-01-01): V6-0 — 161M'den yerel devam eğitimi (A770)
- Ön kayıt `research/v6/DESIGN_V6_0.md` (G1–G5 + Ek 1). Eğitim Windows zamanlanmış görevi **`CINAR_V6_0`** (`research/v6/run_v6_0.bat`;
  kopmada kaldığı yerden devam, toplam bütçe 10 sa). **Bitti 12:12** (kesintisiz; 2.047 adım, 134M token, 9,85 sa bütçe).
  Son ölçüm (tam küme): temiz_kanonik 1,6034 → **1,1775**, temiz_tam1024 1,5756 → **1,1431**, v6_val1024 1,6496 → **1,135**
  (G1/G2 geçti; sızıntı denetimi ihmal edilebilir, `results/v6/v6_0/leak_check.json`). Eğitim sürecindeki V3.2 paketi eşiklerde:
  5n k4 70,83 (taban 79,17), yazmaç 15,0 (taban 25,0), parite 100 — resmî G3 sonrası kuyruğundaki regress'ten.
- Günlük `E:\cinar_cikti\v6\v6_0\train_log.txt`; son ağırlık `cinar_v6_S161_final.pt` (fp32) + `v6_result.json`.
- Sonrası kuyruğu görev **`CINAR_V6_0_SONRASI`** (`research/v6/run_v6_0_after.sh`): G3 gerileme → D0 eski köprü (teşhis) →
  G5 sıcak başlangıçlı P8b (3 tohum, 300 adım) → G4 kesin akış → `results/v6/v6_0/V6_0_SUMMARY.md`. Günlük `results/v6/v6_0/logs/`.
- **Sonuç (17:51): gövde PASS, G5 PASS** — rapor **`research/v6/REPORT_V6_0.md`**. G3 iki kalem tam eşikte (5n k4 70,83, yazmaç 15,0);
  kod OOD 18,75 → 70,83 (sentetik); G4 65K'da 0,0 MB fark. Köprü: D0 uyarlamasız 21,42; G5 (+300 adım) 88,35; D1 eski gövde +300 90,62
  (yeni gövde katkısı gösterilemedi); Ek 4 yeni gövde +1.000 adım 88,74 (< 90,62 → "yeni gövde bedeli"; fark tohum saçılımı içinde,
  darboğaz ayrıştırıcının birleşik ad+uzunluk kaymasında olay seçimi, tohum 0 çözüyor 1–2 çözmüyor). Resmî köprü `_w300`.
- **Ek 5 (20:40, görev `CINAR_V6_0_WS0`, `run_v6_0_ws0.sh`):** yeni gövde, hep eski s0 köprüsünden sıcak başlangıç, veri tohumu 3–5,
  1.000 adım → test OOD 99,22 / 99,02 / 98,44 (ort. 98,89, tavanla aynı; seg_ood 97–99). Kural H (≥2/3 ≥ 95) tuttu: **miras**.
  Doğrulamayla seçilen **önerilen köprü `_ws0_s4`** (val OOD 100,0 → test 99,02). Resmî G5 hükmü (`_w300`) değişmedi. Rapor §5.5.
- Veri `E:\cinar_veri\v6_0\manifest.json` (475M token). Colab V6 (sıfırdan) ayrıca: kredi gelince kullanıcı başlatır.
- Colab paketi 2027-01-01 18:10'da yeniden üretildi (kod 8301c5d, zip SHA-256 `1950c30c…8eaa`, T4 duman testi bölümü S;
  paketten açılan kodla `tests.test_v6` 9/9 OK); eski paket `E:\cinar_cikti\v6\colab_paket\eski_2026-12-30\`.
- **Colab paketi 2027-01-01 21:40 yeniden üretildi** (kod 140d836, zip SHA-256 `b51b33d5…adb52`): **B2 seçeneği = V6-0'dan devam**
  (ön kayıt taslağı `research/v6/DESIGN.md` Ek 6, kapılar B2-1..B2-5, `eval_v6.py gates_b2`), `train_v6 --shard_w`, defterde S2/B2
  hücreleri (B/S/A değişmedi). S2 yerelde A770'te gerçek V6-0 ağırlığıyla 7/7; paketten `tests.test_v6` 11/11 OK. B2 için Drive'a
  `CINAR_V6/v6_0/` altına 3 dosya (OKU_BENI.txt adım 0). B mi B2 mi: KULLANICI karar verir. Önceki paket `eski_2027-01-01_8301c5d\`.
- V6-0 iki dilli PDF: `docs/v6_0/CINAR_V6-0_{Rapor_TR,Report_EN}.pdf` (`build_v6_0_report.py`, commit 0dfcfc5).
- **Deneme prototipi** `research/v6/demo_v6_0.py` (V6-0 gövdesi + `_ws0_s4`): yeni tohumla 64 orijinal-biçim OOD soruda 64/64; kalıp
  dışı serbest Türkçe soruda komut bulunamadı (`results/v6/v6_0/demo_ws0_s4.md`).
- **Ek 7 — FAIL (3 tohum bitti 01:00; rapor §5.6):** serbest Türkçe ifade aileleri (`nlvars_free.py`: eğitim F1–F5 / doğrulama V1 /
  test T1–T2) + ad önseli rule 1; sıcak başlangıç `_ws0_s4`, tohum 6–8, 1.000 adım. Test (3 tohum ort.): resmî 97,85, görülen
  aileler 97,20, görülmemiş aileler 18,29 / 9,11 (kontroller 22,85'e kadar); tavan 100 → darboğaz ayrıştırıcı (yüzey ezberi).
  Ön kayıt `DESIGN_V6_0.md` Ek 7 (e4e7f36). Özet `results/v6/v6_0/EK7_SUMMARY.md`. Teşhis `_ek7r0` (ad kuralı 0, tohum 6): 16,02 / 15,04 → neden ad önseli değil.
- **Ek 8 FAIL (3 tohum):** bileşimsel ifade havuzu (`nlvars_pool.py`), aynı test; görülmemiş aile kısa **72,20** / uzun **31,12**
  (Ek 7'ye göre +53,9 / +22,0), görülen 97,85, resmî 97,85; eşik 80. "büyüt" %0 (V1 teşhisi). Seçilen `_ek8_s8`. Rapor §5.7.
- **Ek 9 FAIL (3 tohum):** havuz + sözcük sonu çapası; görülmemiş aile kısa **64,52** / uzun **25,98** (Ek 8'e göre −7,7 / −5,1).
  Fiil tanıma düzeldi ("büyüt" %53–100) ama rol ataması (hedef yazmaç) yanlış: kopyada hedef %20–30, artırmada %2–13
  (`diag_roles.py`). Serbest Türkçe köprüsü doğrulamayla `_ek8_s8`. Sonraki deneme yeni bağımsız test aileleri ister. Rapor §5.8.
- **Ek 10 (BİTTİ 07:31 → 10:36; FAIL; `REPORT_V6_0.md` §5.9):** argüman çerçevesi dilbilgisi (`nlvars_frames.py`) + 2–6
  değişken + YENİ bağımsız aileler V2 (doğrulama) / T3–T4 (test, 2–4 değişken); ön kayıt 3be79d8. Özet `EK10_SUMMARY.md`
  (`summarize_ek10.py`), değerlendirme `eval_ek10.py`; taban `_ek8_s8` aynı sorularda.
  3 tohum testi: yeni T3–T4 kısa / uzun **58,85 / 40,76** (taban Ek 8 s8 59,18 / 28,32; kontroller ≤ 30,6 / 28,5); eski T1–T2
  53,84 / 34,18 (taban 75,39 / 39,26: gerileme). G10-1/2/3 tutmadı, G10-4/5 tuttu. Kopyada hedef doğru %80–97 (Ek 8 s8 %11).
  Seçilen Ek 10 köprüsü `_ek10_s6` (V2 doğrulama); serbest Türkçe genel köprüsü `_ek8_s8` olarak kalır.
- **Ek 10 teşhisleri (02-01 08:50–09:10; `REPORT_V6_0.md` §5.10, ön kayıt Ek 10-S/S2/N/Ç):** kökü-dışarıda-bırak fiil sondası
  şans düzeyinde (V6-0 gövdesi 39,6, eski 161M 42,4; denetim 40,6) → görülmemiş kök genellemesi gövdede yok. Değişken sayısı sorun
  değildi (Ek 8 s8 2–3 değişkende 95–100). Bilinen kök + görülmemiş çekim: Ek 10 s6 85,2 / 58,6 (ulaç -ıp en zayıf).
- **Ek 11 (ön kayıt a593de3; görev `CINAR_V6_0_EK11`; 10:36–13:40) — FAIL (`REPORT_V6_0.md` §5.11):** çekim çeşitliliği (`tr_inflect.py`,
  `nlvars_infl.py`, `--free_pool 4`); çekim TÜRÜ bölmesi eğitim 6 / doğrulama 3 (V3a/c/d) / test 3 (T5–T7: -ArAk, -DIktAn sonra,
  geçmiş 3. tekil). Taban Ek 10'un üç köprüsü; özet `EK11_SUMMARY.md` (`summarize_ek11.py`). Eğitim kancası `train_p8b.py`'ye
  Ek 10 tohum 8 başladıktan sonra eklendi (e3761e7; Ek 10'un üç tohumu aynı kodla koştu).
  Sonuç (3 tohum, test): görülmemiş çekim T5–T7 kısa / uzun 74,80 / 46,42 (Ek 10 köprüleri 61,52 / 29,62); işlemcisiz kontrol uzun
  29,62; görülen aileler 92,64 (< 95, s7 88,09); resmî 97,01. G11-4 ve G11-6 tuttu, diğerleri tutmadı. Seçilen `_ek11_s7` (doğrulama 65,62).
- **Ek 12 (ön kayıt ec4f60d, 10:56; görev `CINAR_V6_0_EK12`; 13:40–16:49) — FAIL (`REPORT_V6_0.md` §5.12; T8–T9 91,67 / 91,99,
  görülen aileler 85,94 < 95, H12 47,5 < 75; seçilen `_ek12_s8`; demo `_ek8_s8` kalır):** geniş fiil sözlüğü
  (`nlvars_lex.py`, `--free_pool 5`; bütün çekim türleri ve önceki tutulan kökler eğitimde → KAPSAMA deneyi, genelleme değil) + el
  yazısı 40 soru H12 (`hand12.py`, `eval_hand12.py`). Ana ölçüt T8–T9 (`lx_new_*`) ve H12; T10 tutulan kökler kontrolü. Eğitim
  kancası `train_p8b.py`'ye Ek 11 tohum 8 başladıktan sonra eklendi (işlemcide 4 adım duman testi; `lx_val_ood` kaydı çalışıyor).
- **Ek 13 (ön kayıt bbb1f74 / 1d5bbc5, 16:06; görev `CINAR_V6_0_EK13`; 16:49–20:05) — FAIL (`REPORT_V6_0.md` §5.14; görülen aileler
  80,15, resmî 93,42, T8–T9 93,75 / 86,78, H12 57,5; F1 artırma 0 → 83–86 ama bildirim hedefi ve çıkarma bozuldu; demo `_ek8_s8`
  kalır):** sözcük SONRASI
  çapası (`nlvars_post.py`, `--free_pool 6`; Ek 12 ile aynı metinler, olaylar +1 token). Teşhis (doğrulama + eğitim üreteçleri,
  `results/v6/v6_0/diag_seen/`): nedensel ayrıştırıcıda " artır" gibi kök tokenları ekli kullanım çoğaldıkça yalın biçimde atlanıyor
  (F1 artırma Ek 8 %100 → Ek 12 %0; Ek 12 verisinde " artır" %0 yalın). Kapılar G13-1 free_seen_ood ≥ 95 ... G13-4 H12 ≥ Ek 12 − 2,5;
  prototip köprüsü doğrulamayla seçilir (`summarize_ek13.py`).
- **Ek 14 (ön kayıt research/v6/DESIGN_V6_0.md Ek 14; görev `CINAR_V6_0_EK14`; ~20:30'da başlar, ~00:30 biter):** uyarlanır
  çapa (`nlvars_adapt.py`, `--free_pool 7`; Ek 12 ile aynı metinler, olay yalnız `ambig_tokens.json`'daki 23 belirsiz kök tokenında
  +1). Kapılar Ek 13 ile aynı (taban Ek 12); mekanizma M14-a (F1 artırma ≥ 90) ve M14-b (bildirim hedefi hatası ≤ 2 × Ek 12, F2
  çıkarma ≥ 95). Özet `summarize_ek14.py` → `EK14_SUMMARY.md`.

## Dallar ve commitler (yerel; push YOK)
- `research/v5` — V5-G kapanışı `8307aa9` (PARTIAL 4/5).
- `research/v5.2` — V5.2a ön kaydı `0df5d86`; ara durum `d6e5fde`; P3c `79078f6`; P2-W + kuyruk onarımı `49f3258`; V5.2b it2 ön kaydı `b6be92d`; ekler `0296da8`; V5.2b raporu `c48d626`.

## Ağırlıklar
- V5 161M (salt okunur): `E:\cinar_cikti\v5\cinar_160m_v5.pt` (SHA-256 `006c9d03…0938`, her koşuda doğrulanır).
- V5.2 çıktıları: `E:\cinar_cikti\v5_2\` (V5.2a, V5.2a+, çekirdekler `core_v2_*`, P1 `p1\`, P3 `p3\`, V5.2b `v52b_*`).

## Fazlar (CINAR_V5_2_RESEARCH_AGENT.md numaralandırması)

| Faz | Durum | Not |
|---|---|---|
| **P0 V5.2a** (ön kayıtlı) | **TAMAM: FAIL** (A1 Py IID 91,9; A4 sayılar 68/40); A2/A3/A5/A6/A7 PASS; **B1 FAIL** yalnız Py IID 92,2 (tavan da 92,2) — BPB 1,6034 → **1,5964** (tekrarsız 1,6116), NL −1,4, V3.2 −0,8, kod +1,4 | `V5.2a_REPORT.md` tamam (12-27 05:30). |
| **V5.2a+** (`DESIGN_v52a_plus.md`) | **Test 3 tohum: P1–P6 PASS, C1 FAIL → ön kayıtlı yetenek iddiası FAIL** | Köprü = tavan (±0,1); IID 97,8/97,4, len32 93,9, len64 90,1, num_arith 96,8, num_held 95,8 (V5.2a: 68/40); randproc ~%5. C1: tohum 1 çekirdeği kusurlu (IF_GT 32, IF_EQ 64 /4096). P6 (s0): BPB 1,6034, nl_vars 28→14. `V5.2a_REPORT.md` §5. |
| **P1 sözdizimi** (`p1_syntax/REPORT.md`) | Ön kayıtlı `counter` **FAIL**; iterasyon 2: `counter2` PARTIAL, **`counter2_ctx` PASS** (3 tohum, tüm rejimler ≥ %96; derinlik 3–8, tek token'da 3–8 kapanış) | Düz SWA derinlikte %0, geniş veri `flat_cov` %18–26, SoftStack %0. V5.2b `counter2_ctx` reçetesini kullanır. |
| **P2-W genişlik** (`p2_core/REPORT_width.md`) | **W1 PASS, W2 PASS** | Donmuş 6-bit çekirdek 6/8/12/16/24/32 bitte 0 hata; öğrenilen otomatlardan ayrık anlam çıkarıldı, sınıf-düzeyi marj sertifikası ε_R=0,013 (her genişlik/uzunluk ADD/SUB/ADDI/IF kesin; yığın/PC ampirik). |
| **P2-S keskinleştirme** (`p2_core/REPORT_sharpen.md`) | HS **ÇÜRÜDÜ** (S1 FAIL, S2 PASS) | inv_t 12→48 V5-A len128'i iyileştirmedi (kayıp = ayrık karar hatası, sızıntı değil). Çekirdek v2 oracle tavanı val+test 14/14 hücre **%100** (len128 dahil). |
| **P2 işlemci** (`p2_core/REPORT.md`) | **H4 FAIL** (Q1–Q3) | Başarılı başlatmada her şey %100 (L1024, derinlik 3–8); güvenilirlik ≈1/3. H1–H4 ile çizgi kapatıldı (§15); alternatifler raporda. |
| **P2-R güvenilirlik protokolü** (`p2_core/REPORT_reliability.md`) | **PARTIAL** (R1 2/3, R2 0/3) | Yeniden başlat + 0..15 doğrulamasıyla seç: kusursuz başlatma oranı toplam 4/15; 0..15 ölçütü 0..63'ü garanti etmedi (s11); `cf` tarifesi P1 deep %32–43. Öneri: çekirdeği bir kez 0..63 + P1 sertifikasıyla sabitle, LM tohumlarında donmuş kullan. |
| **V5.2b** birleşik 161M (`v52b/REPORT.md`) | **TAMAM: FAIL** (R1 R2 R7 PASS; R3 R4 R5 R6 FAIL; 3 tohum) | Türkçe 13 rejimde %100; Python sığ rejimler ≥ %99,5 ama derin iç içe 58,6 ± 34,5 (98,0 / 43,4 / 34,4). Teşhis (doğrulama): sayaçlar her derinlikte %100; hata girinti token'larında p−c ≥ 2'de yanlış kapanış = tohuma bağlı kısa yol (s0 kapıyı kapatır; s1/s2 kaydırmayla sıfırlar). R6: BPB birebir, k2 −4,0 (`nl_vars` 28 → 14 = P8a sızıntısı; kanıt kapısı V5.2b'ye bayrak olarak bağlandı, kapı-açık ölçüm raporlanır). Çekirdek 409,5 KB. **İterasyon 2** (`REPORT_it2.md`): **FAIL, H-it2 desteklenmedi** (test2, 3 tohum: Python deep 72,0 ± 0,5, deep_held 72,8; I1 FAIL, I2 PASS yanlış kapanış ≤ %0,16, I3 PASS; R6 PASS sınırda, kanıt kapısıyla NL_OOD 29,33). Teşhis: kısa yol elendi (yanlış kapanış %0) ama kapı derin gerçek kapanışların yarısında kapalı; tohumlar aynı çözüme yakınsadı (std 34,5 → 0,4). |
| **P3a programlanabilirlik** (`p3_program/REPORT.md`) | **PASS** (L1–L5, 3 tohum) | 104 parametrelik öğrenilmiş PC: eğitim ≤8 yineleme → it63, iç içe, dal içi döngü %100, durma %100; `final_only` (PC etiketsiz) da %100; GRU %18, tek geçiş %8 (it32). |
| **P3b** 161M + döngülü metin (`p3_program/REPORT_P3b.md`) | **TAMAM: PASS** (B1–B5, 3 tohum; B6 PASS; ön kayıtlı kol `it2_destek=0`) | Eğitim ≤ 8 yineleme → it16/32/63 Py 100/100/99,9, TR 100; iç içe, uzun iç içe, dal içi (TR 98,2), art arda ≥ 98,2; durma ve bölütleme %100; it32 programsıza +89,5/+91,4, işlemcisize +82,2/+83,9; köprü = oracle tavanı. LM: BPB 1,6035 (+0,0001), NL −1,67 (graph 50→40), V3.2/kod 0. Gecikme NL 394 → 1.921 ms. 16:40 bellek baskısıyla kuyruk durdu, tohum 1 baştan (günlük saklandı). |
| **P3c** ISA-8 + V4 `code_exec` (`p3c/`) | **P3c-a PASS** (C1–C3, `REPORT_a.md`); **P3c-b PARTIAL** (3 tohum, `REPORT_b.md`): 161M LM ham metinden **OOD %54,0 ± 5,2** (K1 PASS; eşit bütçeli işlemcisiz 21,0 → +33,0; LM tek başına 5,9; sızıntısız en kötü durum ≥ 53,9), **IID %77,4 < 90 (K2 FAIL)**; K4 BPB +0,0001 PASS, K5 durma %100 PASS. | Kayıp ayrıştırmada: F1 (sıralı güncelleme + takas + tek satır if/else) IID 22,5 / OOD 9,9 (oracle 95). Sonraki: F1 çok-komutlu satır ayrıştırma (yeni ön kayıt); örnek başına sızıntısız yeniden değerlendirme (GPU, kısa). |
| **P4 gözetim azaltma** (`p4_supervision/REPORT.md`) | **TAMAM: PASS** (G4-1, G4-2; doğrulamayla seçilen `lab f=0,1`); **G4-F0 FAIL** | 29 koşu, 3 tohum: 4.000 etiketli program (f=0,02) tam gözetime eşit (M 94,08, Z 99,81; f*=0,02); yalnız cevap (f=0) = sabit taban 9,67; `evst`/`self` kısa yola çöker (Z = 0; sözde etiket zincir hassasiyeti %0); `final` cevap gradyanı ayrıştırıcıyı bozar (4,2; oran 17,6). Ek 2 XPU düzeltmesi, Ek 3 toplu `evst` (2,3×). |
| **P6 uyarlamalı planlama** (`p6_adaptive/REPORT.md`) | **PARTIAL** | G6-1 PASS: tam mesafe uyarlamalı %100 (eğitim ≤4 → d18–24), eşit bütçeli sabitten +28,5. G6-2 FAIL üç iterasyonda (en iyi 85,8/87,3 < 90; bozma %0) → öz-denetim çizgisi kapatıldı. |
| **P5 bileşim** (`p5_compose/REPORT.md`) | **FAIL** (G5-1..4) | Kontrollü eylem C4 %27,8; en iyi kontrol v5b_dense %32,6; kontrolsüz %32,7. Prob: durum temsili C4'te çöküyor (perm %87→%6). C4 çizgisi kapatıldı (V5-B ×3 + P5); öneri: ayrık simpleks faktör durumu (ayrı ön kayıt). |
| **P7a matematik** (`p7_math/REPORT.md`) | İterasyon 1 (ön kayıtlı) **PARTIAL** (ood_coeff 73,4); **iterasyon 2 PASS** (ood_coeff **99,02** = 8-bit tavanı, 3 tohum std 0; kontroller ≤ 7,7) | V5-D linear_eq değiştirilmeden; ikincil: eğitimde dağıtma görülünce ood_tree **%100** (kontroller %15). Sürekli kontroller ayrıştırmayı %94–97 öğreniyor ama cevap %6–16 → duvar aritmetikteydi. P7b (poly_equiv) CPU'da. |
| **P7b polinom** (`p7_math/REPORT_P7b.md`) | Ön kayıtlı **FAIL** (G7b-1/2 FAIL, G7b-3 PASS); **Ek 1 PASS** (ikincil) | `alg` ood_coeff %99,54 ama ood_tree %47,85; Ek 1 `alg_cov` (eğitimde dağıtma 2–3 terim): ood_tree **100**, ood_coeff **100** (3 tohum std 0), eşit gözetimli işlemcisiz 52,15 (+47,85). ood_sym ~%58 (görülmemiş harf) açık sınır. |
| **P7c fizik** (`p7_math/REPORT_P7c.md`) | Ön kayıtlı **FAIL** (G7c-1..4); H-dim FAIL; **Ek 1 PASS** (ikincil) | Birim önseli `hnn_dim`: ood_par err@100 sarkaç 1,21 → **0,00575**, Kepler 1,10 → **0,123**; dE de düşük. Önsel (boyut analizi elle) — yasa keşfi değil. Kepler ood_ic / sarkaç ood_ic hâlâ zayıf. |
| **P8a yanlış etkinlik** (`p8_integrated/REPORT_P8a.md`) | **PASS** (G8a-1, G8a-2; 3 tohum) | Kanıt kapısı k=1 (elle, belgeli): NL 6 alan ort. açık 29,1 → kapılı 31,0 = kapalı; program yeteneği birebir aynı (fark 0,00). |
| **P8b doğal-dil nl_vars** (`p8_integrated/REPORT_P8b.md`) | **FAIL** (erken durdurma; s0 test ood 28,1 vs LM 20,5; oracle paketle 96,1) | Darboğaz ad→yazmaç bağlama: dst %79 / src1 %50 (iid), tanım > 64 token uzakta %20–36. |
| **P8b Ek 1 sembol tablosu** (`REPORT_P8b.md` EK 1) | **FAIL** (G8b-1/2/5; G8b-3/4 PASS; 3 tohum) | ood **57,4 ± 0,2** (LM 20,5; eşit gözetimli işlemcisiz 26,2; oracle 97,5), iid 99,8, ood_len 83,3, ood_name 91,1; **resmî nl_vars 28 → 58**; program unutma +0,42; nl_graph 50 → 43 (kanıt kapısı kapalı). Teşhis: takas src1 ve COPY kaçışı (tokenizer ad bölünmesi). |
| **P8b Ek 2 ad-sırası işaretçisi** (`REPORT_P8b.md` EK 2, son hipotez) | **PARTIAL** (G8b-1..4 PASS, G8b-5 FAIL; 3 tohum) | ood **84,6 ± 3,1** (88,7 / 83,8 / 81,3; LM 20,5; eşit gözetimli işlemcisiz 26,2; randproc 22,0; oracle 98,7), iid 99,8, ood_len 99,2, ood_name 93,2; **resmî nl_vars 28 → 86**; program unutma +0,39; G8b-5: nl_graph 50 → 46 (kanıt kapısı kapalı; k=1 ikincil ölçüm CPU'da). P8b çizgisi kapandı. |
| **P9 bellek/akış** (`p9_stream/REPORT_P9.md`) | **P9-1/2/3 PASS, P9-4 FAIL** | Kesin akış motoru (V5-F motoru durum taşımıyordu; C=1 BPB 1,7553 → 1,7145). 65K XPU 353 MB sabit; KV dışı 418.604 B; köprülü akış cevapları tam geçişle birebir ama bf16 logit farkı 1,5 (fp32'de 2,7e-3). XPU üretim 6,2 tok/s < CPU 15,6. 16K–65K önek BPB kesin motorda 1,63 (eğitim uzunluğu ötesi). |
| **P10 final** (`V5.2_FINAL.md`) | KAPANDI (2026-12-30) | Faz karnesi, V6 asgari koşulları (henüz sağlanmadı), 500M planı (eğitim YOK). Demo: `research/v5_2/demo/demo_cinar.py` (LM yalnız vs LM+işlemci + komut izi). |

## Çalışan kuyruklar (2026-12-30 04:10)
- **GPU: boş.** V5.2 kuyruklarının hepsi bitti (son: V5.2b doğrulama eğrisi 03:57; `v52b/REPORT.md` §9). V6 eğitimi başlatılmadı (kullanıcı Colab'da başlatır).
- XPU bellek: adım başına `torch.xpu.empty_cache()` (sitecustomize) zorunlu; expandable_segments eğitimde çöker, memory_fraction segfault.
- Kuyruk dersleri: bekleme koşulunu eski "DONE" satırlarına karşı sayımla yaz; bağımlılık dosya yollarını doğrula; kullanıcının oyunları commit belleğini tüketir (bekçi bekler, öldürme).

## Sıradaki adımlar
1. ~~it2 raporu~~ TAMAM (`v52b/REPORT_it2.md`).
2. ~~P3b~~ TAMAM: PASS (`p3_program/REPORT_P3b.md`).
3. ~~P4~~ TAMAM: PASS, G4-F0 FAIL (`p4_supervision/REPORT.md`).
4. ~~V5.2'yi kapat~~ TAMAM: `V5.2_FINAL.md` karnesi + iki dilli PDF + `V6_ARCHITECTURE.md` (nihai öneri). Dal `research/v6` push edildi.
5. **V6 hazır, başlatılmadı (kullanıcı başlatır):** Colab paketi `E:\cinar_cikti\v6\colab_paket\` (commit `f085dd5`; ön kayıt
   `research/v6/DESIGN.md` Ek 1–5). Dönüşte sırasıyla: (a) `research/v6/eval_v6.py --result --v6_val --ckpt` → K1–K4, K6 (~5 dk);
   (b) `bash research/v6/run_v6b.sh <ağırlık> <v6_result.json>` → V6-B zinciri 3 tohum (~13–15 sa, A770) + K5. İkisi de 161M ile
   kuru koşuda doğrulandı (P9 sayıları birebir; zincir 13/13 iş, 161M çıktılarına dokunmadan).
