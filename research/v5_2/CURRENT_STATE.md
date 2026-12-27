# ÇINAR V5.2 — CURRENT_STATE (canlı durum belgesi)

_Son güncelleme: 2026-12-26 19:30 (TSİ). Rakamlar ham JSON'dan; bu belge özet ve yön gösterir, sonuç belgesi değildir._

## Dallar ve commitler (yerel; push YOK)
- `research/v5` — V5-G kapanışı `8307aa9` (PARTIAL 4/5).
- `research/v5.2` — V5.2a ön kaydı `0df5d86`; ara durum `d6e5fde`; P3c `79078f6`; P2-W + kuyruk onarımı `49f3258`.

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
| **V5.2b** birleşik 161M (`v52b/DESIGN.md`) | Ön kayıt + kod + testler hazır; çekirdek doğrulamayla seçildi (`core_v2_p2h4_s0`). İlk koşu: 3 tohum st=300 eğitim-içi doğrulamada XPU segfault (ağırlık yok); düzeltilip 12-27 11:04'te yeniden başladı. | `run_v52b.sh` (~2,3 sa/tohum: ~6,8 s/adım × 1200). |
| **P3a programlanabilirlik** (`p3_program/REPORT.md`) | **PASS** (L1–L5, 3 tohum) | 104 parametrelik öğrenilmiş PC: eğitim ≤8 yineleme → it63, iç içe, dal içi döngü %100, durma %100; `final_only` (PC etiketsiz) da %100; GRU %18, tek geçiş %8 (it32). |
| **P3b** 161M + döngülü metin (`p3_program/DESIGN_P3b.md`) | Ön kayıt + kod + testler; GPU kuyruğu V5.2b'den sonra (`run_p3b.sh`) | `while`/`OLDUĞU SÜRECE`; kapılar B1–B6. |
| **P3c** ISA-8 + V4 `code_exec` (`p3c/`) | **P3c-a PASS** (C1–C3, `REPORT_a.md`); **P3c-b PARTIAL** (3 tohum, `REPORT_b.md`): 161M LM ham metinden **OOD %54,0 ± 5,2** (K1 PASS; eşit bütçeli işlemcisiz 21,0 → +33,0; LM tek başına 5,9; sızıntısız en kötü durum ≥ 53,9), **IID %77,4 < 90 (K2 FAIL)**; K4 BPB +0,0001 PASS, K5 durma %100 PASS. | Kayıp ayrıştırmada: F1 (sıralı güncelleme + takas + tek satır if/else) IID 22,5 / OOD 9,9 (oracle 95). Sonraki: F1 çok-komutlu satır ayrıştırma (yeni ön kayıt); örnek başına sızıntısız yeniden değerlendirme (GPU, kısa). |
| **P4 gözetim azaltma** (`p4_supervision/DESIGN.md`) | Ön kayıt + kod + testler (4/4); GPU kuyruğu P3b'den sonra (`run_p4.sh`) | V5-G ölçeği; etiket oranı f=1/0,5/0,1/0,02/0; `lab`/`self`/`evst` (yürütmeyle doğrulanmış öz-eğitim)/`final` (noalign); kapılar G4-1 cevap ≥0,9×, G4-2 doğru işlem zinciri ≥0,9×. |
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
| **P10 final** (`V5.2_FINAL.md`) | TASLAK | Faz karnesi, V6 asgari koşulları (henüz sağlanmadı), 500M planı (eğitim YOK). Demo: `research/v5_2/demo/demo_cinar.py` (LM yalnız vs LM+işlemci + komut izi). |

## Çalışan kuyruklar (19:30)
- **GPU** (tek iş, 12-27 11:05): V5.2a kuyruğu BİTTİ (Faz B dahil) → P3c-b BİTTİ (08:36, PARTIAL) → **V5.2b yeniden koşuyor** (11:04) → P3b → P4 → V5.2b doğrulama eğrisi (`run_v52b_val.sh`). V5.2b geçmişi: 08:37 ilk B_s0 ~09:00 Claude Code bellek baskısıyla sonlandırıldı (`B_s0_killed_mem_0927.log`); 09:13 bellek bekçisiyle (`mem_guard.sh`, ≥20 GB boş commit) yeniden; **üç tohum da st=300 eğitim-içi doğrulamada (eval52b) XPU segfault rc=139**, ağırlık kaydedilmedi (`*_fail1058.log`); P3b V5.2b ağırlığı istediği için rc=1 (`*_fail1059.log`), durduruldu. Düzeltme: eğitim-içi doğrulama kapalı (seçimde kullanılmıyordu), her 300 adımda ara checkpoint + devam durumu, çökerse kaldığı adımdan devam (CPU'da kesintisiz koşuyla bit-bit aynı), test değerlendirmesi rejim rejim kısmi JSON; doğrulama eğrisi ara checkpointlerden ayrı süreçte. Önceki not: P8b Ek 2 BİTTİ (12-26 22:36) → V5.2a Faz B. **B_replay_s0 23:02'de rc=139** (200. adım izleme kuralı tetiklenmemişti: 1,6087 → 1,6065); muhtemel neden eşzamanlı CPU teşhislerinin commit baskısı (Faz B süreci ~19 GB). B_replay_s1 koşuyor; `run_v52a_B_s0_rerun.sh` PAUSE_QUEUE_FIX ile s1'den sonra aynı komutu araya alıyor; ilk log silinmedi. Sonra P3c-b → V5.2b → P3b → P4.
- **CPU:** Ek 1 kanıt kapılı (k=1) yanlış etkinlik, ikincil (`run_ek1_ev1_cpu.sh`).
- Kuyruk dersleri: bekleme koşulunu eski "DONE" satırlarına karşı sayımla yaz; bağımlılık dosya yollarını doğrula.

## Sıradaki adımlar
1. P3a sonuçları → `summarize_p3.py` → REPORT. PASS ise P3b ön kaydı: 161M köprüsü + program belleği (döngülü Python/Türkçe, `while`/`OLDUĞU SÜRECE`).
2. V5.2a+ ve V5.2a kuyrukları → SUMMARY'ler → `V5.2a_REPORT.md` son hali.
3. V5.2b → SUMMARY → REPORT.
4. P1 3 tohum → REPORT.
5. P3c-a → C1–C3 → REPORT; P3b ve P3c-b GPU sonuçları → REPORT'lar. P3c-b, ajan belgesi P3 hedefinin (V4 code_exec OOD ≥ %50, kontrol +15) doğrudan sınavı.
