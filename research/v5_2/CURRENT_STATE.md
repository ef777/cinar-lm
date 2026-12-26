# ÇINAR V5.2 — CURRENT_STATE (canlı durum belgesi)

_Son güncelleme: 2026-12-26 14:30 (TSİ). Rakamlar ham JSON'dan; bu belge özet ve yön gösterir, sonuç belgesi değildir._

## Dallar ve commitler (yerel; push YOK)
- `research/v5` — V5-G kapanışı `8307aa9` (PARTIAL 4/5).
- `research/v5.2` — V5.2a ön kaydı `0df5d86`; ara durum `d6e5fde`; P3c `79078f6`; P2-W + kuyruk onarımı `49f3258`.

## Ağırlıklar
- V5 161M (salt okunur): `E:\cinar_cikti\v5\cinar_160m_v5.pt` (SHA-256 `006c9d03…0938`, her koşuda doğrulanır).
- V5.2 çıktıları: `E:\cinar_cikti\v5_2\` (V5.2a, V5.2a+, çekirdekler `core_v2_*`, P1 `p1\`, P3 `p3\`, V5.2b `v52b_*`).

## Fazlar (CINAR_V5_2_RESEARCH_AGENT.md numaralandırması)

| Faz | Durum | Not |
|---|---|---|
| **P0 V5.2a** (ön kayıtlı) | Faz A bitti: **FAIL** (A1 Py IID 91,9; A4 sayılar 68/40); A2/A3/A5 PASS | Gerileme/akış/Faz B kuyrukta (V5.2a+ GPU bitince). `V5.2a_REPORT.md` TASLAK. |
| **V5.2a+** (`DESIGN_v52a_plus.md`) | **Test 3 tohum: P1–P6 PASS, C1 FAIL → ön kayıtlı yetenek iddiası FAIL** | Köprü = tavan (±0,1); IID 97,8/97,4, len32 93,9, len64 90,1, num_arith 96,8, num_held 95,8 (V5.2a: 68/40); randproc ~%5. C1: tohum 1 çekirdeği kusurlu (IF_GT 32, IF_EQ 64 /4096). P6 (s0): BPB 1,6034, nl_vars 28→14. `V5.2a_REPORT.md` §5. |
| **P1 sözdizimi** (`p1_syntax/REPORT.md`) | Ön kayıtlı `counter` **FAIL**; iterasyon 2: `counter2` PARTIAL, **`counter2_ctx` PASS** (3 tohum, tüm rejimler ≥ %96; derinlik 3–8, tek token'da 3–8 kapanış) | Düz SWA derinlikte %0, geniş veri `flat_cov` %18–26, SoftStack %0. V5.2b `counter2_ctx` reçetesini kullanır. |
| **P2-W genişlik** (`p2_core/REPORT_width.md`) | **W1 PASS, W2 PASS** | Donmuş 6-bit çekirdek 6/8/12/16/24/32 bitte 0 hata; öğrenilen otomatlardan ayrık anlam çıkarıldı, sınıf-düzeyi marj sertifikası ε_R=0,013 (her genişlik/uzunluk ADD/SUB/ADDI/IF kesin; yığın/PC ampirik). |
| **P2-S keskinleştirme** (`p2_core/REPORT_sharpen.md`) | HS **ÇÜRÜDÜ** (S1 FAIL, S2 PASS) | inv_t 12→48 V5-A len128'i iyileştirmedi (kayıp = ayrık karar hatası, sızıntı değil). Çekirdek v2 oracle tavanı val+test 14/14 hücre **%100** (len128 dahil). |
| **P2 işlemci** (`p2_core/REPORT.md`) | **H4 FAIL** (Q1–Q3) | Başarılı başlatmada her şey %100 (L1024, derinlik 3–8); güvenilirlik ≈1/3. H1–H4 ile çizgi kapatıldı (§15); alternatifler raporda. |
| **V5.2b** birleşik 161M (`v52b/DESIGN.md`) | Ön kayıt + kod + testler hazır; çekirdek doğrulamayla seçildi (`core_v2_p2h4_s0`) | GPU kuyruğu V5.2a kuyruğundan sonra otomatik (`run_v52b.sh`). |
| **P3a programlanabilirlik** (`p3_program/REPORT.md`) | **PASS** (L1–L5, 3 tohum) | 104 parametrelik öğrenilmiş PC: eğitim ≤8 yineleme → it63, iç içe, dal içi döngü %100, durma %100; `final_only` (PC etiketsiz) da %100; GRU %18, tek geçiş %8 (it32). |
| **P3b** 161M + döngülü metin (`p3_program/DESIGN_P3b.md`) | Ön kayıt + kod + testler; GPU kuyruğu V5.2b'den sonra (`run_p3b.sh`) | `while`/`OLDUĞU SÜRECE`; kapılar B1–B6. |
| **P3c** ISA-8 + V4 `code_exec` (`p3c/`) | **P3c-a PASS** (C1–C3, 3 tohum, `REPORT_a.md`): öğrenilmiş REM 1.792/1.792, W_pc8 P3a 8 rejim ve V4 code_exec IID+OOD oracle paketlerle **%100** (durma %100). Sızıntı: iid_f3 256/256, iid_f0 ~%80, ood_f3 %27 (sızıntısız 5 küme de %100). | P3c-b (161M LM ayrıştırıcı; K1 OOD ≥50 + kontrol +15) GPU kuyruğunda V5.2a'dan sonra; CPU pilotu (doğrulama) koşuyor. P3c-b raporunda OOD sızıntısız alt küme ayrıca verilmeli. |
| **P4 gözetim azaltma** (`p4_supervision/DESIGN.md`) | Ön kayıt + kod + testler (4/4); GPU kuyruğu P3b'den sonra (`run_p4.sh`) | V5-G ölçeği; etiket oranı f=1/0,5/0,1/0,02/0; `lab`/`self`/`evst` (yürütmeyle doğrulanmış öz-eğitim)/`final` (noalign); kapılar G4-1 cevap ≥0,9×, G4-2 doğru işlem zinciri ≥0,9×. |
| **P6 uyarlamalı planlama** (`p6_adaptive/REPORT.md`) | **PARTIAL** | G6-1 PASS: tam mesafe uyarlamalı %100 (eğitim ≤4 → d18–24), eşit bütçeli sabitten +28,5. G6-2 FAIL üç iterasyonda (en iyi 85,8/87,3 < 90; bozma %0) → öz-denetim çizgisi kapatıldı. |
| **P5 bileşim** (`p5_compose/REPORT.md`) | **FAIL** (G5-1..4) | Kontrollü eylem C4 %27,8; en iyi kontrol v5b_dense %32,6; kontrolsüz %32,7. Prob: durum temsili C4'te çöküyor (perm %87→%6). C4 çizgisi kapatıldı (V5-B ×3 + P5); öneri: ayrık simpleks faktör durumu (ayrı ön kayıt). |
| **P7a matematik** (`p7_math/REPORT.md`) | İterasyon 1 (ön kayıtlı) **PARTIAL** (ood_coeff 73,4); **iterasyon 2 PASS** (ood_coeff **99,02** = 8-bit tavanı, 3 tohum std 0; kontroller ≤ 7,7) | V5-D linear_eq değiştirilmeden; ikincil: eğitimde dağıtma görülünce ood_tree **%100** (kontroller %15). Sürekli kontroller ayrıştırmayı %94–97 öğreniyor ama cevap %6–16 → duvar aritmetikteydi. P7b (poly_equiv) CPU'da. |
| **P7b polinom** (`p7_math/REPORT_P7b.md`, taslak) | Ön kayıtlı **FAIL** (G7b-1/2 FAIL, G7b-3 PASS) | `alg` ood_coeff **%99,54** (V5-D en iyi 57,2) ama ood_tree %47,85 (hep "eşit değil"; eğitimde E2'de dağıtma yok). Ek 1 (kapsam kolu `alg_cov`, ikincil) CPU'da koşuyor. |
| **P7c fizik** (`p7_math/REPORT_P7c.md`, taslak) | Ön kayıtlı **FAIL** (G7c-1 FAIL: Kepler `geo` kaçış, blow %98; G7c-2 0/3, G7c-3/4 1/3); H-dim FAIL (sarkaç 0,0047 > 2×iid) | Birim önseli `geo_dim` parametre OOD'de sarkaç **~190×**, Kepler 4,5× daha iyi; V5-E Kepler üstünlüğü tekrarlanmadı (HNN en sağlam). Ek 1 `hnn_dim` CPU'da. |
| **P8a yanlış etkinlik** (`p8_integrated/DESIGN_P8a.md`) | Tanı: köprü açıkken nl_vars 28→14 (P0 ve A0; kapı yanıt konumunda 0,99, istem başına olay 0,3); kanıt kapısı k=1 ile P0: **6 alanın hepsi kapalı düzeyine döndü** (nl_vars 28/28) | CPU kuyruğu (s1, s2, A modelleri, köprü testi kapılı/kapısız) koşuyor; `summarize_p8a.py` hazır. |
| **P8b doğal-dil nl_vars işlemciyle** (`p8_integrated/DESIGN_P8b.md`, ön kayıt `0a1d537`) | GPU kuyruğunda (V5.2a regress_A_s2 bitince, PAUSE ile V5.2a kuyruğunun önüne) | 161M LM tek başına NL_OOD nl_vars %28; hedef ood ≥ 80 ve +30. Varyantlar bridge/randproc/noproc_e2e/lm_only/zeroshot/oracle. |
| P9–P10 | NOT RUN | |

## Çalışan kuyruklar
- GPU: `run_v52p.sh` (V5.2a+) → `regress_A_s0` → `run_v52p_fix.sh` (evalAp onarımı; evalAp_s0 ve s1 XPU'da rc=139) → `run_v52a.sh` kalanı (ön kayıtlı) → `p3c/run_p3c_b.sh` (09:30 kararı: V5.2b/P3b'ye bağlı olmadığı için öne alındı) → `v52b/run_v52b.sh` → `p3_program/run_p3b.sh`.
- CPU (boşta öncelik, maske 0xFFC): P1 (`run_p1.sh`, `run_p1_v2.sh`), P3a (`p3_program/run_p3.sh`), P3c-a (`p3c/run_p3c_a.sh`); P3c-a bitince `run_cpu_followup.sh` (P1 counter2_ctx s1 OOM yeniden koşusu + P3c-b CPU pilotu, commit bellek korumalı).
- **Commit belleği:** XPU eğitim süreci ~14 GB commit tutuyor; 50,8 GB sınırda 1,5 GB'a düştü (P1 counter2_ctx s1 OOM). Yeni CPU işinden önce boş commit ≥ 5 GB beklenir.

## Sıradaki adımlar
1. P3a sonuçları → `summarize_p3.py` → REPORT. PASS ise P3b ön kaydı: 161M köprüsü + program belleği (döngülü Python/Türkçe, `while`/`OLDUĞU SÜRECE`).
2. V5.2a+ ve V5.2a kuyrukları → SUMMARY'ler → `V5.2a_REPORT.md` son hali.
3. V5.2b → SUMMARY → REPORT.
4. P1 3 tohum → REPORT.
5. P3c-a → C1–C3 → REPORT; P3b ve P3c-b GPU sonuçları → REPORT'lar. P3c-b, ajan belgesi P3 hedefinin (V4 code_exec OOD ≥ %50, kontrol +15) doğrudan sınavı.
