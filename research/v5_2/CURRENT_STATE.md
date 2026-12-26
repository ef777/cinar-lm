# ÇINAR V5.2 — CURRENT_STATE (canlı durum belgesi)

_Son güncelleme: 2026-12-26 12:35 (TSİ). Rakamlar ham JSON'dan; bu belge özet ve yön gösterir, sonuç belgesi değildir._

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
| **V5.2a+** (`DESIGN_v52a_plus.md`) | Eğitim 3 tohum bitti; **P6 (LM korunur, s0) PASS**: BPB 1,6034 (=taban), NL_OOD 27,7 (taban 29,7; nl_vars 28→14), V3.2 9 metrik aynı, kod IID 77,1/OOD 17,7, k-eğrisi ±1; NL soru gecikmesi 394→985 ms. Test değerlendirmesi onarım kuyruğunda (rejim başına süreç) | s0 doğrulama: IID %100, num_held %98; CPU val n=8 len128 Py %100. `evalAp_s0` GPU'da segfault (rc=139) → `run_v52p_fix.sh` rejim başına ayrı süreçle yeniden koşar (`PAUSE_QUEUE_FIX` ile V5.2a kuyruğundan önce). Kuyruk sonu `regress_P_s0` PAUSE kilitlenmesi düzeltildi. |
| **P1 sözdizimi** (`p1_syntax/`, `REPORT.md` taslak) | v1 ön kayıtlı `counter` **FAIL** (test 0, 2 tohum); v2 (Ek 2, iterasyon 2) `counter2` 3 tohum TEST: iid/long_block %100, deep 95,3, deep_long 98,8, ladder 88,9, cascade 83,3 → **PARTIAL**; `counter2_ctx` 2 tohum: hepsi ≥ 96,3 → PASS (geçici) | v1 tohum 2 CPU'da; `counter2_ctx` s1 OOM sonrası yeniden koşu (`run_cpu_followup.sh`). `SUMMARY.md` otomatik. |
| **P2-W genişlik** (`p2_core/REPORT_width.md`) | **W1 PASS, W2 PASS** | Donmuş 6-bit çekirdek 6/8/12/16/24/32 bitte 0 hata; öğrenilen otomatlardan ayrık anlam çıkarıldı, sınıf-düzeyi marj sertifikası ε_R=0,013 (her genişlik/uzunluk ADD/SUB/ADDI/IF kesin; yığın/PC ampirik). |
| **P2-S keskinleştirme** (`p2_core/REPORT_sharpen.md`) | HS **ÇÜRÜDÜ** (S1 FAIL, S2 PASS) | inv_t 12→48 V5-A len128'i iyileştirmedi (kayıp = ayrık karar hatası, sızıntı değil). Çekirdek v2 oracle tavanı val+test 14/14 hücre **%100** (len128 dahil). |
| **P2 işlemci** (`p2_core/REPORT.md`) | **H4 FAIL** (Q1–Q3) | Başarılı başlatmada her şey %100 (L1024, derinlik 3–8); güvenilirlik ≈1/3. H1–H4 ile çizgi kapatıldı (§15); alternatifler raporda. |
| **V5.2b** birleşik 161M (`v52b/DESIGN.md`) | Ön kayıt + kod + testler hazır; çekirdek doğrulamayla seçildi (`core_v2_p2h4_s0`) | GPU kuyruğu V5.2a kuyruğundan sonra otomatik (`run_v52b.sh`). |
| **P3a programlanabilirlik** (`p3_program/`) | `pc` s0/s1 TEST: 10/10 rejim **%100** (it63, iç içe, dal içi döngü; durma %100; sızıntı 0); `final_only` s0/s1 val_full %100; kalan varyantlar CPU'da | Program belleği + simpleks PC + çerçeve-adresli geri kenar; öğrenilen 104 parametre (Walsh W_pc). |
| **P3b** 161M + döngülü metin (`p3_program/DESIGN_P3b.md`) | Ön kayıt + kod + testler; GPU kuyruğu V5.2b'den sonra (`run_p3b.sh`) | `while`/`OLDUĞU SÜRECE`; kapılar B1–B6. |
| **P3c** ISA-8 + V4 `code_exec` (`p3c/`) | **P3c-a PASS** (C1–C3, 3 tohum, `REPORT_a.md`): öğrenilmiş REM 1.792/1.792, W_pc8 P3a 8 rejim ve V4 code_exec IID+OOD oracle paketlerle **%100** (durma %100). Sızıntı: iid_f3 256/256, iid_f0 ~%80, ood_f3 %27 (sızıntısız 5 küme de %100). | P3c-b (161M LM ayrıştırıcı; K1 OOD ≥50 + kontrol +15) GPU kuyruğunda V5.2a'dan sonra; CPU pilotu (doğrulama) koşuyor. P3c-b raporunda OOD sızıntısız alt küme ayrıca verilmeli. |
| **P4 gözetim azaltma** (`p4_supervision/DESIGN.md`) | Ön kayıt + kod + testler (4/4); GPU kuyruğu P3b'den sonra (`run_p4.sh`) | V5-G ölçeği; etiket oranı f=1/0,5/0,1/0,02/0; `lab`/`self`/`evst` (yürütmeyle doğrulanmış öz-eğitim)/`final` (noalign); kapılar G4-1 cevap ≥0,9×, G4-2 doğru işlem zinciri ≥0,9×. |
| **P6 uyarlamalı planlama** (`p6_adaptive/REPORT.md`) | **PARTIAL**: G6-1 PASS (mix_1_16 uyarlamalı %100 vs eşit bütçeli sabit 71,5 → +28,5; eğitim mesafe ≤4, d18–24 %100, 3 tohum std 0); G6-2 FAIL (öz-denetim+yeniden hesap iter.1 73,9/77,5, iter.2 eşik doğrulamadan 83,1/86,2 < 90; bozma %0). `class` kontrolü OOD %0. Iter. 3 (sınıf dengeli doğrulayıcı, Ek 2) CPU'da | Tam en kısa yol mesafesi (V5-C paritesinden ayrı), erişim-bayrağı ilk-geçiş sayacı, eşit-bütçe sabit k̄ (doğrulamadan), hata enjeksiyonu + öğrenilen doğrulayıcı/yeniden hesap; kapılar G6-1 (+10), G6-2 (düzeltme ≥0,9×, bozma ≤%2). |
| **P5 bileşim** (`p5_compose/DESIGN.md`) | Ön kayıt + kod + testler (3/3); CPU kuyruğu P6'dan sonra (`run_p5.sh`, 8 kol × 3 tohum) | **Modelsiz ön analiz:** V5-B C4 cevabı eğitimden yalnız %54,7 (ezber) / %73,8 (eşdeğişimli) belirlenmiş → C4 ≥ %80 katı tanımlanabilirliğin ötesinde (önceden yazıldı). H-P5: kontrollü cebirsel eylemler (çapraz op = hedef dilimin kendi grup eylemi, parametreleri diğer dilimlerden kontrol). |
| **P7a matematik** (`p7_math/DESIGN.md`) | Ön kayıt `f704721`; CPU kuyruğu P6 iter. 3'ten sonra (`run_p7.sh`, 27 koşu) | V5-D `linear_eq` DEĞİŞTİRİLMEDEN (test = V5-D test kümeleri); karakter ayrıştırıcı → ISA-8 programı + sabit çözüm kuyruğu (yapısal) → donmuş P3c-a bilgisayarı. Derleyici tüm kümelerde 0 hata; oracle-program tavanı ~%99 (8-bit taşma 5/512). Kapılar G7-1 ood_coeff ≥80, G7-2 kontrolden +30, G7-3 iid ≥95. |
| P8–P10 | NOT RUN | |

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
