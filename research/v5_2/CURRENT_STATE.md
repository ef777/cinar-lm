# ÇINAR V5.2 — CURRENT_STATE (canlı durum belgesi)

_Son güncelleme: 2026-12-26 07:58 (TSİ). Rakamlar ham JSON'dan; bu belge özet ve yön gösterir, sonuç belgesi değildir._

## Dallar ve commitler (yerel; push YOK)
- `research/v5` — V5-G kapanışı `8307aa9` (PARTIAL 4/5).
- `research/v5.2` — V5.2a ön kaydı `0df5d86`. Sonraki tüm V5.2 işi bu dalda (henüz commit edilmedi).

## Ağırlıklar
- V5 161M (salt okunur): `E:\cinar_cikti\v5\cinar_160m_v5.pt` (SHA-256 `006c9d03…0938`, her koşuda doğrulanır).
- V5.2 çıktıları: `E:\cinar_cikti\v5_2\` (V5.2a, V5.2a+, çekirdekler `core_v2_*`, P1 `p1\`, P3 `p3\`, V5.2b `v52b_*`).

## Fazlar (CINAR_V5_2_RESEARCH_AGENT.md numaralandırması)

| Faz | Durum | Not |
|---|---|---|
| **P0 V5.2a** (ön kayıtlı) | Faz A bitti: **FAIL** (A1 Py IID 91,9; A4 sayılar 68/40); A2/A3/A5 PASS | Gerileme/akış/Faz B kuyrukta (V5.2a+ GPU bitince). `V5.2a_REPORT.md` TASLAK. |
| **V5.2a+** (`DESIGN_v52a_plus.md`) | GPU'da (Ap_s1) | s0 doğrulama: IID %100, num_held %98; CPU val n=8 len128 Py %100. `evalAp_s0` GPU'da segfault (rc=139) → V5.2b kuyruğunun başında yeniden koşacak. |
| **P1 sözdizimi** (`p1_syntax/`) | v1 ön kayıtlı `counter` **FAIL** (s0 test 0); v2 (Ek 2) `counter2`/`counter2_ctx` s0 doğrulamada 6 rejim **%100** | 3 tohum sürüyor (CPU). |
| **P2 işlemci** (`p2_core/REPORT.md`) | **H4 FAIL** (Q1–Q3) | Başarılı başlatmada her şey %100 (L1024, derinlik 3–8); güvenilirlik ≈1/3. H1–H4 ile çizgi kapatıldı (§15); alternatifler raporda. |
| **V5.2b** birleşik 161M (`v52b/DESIGN.md`) | Ön kayıt + kod + testler hazır; çekirdek doğrulamayla seçildi (`core_v2_p2h4_s0`) | GPU kuyruğu V5.2a kuyruğundan sonra otomatik (`run_v52b.sh`). |
| **P3a programlanabilirlik** (`p3_program/`) | ÇALIŞIYOR (CPU, 3 tohum × 5 varyant) | Program belleği + simpleks PC + çerçeve-adresli geri kenar; öğrenilen 104 parametre. Duman (val n=16): 10/10 rejim %100 (63 yineleme, iç içe, dal içi döngü). Ek 1–2: keskinleştirme, Walsh parametreleme, normalleştirme-öncesi PC kaybı, yeni kilitli test. |
| P4–P10 | NOT RUN | — |

## Çalışan kuyruklar
- GPU: `run_v52p.sh` (V5.2a+) → `run_v52a.sh` (ön kayıtlı; `PAUSE_QUEUE` kalkınca) → `v52b/run_v52b.sh` (V5.2b).
- CPU (boşta öncelik, maske 0xFFC): P1 (`run_p1.sh`, `run_p1_v2.sh`), P3a (`p3_program/run_p3.sh`).

## Sıradaki adımlar
1. P3a sonuçları → `summarize_p3.py` → REPORT. PASS ise P3b ön kaydı: 161M köprüsü + program belleği (döngülü Python/Türkçe, `while`/`OLDUĞU SÜRECE`).
2. V5.2a+ ve V5.2a kuyrukları → SUMMARY'ler → `V5.2a_REPORT.md` son hali.
3. V5.2b → SUMMARY → REPORT.
4. P1 3 tohum → REPORT.
