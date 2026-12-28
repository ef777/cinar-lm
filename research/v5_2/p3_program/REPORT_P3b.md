# ÇINAR V5.2 — P3b raporu: 161M LM içinde döngü yürütme

_Yazıldı: 2026-12-28 (TSİ). Ön kayıt: `DESIGN_P3b.md` (2026-12-26 08:01; Ek 2 2026-12-27 ~21:05, commit `0296da8`).
Bütün rakamlar ham JSON'dan: `results/v5_2/p3_program/p3b/p3b_train_s{0,1,2}.json` (test), `results/v5_2/v52a/regress_L_s0.json` (B6);
özet `results/v5_2/p3_program/p3b/SUMMARY_P3b.{md,json}` (`summarize_p3b.py`, otomatik)._

## Durum: **PASS** (B1–B5 PASS, 3 tohum; karar kuralı §5). B6 ayrıca: **PASS**

## 1. Ne soruldu
P3a'da kanıtlanan öğrenilmiş program sayacı (104 parametrelik `W_pc`, donmuş VE-monoid çekirdek `core_v2_p2h4_s0` ile), donmuş
161M Türkçe LM'nin (`cinar_160m_v5.pt`, SHA-256 `006c9d03…0938`, her koşuda doğrulandı) gizli durumlarından **ham metinle**
sürüldüğünde, cevap LM'nin **kendi token çıkışında** doğru üretilir mi? Eğitimde ≤ 8 yineleme ve derinlik-1 döngü; testte
16/32/63 yineleme, sıfır yineleme, iç içe döngüler, uzun iç içe döngüler, dal içindeki döngüler, art arda iki döngü.
Biçimler: girintili Python `while` ve Türkçe `… OLDUĞU SÜRECE: … BİTİR`.

## 2. Hangi kol koştu (Ek 2)
Ek 2 kuralı: V5.2b iterasyon 2 hipotezi (I1 **ve** I2) desteklenirse it2 ağırlıklarıyla başlanır. İt2 testinde I1 FAIL
(`v52b/REPORT_it2.md`) → **ön kayıtlı kol** koştu: kuyruk günlüğü `[2026-12-28 12:54:32] EK2 it2_destek=0 kol=on_kayit`.
Başlangıç `v52b_bridge_s{seed}`, `--cnt_gate_w 0`, etiket yok. `W_pc`: P3a doğrulamasında üç tohum eşit (val ort. ve min %100) →
eşitlikte tohum sırası kuralıyla `p3_pc_s0.pt` (`results/v5_2/p3_program/wpc_select_val.json`). Test kümesi seçimde kullanılmadı.

## 3. Test sonuçları (n = 256 / rejim / biçim; `gen` = cevap LM'nin kendi çıkışından; 3 tohum ort. ± örneklem std)

### Python
| varyant | iid | it16 | it32 | it63 | zero | nested | nested_long | loop_in_if | seq2 | noloop |
|---|---|---|---|---|---|---|---|---|---|---|
| **bridge** | 100,0 ± 0,0 | 100,0 ± 0,0 | 100,0 ± 0,0 | 99,9 ± 0,2 | 100,0 ± 0,0 | 100,0 ± 0,0 | 100,0 ± 0,0 | 99,9 ± 0,2 | 100,0 ± 0,0 | 100,0 ± 0,0 |
| bridge@oracle (tavan) | 100,0 | 100,0 | 100,0 | 99,9 ± 0,2 | 100,0 | 100,0 | 100,0 | 100,0 | 100,0 | 100,0 |
| noprog | 17,6 ± 0,8 | 8,7 ± 0,2 | 10,6 ± 0,7 | 11,2 ± 0,6 | 99,0 ± 0,6 | 37,9 ± 1,8 | 22,5 ± 0,8 | 55,1 ± 0,8 | 22,4 ± 1,6 | 98,4 ± 0,8 |
| noproc | 23,3 ± 1,6 | 20,2 ± 0,6 | 17,8 ± 1,3 | 20,7 ± 1,6 | 31,1 ± 1,6 | 18,5 ± 1,0 | 0,4 ± 0,4 | 33,3 ± 5,8 | 22,9 ± 0,9 | 11,1 ± 0,5 |

### Türkçe
| varyant | iid | it16 | it32 | it63 | zero | nested | nested_long | loop_in_if | seq2 | noloop |
|---|---|---|---|---|---|---|---|---|---|---|
| **bridge** | 100,0 ± 0,0 | 100,0 ± 0,0 | 100,0 ± 0,0 | 100,0 ± 0,0 | 100,0 ± 0,0 | 100,0 ± 0,0 | 100,0 ± 0,0 | 98,2 ± 2,8 | 100,0 ± 0,0 | 100,0 ± 0,0 |
| bridge@oracle (tavan) | 100,0 | 100,0 | 100,0 | 100,0 | 100,0 | 100,0 | 100,0 | 100,0 | 100,0 | 100,0 |
| noprog | 16,5 ± 0,2 | 9,0 ± 0,4 | 8,6 ± 0,0 | 11,1 ± 1,0 | 98,8 ± 0,4 | 39,8 ± 0,4 | 23,4 ± 2,1 | 52,3 ± 1,0 | 23,2 ± 1,3 | 97,5 ± 1,2 |
| noproc | 21,9 ± 1,0 | 19,9 ± 0,7 | 16,1 ± 1,2 | 20,7 ± 1,4 | 29,3 ± 2,0 | 17,2 ± 1,4 | 0,4 ± 0,4 | 41,8 ± 4,1 | 23,7 ± 0,5 | 12,2 ± 0,6 |

Tohum başına bridge: tek eksikler Python `it63` (tohum 0: 99,61; aynı örnek `bridge@oracle`'da da yanlış → tavan) ve
`loop_in_if` (tohum 1: Py 99,61, TR **94,92**; tohum 2: TR 99,61). Durma (bridge) ve satır bölütleme her rejimde, her tohumda %100.

**Kontrollerin okunuşu.** `noprog` döngü gövdesini bir kez yürüten V5.2b arka ucudur: döngünün tek bir `IF` gibi davrandığı
durumlarda (sıfır yineleme, döngüsüz program) doğrudur (%97–99), yineleme gereken her rejimde %9–55'e düşer. `noproc`
(aynı gözetim, çekirdeksiz) her rejimde %0–42; uzun iç içe döngülerde %0,4. Yani kazanç ne veriden ne gözetimden, program
belleği + PC + donmuş çekirdekten geliyor.

## 4. Kapılar (ön kayıtlı, §5; 3 tohum ortalaması, Py ve TR ayrı)
| kapı | ölçüt | Python | Türkçe | durum |
|---|---|---|---|---|
| B1 | noloop ≥ 97 ve iid ≥ 95 | 100,0 / 100,0 | 100,0 / 100,0 | **PASS** |
| B2 | it16/it32/it63 ≥ 90 | 100,0 / 100,0 / 99,9 | 100,0 / 100,0 / 100,0 | **PASS** |
| B3 | zero/nested/nested_long/loop_in_if/seq2 ≥ 90 | en düşük loop_in_if 99,9 | en düşük loop_in_if 98,2 | **PASS** |
| B4 | it32: bridge − noprog ≥ 50 ve bridge − noproc ≥ 50 | +89,5 / +82,2 | +91,4 / +83,9 | **PASS** |
| B5 | durma ≥ 99 her rejimde | 100 (en düşük) | 100 (en düşük) | **PASS** |
| B6 | LM korunur (1 tohum; A6 toleransları) | BPB +0,0001; NL −1,67; V3.2 0; kod 0; k en kötü −0,67 | | **PASS** |

**Karar (B1–B5 → PASS): PASS.** B6 ön kayıt gereği ayrıca raporlanır (§5).

## 5. B6 — dil modeli korunur mu (tohum 0, `regress_L_s0.json`)
| ölçüt | taban (V5 161M) | P3b tohum 0 (köprü açık) | fark | tolerans | durum |
|---|---|---|---|---|---|
| Türkçe BPB (kanonik) | 1,6034 | 1,6035 | +0,0001 | ≤ +0,005 | PASS |
| NL_OOD 6 alan ort. | 29,67 | 28,00 | −1,67 | ≥ −3 | PASS |
| V3.2 ort. | 46,57 | 46,57 | 0,00 | ≥ −3 | PASS |
| Kod IID / OOD | 75,0 / 18,75 | 75,0 / 18,75 | 0 / 0 | ≥ −3 | PASS |
| k-eğrisi k0 / k1 / k2 / k4 | 2,67 / 30,67 / 32,00 / 31,33 | 2,00 / 30,67 / 32,67 / 30,67 | −0,67 / 0 / +0,67 / −0,67 | ≥ −3 | PASS |

Türkçe metinde köprü kapısı açık oranı **0,0** (ort. kapı 0,000178; 16.384 token; olay oranı 0) — köprü doğal metne karışmıyor.
NL_OOD alt alanları: perm 0, vars 28, arith 8, bool 68, geom 24, graph **40** (taban 50; tek gerileyen alt alan — alan başına
örneklem küçük, ortalama tolerans içinde; bu alt alan ayrıca izlenmeli).

**Gecikme bedeli (kapı değil, raporlanır):** NL_OOD soru başına gecikme taban 394 ms → P3b köprüsüyle **1.921 ms** (~4,9×; V5.2b köprüsü 731 ms, it2 811 ms; aynı betik,
tek ölçüm, GPU paylaşımı etkileyebilir).
Program çekirdeği DUR'a kadar en çok 2.048 iç adım koşuyor (32 adımda bir durma denetimi) ve bu döngü Python'da. V6'da çekirdek
adımlarının toplu/derlenmiş yürütülmesi ve P8a kanıt kapısıyla (olay yoksa çekirdek hiç çalışmaz) bu bedel düşürülmeli.

**Bellek (L=256 profili, aynı JSON):** sabit çekirdek 419.424 B; P3b ekleri program belleği 13.260 B + PC çerçeveleri 4.052 B
(toplam 436.736 B < 500 KB = 512.000 B). SWA KV (2.686.976 B @ L=256) pencereyle sınırlı; uzun akış ölçümü P9'da (65K sabit).
Köprü parametreleri 2.520.184 (eğitilen 2.517.280); LM ağırlıkları değişmedi (SHA doğrulandı).

## 6. Çıkarım arayüzü (belgeli yapısal önseller)
* Çıkarımda harici Python, sembolik çözücü veya oracle **yok**; `bridge@oracle` yalnız değerlendirme tavanıdır.
* Elle konan yapısal önseller (açıkça belgeli, gizli değil): V5-A ISA + `while`; program belleği 64 yuva + DUR; en çok 2.048 iç adım,
  32 adımda bir durma denetimi; IndentScan sayaçları (Z_16, kaydırmalar −2/−1/0); çekirdek ve `W_pc` donmuş (P2-W'de 6–32 bit
  sertifikalı; P3a'da öğrenilmiş). Öğrenilen: parser (1.949.919 parametre; döngü biti başı yeni) ve okuma/kapı arka ucu (567.361).
* Eğitim yalnız parse gözetimli (paket etiketleri derleyiciden); cevap kaybı yalnız okuma/kapıya. Etiket bağımlılığı P4'te ölçülüyor.

## 7. Sınırlar ve dürüst notlar
* **Sentetik ISA:** toplama/çıkarma/karşılaştırma/dal/`while`. Gerçek `code_exec` (for-range, `%`, işaretli sayılar, listeler)
  bu fazın dışında; o yol P3c-b'de (161M, OOD %54,0 ± 5,2, PARTIAL).
* **Gizli kısa yol (Ek 2):** tohum 1 ve 2'nin başlangıç ağırlıkları V5.2b'deki Python sayım kapısı kısa yolunu taşıyor. P3b
  rejimlerinde derinlik ≤ 2 olduğundan tetiklenmedi (sayım %100); daha derin iç içe Python blokta tetiklenir (V5.2b `deep`
  43,4 / 34,4). İt2 bu kısa yolu kaldırdı ama derin genellemeyi sağlamadı (FAIL) → aktarılmadı. V6 için önerilen düzeltme
  (kapıyı token türüne bağlamak) denenmedi; ayrı ön kayıt ister.
* **Uzunluk:** test 63 yinelemeye kadar; program belleği 64 komutla sınırlı. Daha uzun programlar ölçülmedi.
* **Doğal dil:** buradaki Türkçe biçim yapılandırılmış sözde koddur (`OLDUĞU SÜRECE … BİTİR`), serbest Türkçe değil; serbest dil
  P8b'de (Ek 2: %84,6, PARTIAL).

## 8. Sapmalar ve olaylar (silinmedi)
* 2026-12-28 ~16:40: sistem belleği kritik düşünce (kullanıcının ayrı bir DXF çizim süreci ~11 GB) Claude Code arka plan kuyruklarını
  sonlandırdı; `P3b_s1` ~400. adımda öldü (eğitimde ara devam yok). Kısmi günlük `logs/P3b_s1_reaped1640.log` olarak saklandı;
  tohum 1 aynı komutla baştan koştu (17:12–19:03). Kuyruk betiği tamamlanan tohumu atlayacak şekilde idempotent yapıldı (commit).
  Ön kayıttaki hiçbir şey (veri, adım, seçim, test, kapı) değişmedi.
* Tohum süreleri farklı (8.502 / 5.647 / 6.745 sn eğitim): GPU paylaşımı (kullanıcı uygulamaları); sonuçları etkilemez.
