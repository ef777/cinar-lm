# ÇINAR V5.2 — P2-R RAPORU: "yeniden başlat + doğrulamayla seç" protokolü

**Ön kayıt:** `research/v5_2/p2_core/DESIGN_reliability.md` (commit `f8ae423`, koşulardan önce) · **Ham:** `results/v5_2/v52a_plus/core_v2_pr_r*_s1{0,1,2}.json`,
test `results/v5_2/p2_core/p2_test_reliability.json`; tablo `SUMMARY_reliability.md` (`summarize_reliability.py`) · **Ağırlıklar:**
`E:\cinar_cikti\v5_2\core_v2_pr_r*_s*.pt` · **Donanım:** CPU, 2 iş parçacığı, boşta öncelik; 9 koşu, toplam 2,40 sa · **Durum: PARTIAL**

## Sonuç
| meta-tohum | denemeler (kriter 0..15 / 0..63 hata) | seçilen | R1: 0..63 hata | R2: rand_L128 | R2: P1 deep |
|---|---|---|---|---|---|
| 10 | r0 ✓/0 | `pr_r0_s10` | **0** | 93,75 | 42,58 |
| 11 | r0 ✗/64 · r1 ✗/38 · r2 ✓/**58** | `pr_r2_s11` | 58 | 100,0 | 32,42 |
| 12 | r0 ✗/157 · r1 ✗/64 · r2 ✗/64 · r3 ✗/128 · r4 ✓/0 | `pr_r4_s12` | **0** | 100,0 | 37,89 |

R1 (seçilen çekirdek 0..63 kapsamlıda 0 hata) **2/3**; R2 (rand_L128 ≥ 95 VE P1 deep ≥ 95) **0/3** → ön kayıtlı karar **PARTIAL**.

## Okuma
1. **Başlatma başına kusursuz çekirdek oranı:** bu deney 2/9, önceki `cf` 2/6 → toplam **4/15 (%27)**. Ortalama 3 başlatma / meta-tohum.
2. **Seçim ölçütü yetersiz:** 0..15 kapsamlı kusursuzluk 0..63'ü garanti etmedi (`pr_r2_s11`: 0..15'te 0 hata, 0..63'te IF_EQ 58 hata).
   9 koşunun 8'inde ölçüt ↔ 0..63 uyumlu, 1'inde değil. **Ders:** 0..63 kapsamlı doğrulama ucuz (2×4.096 çift, saniyeler);
   doğru mühendislik protokolü bileşeni TAMAMEN doğrulayıp sonra kullanmaktır (genelleme iddiası o zaman P2-W 6→32 bit ve test
   programlarına taşınır).
3. **`cf` tarifesi derin yuvalamayı öğretmiyor:** üç seçilen çekirdek de P1 deep'te %32–43 (eğitim programları sığ; V5.2b'nin
   doğrulamayla seçtiği `p2h4_s0` çekirdeği burada %100'dü). R2'nin P1 deep koşulu bu tarife için önceden gerçekçi değildi — kapı
   değiştirilmedi, sonuç olduğu gibi raporlanır.
4. V6 koşulu "tekrarlanabilir yürütme" açısından: çekirdek eğitimi tek başına güvenilir değil (≈1/4), ama bir kez kusursuz çekirdek
   bulununca o çekirdek tüm sonraki tohumlarda DONMUŞ kullanılabilir (V5.2a+/V5.2b böyle yapıyor). Öneri: V6'da çekirdek(ler) bir
   kez eğitilip 0..63 kapsamlı + P1 + uzun program sertifikasıyla sabitlenir; dil modeli tohumları bu donmuş çekirdekle koşulur.
