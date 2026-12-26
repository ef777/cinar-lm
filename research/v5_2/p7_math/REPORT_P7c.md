# ÇINAR V5.2 — P7c RAPORU: fizik — yeni başlangıç koşulları ve yeni fizik parametreleri (eşit bütçe, 3 tohum)

**Ön kayıt:** `research/v5_2/p7_math/DESIGN_P7c.md` (+ Ek 1, sonuçlardan SONRA) · **Ham sonuçlar:** `results/v5_2/p7_math/p7c_*_s{0,1,2}.json`
· **Tablo:** `SUMMARY_P7c.md` (`summarize_p7c.py`, elle kopya yok) · **Donanım:** CPU, koşu başına ~1–2 dk · **Durum:** ön kayıtlı karar
**FAIL** (G7c-1..4 FAIL; ikincil H-dim FAIL). **Ek 1 (ikincil, sonuçlardan SONRA): PASS** — birim önseli HNN'e eklenince parametre OOD hatası sarkaçta 1,21 → **0,00575** (~210×), Kepler'de 1,10 → **0,123** (~9×); enerji sürüklenmesi de düşük.

## 1. Ne ölçüldü
Sarkaç (κ), Kepler (μ), katı cisim (a) — parametre modele girdi. Rejimler: `iid`, `ood_ic` (dönen sarkaç / e ∈ [0,40, 0,65] / ‖L‖ × 1,8),
`ood_par` (eğitim dışı parametre). 2.000 adım, n=128/rejim, test başlangıçları tüm kollarda aynı. Kollar ~4.750–4.870 parametre:
`geo` (V5-E önselleri), `geo_dim` (+ birim analizi), `plain` (geometrisiz simplektik; katı cisimde Cayley'siz aynı adım), `hnn`, `mlp`.

## 2. Ana sonuçlar (3 tohum ortalaması; ayrıntı ve std `SUMMARY_P7c.md`)
| sistem | rejim | ölçüt | `geo` | `geo_dim` | `plain` | `hnn` | `mlp` |
|---|---|---|---|---|---|---|---|
| sarkaç | iid | err@100 | 8,4e-4 | 1,2e-3 | 1,6e-3 | **6,6e-4** | 3,1e-3 |
| sarkaç | ood_ic | dE@2000 | 32,8 | 13,0 | **1,18** | 41,7 | 33,6 |
| sarkaç | ood_par | err@100 | 0,93 | **0,0047** | 1,18 | 1,21 | 0,90 |
| Kepler | iid | blow@2000 (%) | **43,0** | 15,1 | 0 | 0 | 0 |
| Kepler | ood_ic | dE@2000 | 1,0e4 (patlama %98) | 268 (%33) | 60,9 | **2,44** | 122 |
| Kepler | ood_par | err@100 | 0,77 | **0,23** | 1,03 | 1,10 | 7,53 |
| katı | ood_ic | dE@2000 | 0,141 | — | 0,141 | **0,020** | 47,1 |
| katı | ood_ic | ‖L‖ sürüklenmesi @2000 | **≤ 1e-6** | — | 1,1e-3 | ≤ 1e-6 | 4,64 |
| katı | ood_par | err@100 | 0,078 | — | 0,078 | **0,043** | 0,285 |

Oracle'ın kendi enerji tabanı ≤ 2e-5. Oran kuralı: 10⁻⁶ altındaki değerlerden oran çıkarılmadı.

## 3. Kapılar
* G7c-1 kararlılık: `geo` en kötü blow@2000 = %98,4 (Kepler ood_ic) → **FAIL**.
* G7c-2 korunum (dE@2000, ood_ic): 0/3 → **FAIL** (sarkaçta `plain`, Kepler ve katı cisimde `hnn` daha iyi).
* G7c-3 tahmin (err@100, ood_ic): 1/3 (yalnız sarkaç) → **FAIL**.
* G7c-4 parametre OOD (err@100, ood_par): 1/3 (yalnız Kepler) → **FAIL**.
* İkincil H-dim: Kepler ✓; sarkaç ✗ (ood_par 0,0047 > 2 × iid 0,0024) → **FAIL** (ön kayıt ölçütüyle).

## 4. Bulgular (dürüst okuma)
1. **V5-E'nin tek tohumlu Kepler üstünlüğü tekrarlanmadı.** μ parametresi girdi olunca öğrenilen radyal kuvvet eğitim aralığının
   kenarında (μ = 0,8) ~%9 zayıf kalıyor; yörünge genişleyip eğitilmemiş r bölgesine çıkıyor ve kuvvet dışdeğerlemesiyle kaçıyor
   (tanı: duman koşusu, DESIGN notu). Merkezi kuvvet yapısı Lz'yi patlamayan rollout'larda tam koruyor (ood_par dM 1,6e-6), ama
   kararlılık sağlamıyor. Eşit bütçeli HNN üç rejimde de kararlı ve enerjide en iyi.
2. **Katı cisim:** Cayley, ‖L‖'yi makine hassasiyetinde koruyor (Cayley'siz ablasyon 1e-3); fakat aynı başlatma ve aynı veriyle yörünge
   hatası ve enerji birebir aynı. Bu ayarda (dt = 0,1) hata öğrenilmiş ω'dan geliyor, integratörden değil.
3. **Birim (boyut) analizi önseli parametre dışı genellemede en güçlü etki:** sarkaçta ood_par err@100 0,0047 (en iyi kontrol `mlp`
   0,90 → ~190×), Kepler'de 0,23 (en iyi kontrol `plain` 1,03 → 4,5×). Bu önsel λ'nın fiziksel birimini bilir; yasa keşfi değil, simetri
   (ölçek dönüşümü) bilgisidir. Katı cisimde a boyutsuz olduğundan uygulanamaz.
4. **Hız:** HNN adım başına ~3× yavaş (RK4 + otomatik türev); `geo` ~5 µs/adım/yörünge (CPU, 2 iş parçacığı).

## 5. Sınırlar
Tamamen sentetik (float64 oracle); **gerçek veri NOT RUN** (çevrim dışı ortamda ölçüm verisi yok). Geometrik ve birim önselleri yasa
keşfi değildir. Tek eğitim reçetesi (8 adımlık rollout, 1.200 adım); kontroller için ayrıca ayar yapılmadı (tüm kollar aynı reçete).
Kepler `geo` patlamaları, tasarımdaki özellik seçiminden ([1/r, 1/r², r]; sınırsız r girdisi) kaynaklanıyor olabilir — bu bir
iyileştirme hipotezidir, test edilmedi.

## 6. Kısa Türkçe özet (§15)
**Ölçülen:** 3 sistem × 3 rejim × 5 kol × 3 tohum, 2.000 adım. **Başarısız:** ön kayıtlı dört kapı; V5-E'nin Kepler sonucu parametreli
kurulumda tekrarlanmadı. **Olumlu:** birim önseli parametre OOD'de 4,5–190×; Cayley Casimir'i tam koruyor; HNN genel olarak en sağlam.
**Ek 1 tamamlandı (PASS, §7).** **Kaynak:** CPU ~51 koşu × 1–2 dk; GPU yok.

## 7. Ek 1 sonucu — birim önseli mimariden bağımsız (ikincil; ana kararı DEĞİŞTİRMEZ)

| sistem | kol | ood_par err@100 | ood_par dE@2000 | iid err@100 |
|---|---|---|---|---|
| sarkaç | `hnn` | 1,21 ± 0,012 | 0,0657 | — |
| sarkaç | `hnn_dim` | **0,00575 ± 0,0014** | **0,00238** | 0,00102 |
| Kepler | `hnn` | 1,10 ± 0,22 | 0,242 | — |
| Kepler | `hnn_dim` | **0,123 ± 0,038** | **0,0708** | 0,0645 |

Kapı (her iki sistemde ood_par err@100 < `hnn`/2 ve dE@2000 ≤ `hnn`): **PASS**. Okuma: boyutsuzlaştırma (sarkaç p̃ = p/√κ, dt̃ = dt·√κ;
Kepler (q, p)/μ^(1/3)) parametre dışdeğerlemesini **simetri ile değiştirir** — öğrenilen H_θ λ'yı hiç görmez; kazanç hem simplektik
SympNet (`geo_dim`) hem HNN gövdesinde ortaya çıkıyor. Bu bir **önsel**dir (boyut analizi elle verildi), fizik yasası keşfi DEĞİLDİR.
Kepler `hnn_dim` ood_ic'de yine zayıf (err@100 2,48; ana tablodaki kaçış sorunu sürer); sarkaç ood_ic (ayrık çizgisi dışı enerji) her
kolda başarısız. Ham: `results/v5_2/p7_math/p7c_*_hnn_dim_s*.json`; tablo `SUMMARY_P7c.md`.
