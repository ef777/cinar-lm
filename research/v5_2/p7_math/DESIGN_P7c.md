# ÇINAR V5.2 — P7c: fizik — yeni başlangıç koşulları VE yeni fizik parametreleri, eşit bütçe, 3 tohum — ÖN KAYIT

_Yazıldı: 2026-12-26 ~13:45, herhangi bir P7c ana koşusundan ÖNCE. Yapılanlar: oracle doğrulaması (λ=1'de V5-E oracle'larıyla birebir,
maks. fark 0), bütçe eşleme, 300 adımlık duman koşuları (tohum 99, geçici dizine; sayılar seçim için kullanılmadı) ve bir hata ayıklama:
Kepler `geo` (V5-E yapısı) kısa eğitimde bazı iid yörüngelerde **kaçış** gösterdi (öğrenilen kuvvet μ=0,8 kenarında %9 zayıf → yörünge
eğitim r-aralığının dışına çıkıyor → kuvvet dışdeğerlemesi). Bu bir hata değil, öğrenilmiş yasa davranışıdır; tasarım değiştirilmedi._

## 1. Soru ve V5-E'den farkı
V5-E (tek tohum, parametresiz, HNN yok, katı cisimde simplektik ablasyon NOT RUN) geometrik önselli integratörlerin uzun ufukta korunumu
iyileştirdiğini gösterdi. Ajan belgesi P7: sarkaç, Kepler, katı cisim; **yeni başlangıç koşulları ve parametreler**; SympNet, HNN, MLP
eşit bütçe; enerji/momentum sürüklenmesi, yörünge hatası, uzun zaman kararlılığı; sıfıra yuvarlanan değerden sonsuz oran çıkarmamak;
geometrik önsel ≠ yasa keşfi; gerçek ve sentetik veri ayrı.

## 2. Sistemler, parametreler, rejimler (`p7c_physics.py`)
| sistem | dinamik | parametre λ (modele girdi) | eğitim λ | ood_par λ | ood_ic |
|---|---|---|---|---|---|
| sarkaç | H = p²/2 − κ cos q | κ (T⁻²) | [0,5, 1,5] | [2,0, 3,0] | dönen, yüksek enerji (V5-E OOD) |
| Kepler | H = ‖p‖²/2 − μ/‖q‖ | μ (L³T⁻²) | [0,8, 1,2] | [1,6, 2,0] | e ∈ [0,40, 0,65] (eğitim e ≤ 0,25) |
| katı cisim | L̇ = L × I⁻¹L, I = (1, a, 3) | a (boyutsuz) | [1,5, 2,5] | [1,1, 1,4] ∪ [2,6, 2,9] | ‖L‖ ölçeği 1,8× |

`iid` = eğitim dağılımı (yeni tohumlar). Eğitim: 2.048 yörünge × 8 adım (float64 oracle), 1.200 adım, B=128, AdamW 3e-3 kosinüs,
8 adımlık rollout MSE — tüm kollar AYNI. Doğrulama (iid, n=64, 100 adım) yalnız günlük; seçim YOK. Test: n=128/rejim, **2.000 adım**,
tohumlar 7.920.000+ (model tohumlarından bağımsız, tüm kollar için aynı başlangıçlar).

## 3. Kollar (eşit bütçe: ~4.750–4.870 parametre, gizli boyut otomatik eşlenir)
* `geo` — V5-E yapısal önselleri + λ girdisi: sarkaçta S¹ Fourier özellikli kuvvet + simplektik Verlet; Kepler'de merkezi kuvvet
  (ΔLz = 0 yapısal) + simplektik; katı cisimde SO(3) Cayley Lie-Poisson (‖L‖ yapısal olarak sabit).
* `geo_dim` (sarkaç, Kepler) — `geo` + **birim (boyut) analizi önseli**: λ'nın fiziksel birimi bilinir; durum/zaman λ ile
  boyutsuzlaştırılır (sarkaç p̃ = p/√κ, dt̃ = dt·√κ; Kepler q̃, p̃ = (q, p)/μ^(1/3)), ağ λ'yı GÖRMEZ. Katı cisimde a boyutsuz →
  bu önsel tanımsız (kol yok).
* `plain` — simplektik ama geometrisiz (V5-E PlainSympNet + λ); katı cisimde aynı orta-nokta Lie-Poisson adımı **Cayley'siz**
  (açık Euler; V5-E'de NOT RUN olan ablasyon).
* `hnn` — Hamiltonian NN H_θ(z, λ) (katı cisimde Lie-Poisson L × ∇H), tek RK4 adımı.
* `mlp` — artık MLP z + dt·f(z, λ).

## 4. Ölçütler (`evaluate`)
`err@H` = ilk H adımda zaman-ortalamalı durum hatası (sarkaçta (sin q, cos q, p), diğerlerinde ham durum; kare toplam) · `dE@H` =
zaman-ortalamalı |E_t − E_0| (GERÇEK λ ile) · `dM@H` = Kepler Lz / katı cisim ‖L‖ sürüklenmesi · `blow@H` = sonlu olmayan veya |z| > 10³
rollout yüzdesi · H ∈ {100, 500, 2000} · medyanlar ve oracle'ın kendi taban sürüklenmesi de kaydedilir · hız (µs/adım/yörünge).
**Oran kuralı:** üstünlük oranı yalnız iki değer de taban 10⁻⁶'nın üstündeyse verilir; aksi "≤ taban".

## 5. Ön kayıtlı kapılar (TEST, 3 tohum ortalaması; kontroller = {plain, hnn, mlp})
* **G7c-1 kararlılık:** `geo` blow@2000 = 0 (3 sistem × 3 rejim × 3 tohum).
* **G7c-2 korunum:** `geo` dE@2000 (ood_ic) < en iyi kontrol — ≥ 2/3 sistemde.
* **G7c-3 tahmin:** `geo` err@100 (ood_ic) < en iyi kontrol — ≥ 2/3 sistemde.
* **G7c-4 parametre OOD:** `geo` err@100 (ood_par) < en iyi kontrol — ≥ 2/3 sistemde.
* Karar: dördü → PASS; G7c-1 + (2, 3, 4'ten en az biri) → PARTIAL; aksi FAIL.
* **İkincil H-dim:** `geo_dim` ood_par err@100 ≤ 2 × kendi iid err@100 **ve** < `geo` ood_par err@100 — sarkaç VE Kepler'de.
  Öngörü (önceden yazılı): tutar; katı cisimde önsel tanımsız olduğundan parametre OOD'si öğrenilmiş dışdeğerlemeye kalır.

## 6. Sınırlar (önceden)
* Tamamen sentetik (float64 oracle). **Gerçek veri: NOT RUN** (çevrim dışı ortamda gerçek ölçüm verisi yok; gerçek gezegen
  parametreleriyle simülasyon da sentetiktir). Geometrik ve birim önselleri **yasa keşfi değildir**: hangi yapının (periyodiklik,
  merkezi kuvvet, Casimir, parametrenin birimi) verildiği açıkça yazılır; öğrenilen yalnız kuvvet/potansiyel/açısal hız fonksiyonlarıdır.
* `geo_dim` λ'nın tek boyutlu parametre olduğunu ve birimini bilir — bu güçlü bir önseldir; ayrı kol olarak raporlanır, ana kapılar `geo` ile.
* Kepler'de faz kayması err@H'yi doyurur (yörünge şekli korunsa bile); bu yüzden dE ve dM birlikte okunur.

## Ek 1 — birim önseli mimariden bağımsız mı? (2026-12-26 ~13:55; P7c TEST sonuçları GÖRÜLDÜKTEN SONRA; ana karar değişmez)
Gözlem (SUMMARY_P7c.md): ana karar FAIL (Kepler `geo` kaçış/patlama, korunumda HNN önde); `geo_dim` parametre OOD'de açık ara en iyi
(sarkaç err@100 0,0047 vs en iyi kontrol 0,90; Kepler 0,23 vs 1,03) ama H-dim sarkaçta "≤ 2 × iid" ölçütünü kaçırdı (0,0047 > 0,0024).
* Kol `hnn_dim` (sarkaç, Kepler; 3 tohum): HNN + aynı boyutsuzlaştırma (sarkaç p̃ = p/√κ, dt̃ = dt·√κ; Kepler (q, p)/μ^(1/3)); H_θ λ görmez.
* İkincil kapı (Ek 1): `hnn_dim` ood_par err@100 < `hnn` ood_par err@100 / 2 **ve** ood_par dE@2000 ≤ `hnn` ood_par dE@2000 — her iki
  sistemde. (Öngörü: tutar — önsel parametre dışdeğerlemesini simetriyle değiştirir.)
