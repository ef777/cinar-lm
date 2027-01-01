# ÇINAR V6 — Sıfırdan Ön-Eğitim (Colab A100, 8 saat) · ÖN KAYIT

> Bu belge eğitimden **önce** yazıldı (2026-12-26). Kapılar ve ölçüm protokolü sonuçlara bakılarak değiştirilmez;
> değişiklik gerekirse "ön kayıt dışı" diye ayrıca işaretlenir.
>
> **Ek 1 (2026-12-27, eğitimden ÖNCE, kullanıcı onayıyla — "ekle"):** V3.2'nin durum takibi gücünü V6'da korumak için
> veriye %1 sentetik V3.2 muhakeme verisi (§3.1) ve ölçmek için K6 kapısı (§6) eklendi. Gerekçe: V3.2-152M'de 5 nesne
> 4 hamle %95,8 iken V4 ince ayarında %58,3'e düştü, V5-161M'de %79,2'de kaldı; V6 sıfırdan eğitildiği için V3.2 tarifiyle
> geri kazanmak mümkün. Hiçbir V6 sonucu görülmeden yazıldı.

## 0. Onay ve bütçe
- Kullanıcı onayı (2026-12-26): "200 krediyle a100 gpuda egitelim", "güvenlik olarak 8 saat yap".
- A100 ≈ 22 kredi/saat (kullanıcının gözlemi) → 200 kredi ≈ 9,1 sa. **A100 oturum(lar)ının toplamı ≤ 8 sa**
  (`--budget_total_h 8`, `butce.json`; kopma sonrası devam bütçeyi aşamaz). Veri hazırlama CPU çalışma zamanında yapılır.
- Veri yerel PC'ye indirilmez; tamamı Colab'da indirilip işlenir (kullanıcı isteği).

## 1. Soru
Aynı ÇINAR mimarisi (161M ayarı), **~30–50× daha fazla ve daha çeşitli veriyle, sıfırdan ve 4× uzun bağlamla (T=1024)**
eğitilirse: (a) Türkçe dil kalitesi ne kadar artar, (b) uzun metinde sabit boyutlu belleğin doyması (P9 bulgusu) azalır mı,
(c) V5.2 işlemci köprüsü daha güçlü gövdede de çalışır mı?

Neden 500M değil: 8 sa A100'de tahmini etkin hız 50–100 TFLOP/s → 1,4–2,9e18 FLOP. Chinchilla dengesi bu bütçede
~110–220M parametre ve ~2–3 milyar token verir; 500M ancak ~0,5–1 milyar token görür (yetersiz eğitilir). Ayrıca aynı
boyut, mevcut 161M ile **temiz bir kıyas** sağlar (tek değişken: veri + bağlam + sıfırdan eğitim).

## 2. Model (sabit)
`CinarV5LM` — 161M ile birebir aynı ayarlar: d=832, n=12, h=13, hg=8, SWA W=64, HP-SO(6) katman [2,4], seyrek delta hipokamp,
monoid/yuva/yığın, V5 exec (köşegen), uyarlamalı düşünme (k=2); V5-B yönlendirici KAPALI. Değişen tek ayar `T_max=1024`.
Toplam 161,3M parametre (gömme 53,3M, çıkışla bağlı).

## 3. Veri (sabit kurallar; `research/v6/data_v6.py`)
| Kaynak | Oran | Lisans |
|---|---|---|
| FineWeb2-HQ `tur_Latn` (epfml) | %87 | ODC-By 1.0 + Common Crawl şartları |
| Türkçe Vikipedi 20231101 | %6 | CC BY-SA 3.0 / GFDL |
| FineWeb-Edu `sample/10BT` (İngilizce) | %4 | ODC-By 1.0 |
| FineMath `finemath-4plus` (İngilizce) | %3 | ODC-By 1.0 |
| **Sentetik V3.2 muhakeme** (Ek 1, §3.1) | **%1** | ÇINAR projesi (üreteç) |

(FineWeb2-HQ payı %87 → %86 oldu; diğerleri aynı.)

- Hedef 3,0 milyar token (eğitim bunun bir kısmını görebilir; pencereler tüm parçalardan rastgele örneklendiği için
  karışım oranı durma noktasından bağımsızdır).
- Filtreler: <200 karakter at; tam metin tekrarı (blake2b-64) at; **13-gram kirlilik**: `temiz_tr_val` ve V6 doğrulama
  belgelerine karşı, belgenin ≥20 isabeti veya 13-gramlarının ≥%5'i eşleşirse at. Görev üreteçlerimizin (P-fazları)
  hiçbir çıktısı ön-eğitime girmez.
- V6 doğrulama: FineWeb2-HQ `tur_Latn` **son dosyası** (eğitimde hiç kullanılmaz), ilk 5M token.
- Tokenizer: EKİN `a8b.ekt` (V=64.000), belge başına 0 belirteci (temiz_tr_* ile aynı).

### 3.1 Sentetik V3.2 muhakeme verisi (Ek 1)
- Üreteç: V3.2'nin eğitildiği `cinar_150m_akil_v2.v2_muhakeme_cifti` **değiştirilmeden** (aynı oranlar: %24 üç bardak 1–16
  hamle, %22 beş bardak 1–12 hamle, %18 yazmaç/kod, %14 sıralama, %11 kıyas, %11 aritmetik). Tohum 606000 (V3.2 eğitim
  910000+ ve sınav 3001/5001/7001 tohumlarından ayrı).
- Biçim: `[0][SORU] soru [CEVAP] cevap [SON]` — V3.2 sınavının puanladığı biçimle aynı (sınav `[SORU] … [CEVAP] ön-ek`
  bağlamında adayları log-olasılıkla puanlar).
- **Sınav soruları çıkarılır:** V3.2 gerileme sınavının (3 nesne, 5 nesne, yazmaç) tam soru metinleri sınavın kendi kodu
  çalıştırılarak toplanır (221 benzersiz soru) ve üretilen soru bunlardan biriyle birebir aynıysa atılır (~%9'u). Not: küçük
  hamle sayılarında olası dizilim uzayı küçük olduğundan (ör. 5 bardak 4 hamle = 256 dizi) bu kural V6'yı V3.2'den **daha
  zor** bir koşula sokar — V3.2 bu soruları eğitimde görmüş olabilir, V6 birebir aynısını görmez. Yazmaç sınavı eğitim
  üretecinden farklı bir şablon kullanır.
- 13-gram kirlilik filtresi bu kaynağa uygulanmaz (sentetik; Vikipedi/V6 doğrulama metniyle ilgisiz).
- Bu, §7'deki "görev verisinin ön-eğitime karıştırılması" yasağının **tek ve açık istisnasıdır**: yalnız V3.2 muhakeme
  üreteci. P-fazlarının (P3, P8b `nl_vars`, V5.2a program dili vb.) hiçbir üreteci girmez; K5 değerlendirmesi temiz kalır.

## 4. Eğitim (sabit)
T=1024, ~262K token/adım, bf16, Muon (2B gizli matrisler, lr 0,02) + AdamW (gömme/norm lr 1,2e-3, wd 0,01;
Lie/kapı lr 2e-3, wd 0), β=(0,9; 0,95), kırpma 1,0, ısınma 300 adım, WSD: son %18 zamanda lr ×0,1'e doğrusal düşüş.
NaN → son kayda dön, lr ×0,5 (olay olarak kaydedilir). Tek tohum (0).

## 5. Ölçüm protokolü
- `temiz_kanonik`: `val_bpb_olc` ile birebir (B=8, T=256, 24 parti). 161M: **1,6034**.
- `temiz_tam256`, `temiz_tam1024`: temiz_tr_val'in tamamı.
- `v6_val256`, `v6_val1024`: V6 doğrulama (ilk 2M token). 161M'nin T_max=512 olduğu için kıyas **T=256** ile yapılır
  (161M bu ölçümü yerelde, aynı kodla alır).
- V3.2 gerileme sınavı (K6): eğitim sonunda, son ağırlık kaydedildikten sonra, aynı süreçte (`--tok` verilince;
  `reserve_min` 20 → 30 dk).
- Uzun bağlam: P9 kesin akış motoru (`research/v5_2/p9_stream/exact_stream.py`) ile 4K–16K konum aralığında BPB,
  aynı metinde parça-sıfırlamalı motorla karşılaştırılır (yerelde A770).

## 6. Kapılar
| Kapı | Ölçüt | Gerekçe |
|---|---|---|
| **K1 (ana)** | `temiz_kanonik` ≤ **1,570** | 161M kendi alanında (Vikipedi) 1,6034; V6 bu alanı kirlilik filtresinden sonra yalnız %6 görüyor |
| K2 | `v6_val256`: V6 ≤ 161M − 0,10 | Genel Türkçe web metninde kazanç |
| K3 | Kesin akış, 4K–16K konum BPB ≤ parça-sıfırlamalı motor | P9'da 161M bunu geçemedi (1,501 > 1,491); T=1024 eğitimin belleği doyumdan kurtarıp kurtarmadığı |
| K4 | 1K→65K akışta tepe VRAM farkı ≤ 1 MB | Sabit bellek iddiasının korunması |
| **K6 (V3.2 korunumu, Ek 1)** | V3.2 gerileme sınavı (`v32_suite` = `run_v32_regression_check` ile aynı hesap), sonda: **5 nesne 4 hamle ≥ %95,8** (V3.2-152M) **ve** 3 nesne 16 hamle ≥ %30,0 (V5-161M) **ve** yazmaç ≥ %40,0 (V3.2-152M) | V6'nın V3.2'nin durum takibi gücünü taşıdığını ölçmek; soru sayıları küçük (24 / 30 / 20 → bir soru = %4,2 / %3,3 / %5) |
| K5 (V6-B, sonra) | P8b Ek 2 reçetesi donmuş V6 gövdesinde, 3 tohum, `nl_vars` test OOD ≥ 161M Ek 2 3-tohum ortalaması | İşlemci köprüsünün daha güçlü gövdeye taşınması |

Karar: K1 tutarsa V6 "dil kalitesi PASS"; K3 ayrıca raporlanır; K6 ayrı bir karar olarak raporlanır ("V3.2 korunumu
PASS/FAIL"). Ek olarak (kapı değil) 5 nesne 8 hamle ve parite oranları, serbest üretim doğruluğu raporlanır. Ön-eğitim tek tohumdur (bütçe) — bu bir sınırlamadır ve
raporda açıkça yazılır. K5 yerelde 3 tohumla koşulur.

## 7. Yapılmayacaklar
- 8 sa'yi aşan A100 kullanımı; kullanıcı onayı olmadan ek kredi.
- Test kümelerine bakarak ayar değişikliği; görev verisinin ön-eğitime karıştırılması (tek istisna §3.1: V3.2 muhakeme
  üreteci, sınav soruları birebir çıkarılarak).
- Başarısız/yarım koşuların silinmesi (Drive'daki `train_log.txt`, `butce.json`, `v6_result.json` saklanır).

## Ek 2 — uygulama düzeltmeleri (2026-12-30, eğitimden ÖNCE; model, veri, kurallar ve kapılar DEĞİŞMEDİ)
- **Çalışma zamanını kapatma:** `runtime.unassign()` eğitim betiğinin içinden (`!python` alt süreci) çağrılıyordu; Colab bu
  çağrıyı yalnız defter çekirdeğinden güvenilir işler. Çağrı defterdeki eğitim hücresinin sonuna taşındı (eğitim bitince
  ya da hata verince çalışır). Amaç: A100'ün boşta kredi yakmaması.
- **Bütçe kaydı:** `butce.json` 20 dakikalık ara kayıtlar yerine dakikada bir yazılıyor; kopmada hesaba geçmeyen süre
  ~20 dk'dan ~1 dk'ya iner, böylece toplam A100 kullanımı 8 saat sınırının altında kalır.
- **Hız ölçümü (A770, sentetik token, veri indirilmedi):** S161, T=1024: mikro-parti 2 ile 0,92 s/adım (optimizer dahil) =
  ~2.200 token/s; mikro 1 → 2'de ileri+geri süresi 0,67 → 0,75 s (neredeyse sabit). Bir adımda ~82.000 aten çağrısı var:
  model hesapla değil işlem başlatma yüküyle sınırlı. A100'de büyük mikro-partiyle kaba tahmin ~30–65 bin token/s →
  8 saatte **~0,9–1,7 milyar token** (hedeflenen 3 milyar verinin bir kısmı; §3 zaten 'eğitim bunun bir kısmını görebilir'
  diyor). Gerçek hız eğitim günlüğünde (`tok/s`, `MFU`) ilk dakikalarda görülür; kapılar değişmez.
- **`--compile` (isteğe bağlı, varsayılan KAPALI):** `torch.compile` ileri geçişi tek grafta kırılmasız yakalıyor (dynamo
  explain: 1 graf, 0 kırılma), ama yerelde (Windows XPU) derleme 30 dk'da bitmedi; Colab'daki derleme süresi
  doğrulanamadığı için ön kayıtlı koşuda kapalı. Açılırsa deneme adımı ya da eğitim sırasında hata olursa kendiliğinden
  eager'a döner.

## Ek 3 — hızlı parçalı delta (2026-12-30, eğitimden ÖNCE; model, veri, kurallar ve kapılar DEĞİŞMEDİ)

- **Ne:** `research/v6/fast_delta.py` — hipokamp/korteks belleğinin `katmanlar.delta_parcali` işleminin **matematiksel
  olarak aynı** ama daha az işlemli uygulaması. Parçadan bağımsız kısım ((I+L)⁻¹ çözümü, QKᵀ maskesi) tüm parçalar için
  toplu hesaplanır; sıralı döngüde parça başına yalnız 3 `baddbmm` kalır (u = U − W Sᵀ; o = (q − QK W) Sᵀ + QK U;
  Sᵀ ← Sᵀ + kᵀ u). Parametre ve kayıt biçimi aynı; `katmanlar.py` ve önceki deneyler değişmedi.
- **Hassasiyet:** hızlı sürüm autocast DIŞINDA tamamen fp32 çalışır (başvuruda matmul'lar autocast altında bf16'ya iner;
  autocast'li `baddbmm` birikmeli durumu da bf16'ya yuvarlayacağı için bu bilinçli seçildi). bf16 eğitim ayarında 3 girdide
  fp32 başvuruya göre sapma iki sürümde de aynı düzeyde: |Δkayıp| başvuru 1,1e-3 / 4,2e-4 / 6,2e-4, hızlı 1,0e-3 / 4,5e-4 /
  7,8e-4; gradyan göreli sapması ikisinde de 0,067–0,068.
- **Eşdeğerlik (ölçüldü):** 161M tam model, T=1024, aynı ağırlık/girdi: kayıp birebir aynı (CPU 11,254817; XPU
  11,233845), logit en büyük farkı 3,9e-6 (CPU) / 8,6e-6 (XPU), gradyan göreli farkı 1,5e-6 / 3,4e-6. Eğitim başında
  cihazda öz-denetim yapılır (ileri+geri, göreli fark ≤ 1e-4); geçmezse başvuru sürümüyle devam edilir ve günlüğe yazılır
  (`fast_delta` sonuç JSON'unda).
- **Kazanç (A770):** bir ileri+geri adımında aten çağrısı 25.154 → 15.656 (−%38), gerçek çekirdek 10.853 → 7.829
  (−%28); bf16 + optimizer dahil adım (mikro 2) 0,91 → 0,74 s (**1,23×**, iki ölçümde aynı); tepe bellek aynı (6,6 GB).
  A100'de gerçek değer günlükteki `tok/s`.
- **Bayrak:** `--fast_delta 1` (varsayılan). Ayrıca mikro-parti yoklaması artık bellek dışı `RuntimeError`'ları da
  yakalayıp daha küçük partiye iner.

## Ek 4 — değerlendirme betiği (2026-12-30, eğitimden ÖNCE; kapılar ve eşikler DEĞİŞMEDİ)

- `research/v6/eval_v6.py`: K1–K4 ve K6'yı §5–6'daki protokolle hesaplar; eşikler betikte sabittir. Girdi: Colab'dan
  `v6_result.json`, `data/v6_val.u16`, son ağırlık. K3 `p9_long.py`, K4 `p9_xpu.py` kodunu yeniden kullanır.
- **Protokol doğrulaması (161M ile, yerelde):** `bpb_windows` kanonik = **1,6034** (`val_bpb_olc` ile aynı; K1 kıyası
  aynı kodla); `temiz_tam256` = **1,5867**. 161M'yi sahte "V6 kaydı" olarak verince betik P9 sayılarını birebir yeniden
  üretti: K3 kesin 1,5007 / eski 1,4908, son-64 adım adım 1,4558 / 1,5408; K4 1K→65K tepe 345,0 → 345,0 MB. Kapı
  mantığına birim testi eklendi (eşik dahil PASS, eşik üstü FAIL, eksik veri = ölçülmedi).
- K2'nin 161M başvurusu `v6_val.u16` gelince aynı betikle ölçülür (T=256, B=16, ilk 2M token; Colab'da V6 bf16, yerelde
  161M fp32 — K1'de iki hassasiyet aynı sonucu verdi).

## Ek 5 — V6-B (K5) zinciri hazırlığı (2026-12-31, V6 eğitiminden ÖNCE; K5 ölçütü DEĞİŞMEDİ)

- **Zincir:** P8b Ek 2, V5.2a+ köprüsünden; o da V5.2a Faz A köprüsünden başlar. Üçü de gövde özniteliklerini okuduğu için
  V6 gövdesinde üçü de yeniden koşulur, 161M'deki komutlarla birebir: V5.2a A (`--steps 2500 --n_a 2`) → V5.2a+
  (sertifikalı `core_v2_sel_s{s}`, yeniden eğitilmez) → P8b Ek 2 (`--symtab 2 --tag _st2`) → nl_vars testi (`--n 512`).
  Kuyruk: `research/v6/run_v6b.sh <V6 ağırlığı> <v6_result.json>` (kaldığı yerden devam, bellek bekçisi, bir yeniden deneme).
- **Gövde seçimi:** `research/v5_2/v52_model.py` gövde yolu/SHA, ağırlık klasörü ve sonuç kökünü ortam değişkeninden alır
  (`CINAR_LM_CKPT`, `CINAR_LM_SHA256`, `CINAR_OUT_W`, `CINAR_RES_ROOT`). Değişkenler yoksa V5.2 yolları birebir aynıdır
  (doğrulandı; V5.2 testleri 97/97). Başka gövde verilip ağırlık/sonuç klasörü 161M'ninkiyle aynı bırakılırsa içe aktarma hata
  verir. Yükleyici V6 kayıt biçimini (`cfg` + bf16 `model`) okur.
- **K5 hesabı:** `eval_v6.py --k5_dir`: V6-B'nin 3 tohumluk nl_vars test OOD ortalaması, 161M'nin ham Ek 2 dosyalarından
  hesaplanan ortalamayla (**84,57**; kontroller randproc 22,0 / işlemcisiz 26,24 / yalnız LM 20,51) karşılaştırılır.
- **Kuru koşu:** 161M, V6 kayıt biçiminde (bf16) sahte gövde olarak verildi; `V6B_SMOKE=1` (aşama başına 3 adım) ile 3 tohum ×
  4 aşama + K5 = 13/13 iş hatasız (233 s); eğitim kayıtlarındaki gövde SHA'sı sahte gövdeninki; ikinci çağrı her işi atladı;
  161M ağırlık ve sonuç klasörlerine hiçbir şey yazılmadı.
- **Hızlı delta V6-B zincirinde KULLANILMAZ (ölçüm, 2027-01-01):** P8b Ek 2 eğitiminde (kısa diziler, donmuş gövde) 30 adım,
  iki tekrar: başvuru delta 98 / 109 s, hızlı delta 116 / 150 s (kayıplar 3 ondalığa kadar aynı). Hızlı sürüm yalnız uzun
  dizide (T=1024, V6 eğitimi) kazandırıyor (Ek 3, 1,23×); kısa dizide toplu üçgen çözümün ek yükü baskın. Zincir başvuru
  sürümüyle koşar (V5.2 ile birebir aynı kod yolu).

## Ek 6 — B2: V6-0'dan devam seçeneği (2027-01-01 ~20:59, TASLAK; eğitimden ÖNCE; B'nin K1–K6'sı DEĞİŞMEDİ)

**Durum:** kullanıcı Colab'da B (sıfırdan) yerine B2'yi seçerse geçerlidir. Seçim ve başlatma kullanıcınındır; bu ek bir
başlatma kararı değildir. B2 koşulursa rapor, hangi bölümün (B/B2) koşulduğunu ve bu ekin o anki halini yazar.

- **Neden:** V6-0 (`research/v6/REPORT_V6_0.md`) 134M token'la K1'in hedefini (1,570) çoktan geçti (temiz_kanonik 1,1775)
  ve doymadı. Aynı 8 saatte sıfırdan başlamak yerine V6-0'dan devam etmek, aynı bütçeyle daha iyi bir gövde verebilir.
  Bu bir **ölçüm sorusudur**, iddia değil: sıfırdan V6 ile kıyas yapılmayacak (ikisini birden koşacak kredi yok).
- **Reçete (V6-0 ile aynı, yalnız veri ve parti farklı):** `--init` V6-0 son ağırlığı (SHA-256 `4eb8c184…bd4fd4a`), katı
  yükleme; `--aux_v5 1`, `--replay_w 0.3` (161M görev karışımı), `--replay_lm` eski Türkçe veri; öğrenme hızları sıfırdan
  reçetenin 0,3 katı (`--lr_muon 0.006 --lr_adam 3.6e-4 --lr_lie 6e-4`), `--warmup 150 --decay_frac 0.2`, `--final_fp32 1`.
  Parti Colab varsayılanı (262.144 token/adım; V6-0'da 65.536). Veri: Bölüm A'nın ~3 milyar token'ı + `--shard_w
  train_code=0.02,train_temiz=0.05` (GitHub Python %2, eski Türkçe %5; V6-0'da %4,3 / %11,6 — 3 milyar içinde aynı payı
  tutmak bu küçük parçaları 3–10 kez tekrarlatırdı). Bölüm A verisi V6-0'ın kullandığı fw2hq dosyalarını da içerir
  (~%11 tekrar); doğrulama kümesi (fw2hq'nun son dosyası) iki koşuda da eğitimde hiç kullanılmaz.
- **Kapılar (devam için; eşikler V6-0 sonuçlarına göre, eğitimden önce):**

| Kapı | Ölçüt | Gerekçe |
|---|---|---|
| **B2-1 (ana)** | `v6_val1024` ≤ **1,100** (V6-0: 1,1350) | Aynı doğrulama kümesinde devamın kazancı |
| B2-2 | `temiz_kanonik` ≤ **1,1775** (V6-0) | Eski ölçütte gerileme olmaması |
| B2-3 | V3.2 sınavı (`final_v32`): 5 nesne k4 mc ≥ 70,83, parite ≥ 91,67, yazmaç mc ≥ 15,0 | V6-0'ın G3 eşikleri; daha fazla gerileme olmaması |
| B2-4 | Yerelde: 1K → 65K kesin akış tepe VRAM farkı ≤ 5 MB | Sabit bellek (G4 ile aynı) |
| B2-5 (sonra, yerelde) | Köprü: `_ws0_s4`'ten sıcak başlangıç, 1.000 adım, 3 veri sırası; nl_vars test OOD ort. ≥ **95,0** | Ek 5 tarifinin yeni gövdede tekrarı |

  İkincil (kapı değil): NL_OOD, k_think, sentetik kod OOD (V6-0: 70,83), gecikme. K1–K6 ayrıca hesaplanıp raporlanır.
- **Kod:** `train_v6.py --shard_w` (varsayılan boş = eski davranış, birim testi `TestShardWeights`), defterde S2 (T4 devam
  duman testi) ve B2 hücreleri; B, S ve A hücreleri değişmedi. C hücresi `ckpt_devam/` varsa onu okur.
- **Yerel sınama (2027-01-01 21:00–21:14, eğitim değil):** S2 hücresi paketten (HEAD d10eece) açılan kodla, gerçek V6-0 ağırlığı
  ve A770 üzerinde taklit edildi (yalnız yollar ve aygıt değişti): 7/7 denetim TAMAM (katı yükleme, tekrar partisi, parça
  payları 0,02 / 0,05, 3 adım, son değerlendirme, V3.2 sınavı, ağırlık dosyası). 3 adım sonra temiz_kanonik 1,1775 (V6-0 ile
  aynı: doğru ağırlık yüklendi), V3.2 5 nesne k4 mc 70,83. B2-1..B2-5 kapıları `eval_v6.py` içinde (`gates_b2`, birim testi),
  devam koşusunun sonuç dosyasında `args.init` doluysa otomatik hesaplanır; B2-5 için `--b2_bridge_dir`.
