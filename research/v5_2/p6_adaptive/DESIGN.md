# ÇINAR V5.2 — P6: uyarlamalı planlama, kendi hesabını denetleme ve hata düzeltme — ÖN KAYIT

_Yazıldı: 2026-12-26 (dosya oluşturma zamanı geçerlidir), ana koşulardan ÖNCE. Yalnız duman koşuları (`_smoke`, ≤250 adım,
n ≤ 32) yapıldı; sayıları kullanılmadı. Değişiklikler tarihli "Ek" olur._

## 1. Ajan belgesi P6 ile ilişki
"V5-C graph reachability/parity sonuçlarını koru; tam shortest path ile parity görevini ayır… K0/1/2/4/8/16/32/64 eğrileri; aşırı
düşünme, yanlış erken durma, tohum başarısızlığı… Model kendi işlem çıktısını kontrol etmeyi ve gerektiğinde yeniden hesaplamayı
öğrensin… Hata enjeksiyonu ile düzeltme oranı ve doğru cevabı bozma oranı… Hedef: eşit bütçeli sabit kontrolü ≥10 puan geçmek,
doğru cevap bozma ≤2%." V5-C kodu ve sonuçları DEĞİŞTİRİLMEZ (adım hücresi içe aktarılır).

## 2. Görev (V5-C paritesinden AYRI): TAM en kısa yol mesafesi
Çizgeler V5-C katmanlı omurga yöntemiyle (kısa yol yaratmayan kirişler). Eğitim: N 6–10, mesafe 0–4 veya erişilemez (1/6).
Değerlendirme rejimleri: `iid` (eğitimle aynı dağılım), `ood_d6_10` (N 12–18), `ood_d12_16` (N 18–24), `ood_d18_24` (N 26–32),
`mix_1_16` (N 18–24, mesafe 1–16 düzgün + %10 erişilemez; örnek başına gereken adım çok değişken). Tohumlar: eğitim 7.1M+,
doğrulama 7.2M+, test 7.3M+ (rejim başına ayrık RNG). Cevap = tam mesafe (ya da erişilemez); tam eşleşme doğruluğu.
Örtüşme: `iid` testinin örneklenmiş eğitimle ~%6'sı aynı çizge (küçük çizgeler); OOD rejimlerinde N aralığı ayrık.

## 3. Modeller (aynı adım hücresi; d = 64)
* **`reach` (ana):** düğüm başına "ulaşıldı" başı. Cevap = dst bayrağının 0,5'i İLK geçtiği adım (yapısal önsel: çıktı = yineleme
  sayacı; açıkça belgelenir). Eğitim: rastgele derinlik k ~ U[1,12], her adımda r_i(t) = 1[dist_i ≤ t] BCE (ara gözetim).
  Kendini düzeltme eğitimi: örneklerin %25'inde rastgele bir adımda geçici hata (düğüm durumlarının %30'u kendi aralarında
  karıştırılır), sonraki adımlar doğru etiketlerle gözetilir. Öğrenilen doğrulayıcı v: son durum + modelin KENDİ yörünge istatistikleri
  (1→0 bayrak geçişleri, dst bayrak değişimleri) → "cevabım doğru mu?" (etiket yalnız eğitimde; bitmiş yörüngelerde).
* **`class` (kontrol):** aynı hücre + V5-C tarzı dst sınıf başı (0..16 + erişilemez), sabit-nokta durması.

## 4. Çıkarım (oracle YOK)
* **Uyarlamalı:** ulaşılmış-düğüm kümesi 2 ardışık adım değişmeyince dur (≤ 64 adım). `class`: argmax 2 adım sabit.
* **Eşit-bütçe sabit kontrol:** AYNI `reach` modeli, sabit k̄ adım; k̄ = o rejimde uyarlamalı modun DOĞRULAMA ortalama adımı (testten değil).
* **Doğrula + yeniden hesapla:** durduktan sonra v < 0,5 ise girdiden baştan yeniden hesapla (uyarlamalı); yeni cevabı al.
* **Hata enjeksiyonu (yalnız değerlendirme):** ulaşılabilir ve mesafe ≥ 2 örneklerde t_inj = mesafe // 2 adımında geçici hata (%30
  düğüm karıştırma). Ölçülür: devam (yalnız iyileşme), doğrula+yeniden hesap, tespit oranı, ek adım.

## 5. Ön kayıtlı kapılar (3 tohum ortalaması, test, n = 512 / rejim)
* **G6-1** `mix_1_16`: `reach` uyarlamalı − eşit-bütçe sabit k̄ ≥ 10 puan.
* **G6-2** Hata enjeksiyonu (`mix_1_16` ve `ood_d6_10`): doğrula+yeniden hesap doğruluğu ≥ 0,9 × aynı örneklerin temiz doğruluğu;
  temiz veride doğrulama sonrası bozma oranı ≤ %2.
* **G6-3** (raporlanır) tam mesafe OOD: `ood_d6_10`, `ood_d12_16`, `ood_d18_24` uyarlamalı doğruluk; `class` kontrolü; k-eğrileri;
  aşırı düşünme (k=64 − uyarlamalı); yanlış erken durma; tohum başarısızlığı (tek tohumda < ortalama − 20).
* Karar: G6-1 + G6-2 → PASS; biri → PARTIAL; hiçbiri → FAIL.

## 6. Önceden bilinen sınırlar
* Yeniden hesap girdiden baştan ve deterministiktir: GEÇİCİ hatalarda temiz cevabı bozamaz (bozma oranı yapı gereği ~0) — asıl
  maliyet yanlış alarm × ek adımdır ve raporlanır. Kalıcı hatalar kapsam dışı.
* "Ulaşıldı" başı + ilk-geçiş sayacı yapısal bir okuma önselidir; mesafe sınıf başı yerine yineleme sayısından okunur (`class`
  kontrolü bu önselin etkisini gösterir). Bağımlı/bağımsız alt görev planlaması ve paralel yürütme bu fazda ÇALIŞTIRILMADI.
* CPU (A770 başka işte); 3 tohum; tahmini ~30 dk/koşu.

## Ek 1 (2026-12-26 ~11:15, test sonuçları görüldükten SONRA; iterasyon 2 olarak etiketlenir)
**Ön kayıtlı sonuç (iterasyon 1) değişmez:** G6-1 PASS (+28,5), G6-2 FAIL (doğrula+yeniden 73,9 / 77,5 < 90), karar PARTIAL.
**Teşhis (doğrulama, tohum 0):** enjeksiyon hatalarının %72–82'si "çok küçük" cevap (dst bayrağı erken yanıyor; ilk-geçiş okuması geri
alınamaz). Doğrulayıcı ayırt ediyor ama kalibrasyonsuz: yanlışlarda ort. p(doğru) 0,65–0,77, doğrularda 0,96; sabit eşik 0,5 ile
tespit %12–22.
**İterasyon 2 (yeniden eğitim YOK):** yeniden hesap eşiği τ YALNIZ DOĞRULAMADAN seçilir: τ ∈ {0,5, 0,6, 0,7, 0,8, 0,85, 0,9, 0,95,
0,97, 0,99}; kural: temiz doğrulamada ortalama yanlış alarm ≤ %5 (hesap bütçesi) koşuluyla 5 rejimin enjeksiyon doğrula+yeniden
ortalamasını en çoklayan τ (eşitlikte küçük τ). Tohum başına ayrı τ. Test aynı enjeksiyon protokolüyle bir kez ölçülür.
G6-2 aynı eşiklerle "iterasyon 2" olarak değerlendirilir (≥ 0,9 × temiz, bozma ≤ %2) ve ek adım maliyeti raporlanır.
Not: geçici hatada yeniden hesap girdiden temiz koşar → bozma yapı gereği ~0; asıl ödünleşim yanlış alarm × ek adım.

## Ek 2 (2026-12-26 ~11:20) — iterasyon 3 (REPORT §6 hipotezi; sonuçlardan ÖNCE yazıldı)
Hipotez: doğrulayıcı başarısızlığı eğitimdeki sınıf dengesizliğinden. Değişiklik yalnız iki ayar: `--ver_bal 1` (doğrulayıcı BCE'sinde
yığın içi sınıf dengeleme, yanlış sınıf ağırlığı n_doğru/n_yanlış, ≤ 20) ve `--p_inj 0.5`; etiket `_it3`, tohum 0/1/2, diğer her şey
aynı. Değerlendirme: aynı test (τ=0,5) + Ek 1 kuralıyla doğrulamadan τ (`eval_tau.py _it3`). G6-1/G6-2 aynı eşiklerle "iterasyon 3".
§15 gereği bu, öz-denetim için üçüncü ve son ayar; başarısızsa çizgi raporlanıp kapatılır.
