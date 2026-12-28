# ÇINAR V5.2b İTERASYON 2 — Sayım kapısı ara gözetimi: RAPOR

**Durum: FAIL** (V5.2b karar kuralı: R1, R2 PASS; R3, R4, R5 FAIL; R6 PASS (sınırda); R7 PASS).
**Hipotez H-it2: desteklenmedi** (I1 FAIL, I2 PASS, I3 PASS).

Ön kayıt: `DESIGN_it2.md` (commit `b6be92d`; Ek 1 `0296da8`, Ek 2 `c48d626`). Hepsi iterasyon-2 eğitiminden önce yazıldı.
Ön kayıtlı V5.2b hükmü (`REPORT.md`, FAIL) bu rapordan bağımsızdır ve değişmez.
Bütün sayılar ham JSON'dan alındı:
* `results/v5_2/v52b/v52b_it2_s{0,1,2}_test2.json` ve `_test.json`
* `SUMMARY_it2_test2.{md,json}`, `SUMMARY_it2_test.{md,json}`
* `diag_count_it2_val_python.json`, `diag_count*_val_python_rel.json`
* `results/v5_2/v52a/regress_V_it2_s0*.json`

Donanım Intel Arc A770 (XPU), tohum 0/1/2, tek iş. Kuyruk günlüğü `results/v5_2/v52b/logs/queue_it2.txt`; hiçbir iş rc ≠ 0 ile bitmedi.

## 1. Ne denendi
V5.2b'de tohum 1 ve 2, girinti token'larında sıfırı sayım kapısıyla değil sabit bir kaydırmayla üretiyordu. Bu kaydırma kısa yolu,
eğitimde görülmeyen p − c ≥ 2 durumlarında yanlış blok kapanışına yol açıyordu (`REPORT.md` §5).

**Tek değişiklik:** kapıyı mevcut sayım etiketinden doğrudan gözetmek, `cnt_gate_w · BCE(g, [cnt > 0])`, `cnt_gate_w = 1,0`.
* Yeni bilgi ya da yeni etiket yok; çıkarım değişmiyor.
* Diğer her şey V5.2b ile aynı: mimari, veri, başlangıç ağırlığı, 1.200 adım, B = 48, çekirdek `core_v2_p2h4_s0`.
* Birincil değerlendirme yeni bağımsız `test2` kümesinde. Eski `test` ikincil, çünkü daha önce görüldü.

## 2. Sonuçlar (test2, 3 tohum ortalaması ± örneklem std, tam cevap doğruluğu %)

| Python | iid | len128 | num_held | struct | deep | deep_long | ladder | cascade | deep_held |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bridge@oracle | 100,0 | 98,4 | 100,0 | 100,0 | 100,0 | 99,7 | 99,9 | 100,0 | 100,0 |
| **bridge** | 100,0 | 98,4 ± 0,8 | 100,0 | 100,0 | **72,0 ± 0,5** | 50,8 ± 0,0 | 92,5 ± 1,3 | 90,9 ± 0,6 | **72,8 ± 0,2** |
| randproc | 9,5 | 15,1 | 8,6 | 3,9 | 58,9 | 42,7 | 65,9 | 64,8 | 56,5 |
| noproc | 9,0 | 5,5 | 3,6 | 3,5 | 58,9 | 42,4 | 66,0 | 64,8 | 55,5 |
| bölütleme (bridge) | 100,0 | 100,0 | 100,0 | 100,0 | 7,8 | 2,1 | 18,5 | 21,5 | 11,1 |

Türkçe: bridge bütün 13 rejimde %99,7–100. noproc deep %61,1, randproc deep %55,5.

**V5.2b ile aynı eski test kümesinde kıyas** (Python, bridge, tohum 0 / 1 / 2):

| rejim | V5.2b | it2 |
|---|---|---|
| deep | 98,0 / 43,4 / 34,4 (ort. 58,6 ± 34,5) | 68,0 / 68,4 / 67,6 (ort. 68,0 ± 0,4) |
| ladder | 99,6 / 73,4 / 56,2 | 94,9 / 95,7 / 95,3 |
| cascade | 100,0 / 52,7 / 35,9 | 87,9 / 87,5 / 87,9 |
| deep_held | 98,0 / 54,7 / 35,9 | 75,8 / 75,0 / 75,8 |

Gözetim tohumlar arası farkı neredeyse sıfırladı (std 34,5 → 0,4) ve ortalamayı yükseltti (58,6 → 68,0). Ama V5.2b'de tavanda olan
tohum 0'ı %98'den %68'e düşürdü. Üç tohum aynı, orta düzey çözüme yakınsadı.

## 3. Ön kayıtlı kapılar (test2)

| kapı | durum | değerler |
|---|---|---|
| R1 iid ≥ 97 | PASS | Py 100,0, TR 100,0 |
| R2 len128 ≥ 90 | PASS | Py 98,4, TR 99,7 |
| R3 deep/ladder/cascade/struct ≥ 90 | **FAIL** | Py deep 72,0 (ladder 92,5, cascade 90,9, struct 100); TR hepsi ≥ 99,9 |
| R4 num_arith ≥ 90, num_held ≥ 85, deep_held ≥ 80 | **FAIL** | Py deep_held 72,8 (num_arith 100, num_held 100); TR hepsi ≥ 99,9 |
| R5 ablasyon | **FAIL** | Py deep − noproc 13,2; TR deep − noproc 38,9 (en çok 38,9 mümkündü, `DESIGN_it2.md` §5) |
| R6 LM korunur (tohum 0) | PASS (sınırda) | §5 |
| R7 sabit çekirdek < 500 KB | PASS | 409,5 KB; it2 parametre eklemez, mimari V5.2b ile aynı |
| **I1** Python derin rejimler her tohumda ≥ 90 | **FAIL** | deep 72,3 / 72,3 / 71,5; deep_held 73,0 / 72,7 / 72,7 (ladder, cascade 90,2–93,4) |
| **I2** yanlış kapanış < %0,5 (doğrulama) | PASS | deep 0,10 / 0,16 / 0,00 %; cascade 0,00 / 0,03 / 0,00 % |
| **I3** iid/len128/num_held ≥ V5.2b − 2 | PASS | en büyük düşüş Py len128 −1,0 |

Eski testte de hüküm aynı: R3/R4/R5/I1 FAIL; I2, I3 PASS (`SUMMARY_it2_test.md`).
Normalize ablasyon, deep için (bridge − noproc) / (oracle − noproc), kapı değil: Python 0,32, Türkçe 1,00.

## 4. Mekanizma (DOĞRULAMA kümesi, n = 24/rejim, Python deep + cascade)
Ham veri: `diag_count_val_python.json` (V5.2b), `diag_count_it2_val_python.json` (it2) ve gerçek kapanış kırılımı
`diag_count{,_it2}_val_python_rel.json`. Kırılım, test sonucu görüldükten sonra eklendi; yalnız teşhis içindir. Önceki anahtarlar
yeniden koşuda birebir aynı çıktı; önceki dosyalar korundu.

| ölçüm (tohum 0 / 1 / 2) | V5.2b | it2 |
|---|---|---|
| girinti token'ında, p − c = 1 iken kapı kapalı | 100 / 78 / 78 | **100 / 100 / 100** |
| girinti token'ında yanlış kapanış, p − c ≥ 3 (deep) | 0 / 38 / 38 | **0 / 0 / 0** |
| gerçek kapanışta sayım doğru (deep, gerçek = 1) | 100 / 100 / 100 | **48 / 40 / 44** |
| gerçek kapanışta kaydırma doğru (her iki durumda) | 100 | 100 |
| gerçek kapanışta kapı açık, p − c = sayım (deep, n = 95) | 100 / 100 / 100 | **55 / 47 / 53** |
| gerçek kapanışta kapı açık, p − c = sayım + 1 (`else:` satırları; deep, n = 27) | 100 / 100 / 100 | **26 / 30 / 26** |
| c ve p sayaçları, "+1" eylemi (her derinlik) | 100 | 100 |

Gerçek kapanışlarda sayım doğruluğu ile kapının açık olma oranı her hücrede birebir aynı. it2'deki hatanın tamamı kapıdan geliyor.

**Neden:**
* V5.2b tohum 0'ın kapısı token kimliğine bağlı basit bir kural öğrenmişti: girinti token'ında kapalı, başka her yerde açık. Bu kural
  derinlikten bağımsız olduğu için her derinliğe genelliyordu.
* it2 kapıya "yalnız gerçek kapanış token'ında açıl" hedefini verdi. Gerçek kapanış, satırın ilk token'ıdır ve önündeki girintiden kısadır;
  bu bağlama bağlı bir fonksiyon. Eğitimde derinlik en çok 2 olduğu için doğrusal kapı okuması bu fonksiyonu derin kapanışlara
  genelleyemedi ve kapanışların yarısında kapalı kaldı.
* Kısa yol gerçekten elendi: yanlış kapanış %0'a indi ve I2 PASS. Ama "anlamca doğru" ara hedef, öğrenilecek fonksiyonu kısa yolun
  bozduğundan daha zor bir fonksiyonla değiştirdi.

## 5. LM korunur (R6, tohum 0, köprü açık; V5.2a A6 ölçütleri)
Ham: `regress_V_it2_s0.json` ve eşleştirilmiş taban `regress_base.json`.

| ölçüt | taban | it2 s0 | fark | eşik | |
|---|---:|---:|---:|---|---|
| BPB kanonik | 1,6034 | 1,6034 | 0,0000 | ≤ +0,005 | ✓ |
| NL_OOD ort. | 29,67 | 26,67 | −3,00 | ≥ −3 | ✓ (sınırda) |
| V3.2 (9 metrik ort.) | 46,57 | 46,57 | 0,00 | ≥ −3 | ✓ |
| kod IID / OOD | 75,0 / 18,75 | 78,1 / 17,7 | +3,1 / −1,0 | ≥ −3 | ✓ |
| k-eğrisi k0 / k1 / k2 / k4 | 2,7 / 30,7 / 32,0 / 31,3 | 7,3 / 28,0 / 31,3 / 30,0 | +4,7 / −2,7 / −0,7 / −1,3 | her biri ≥ −3 | ✓ |

**R6: PASS, sınırda.**
* Geçişin kaynağı ile V5.2b'nin FAIL'i (k2 −4,0) arasındaki fark küçük örneklem gürültüsü düzeyinde. `nl_vars` düşüşü aynı: 28 → 14.
* Türkçe metinde kapı açık oranı 0.

**P8a kanıt kapısı ile (`min_events = 1`; raporlanır, kapı değil, `DESIGN_it2.md` Ek 2):**

| | NL_OOD | nl_vars | k0 / k1 / k2 / k4 |
|---|---:|---:|---|
| taban | 29,67 | 28 | 2,7 / 30,7 / 32,0 / 31,3 |
| V5.2b + kapı | 29,33 | 26 | 2,7 / 30,0 / 31,3 / 30,7 |
| it2 + kapı | 29,33 | 26 | 2,7 / 30,0 / 31,3 / 30,7 |

Kanıt kapısı her iki modelde de dil modeli korunumunu geri getiriyor; bütün farklar ≥ −1. V5.2b, kapıyla ölçülseydi R6'yı geçerdi.
Bu yüzden V6 için kapı varsayılan açık önerilir (`V6_ARCHITECTURE.md`).

## 6. Sonuç
* **Hüküm FAIL. H-it2 desteklenmedi.** Ara gözetim kısa yolu eledi ve tohum bağımlılığını kaldırdı. Ama Python'da 3–8 derinliği
  çözmedi; üç tohum %72'de birleşti.
* **P3b'ye aktarım yapılmadı.** Ön kayıtlı kural (I1 ve I2 PASS) sağlanmadı. P3b ön kayıtlı haliyle `v52b_bridge_s{seed}` ağırlıklarıyla
  otomatik başladı (`p3b/logs/queue.txt`: `EK2 it2_destek=0 kol=on_kayit`, 2026-12-28 12:54).
* **V6 için ders (denenmedi, yeni dal açılmadı):** Sayım kapısı bağlamdan okunacağına token türüne bağlanabilir (girinti birimi mi,
  satırın ilk token'ı mı), yani açıkça belgelenmiş bir yapısal önsel. Bu, V5.2b tohum 0'ın kendiliğinden bulduğu ve her derinliğe
  genellenen çözümdür. Kullanıcı talimatı gereği ("iterasyon 2 sonrasında yeni araştırma dalı açma") bu, ayrı ön kayıtla ileride
  denenecek bir öneri olarak `V6_ARCHITECTURE.md`'ye yazıldı.

## 7. Sapmalar
1. **Gerçek kapanış kırılımı test sonrası eklendi.** Kaynak: `diag_count.py`, `--suffix _rel`. Doğrulama kümesinde, yalnız teşhis amaçlı;
   hiçbir kapıyı değiştirmez.
   * CPU'da koştu: 9 dk, 4 iş parçacığı. O sırada GPU'da yalnız dil modeli ölçümü çalışıyordu (eğitim değil) ve 16 GB commit boştu.
   * Mevcut anahtarlar kuyruğun ürettiği dosyalarla birebir aynı çıktı.
2. **Bellek beklemesi.** Kuyruk 2026-12-27 21:13–00:57 arasında bellek bekçisinde bekledi (boş commit < 20 GB, kullanıcı uygulaması
   açıktı); veri kaybı yok.
