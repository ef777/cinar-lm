# ÇINAR V5.2 — P3c-a RAPORU: V4 `code_exec` için öğrenilmiş 8-bit sinirsel bilgisayar (yürütme tavanı)

**Ön kayıt:** `research/v5_2/p3c/DESIGN.md` (Ek 1–2 dahil) · **Ham sonuçlar:** `results/v5_2/p3c/{rem_v3_s*,pc8_s*}.json`,
otomatik tablo `results/v5_2/p3c/SUMMARY_a.md` (`summarize_p3c_a.py`) · **Ağırlıklar:** `E:\cinar_cikti\v5_2\p3c\{rem_v3,pc8}_s{0,1,2}.pt`
· **Donanım:** CPU (2 iş parçacığı, boşta öncelik), W_pc koşu başına ~6.550–6.606 s · **Durum: PASS (C1–C3, 3 tohum)**

## 1. Ne ölçüldü
Bu faz yalnız **yürütmeyi** ölçer: V4 `code_exec` programları (eğitim-zamanı derleyicinin ürettiği ISA-8 paketleri = "oracle
paketler") öğrenilmiş program çekirdeği `ProgramCore8` ile yürütülüyor. Öğrenilen parçalar:
* **REM kalan otomatı** (2.304 parametre, rastgele başlatma; ara gözetim: önek-kalanı, yalnız eğitimde),
* **ISA-8 W_pc** (Walsh, 120 parametre; P3a reçetesi),
* geri kalan (çekirdek v2 tabloları, 8-bit işaretli genişlik, MSB takası, program belleği, PC, çerçeveler) donmuş/yapısaldır ve
  `core8.py` başlığında listelenir.

## 2. Sonuçlar (TEST, tohum 0/1/2; doğruluk / durma %)
* **C1 REM** — tüm 1.792 (x, m) çifti, %40'ı eğitimde hiç görülmemiş: **100 / 100 / 100** (ayrık: 100 / 100 / 100) → **PASS**.
* **C2 P3a kilitli rejimler** (iid, it16, it32, it63, nested, nested_long, loop_in_if, seq2): **24/24 hücre 100 / 100** → **PASS**.
* **C3 V4 code_exec** (aile 0–3, IID ve OOD, n=256/aile): **24/24 hücre 100 / 100** → **PASS**.

Karşılaştırma için (farklı ölçüt, aynı görev ailesi): V5-F 161M LM uçtan uca `code_exec` OOD %4,17; V4-Code %10. Bu iki sayı
metinden cevaba tam sistemdir; P3c-a yalnız yürütme tavanıdır ve **doğrudan kıyas DEĞİLDİR**. Metinden paket üretimi P3c-b'nin işi.

## 3. Sızıntı (test kod metni ∩ örneklenmiş eğitim kod metni; n=256)
| küme | s0 | s1 | s2 |
|---|---|---|---|
| iid_f0 | 203 | 209 | 200 |
| iid_f3 | 256 | 256 | 256 |
| ood_f3 | 68 | 68 | 68 |
| diğer 5 küme | 0 | 0 | 0 |

V4 üreticisinin küçük program uzayları (aile 3 `while` sayacı) nedeniyle IID f3 testinin tamamı, f0'ın ~%80'i ve OOD f3'ün %27'si
eğitimde de görülmüştür. Çekirdek programı ezberlemez, paketleri yürütür; yine de **sızıntısız 5 kümenin (OOD f0/f1/f2 dahil)
tamamı %100** olduğundan C3 sonucu sızıntıya dayanmaz. P3c-b (LM ayrıştırıcısı) için bu sızıntı daha önemlidir ve orada OOD sonuçları
ayrıca sızıntısız alt kümede raporlanmalıdır.

## 4. Başarısız / iptal edilen iterasyonlar (silinmedi)
* REM v1 (yalnız son kalan): tüm çiftler %88,2 (m=6 %67,6, m=7 %49,6). REM v2 (tam yığın, 8.000 adım): eğitim ~%79, ayrık ~%73
  (ezber). v3 önek-kalanı ara gözetimi ile %100 (Ek 1; yordam sonuçlara bakılarak değişti, kapılar değişmedi).
* İlk W_pc koşuları ~2 dk sonra, hiçbir doğrulama görülmeden durduruldu (derleyici `for` biçimi değişti; Ek 2).

## 5. Sınırlar
* Ara gözetim (REM önek-kalanları, W_pc öğretmen zorlaması) yalnız eğitimde; çıkarımda oracle/derleyici/Python yok — ama paketler bu
  fazda derleyiciden geliyor (tanım gereği tavan ölçümü).
* Derleyici şablonları elle yazılmıştır (yalnız eğitim etiketi). `for` sonrası döngü değişkeni Ek 2 ile Python'a eşitlendi.
* Program uzunluğu ≤ 44 komut, ≤ 156 yürütme adımı (V4 dağılımı); daha uzun programlar için P3a'nın it63/nested_long sonuçları geçerli.

## 6. Kısa Türkçe özet (ajan belgesi §15)
**Ölçülen:** öğrenilmiş 8-bit program çekirdeğinin V4 code_exec yürütme tavanı. **Değişen:** REM ara gözetimi (v3), `for` derleme biçimi.
**Başarısız:** REM v1/v2. **Sonraki:** P3c-b — 161M LM'nin metinden bu paketleri üretmesi (GPU kuyruğunda; ön kayıt hazır; OOD
sızıntısız alt küme raporlanacak). **Kaynak:** CPU ~3 × 1,8 saat (paralel), GPU yok.
