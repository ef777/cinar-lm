# ÇINAR v2.7 · Deney günlüğü

[README](../README.md) · [PDF](CINAR_Teknik_Rapor_TR.pdf) · [JSON](../results/) · [Model](ARCHITECTURE.md) · [Code](RUNNING.md) · [Weights](WEIGHTS.md)

## Sekiz hamleden 256 hamleye

ÇINAR, üç nesnenin yerini 256 hamle boyunca izledi. Üç ayrı eğitimde de aynı 120 sorunun tamamını doğru yanıtladı. Yeni 512 soruda da her üç model tam puan aldı.

### Sırayı bilmek neden önemli?

A, B ve C yazılı üç bardak düşünün. Soldaki iki bardağı, ardından sağdaki ikisini değiştirirseniz BCA elde edersiniz. Hamleleri ters sırada yaparsanız sonuç CAB olur. Modelin işi, yalnızca hamleleri görerek altı olası dizilişten doğru olanı bulmak.

Eğitimde en uzun soru sekiz hamleydi. Ara dizilişlere etiket vermedik. Her eğitim grubunda altı satır Türkçe metin, iki satır sembolik soru vardı. Model iki işi aynı ağırlıklarla öğrendi. Bardakların hareketleri özel sembollerle yazıldı.

### Yeni sorular · 256 hamlede doğru tahmin sayısı

- ÇINAR · her tekrar · 512 / 512
- DeltaProduct + ProtoCE · 122 / 512
- Transformer · 90 / 512
- Transformer + ProtoCE · 0 / 512

DeltaProduct için çıkış izdüşümünden önceki okumayı kullandık. Karşılaştırma modelleri birer kez eğitildi. Cevap, 64.064 seçenek içindeki en yüksek puanla belirlendi. Altı geçerli cevaptan rastgele seçimin başarı olasılığı %16,67.

### Sonucun kapsamı

Tekrarlanan hamle örüntülerinde başarı ortalama %89,02’ye indi. Beş nesne ve Türkçe dil kalitesi için ayrıca eğitilen modelleri sonraki bölümlerde inceliyoruz. Tüm eğitimler bir Intel Arc A770 üzerinde yapıldı.

## ÇINAR durumu nasıl saklıyor?

İki farklı hamle dizisi aynı sonuca ulaşabilir. Eğitimde bu dizilerin iç durumlarını birbirine yaklaştırmak tek başına yetmedi. Farklı sonuçları da birbirinden ayırmak gerekiyordu.

### Dönme, sıfırlama ve okuma

Dört katmanlı S3 modelinde iki bellek katmanı yerel dikkatle dönüşümlü çalışıyor. Her bellek katmanında sekiz küçük matris var. Her giriş, matris başına on açı ve bir tutma katsayısı üretiyor. Beş turda uygulanan on düzlem dönmesi Q matrisini oluşturuyor.

P(t) = λ(t) Q(t) P(t−1) + (1 − λ(t)) I      ·      Q(t) ∈ SO(5)      ·      P(0) = I

Katsayı sıfıra yaklaşınca durum birim matrise döner. Q uzunluğu korur. Sıfırlama devreye girdiğinde birikmiş P matrisi bu özelliği kaybedebilir. İki kapı, durumun seyrek belleğe ve doğrudan çıktıya katkısını ayrı ayrı ayarlar.

### ProtoCE · yalnızca eğitimde

İlk bellek katmanının eşittir işaretindeki 200 sayısını alıyoruz. Her cevap için o gruptaki örneklerin ortalamasını hesaplıyoruz. Bir örneği kendi grubuyla karşılaştırırken örneğin kendisini ortalamadan çıkarıyoruz. İkiden az örneği olan gruplar bu kayba katılmıyor.

Ortalama kare uzaklığın negatifini 0,04’e bölüp sınıf puanı olarak kullanıyoruz. Sonraki token kaybına bu puanların çapraz entropisinin yarısını ekliyoruz. Çıkarımda ek parametre gerekmiyor. Tam çöküşte gradyan sıfıra yaklaşabildiğinden başarıyı deneyle sınamak gerekiyor.

### Durum belleğinin hesabı

256 tokenda iki seyrek bellek 32.768, dönme matrisleri 400, yerel anahtar ve değerler 8.192 sayı tutar. Toplam 41.360. Tam dikkatte 524.288 sayı gerekir. 12,7 katlık oran yalnızca bu hesap içindir. Eğitim belleği ve gerçek GPU kullanımı ayrıca ölçülmelidir.

### Hesaplama maliyeti

Taramada ardışık iki güncellemeyi tek bir dönüşüm olarak birleştiriyoruz. T uzunluğunda paralel derinlik logaritmik, toplam iş O(T log T). Yayımlanan dikkat kodu yoğun bir maske oluşturuyor. Sabit boyutlu durum, tek başına sabit çalışma belleği veya hızlanma garantisi vermiyor.

## Üç bardak ve Türkçe metin

En iyi sonuç, son cevap için fazladan ağırlık kullanmadan elde edildi. Üç modelin web metnindeki ortalama kaybı bayt başına 1,8028 bit oldu. Türkçe metin tahmininde en düşük kayıp, ProtoCE kullanan Transformer’a aitti.

### Tam diziliş doğruluğu (%) ve dil kaybı (BPB)

| Model | BPB | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ÇINAR + ProtoCE | 1,8028 | 100,00 | 100,00 | 100,00 | 100,00 | 100,00 | 100,00 |
| DeltaProduct + P (R) | 1,8049 | 85,83 | 51,67 | 35,00 | 30,00 | 31,67 | 23,33 |
| DeltaProduct + P (B) | 1,8040 | 15,83 | 16,67 | 19,17 | 17,50 | 15,00 | 10,83 |
| DeltaProduct | 1,8029 | 21,67 | 15,83 | 13,33 | 19,17 | 17,50 | 13,33 |
| Transformer + P | 1,7924 | 22,50 | 14,17 | 16,67 | 20,00 | 16,67 | 0,00 |
| Transformer | 1,7963 | 22,50 | 14,17 | 16,67 | 15,83 | 14,17 | 15,00 |

P, ProtoCE kaybını gösterir. DeltaProduct melez modelinde kaybı iki noktada denedik. R izdüşümden önceki okumayı, B ilk blok çıkışını gösteriyor. Transformer için de blok çıkışını kullandık. 256 hamlede %15 alan Transformer ek kayıp kullanmadı.

### Aynı üç modelin farklı sınavları

| Tohum | BPB | 256 hamle | Tekrarlı | Türkçe sonrası |
|---|---:|---:|---:|---:|
| 0 | 1,8038 | 120 / 120 | 246 / 258 | 120 / 120 |
| 1 | 1,8022 | 120 / 120 | 214 / 258 | 120 / 120 |
| 2 | 1,8025 | 120 / 120 | 229 / 258 | 120 / 120 |

Tekrarlı sınavda bir, iki veya üç hamlelik kalıpları 256 adıma uzattık. Başarı ortalama %89,02 oldu. Diğer sınavda önceki sorudan sonra 48 Türkçe token ve yeni bir 64 hamlelik soru verdik. Bu deney, metinde anlatılan olayları anlamayı ölçmüyor.

Eğitim 2.000 adım sürdü. Her uzunluk için son testte aynı 120 soruyu kullandık. Geliştirme örnekleri ayrıydı. Türkçe BPB ilk 40.960 hedef token üzerinden hesaplandı. Kontrol modellerinde yalnızca tohum 0 kullanıldı.

## Beş nesne, 120 olası sıralama

Beş bardakta iki farklı sorunun cevabını aradık. Bardakların tam sırası nedir? Bu sıraya ulaşmak için gereken ikili takas sayısı tek mi çift mi? İkinci sorunun cevabını bilmek ilkini çözmeye yetmiyor.

### Tam sıra ve parite (%)

| Hamle | ÇINAR | DeltaProduct | Transformer | ÇINAR tek/çift |
|---|---:|---:|---:|---:|
| 16 | 100,00 | 100,00 | 94,58 | 100,00 |
| 32 | 91,67 | 100,00 | 0,83 | 100,00 |
| 64 | 52,50 | 99,58 | 0,42 | 99,17 |
| 128 | 15,00 | 93,75 | 0,42 | 97,08 |
| 256 | 2,92 | 83,33 | 0,42 | 96,67 |
| 512 | 1,25 | 55,42 | 0,42 | 96,67 |
| 1024 | 2,08 | 15,42 | 0,83 | 97,08 |

Ayrı modelleri Türkçe metin olmadan, dört komşu takas ve bir değişiklik yapmama hamlesiyle eğittik. İlk 800 adımda en fazla 4, kalan 3.200 adımda en fazla 16 hamle verdik. Üç model de ProtoCE kullandı. Deney tek tohumla yapıldı.

Tam sıra için tüm sözlüğü kullandık. Pariteyi 120 geçerli cevap içindeki en yüksek puanlı tahminden hesapladık. 1.024 hamlede DeltaProduct %53,33, Transformer %57,92 parite doğruluğu aldı. DeltaProduct uzun dizilerde tam sırayı daha iyi korudu.

### 120 farklı hamle, eğitimde en fazla iki adım

| Hamle | 4 | 8 | 16 | 32 | 64 | 256 | 1024 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ÇINAR (%) | 90,83 | 65,42 | 42,08 | 16,25 | 7,50 | 4,17 | 3,75 |

Tablo 3.000. adımdaki son ağırlıkları gösteriyor. Her uzunlukta 240 örnek sınandı. 14.400 olası işlem çiftinin tümü taranmadı. Ara ölçümlerdeki en yüksek değerleri son modelin başarısı olarak kullanmadık.

## Türkçe tahminindeki fark

ÇINAR dört metin grubunda da KÖK-G’den biraz daha az bit kullandı. Fark web metinlerinde en yüksek, haberlerde en düşüktü. İki model de aynı sayıda eğitim tokenı gördü.

### Dört metin grubu · düşük değer daha iyi

| BPB | Web | Wiki | Haber | Bozuk |
|---|---:|---:|---:|---:|
| KÖK-G | 1,2126 | 1,2453 | 1,5118 | 2,1203 |
| ÇINAR | 1,2080 | 1,2420 | 1,5116 | 2,1183 |

Bu deneyde KÖK-G 20,28 milyon, ÇINAR 21,41 milyon parametreye sahipti. Her biri 1.500 adımda 6.144.000 token gördü. ÇINAR ayrıca biçimbilimsel önbellek ve sürpriz sinyali kullandı. Bu yüzden küçük farkları tek bir katmana bağlayamıyoruz.

### Ağırlıkları değiştirmeden belleği güncellemek

| BPB | Web | Wiki | Haber | Bozuk |
|---|---:|---:|---:|---:|
| KÖK-G · durağan | 1,2032 | 1,2488 | 1,3802 | 2,1152 |
| KÖK-G · hızlı | 1,1927 | 1,2373 | 1,3606 | 2,0880 |
| ÇINAR · durağan | 1,1988 | 1,2455 | 1,3798 | 2,1131 |
| ÇINAR · hızlı | 1,1891 | 1,2345 | 1,3602 | 2,0855 |

Hızlı belleği ilk 300 bin baytta ayarladık. Kalan bölümde her iki modeli aynı metinlerde bellek açık ve kapalı ölçtük. ÇINAR için iyileşme %0,82 ile %1,43 arasındaydı. İlk tablonun metin aralığı farklı olduğu için kazanç hesabında yalnızca ikinci tabloyu kullandık.

### Modelin tuttuğu durum

Üç bellek katmanı 49.752 sayı tutuyor. Yerel dikkat için 12.672 anahtar ve değer eklenince toplam 62.424 oluyor. Tam dikkat 256 tokenda 589.824, 1.024 tokenda 2.359.296 sayı tutar. Harici sayım tabloları ile belge ve hızlı bellek bu hesapta yok.

## Deneyleri yeniden sınamak

En iyi sonucu veren üç modeli yeniden eğitmeden kontrol ettik. İşlemcide her birine yalnızca eşittir işaretine kadar olan kısmı verdik. Doğru cevabın bulunduğu token girdide yoktu.

### Hangi değişiklik ne sağladı?

İlk prototipte durum takibi ve ilişkisel hatırlama için ayrı modeller eğitildi. ÇINAR v1, 64 hamlede %80,1 ve 64 anahtar-değer çiftini hatırlamada %96,8 aldı. DeltaProduct aynı görevlerde %35,9 ve %73,4 aldı. Bu ölçümler iki yeteneğin aynı ağırlıklarda birleştiğini göstermiyor.

v2.4’te görev sembolleri için ayrı kimlikler kullandık. Çift kapılı model sorular arasında eski durumu yeterince silemedi. v2.6’da yalnızca sınıf içi uzaklığı küçültmek farklı cevapların birbirine benzemesine yol açtı. v2.7’de cevap sınıflarını karşılaştırmaya başladık.

### Yeniden üretim

S3 için v27_proto_000_05_t0.pt, t1 ve t2 ağırlıklarını kullanın. evaluate_s3.py ile 256 hamlelik sınavı çalıştırın. Yeni sınavın örnek anahtarı cinar_release_check_01, soru sayısı 512. Altı modelin sonuçları cpu_replay_256.json dosyasında.

Ağırlıkları SHA-256 kayıtlarıyla karşılaştırmak için verify_weights.py dosyasını çalıştırın. Model ayrıntıları docs/ARCHITECTURE.md, komutlar docs/RUNNING.md içinde. Türkçe eğitimin birebir tekrarı için ayrıca derlem, sözlük ve sayım tabloları gerekiyor.

### Bir sonraki deney

Uzun Türkçe belgelerde bir kural değiştiğinde model eski kararı bırakıp hâlâ geçerli istisnayı koruyabiliyor mu? Bunu sınamak için doğal belgeler, yeni eğitim tekrarları ve aynı bütçeyle eğitilmiş karşılaştırma modelleri gerekiyor.

### Kod ve deney kayıtları

Ortak model s3_model.py dosyasında. sinav_v27_proto.py eğitim kaybını, sinav_v27_bazlar.py karşılaştırma modellerini, sinav_s5_kesin.py beş nesne sınavını tanımlar. Türkçe metin deneyleri cinar.py ve hizli_bellek.py dosyalarında yer alır.

## Krohn–Rhodes ve etiketsiz ProtoCE

S3 ve S5 yalnızca tersinir yer değiştirmelerden oluşur. Gerçek kod izlemede bunlara üzerine yazma (SET) ve duruma bağlı koşullu dallanma (IF) eklenir. Ayrıca v2.7’deki ProtoCE eğitimde eşittir işaretini ve altı cevap sınıfını biliyordu. İki açık soruyu yeni deneylerle sınadık.

### 27 durumlu Krohn–Rhodes program izleme · şans %3,70

| Model (%) | MIX12 | MIX64 | MIX256 | OVR64 | BRN32 | CARRY |
|---|---:|---:|---:|---:|---:|---:|
| ÇINAR (doğal) | 86,7 | 50,4 | 50,4 | 97,4 | 23,0 | 3,3 |
| ÇINAR + ProtoCE | 78,5 | 44,4 | 34,8 | 95,2 | 18,9 | 2,6 |
| DeltaProduct + ProtoCE | 97,0 | 48,1 | 21,9 | 87,0 | 27,8 | 4,8 |
| Transformer + ProtoCE | 84,1 | 15,9 | 8,9 | 58,9 | 10,0 | 3,7 |

Eğitim en fazla 12 komutta ve sıfır ara adım etiketiyle yapıldı. Doğal ÇINAR 64’ten 256 komuta bozulmadan %50,4 sabit kaldı ve 64 adımlı seçici üzerine-yazmada (OVR64) %97,4’e ulaştı. Sıfırlamasız 256 adımlı iç içe dallanma (CARRY) tüm modellerde %3–5 şans düzeyinde kaldı.

### Görev işaretsiz SSL-ProtoCE · 64K Türkçe + S3

| SSL-ProtoCE | BPB | 8h | 16h | 64h | 256h | Dolgu |
|---|---:|---:|---:|---:|---:|---:|
| Naif kör SSL | 1,8600 | 35,0 | 32,5 | 0,0 | 18,3 | 12/120 |
| SSL (0.02<H<1.95) | 1,8335 | 100,0 | 98,3 | 75,8 | 29,2 | 84/120 |
| SSL (H<1.95 · tam) | 1,8346 | 100,0 | 100,0 | 100,0 | 100,0 | 66/120 |

Eşittir işareti ve sınıf kimlikleri kaldırıldığında, yalnızca modelin kendi kestirim entropisi düşük (H<1,95) konumlarda uygulanan SSL-ProtoCE 256 hamlede %100,0 (120/120) verdi. Saf Türkçe metinde kapısız SSL BPB’yi 1,7505’ten 1,7978’e yükseltti; entropi kapısı gürültüyü büyük ölçüde süzdü.

## 59M’den 150M’ye ölçeklenme ve SFT

Son aşamada mimariyi tek Intel Arc A770 16GB üzerinde 59,13 milyon ve 151,85 milyon parametreye büyüttük. İki modeli de filtrelenmiş 55 milyonluk temiz Türkçe Vikipedi/metin derleminden eşit bütçeyle (14,75 milyon ön-eğitim tokenı ve 1.400 adım Türkçe soru-cevap ince ayarı) eğittik.

### Eşit token bütçesinde ölçeklenme (14,75M token)

| Model | Param | O(1) durum | Val BPB | SFT Loss |
|---|---:|---:|---:|---:|
| ÇINAR-59M (d=512, n=8) | 59,13M | 328.480 | 1,4627 | 5,4396 |
| ÇINAR-150M (d=832, n=12) | 151,85M | 738.480 | 1,4403 | 5,2685 |

### Kontrol noktalarına göre doğrulama BPB eğrisi

| Model · Val BPB | 400 | 800 | 1200 | 1600 | 2000 | 2400 |
|---|---:|---:|---:|---:|---:|---:|
| ÇINAR-59M | 1,8112 | 1,6571 | 1,5614 | 1,5087 | 1,4792 | 1,4627 |
| ÇINAR-150M | 1,8066 | 1,6527 | 1,5506 | 1,4931 | 1,4587 | 1,4403 |

151,85 milyon parametreli ÇINAR-150M, B=6 ile yalnızca 3,94 GB tepe VRAM kullandı ve 4.096 tokenda tam dikkat KV-önbelleğinden 110 kat küçük sabit bellekle çalıştı. Her 400 adımda 59M ile arasındaki BPB farkı düzenli biçimde büyüyerek sonunda -0,0224 BPB’ye, SFT doğrulama kaybı farkı ise -0,1711’e ulaştı.

### Canlı Türkçe soru-cevap: dürüst değerlendirme

12 soruluk canlı testte ÇINAR-150M selamlama ve yapay zekâ/fotosentez gibi genel konularda daha akıcı Türkçe cümleler kurdu. Ancak 14,75 milyon ön-eğitim tokenı (parametre başına ~0,1 token) dünya bilgisi ezberlemek için çok küçük olduğundan başkent, tarih ve coğrafya sorularında olgusal hatalar sürdü. Tüm ham cevaplar results/cinar_150m_ornekler.json dosyasındadır.

[Önceki deneylerin arşivi](https://github.com/ef777/cinar-lm/tree/e9b3c41/docs)
