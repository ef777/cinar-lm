# ÇINAR v3.0 · Deney günlüğü

[README](../README.md) · [PDF](CINAR_Teknik_Rapor_TR.pdf) · [JSON](../results/) · [Model](ARCHITECTURE.md) · [Code](RUNNING.md) · [Weights](WEIGHTS.md) · [CPU](../results/audit/) · [Q&A](ANSWERS.md)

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

## Program izleme ve dil deneyleri

Üç yazmaçta 27 olası durum var. Model en fazla 12 komutla eğitildi. Son durumda üç değerin de doğru olmasını istedik. Eğitim sırasında ara durumlar verilmedi.

### İlk deney · tam durum doğruluğu (%)

| Model | MIX 12 | MIX 64 | MIX 256 | OVR 64 | BRN 32 | CARRY 256 |
|---|---:|---:|---:|---:|---:|---:|
| ÇINAR | 86,7 | 50,4 | 50,4 | 97,4 | 23,0 | 3,3 |
| ÇINAR + P | 78,5 | 44,4 | 34,8 | 95,2 | 18,9 | 2,6 |
| DeltaProduct + P | 97,0 | 48,1 | 21,9 | 87,0 | 27,8 | 4,8 |
| Transformer + P | 84,1 | 15,9 | 8,9 | 58,9 | 10,0 | 3,7 |

P, ProtoCE’yi gösterir. MIX karışık komutlar, OVR seçici üzerine yazma, BRN yoğun dallanma, CARRY ise ilk üç atamadan sonra yeni atama olmadan durum takibidir. Her hücrede 270 program var. İlk betik örnekleri Python sürecine göre seçebiliyordu. Sonraki sayfa sabit örneklerle tekrarı gösteriyor.

### Entropi eşiği · ilk deneyler

| Yöntem | BPB | 8 (%) | 16 (%) | 64 (%) | 256 (%) | 96 + 64 |
|---|---:|---:|---:|---:|---:|---:|
| SSL τ = 0.04 | 1,8600 | 35,0 | 32,5 | 0,0 | 18,3 | 12/120 |
| SSL τ = 0.08 | 1,8399 | 13,3 | 13,3 | 15,8 | 14,2 | 20/120 |
| 0.02 < H < 1.95 | 1,8335 | 100,0 | 98,3 | 75,8 | 29,2 | 84/120 |
| H < 1.95 | 1,8346 | 100,0 | 100,0 | 100,0 | 100,0 | 66/120 |

Son sütun, 96 Türkçe tokendan sonra sorulan 64 hamlelik soruları gösteriyor. Her uzunlukta 120 örnek var. v2.7’de farklı bir sınav kullanılmıştı. Önce bir başka soru, sonra 48 Türkçe token ve yeni soru geliyordu.

### Ölçek deneyi · tek eğitim tekrarı

| Model | Parametre | Durum | BPB | SFT loss |
|---|---:|---:|---:|---:|
| 59M | 59131264 | 328480 | 1,4627 | 5,4396 |
| 150M | 151852800 | 738480 | 1,4403 | 5,2685 |

Durum sütunu saklanan sayıların tahminidir. SFT kaybı, soru-cevap eğitimi sırasında izlenen doğrulama örneğine aittir. Ayrı kontrol ve veri örtüşmesi son iki sayfada.

## İlk komutun izini sürmek

İlk komut A yazmacını 0, 1 veya 2 yapıyor. Arkasından gelen 255 komutu hiç değiştirmeden üç programı da çalıştırdık. ÇINAR + ProtoCE, 90 grubun 71’inde üç programın da tüm yazmaçlarını doğru buldu.

### 256 komut · 90 üçlü, 270 program

| Model | A / 270 | ABC / 270 | 3 × A / 90 | 3 × ABC / 90 |
|---|---:|---:|---:|---:|
| ÇINAR + ProtoCE | 268 | 229 | 88 | 71 |
| ÇINAR | 240 | 210 | 60 | 52 |
| DeltaProduct + ProtoCE | 238 | 125 | 64 | 28 |
| Transformer + ProtoCE | 132 | 73 | 0 | 0 |

İlk komuttan sonra yalnız B ve C üzerinde işlem yapılıyor. A sütunu ilk değeri hatırlamayı, ABC üç yazmacı birlikte ölçüyor. Sağdaki iki sütunda puan alabilmek için aynı devam dizisinin üç başlangıcında da doğru cevap gerekiyor.

### Ayrı CPU sınavı · her sütunda 270 program

| Model | MIX 64 | MIX 256 | OVR 64 | BRN 32 | CARRY 256 |
|---|---:|---:|---:|---:|---:|
| ÇINAR + ProtoCE | 132 | 92 | 258 | 49 | 13 |
| ÇINAR | 146 | 124 | 263 | 57 | 17 |
| DeltaProduct + ProtoCE | 140 | 58 | 218 | 77 | 5 |
| Transformer + ProtoCE | 46 | 34 | 154 | 28 | 11 |

ÇINAR ek kayıp olmadan karışık programlarda ve 64 komutluk seçici yazmada önde. 256 komutluk ilk değer deneyinde ise ProtoCE’li sürüm daha iyi. Dallanma ağırlıklı kısa programlarda DeltaProduct önde. Başlangıçtan sonra yeni atama yapılmayan CARRY sınavında modellerin tümü zorlanıyor.

Karışık programların 219/270’inde son 32 komut, 27 olası başlangıcın tamamını tek sonuca götürdü. Bu nedenle yüksek MIX doğruluğu tek başına uzun süreli belleği kanıtlamaz. Bu kontrol gerçek komut tablosunu kullandı.

## Entropi kapısı neyi değiştiriyor?

Yardımcı kayıp, eşittir işaretini veya altı sınıfın listesini aramadan çalışıyor. Modelin eğitim dizileri ise hâlâ özel hamle simgelerini, eşittir işaretini ve doğru cevap tokenını içeriyor.

### Aynı sorular · 120 üzerinden doğru sayısı

| Koşul | L64 | 48 + 64 | 96 + 64 | L256 |
|---|---:|---:|---:|---:|
| H < 1.95 | 120 | 51 | 65 | 120 |
| 0.02 < H < 1.95 | 91 | 90 | 91 | 35 |
| ProtoCE v2.7 | 120 | 120 | 120 | 120 |
| Kontrol | 32 | 25 | 26 | 17 |

Ön ekli sütunlarda sorunun hemen önüne 48 veya 96 Türkçe token koyduk. Önceki yayın koşularından farklı olarak tüm modellere aynı hamleleri verdik. Model cevabı görmeden tam sözlük üzerinden tahmin yaptı. Her model için yalnızca eğitim tohumu 0 kullanıldı.

### 256 hamlede giriş biçimini değiştirmek

| Model | Standart | 96 ön ek | “=” yok | Altı seçenek |
|---|---:|---:|---:|---:|
| H < 1.95 | 120 | 52 | 0 | 23 |
| ProtoCE v2.7 | 120 | 120 | 0 | 15 |

Son iki sütun, eşittir işareti kaldırıldığında son hamle konumunda yapılan okumadır. Son sütunda çıktı altı cevapla sınırlandı. İşareti kaldırmak modelin beklediği sonraki tokenı değiştiriyor. Bu müdahale iç durumun tamamen kaybolduğunu göstermez.

### Dil tahmini ve yorum sınırı

Orijinal ölçümlerde entropi alt sınırını kaldırınca 256 hamle doğruluğu 35/120’den 120/120’ye çıktı. Türkçe ön ekli 64 hamle ise 84/120’den 66/120’ye indi. Web BPB 1,8335’ten 1,8346’ya yükseldi. Saf Türkçede denenen kapısız yardımcı kayıp da BPB’yi 1,7505’ten 1,7978’e yükseltti. Bu farkların nedeni henüz ayrıştırılmadı.

## 59 milyon ve 152 milyon parametre

Ön eğitimde aynı sayıda hedef token işleyen iki modelden büyük olanı, kaydedilen altı kontrol noktasında da daha düşük doğrulama BPB değerine ulaştı. Tek eğitim tekrarı ve iki boyut, genel bir ölçeklenme yasası çıkarmak için yeterli değil.

### Ön eğitim · bayt başına bit, düşük değer daha iyi

| Adım | 59.13M | 151.85M | Fark |
|---|---:|---:|---:|
| 400 | 1,8112 | 1,8066 | -0,0046 |
| 800 | 1,6571 | 1,6527 | -0,0044 |
| 1200 | 1,5614 | 1,5506 | -0,0108 |
| 1600 | 1,5087 | 1,4931 | -0,0156 |
| 2000 | 1,4792 | 1,4587 | -0,0205 |
| 2400 | 1,4627 | 1,4403 | -0,0224 |

Her koşuda 2.400 × 24 × 256 = 14.745.600 hedef token işlendi. Her adımda 24 satırın biri soru-cevap verisinden geldi. Büyük modelde parametre başına 0,097 token düşüyor. İki modelin öğrenme ayarları da değiştiği için farkın tamamını boyuta bağlayamayız.

### Ayrı kontrol · 96 doğrulama sorusu

| Model | Önce | Sonra | Fark |
|---|---:|---:|---:|
| 59M | 5,3498 | 5,2471 | -0,1027 |
| 150M | 5,2310 | 5,0722 | -0,1588 |

Aynı 4.662 cevap tokenında ortalama negatif log olasılığı ölçtük. Eğitimde veya ara doğrulamada sorusu birebir görülen örnekleri çıkardık. Bu ölçüm cevap üretiminin doğruluğunu değerlendirmiyor. Ön eğitim derlemindeki benzer cümleler taranmadı.

Büyük modelin hesaplanan durumu 738.480 sayıdır. Konum tablosu 512, üretim penceresi 480 tokenla sınırlıdır. 4.096 tokenlık belleğe ilişkin oran teorik bir karşılaştırmadır. Gerçek bellek kullanımı ve uzun bağlam performansı ayrıca ölçülmelidir.

## Sohbet örneklerini nasıl okumalı?

Önceki 12 sorunun 11’i eğitim dosyasında birebir geçiyor. Bunları gösterim örneği olarak ayırdık. Yeni 12 sorunun hiçbirini soru-cevap eğitim veya doğrulama bölümlerinde birebir bulmadık.

Doğrulamadaki 1.466 sorudan 27’si eğitimde de geçiyordu. İlk 160 doğrulama çekiminde bunlardan biri seçildi. Tekrarlanan sorular sayfa 10’daki 96 örneğe dahil edilmedi.

### İlk üç yeni soru · Türkçe çıktıların başlangıcı

### Türkiye Cumhuriyeti hangi şehirden yönetilir? Sadece şehir adını yaz.

59M  /  Atıklı, Atıklı.

150M  /  Bu bir şehir, nüfus açısından ülkenin nüfusu yaklaşık 4.5 milyondur.

### Osmanlılar İstanbul’u hangi yılda fethetti? Yalnızca yılı yaz.

59M  /  Bu yılda, 10.000 dolar olan 5.000 $ (0.000) dolardır.

150M  /  Bu gece, 13. yüzyılda yaşamış olan eski kaledir.

### Güneş çevresinde dönen gezegenlerden boyutu en büyük olan hangisidir?

59M  /  Güneş'in etrafında döndürülebilen, Güneş'in etrafında bir gezegendir.

150M  /  Güneşte bulunan gezegenlerden en büyük olan gezegenlerden biridir.

### Sonuçların kapsamı

İki modelde de her adımda en olası tokenı, 1,10 tekrar cezasını, üçlü tekrar engelini ve 40 token sınırını kullandık. Yeni sorular küçük bir nitel inceleme sağlar. Tam yanıtlar ve beklenen kısa cevaplar docs/ANSWERS.md dosyasındadır.

Bu sonuçlar sınırlı token bütçesinde Türkçe dil tahminini ve sentetik program takibini ayrı modellerde inceliyor. Büyük modelin sembolik testlerde aynı puanı alıp almadığı ve güvenilir bir sohbet asistanı olarak çalışıp çalışmadığı ayrıca sınanmalıdır.

## 150M muhakeme ve Qwen2.5-3B kıyası

Doğal Türkçe cümlelerle anlatılan durum takibi ve mantık sorularını sıfır-CoT (ara adım yazmadan doğrudan yanıt) protokolüyle ölçtük. 151,85M ÇINAR-150M-Akıl v1 (39,3M token, SSL-ProtoCE) ile 20 kat büyük 3,09B Qwen2.5-3B-Instruct aynı 7 kategorilik sınavdan geçirildi.

### Doğal Türkçe sıfır-CoT muhakeme · % doğruluk

| Görev | Şans | 150M Base | Akıl v1 | Qwen-3B |
|---|---:|---:|---:|---:|
| 3-Nesne 1h / 2h / 4h | 16,7 | 30 / 13 / 13 | 100 / 100 / 30 | 56,7 / 10,0 / 3,3 |
| 5-Nesne 1h / 2h / 4h | 0,8 | 0 / 0 / 0 | 100 / 100 / 70,8 | 0 / 0 / 0 |
| 5-Nesne 8h (Parite) | 0,8 | 0,0 | 16,7 (P:100) | 0,0 (P:94) |
| Yazmaç 3-adım | 25,0 | 20,0 | 90,0 | 25,0 |
| Sıralama 3-kişi | 33,3 | 41,7 | 45,8 | 79,2 |
| Kıyas / Mantık | 50,0 | 50,0 | 62,5 | 93,8 |
| Aritmetik 2 / 4 adım | 25,0 | 25,0 / — | 30,0 / 25,0 | 70,0 / 15,0 |

3,09B Qwen2.5-3B, kıyas (%93,8) ve sıralamada (%79,2) güçlü kalırken dışarıya CoT yazmadan içsel durum takibinde 2 hamlelik 3-nesnede %10’a, 5-nesnede %0’a ve 3-adımlı yazmaçta %25’e çöktü. 20 kat küçük ÇINAR-150M-Akıl v1 ise 5-nesne 1–2h’de %100 / 4h’de %70,8 (%100 parite) ve yazmaçta %90,0’a çıktı.

### Mekanistik teşhis: Dikkat-sonrası SO(5) (v2)

v1 ağırlık denetimi, SSL-ProtoCE dikkat öncesi b[0].lie katmanına bağlandığında 10 tokenlık doğal dil öbekleri yüzünden b[2..10] ikili kapılarının 0,05’te kapalı kaldığını gösterdi. SSL-ProtoCE’nin SWAX öbek dikkatinden sonraki b[2].lie + b[4].lie katmanlarına taşınması (v2) orta-eğitimde SSL kaybını 3 kat düşürdü (0,376) ve temiz Türkçe BPB’yi 1,4019’a iyileştirdi.

[Önceki deneylerin arşivi](https://github.com/ef777/cinar-lm/tree/e9b3c41/docs)
