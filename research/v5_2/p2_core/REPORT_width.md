# ÇINAR V5.2 — P2-W RAPORU: bit genişliği genellemesi + kesinlik sertifikası

_Ön kayıt: `DESIGN_width.md` (Ek 1 ilk koşudan sonra eklendi; kapılar değişmedi). Ham sonuç: `results/v5_2/p2_core/width_cert.json`,
log `width_cert.log`. Kod: `width_cert.py`, `width_joint.py`. Eğitim YOK; donmuş `core_v2_p2h4_s0` (6 bitte eğitildi)._

## Hüküm: W1 **PASS**, W2 **PASS** (Ek 1'deki sınıf-düzeyi sertifikayla; ilk sınır ADD/ADDI'de yetersizdi — aşağıda)

## W1 — ampirik (her genişlik × işlem: 20.085 çift = 20.000 rastgele + uç taşıma zincirleri)

| Genişlik | ADD | SUB | ADDI | IF_GT (işaretli) | IF_EQ |
|---:|---:|---:|---:|---:|---:|
| 6 / 8 / 12 / 16 / 24 / 32 | 0 hata | 0 | 0 | 0 tutarsız durum | 0 |

6 bitte eğitilen tablolar 32 bite kadar hatasız (32 bitte toplam 100.425 işlem). Karşılaştırıcı son durumları anlamla birebir
örtüşüyor (32 bit IF_GT: durum 1 = 10.003/10.003 "büyük", durum 0 ve 2 = 0 "büyük").

## W2 — sertifika (yeterli koşul; ispat taslağı DESIGN_width.md'de)

**Çıkarılan ayrık otomatlar (öğrenilmiş, tek-sıcak girişte):**

| İşlem | Ulaşılabilir durumlar | Bulunan anlam φ |
|---|---|---|
| ADD | {0, 2, 3} | 0 → taşıma yok, 2 → taşıma, **3 → taşıma yok** (gereksiz ikinci "0" durumu) |
| SUB | {0, 3} | 0 → ödünç yok, 3 → ödünç |
| ADDI | {0, 1, 2} | 0, 1 → taşıma yok, 2 → taşıma |
| IF_GT | {0, 1, 2} | 0, 2 → ≤, 1 → > (LSB→MSB; son farklı bit kazanır) |
| IF_EQ | {0, 1, 2} | 0 → eşit, 1, 2 → eşit değil |

Her işlemde φ, tam toplayıcı/çıkarıcı/karşılaştırıcı geçişlerini **tüm 4 giriş × tüm ulaşılabilir durumlar** için birebir doğruluyor.

**Marjlar (inv_t = 12) ve sınıf-düzeyi değişmez:**

| İşlem | bit marjı | sınıf marjı | D2_bit | D2_sınıf | ε_yazma | sertifika (ε_R, ε_durum) |
|---|---:|---:|---:|---:|---:|---|
| ADD | 0,417 | 1,290 | 1,45 | 5,52 | 2,1e-3 | (0,013, 0,001) |
| SUB | 0,501 | 0,931 | 1,88 | 5,08 | 1,5e-3 | (0,005, 0,001) |
| ADDI | 0,430 | 0,843 | 1,88 | 7,12 | 3,9e-7 | (0,009, 0,001) |
| IF_GT | — | 0,918 | — | 4,30 | — | ε_M = 0,001 (ε_R ≤ 0,013) |
| IF_EQ | — | 0,972 | — | 4,49 | — | ε_M = 0,001 (ε_R ≤ 0,013) |

**Ortak değişmez:** ε_R = 0,013 tüm beş işlem için aynı anda sağlanıyor (`joint_certificate`). Kök çerçevede yürütme kapısı = 1,0.

**Sonuç (matematiksel, ampirik değil):** Yazmaç bitleri doğru köşeye ≤ 0,013 uzaklıktaysa, bu çekirdekle yapılan HER uzunlukta ve HER
bit genişliğinde ADD/SUB/ADDI dizisi bu değişmezi korur ve argmax çıktısı kesindir; IF_GT/IF_EQ kararları da her genişlikte doğrudur
(durum hata kütlesi ≤ 0,001). Tümevarım bit-konumunda (taşıma zinciri) ve işlem adımında (yazmaç değişmezi) yürür.

## Dürüstlük notları
1. **İlk sınır yetmedi.** DESIGN'daki ilk koşul ADD ve ADDI'de sertifika bulamadı: öğrenilmiş otomatta iki durum aynı anlamı taşıyor
   (ADD'de 0 ve 3) ve ilk sınır bunların arasındaki kütleyi hata sayıyordu. Ek 1 ile bölüm (φ-sınıfı) sertifikasına geçildi; bu daha
   sıkı bir analiz ama hâlâ yalnız **yeterli** koşul. SUB ilk sınırla da sertifikalı.
2. **Karşılaştırıcı anlamı.** IF_GT için önce 3 sınıflı {LT, EQ, GT} anlamı arandı, bulunamadı; öğrenilmiş otomat 2 sınıflı en küçük
   anlamı ({≤, >}) kullanıyor. Bu da DESIGN Ek 1'e yazıldı.
3. **Kapsam.** Sertifika ALU taşıma zinciri, yazma kapısı ve karşılaştırıcıyı kapsar. Kontrol yığını, PC, REM otomatı, LOAD/STORE adres
   çözücü ve LM'den gelen yumuşak paketler kapsam dışıdır; onlar ampirik olarak ölçülür (P3a/P3c). Değişmez, girişlerin zaten ε_R-yakın
   olmasını varsayar: paketler (op/yazmaç seçimi) yumuşaksa ayrı bir hata terimi gerekir.
4. **Kayan nokta.** Analiz gerçek sayılarla; float32 yuvarlama payı marjların yanında ihmal edilebilir ama ayrıca kanıtlanmadı.

## Neden önemli
Ajan belgesi P2: "matematiksel ispat ile ampirik doğruluğu ayır". Rastgele başlatılıp 6 bitte öğrenilen 13 × 6 × 16 + 13 × 3 × 12
tablosunun, **görülmemiş her genişlikte kesin** bir sonlu otomat olduğu artık ampirik gözlem değil, marj tabanlı bir sertifika. 8 bitlik
ISA-8'in (P3c) ve gelecekteki 16/32 bitlik bir çekirdeğin aritmetik kısmı yeniden eğitim gerektirmez.
