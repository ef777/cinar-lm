# ÇINAR V6-0 deneme prototipi — örnek sorular

_Gövde `cinar_v6_S161_final.pt` (SHA-256 `4eb8c184e2ea…`), köprü `p8b_bridge_ek8_s8`, kanıt kapısı k=1, açgözlü üretim, aygıt xpu. Üretilen sorular SEED_DEMO=8400000 ile (eğitim/doğrulama/test tohumlarından ayrı), rejim `free_new_ood` (ood = resmî orijinal biçim; free_* = nlvars_free aileleri; ood/_ood: görülmemiş adlar p–s, 8–12 işlem; _iid: a–d, 2–5). El yazısı sorular koşudan önce sabitlendi; seçme yok. Üreten: `research/v6/demo_v6_0.py`._

## Özet (üretilmiş sorular)

| | Doğru / 64 | % |
|---|---|---|
| Yalnız dil modeli | 12 | 18.8 |
| Dil modeli + öğrenilmiş işlemci | 22 | 34.4 |

Süre 100 s. Bu küçük örneklem bir test değildir (resmî test: `p8b_test_nlvars_ws0_s4.json`, n=512: köprü 99,02, yalnız dil modeli 21,09). Puanlama da farklı: burada serbest açgözlü üretim ve dizgi eşitliği; testte cevap satırlarının tamamı öğretmen zorlamalı puanlanır. Yalnız dil modelinin buradaki oranı bu yüzden ve küçük örneklem yüzünden testtekinden farklı olabilir.

## El yazısı sorular (koşudan önce sabitlendi)

**Soru** (V5.2 demo örneği (kalıp içi, görülmemiş adlar, 9 işlem)): Değişkenler: p=3, q=7, r=1, s=9. İşlemler: takas(p, s); r = q; q = (q + 2) mod 10; s = r; takas(q, r); p = 4; s = (s - 1) mod 10; takas(p, q); r = p. Son durumda s kaçtır?

- Doğru cevap: **6**
- Yalnız dil modeli: `5` ✗
- Dil modeli + işlemci: `6` ✓
- İşlemcinin bulduğu komutlar (14): @7 '3' SET dst=r0 src1=r0 src2=r6 sabit=3; @11 '7' SET dst=r1 src1=r1 src2=r6 sabit=7; @15 '1' SET dst=r2 src1=r2 src2=r6 sabit=1; @18 '9' SET dst=r3 src1=r3 src2=r6 sabit=9; @26 ');' SWAP dst=r0 src1=r3 src2=r6; @29 ' q' COPY dst=r2 src1=r1 src2=r6; @36 ' 2' ADDI dst=r1 src1=r1 src2=r6 sabit=2; @43 ' r' COPY dst=r3 src1=r2 src2=r6; @50 ');' SWAP dst=r1 src1=r2 src2=r6; @53 ' 4' SET dst=r0 src1=r0 src2=r6 sabit=4; @60 ' 1' SET dst=r6 src1=r3 src2=r7 sabit=1; @61 ')' SUB dst=r3 src1=r3 src2=r6; @70 ');' SWAP dst=r0 src1=r1 src2=r6; @73 ' p' COPY dst=r2 src1=r0 src2=r6
- Cevap konumunda sorgulanan yazmaç r3 = 6, kapı 0.935

**Soru** (kalıp içi, eğitim adları, 4 işlem): Değişkenler: a=4, b=9, c=1, d=6. İşlemler: a = (a + 2) mod 10; takas(a, b); c = a; d = (d - 1) mod 10. Son durumda c kaçtır?

- Doğru cevap: **9**
- Yalnız dil modeli: `1` ✗
- Dil modeli + işlemci: `9` ✓
- İşlemcinin bulduğu komutlar (9): @7 '4' SET dst=r0 src1=r0 src2=r6 sabit=4; @11 '9' SET dst=r1 src1=r1 src2=r6 sabit=9; @15 '1' SET dst=r2 src1=r2 src2=r6 sabit=1; @19 '6' SET dst=r3 src1=r3 src2=r6 sabit=6; @27 ' 2' ADDI dst=r0 src1=r0 src2=r6 sabit=2; @36 ');' SWAP dst=r0 src1=r1 src2=r6; @39 ' a' COPY dst=r2 src1=r0 src2=r6; @46 ' 1' SET dst=r6 src1=r3 src2=r7 sabit=1; @47 ')' SUB dst=r3 src1=r3 src2=r6
- Cevap konumunda sorgulanan yazmaç r2 = 9, kapı 0.996

**Soru** (KALIP DIŞI serbest Türkçe (ayrıştırıcı bu biçimi eğitimde görmedi; sınırı göstermek için)): x 5 olsun, y 2 olsun. x ile y'nin yerini değiştir, sonra x'e 3 ekle. x kaç olur?

- Doğru cevap: **5**
- Yalnız dil modeli: `0` ✗
- Dil modeli + işlemci: `3` ✗
- İşlemcinin bulduğu komutlar (5): @2 ' 5' SET dst=r0 src1=r0 src2=r6 sabit=5; @3 ' olsun,' SET dst=r0 src1=r0 src2=r6 sabit=5; @6 ' olsun.' SET dst=r0 src1=r0 src2=r6 sabit=2; @12 ' değiştir' SWAP dst=r0 src1=r0 src2=r6; @17 ' ekle' ADDI dst=r1 src1=r1 src2=r6 sabit=3
- Cevap konumunda sorgulanan yazmaç r1 = 3, kapı 1.000

**Soru** (karışık: F1 tanımı + T2 kopyası): Önce m 4 olsun, n 6 olsun. m'yi n'ye eşitleyelim. Peki m şu an kaç?

- Doğru cevap: **6**
- Yalnız dil modeli: `6` ✓
- Dil modeli + işlemci: `4` ✗
- İşlemcinin bulduğu komutlar (4): @3 ' 4' SET dst=r0 src1=r0 src2=r6 sabit=4; @4 ' olsun,' SET dst=r0 src1=r0 src2=r6 sabit=4; @7 ' olsun.' SET dst=r1 src1=r1 src2=r6 sabit=6; @12 ' eşitle' COPY dst=r1 src1=r1 src2=r6
- Cevap konumunda sorgulanan yazmaç r0 = 4, kapı 1.000

**Soru** (karışık tanım + T2 takası + F3 azaltması): Başta a 3 ve b 8 olsun. a ile b'nin yerlerini değiştirelim, sonra a'dan 1 çıkar. a kaçtır?

- Doğru cevap: **7**
- Yalnız dil modeli: `1` ✗
- Dil modeli + işlemci: `7` ✓
- İşlemcinin bulduğu komutlar (5): @3 ' 3' SET dst=r0 src1=r0 src2=r6 sabit=3; @6 ' 8' SET dst=r1 src1=r1 src2=r6 sabit=8; @13 ' değiş' SWAP dst=r0 src1=r1 src2=r6; @19 ' çıkar.' SET dst=r6 src1=r0 src2=r6 sabit=1; @20 ' a' SUB dst=r0 src1=r0 src2=r6
- Cevap konumunda sorgulanan yazmaç r0 = 7, kapı 0.999

**Soru** (F1'e yakın, azaltma sabiti 3 (eğitimde 1–2)): k 2 olsun, t 7 olsun, z 1 olsun. z'ye k'nın değerini ver, sonra t'yi 3 azalt, sonra k ile t'nin yerini değiştir. Son olarak k kaç olur?

- Doğru cevap: **4**
- Yalnız dil modeli: `Son durumda k'in değeri 1 olur.` ✗
- Dil modeli + işlemci: `4` ✓
- İşlemcinin bulduğu komutlar (7): @3 ' olsun,' SET dst=r0 src1=r0 src2=r6 sabit=2; @6 ' olsun,' SET dst=r0 src1=r0 src2=r6 sabit=7; @9 ' olsun.' SET dst=r1 src1=r1 src2=r6 sabit=1; @15 ' ver' COPY dst=r1 src1=r1 src2=r6; @20 ' azalt' SET dst=r6 src1=r0 src2=r6 sabit=3; @21 ', sonra' SUB dst=r0 src1=r0 src2=r6; @27 ' değiştir' SWAP dst=r1 src1=r0 src2=r6
- Cevap konumunda sorgulanan yazmaç r1 = 4, kapı 0.993

## Üretilmiş soruların ilk 5'i (sırayla)

**Soru** (üretilmiş, aile T1, 12 işlem): Diyelim ki p başlangıçta 4, q başlangıçta 2, r başlangıçta 5 ve s başlangıçta 8. r'nin değeri p'ye aktarılsın. Bundan sonra s'den 2 düş. Bundan sonra p ile s'nin değerlerini karşılıklı değiştir. Bundan sonra r'ye 7 verilsin. Bundan sonra q'ye 5 verilsin. Bundan sonra r'nin değeri p'ye aktarılsın. Bundan sonra p'ye 7 verilsin. Bundan sonra s'den 2 düş. Bundan sonra r'nin değeri s'ye aktarılsın. Bundan sonra q'ye 2 verilsin. Bundan sonra q ile s'nin değerlerini karşılıklı değiştir. Bundan sonra q'nün değeri s'ye aktarılsın. En sonunda q neye eşittir?

- Doğru **7** · yalnız dil modeli `2` ✗ · dil modeli + işlemci `3` ✗ · 17 komut

**Soru** (üretilmiş, aile T1, 12 işlem): Diyelim ki p başlangıçta 3, q başlangıçta 7, r başlangıçta 5 ve s başlangıçta 8. s'nin değeri p'ye aktarılsın. Bundan sonra r'nin değeri q'ye aktarılsın. Bundan sonra r'ye 6 verilsin. Bundan sonra q ile r'nin değerlerini karşılıklı değiştir. Bundan sonra p'nin değeri q'ye aktarılsın. Bundan sonra q ile p'nin değerlerini karşılıklı değiştir. Bundan sonra s ile r'nin değerlerini karşılıklı değiştir. Bundan sonra s'ye 4 verilsin. Bundan sonra p'nin üstüne 1 koy. Bundan sonra s'den 1 düş. Bundan sonra p'den 1 düş. Bundan sonra p ile r'nin değerlerini karşılıklı değiştir. En sonunda s neye eşittir?

- Doğru **3** · yalnız dil modeli `1` ✗ · dil modeli + işlemci `3` ✓ · 16 komut

**Soru** (üretilmiş, aile T1, 8 işlem): Diyelim ki p başlangıçta 2, q başlangıçta 1, r başlangıçta 1 ve s başlangıçta 7. s ile r'nin değerlerini karşılıklı değiştir. Bundan sonra r'ye 3 verilsin. Bundan sonra s ile p'nin değerlerini karşılıklı değiştir. Bundan sonra q'nün değeri r'ye aktarılsın. Bundan sonra q'ye 1 verilsin. Bundan sonra s'nin üstüne 2 koy. Bundan sonra r'nin değeri q'ye aktarılsın. Bundan sonra q ile s'nin değerlerini karşılıklı değiştir. En sonunda r neye eşittir?

- Doğru **1** · yalnız dil modeli `2` ✗ · dil modeli + işlemci `0` ✗ · 12 komut

**Soru** (üretilmiş, aile T2, 9 işlem): Hadi p için 6 seçelim, q için 8 seçelim, r için 7 seçelim, s için 7 seçelim. q'yü p'ye eşitleyelim, sonra da p ile s'nin yerlerini değiştirelim, sonra da r'yi 2 kabul edelim, sonra da s ile r'nin yerlerini değiştirelim, sonra da p'yi 1 arttıralım, sonra da p'yi s'ye eşitleyelim, sonra da p'yi q'ye eşitleyelim, sonra da p'yi 1 arttıralım, sonra da r'yi 8 kabul edelim. Peki r şu an kaç?

- Doğru **8** · yalnız dil modeli `8` ✓ · dil modeli + işlemci `7` ✗ · 10 komut

**Soru** (üretilmiş, aile T2, 9 işlem): Hadi p için 5 seçelim, q için 6 seçelim, r için 3 seçelim, s için 4 seçelim. s ile r'nin yerlerini değiştirelim, sonra da r ile s'nin yerlerini değiştirelim, sonra da s ile p'nin yerlerini değiştirelim, sonra da q ile s'nin yerlerini değiştirelim, sonra da r ile p'nin yerlerini değiştirelim, sonra da r ile s'nin yerlerini değiştirelim, sonra da p'yi s'ye eşitleyelim, sonra da s'yi 9 kabul edelim, sonra da s'yi q'ye eşitleyelim. Peki p şu an kaç?

- Doğru **4** · yalnız dil modeli `9` ✗ · dil modeli + işlemci `6` ✗ · 11 komut

