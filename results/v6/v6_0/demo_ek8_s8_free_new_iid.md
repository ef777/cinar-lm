# ÇINAR V6-0 deneme prototipi — örnek sorular

_Gövde `cinar_v6_S161_final.pt` (SHA-256 `4eb8c184e2ea…`), köprü `p8b_bridge_ek8_s8`, kanıt kapısı k=1, açgözlü üretim, aygıt xpu. Üretilen sorular SEED_DEMO=8400000 ile (eğitim/doğrulama/test tohumlarından ayrı), rejim `free_new_iid` (ood = resmî orijinal biçim; free_* = nlvars_free aileleri; ood/_ood: görülmemiş adlar p–s, 8–12 işlem; _iid: a–d, 2–5). El yazısı sorular koşudan önce sabitlendi; seçme yok. Üreten: `research/v6/demo_v6_0.py`._

## Özet (üretilmiş sorular)

| | Doğru / 64 | % |
|---|---|---|
| Yalnız dil modeli | 14 | 21.9 |
| Dil modeli + öğrenilmiş işlemci | 43 | 67.2 |

Süre 79 s. Bu küçük örneklem bir test değildir (resmî test: `p8b_test_nlvars_ws0_s4.json`, n=512: köprü 99,02, yalnız dil modeli 21,09). Puanlama da farklı: burada serbest açgözlü üretim ve dizgi eşitliği; testte cevap satırlarının tamamı öğretmen zorlamalı puanlanır. Yalnız dil modelinin buradaki oranı bu yüzden ve küçük örneklem yüzünden testtekinden farklı olabilir.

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

**Soru** (üretilmiş, aile T1, 3 işlem): Diyelim ki a başlangıçta 2, b başlangıçta 5, c başlangıçta 8 ve d başlangıçta 9. a'nın üstüne 2 koy. Bundan sonra d ile a'nın değerlerini karşılıklı değiştir. Bundan sonra a ile d'nin değerlerini karşılıklı değiştir. En sonunda b neye eşittir?

- Doğru **5** · yalnız dil modeli `2` ✗ · dil modeli + işlemci `5` ✓ · 8 komut

**Soru** (üretilmiş, aile T2, 4 işlem): Hadi a için 2 seçelim, b için 4 seçelim, c için 6 seçelim, d için 6 seçelim. a'yı c'ye eşitleyelim, sonra da a'yı 7 kabul edelim, sonra da d'yi 2 azaltalım, sonra da d'yi c'ye eşitleyelim. Peki b şu an kaç?

- Doğru **4** · yalnız dil modeli `7` ✗ · dil modeli + işlemci `4` ✓ · 7 komut

**Soru** (üretilmiş, aile T1, 3 işlem): Diyelim ki a başlangıçta 4, b başlangıçta 7, c başlangıçta 9 ve d başlangıçta 9. a'nın değeri c'ye aktarılsın. Bundan sonra b ile a'nın değerlerini karşılıklı değiştir. Bundan sonra b'nin değeri c'ye aktarılsın. En sonunda d neye eşittir?

- Doğru **9** · yalnız dil modeli `9` ✓ · dil modeli + işlemci `9` ✓ · 7 komut

**Soru** (üretilmiş, aile T1, 5 işlem): Diyelim ki a başlangıçta 2, b başlangıçta 6, c başlangıçta 4 ve d başlangıçta 2. c'nin değeri d'ye aktarılsın. Bundan sonra c'nin değeri b'ye aktarılsın. Bundan sonra a'nın değeri b'ye aktarılsın. Bundan sonra b ile a'nın değerlerini karşılıklı değiştir. Bundan sonra d ile c'nin değerlerini karşılıklı değiştir. En sonunda a neye eşittir?

- Doğru **2** · yalnız dil modeli `2` ✓ · dil modeli + işlemci `0` ✗ · 10 komut

**Soru** (üretilmiş, aile T2, 5 işlem): Hadi a için 2 seçelim, b için 9 seçelim, c için 2 seçelim, d için 8 seçelim. a'yı 5 kabul edelim, sonra da a ile c'nin yerlerini değiştirelim, sonra da a'yı 2 azaltalım, sonra da a'yı 1 arttıralım, sonra da d'yi c'ye eşitleyelim. Peki a şu an kaç?

- Doğru **1** · yalnız dil modeli `9` ✗ · dil modeli + işlemci `1` ✓ · 8 komut

