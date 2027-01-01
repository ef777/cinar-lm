# ÇINAR V6-0 deneme prototipi — örnek sorular

_Gövde `cinar_v6_S161_final.pt` (SHA-256 `4eb8c184e2ea…`), köprü `p8b_bridge_ws0_s4`, kanıt kapısı k=1, açgözlü üretim, aygıt xpu. Üretilen sorular `nlvars_data` üretecinden SEED_DEMO=8400000 ile (eğitim/doğrulama/test tohumlarından ayrı), resmî OOD biçimi: görülmemiş adlar p–s, 8–12 işlem. El yazısı 3 soru koşudan önce sabitlendi; seçme yok. Üreten: `research/v6/demo_v6_0.py`._

## Özet (üretilmiş sorular)

| | Doğru / 64 | % |
|---|---|---|
| Yalnız dil modeli | 22 | 34.4 |
| Dil modeli + öğrenilmiş işlemci | 64 | 100.0 |

Süre 97 s. Bu küçük örneklem bir test değildir (resmî test: `p8b_test_nlvars_ws0_s4.json`, n=512: köprü 99,02, yalnız dil modeli 21,09). Puanlama da farklı: burada serbest açgözlü üretim ve dizgi eşitliği; testte cevap satırlarının tamamı öğretmen zorlamalı puanlanır. Yalnız dil modelinin buradaki oranı bu yüzden ve küçük örneklem yüzünden testtekinden farklı olabilir.

## El yazısı sorular (koşudan önce sabitlendi)

**Soru** (V5.2 demo örneği (kalıp içi, görülmemiş adlar, 9 işlem)): Değişkenler: p=3, q=7, r=1, s=9. İşlemler: takas(p, s); r = q; q = (q + 2) mod 10; s = r; takas(q, r); p = 4; s = (s - 1) mod 10; takas(p, q); r = p. Son durumda s kaçtır?

- Doğru cevap: **6**
- Yalnız dil modeli: `5` ✗
- Dil modeli + işlemci: `6` ✓
- İşlemcinin bulduğu komutlar (14): @7 '3' SET dst=r0 src1=r0 src2=r6 sabit=3; @11 '7' SET dst=r1 src1=r1 src2=r6 sabit=7; @15 '1' SET dst=r2 src1=r2 src2=r6 sabit=1; @18 '9' SET dst=r3 src1=r3 src2=r6 sabit=9; @26 ');' SWAP dst=r0 src1=r3 src2=r6; @29 ' q' COPY dst=r2 src1=r1 src2=r6; @36 ' 2' ADDI dst=r1 src1=r1 src2=r6 sabit=2; @43 ' r' COPY dst=r3 src1=r2 src2=r0; @50 ');' SWAP dst=r1 src1=r2 src2=r6; @53 ' 4' SET dst=r0 src1=r0 src2=r6 sabit=4; @60 ' 1' SET dst=r6 src1=r7 src2=r7 sabit=1; @61 ')' SUB dst=r3 src1=r3 src2=r6; @70 ');' SWAP dst=r0 src1=r1 src2=r6; @73 ' p' COPY dst=r2 src1=r0 src2=r6
- Cevap konumunda sorgulanan yazmaç r3 = 6, kapı 0.973

**Soru** (kalıp içi, eğitim adları, 4 işlem): Değişkenler: a=4, b=9, c=1, d=6. İşlemler: a = (a + 2) mod 10; takas(a, b); c = a; d = (d - 1) mod 10. Son durumda c kaçtır?

- Doğru cevap: **9**
- Yalnız dil modeli: `1` ✗
- Dil modeli + işlemci: `9` ✓
- İşlemcinin bulduğu komutlar (9): @7 '4' SET dst=r0 src1=r0 src2=r6 sabit=4; @11 '9' SET dst=r1 src1=r1 src2=r6 sabit=9; @15 '1' SET dst=r2 src1=r2 src2=r6 sabit=1; @19 '6' SET dst=r3 src1=r3 src2=r2 sabit=6; @27 ' 2' ADDI dst=r0 src1=r0 src2=r6 sabit=2; @36 ');' SWAP dst=r0 src1=r1 src2=r6; @39 ' a' COPY dst=r2 src1=r0 src2=r6; @46 ' 1' SET dst=r6 src1=r7 src2=r7 sabit=1; @47 ')' SUB dst=r3 src1=r3 src2=r6
- Cevap konumunda sorgulanan yazmaç r2 = 9, kapı 0.996

**Soru** (KALIP DIŞI serbest Türkçe (ayrıştırıcı bu biçimi eğitimde görmedi; sınırı göstermek için)): x 5 olsun, y 2 olsun. x ile y'nin yerini değiştir, sonra x'e 3 ekle. x kaç olur?

- Doğru cevap: **5**
- Yalnız dil modeli: `0` ✗
- Dil modeli + işlemci: `0` ✗
- İşlemcinin bulduğu komutlar (0): yok
- Cevap konumunda sorgulanan yazmaç r0 = 0, kapı 0.992

## Üretilmiş soruların ilk 5'i (sırayla)

**Soru** (üretilmiş, 12 işlem): Değişkenler: p=4, q=4, r=2, s=5. İşlemler: p = r; s = (s - 1) mod 10; takas(p, s); r = 7; q = 5; p = r; p = 7; s = (s - 2) mod 10; s = r; q = 2; takas(q, s); s = q. Son durumda q kaçtır?

- Doğru **7** · yalnız dil modeli `7` ✓ · dil modeli + işlemci `7` ✓ · 18 komut

**Soru** (üretilmiş, 12 işlem): Değişkenler: p=3, q=3, r=7, s=5. İşlemler: s = p; q = 9; r = 6; takas(q, r); q = p; takas(q, p); takas(s, r); s = 4; p = (p - 2) mod 10; p = q; takas(p, r); p = (p - 2) mod 10. Son durumda p kaçtır?

- Doğru **1** · yalnız dil modeli `6` ✗ · dil modeli + işlemci `1` ✓ · 18 komut

**Soru** (üretilmiş, 8 işlem): Değişkenler: p=1, q=7, r=7, s=1. İşlemler: q = 6; r = 7; q = 1; s = (s + 2) mod 10; q = r; takas(q, s); takas(q, r); takas(r, q). Son durumda s kaçtır?

- Doğru **7** · yalnız dil modeli `7` ✓ · dil modeli + işlemci `7` ✓ · 12 komut

**Soru** (üretilmiş, 11 işlem): Değişkenler: p=7, q=5, r=4, s=4. İşlemler: takas(p, s); r = 2; takas(s, r); p = (p + 1) mod 10; p = s; p = q; p = (p + 1) mod 10; r = 8; r = q; q = p; takas(s, r). Son durumda q kaçtır?

- Doğru **6** · yalnız dil modeli `8` ✗ · dil modeli + işlemci `6` ✓ · 15 komut

**Soru** (üretilmiş, 12 işlem): Değişkenler: p=6, q=3, r=7, s=2. İşlemler: takas(q, s); takas(r, p); takas(r, s); p = s; s = 9; s = q; takas(p, q); p = 8; takas(q, r); s = (s - 2) mod 10; p = q; p = s. Son durumda q kaçtır?

- Doğru **3** · yalnız dil modeli `9` ✗ · dil modeli + işlemci `3` ✓ · 17 komut

