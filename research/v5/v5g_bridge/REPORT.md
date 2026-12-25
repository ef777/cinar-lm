# V5-G — Köprü: LM Token Akışından Donmuş Öğrenilmiş İşlemciye (RAPOR)

**Tarih:** 2026-12-25 · **Dal:** `research/v5` · **Donanım:** Intel Arc A770 16 GB (XPU)
**Ön kayıt:** [DESIGN.md](DESIGN.md) (kapılar §5, keşif eki Ek A) · **Ham JSON:** `results/v5/v5g_bridge/` ·
**Otomatik tablolar:** [`results/v5/v5g_bridge/SUMMARY.md`](../../../results/v5/v5g_bridge/SUMMARY.md) (`summarize.py`, elle kopyalama yok) ·
**Testler:** `tests/test_v5g_bridge.py` (5/5) · **Ağırlıklar:** `E:\cinar_cikti\v5\v5g_bridge\`

---

## 0. Tek paragraf

Nedensel bir SWA gövdesi (14,1M param; 12,3M'si ekintok gömmesi, ~1,8M gövde), **düz token akışını** (gerçek girintili Python
veya Türkçe talimat, ekintok + rakam bölme) okurken satır sınırlarını ve **girinti azalmasından blok sonlarını kendisi bularak**
V5-A'nın **donmuş** 2.800 parametrelik öğrenilmiş işlemcisini token-senkron sürebiliyor. Son yapılandırmada (v4c, 3 tohum)
köprü **donmuş çekirdeğin oracle-paket tavanına eşit**: IID `%96,5 / %97,7` (Py/TR), len32 `%88,4 / %91,4`, len128 `%76,2 / %74,5`;
segmentasyon len128 dahil `%100`. Aynı gövde + aynı etiketlerle işlemcisiz kontrol `%31 / %30` IID'de kaldı. Ön kayıtlı 5 kapının
**4'ü geçti** (G1, G2, G4, G5); **G3 (struct) geçmedi** — kayıp tamamen Python'da eğitimde görülmemiş sözdiziminden
(ELSE'siz IF, çift girinti azalması). Sonuç ön kayıtlı ilk koşu DEĞİL, **5. iterasyondur**; başarısız 4 iterasyon ve nedenleri §3'te.

---

## 1. Kurulum (özet; ayrıntı DESIGN.md)

- **Girdi:** `[SORU] <talimat>\n<program> [CEVAP]`. Python biçimi gerçek girintili Python (`pass` işareti yok); Türkçe biçim açık `BİTİR` içerir.
- **Tokenizer:** ekintok (`V=64.064`) + rakam bölme. **Yapısal önsel**, belgelendi.
- **Gövde:** ÇINAR SWA blok matematiği (RMSNorm, qk-norm, RoPE, SwiGLU), `W=64`, 4 blok, `d=192`, parçalı (`C=256`) — `(L,L)` maske yok.
- **İşlemci:** `v5a_cinar_tensor_cpu_core_final_mm0_s0.pt`, **donmuş**. Gövde her token'da paket `(op, dst, src1, src2, imm, ·)` üretir;
  işlemci yalnız **modelin kendi seçtiği** token'larda (`p_NOP < 0,5`) adım atar, diğerleri tam kimliktir (test edildi). `NOP`'un
  "hiçbir şey yapma" anlamı yapısal önseldir. Durum: `R_max=8` yazmaç × 6 bit + 8-derin kontrol yığını = **512 B**.
- **Çıkarımda:** satır bölme / ayrıştırıcı / Python / oracle **yok**. Çekirdek tek-sıcak değil, yumuşak paketlerle çalışır (ana sonuç);
  sert (argmax) kip ayrıca raporlanır.
- **Eğitimde (yalnız eğitim):** token-düzeyi hizalama etiketleri: satır sonu token'ı = komut; girinti azalmasında sonraki satırın ilk `k`
  token'ı = `k`×`ENDIF`; geri kalan = `NOP`.

## 2. Oracle-paket tavanı (eğitimsiz, n=256)

Doğru paketler (etiketlerden tek-sıcak) → aynı donmuş çekirdek. Köprünün ulaşabileceği **üst sınır**; tavanı çekirdeğin kendi hatası belirler
(V5-A'daki `IID %98,8 / STR %80,1` ile uyumlu).

| | iid | len32 | len64 | len128 | struct | num |
|---|---:|---:|---:|---:|---:|---:|
| Python / Türkçe | 96,5 / 97,7 | 88,3 / 91,0 | 82,0 / 77,3 | 74,2 / 73,8 | 74,6 / 85,9 | 96,9 / 97,3 |

## 3. İterasyon tarihi — başarısızlıklar dahil (hepsi tohum 0, n=256, yumuşak)

| Sürüm | Eğitim | IID Py/TR | len32 Py/TR | Seg IID Py/TR | Ne öğrendik |
|---|---|---:|---:|---:|---|
| **v1** (ön kayıtlı) | parse + cevap + iz kaybı | 67,2 / 68,0 | 36,7 / 39,5 | %7 / %27 | IF ve girinti-`ENDIF` olayları kaçırılıyor: token'ların ~%1'i; parse kaybı `0,013` yanıltıcı (NOP baskın). |
| v2 | + olay ağırlığı ×10 + baştan sert (straight-through) kapı | 12,9 / 9,0 | 12,1 / 11,7 | %0 / %0 | Sert kapı baştan → neredeyse hiç adım yok, büyük/gürültülü cevap-iz gradyanı kırpmada parse sinyalini eziyor. |
| v3 | sert kapı eğitimin %60'ından sonra | 31,2 / 35,9 | 12,5 / 13,7 | %1 / %2 | Kapı açılınca çöküş (st 1000→1250). Sert kapı bırakıldı. |
| v3a | olay ağırlığı ×10, kapı yok | 59,4 / 62,5 | 30,1 / 39,1 | %7 / **%100** | Türkçe seg kusursuz ama **ön-uç çekirdeğin eğitilmemiş `MOD` satırını sömürüyor** (`ADDI→MOD` 41, `SUB→MOD` 27; eğitimde MOD yok). Uçtan uca gradyan = "ödül sömürüsü". |
| v4 | **yalnız parse** (çekirdek eğitimde koşmaz), 4000 adım | 90,2 / 89,8 | 76,2 / 67,2 | **%100 / %100** | Parser argmax'ta **%100** (tüm alanlar) ama tavanın altında → etiketsiz alanlar. |
| **v4c** | v4 + **çekirdeğin çağrı kuralı etiketleri** | **96,5 / 97,7** | **88,3 / 91,4** | **%100 / %100** | Tavana eşit. |

**v4 → v4c teşhisi (kritik bulgu):** V5-A çekirdeğinde `ELSE`/`ENDIF` için *takas yazma kapısı* `sigmoid(0)=0,5`'te kalmış; V5-A eğitiminde
bu komutların yazmaç alanları hep `0` olduğundan takas `r0→r0` (etkisiz) idi ve kapı hiç gradyan almadı. v4'te bu alanları "kullanılmıyor" diye
etiketlemediğim için model oralara rastgele yazmaç koyuyor, yarı-açık kapı yazmaçları bozuyordu. Doğrudan test (n=128): model paketleri
Py len32 `%72,7` → kontrol alanları `0` → `%95,3` = oracle. Çıkarımda elle `0` koymak el yazımı kural olurdu; bunun yerine etiketler
çekirdeğin "çağrı kuralına" uyduruldu (`--conv 1`) ve model bunu kendisi öğrendi.

Ek gözlemler: XPU eğitimi **deterministik değil** (aynı tohum/ayar v3–v3a 250. adımda ayrıştı); v1 `noalign` kontrolü (tam-T yumuşak döngü)
değerlendirmede Windows TDR `UR_RESULT_ERROR_DEVICE_LOST` ile **çöktü** (250. adımda IID Py `%14` / TR `%8`; V5-A'daki "hizalamasız başarısız" ile uyumlu),
yeniden koşulmadı.

## 4. Ana sonuç — v4c, 3 tohum (yumuşak, n=256, ortalama ± örneklem std)

| Model | iid | len32 | len64 | len128 | struct | num |
|---|---:|---:|---:|---:|---:|---:|
| oracle-paket tavanı | 96,5 / 97,7 | 88,3 / 91,0 | 82,0 / 77,3 | 74,2 / 73,8 | 74,6 / 85,9 | 96,9 / 97,3 |
| **köprü v4c** | **96,5±0,0 / 97,7±0,0** | **88,4±0,2 / 91,4±0,0** | **83,9±0,2 / 77,2±0,2** | **76,2±0,7 / 74,5±0,2** | 56,5±6,2 / **85,9±0,0** | 7,7±0,8 / 5,2±0,6 |
| **köprü v4c + lit** | 96,5±0,0 / 97,7±0,0 | 88,3±0,0 / 91,4±0,0 | 83,6±0,4 / 77,2±0,5 | 75,7±0,2 / 74,0±0,2 | 46,4±0,8 / 85,9±0,0 | **96,5±0,4 / 97,3±0,0** |
| `body_aux` (işlemcisiz, aynı gövde + aynı etiketler yardımcı kayıp, 4000 adım, tohum 0) | 36,3 / 39,5 | 23,8 / 22,7 | 28,9 / 26,9 | 26,6 / 27,3 | 5,5 / 4,7 | 6,2 / 5,1 |
| `body_aux` + lit (4000 adım, tohum 0) | 35,5 / 31,2 | 24,6 / 21,5 | 28,5 / 24,6 | 25,4 / 21,5 | 5,9 / 4,3 | 4,7 / 3,1 |

- Köprü bazı hücrelerde tavanı ~0,5–2 puan geçiyor (ör. Py len64 83,9 vs 82,0): model nadiren oracle'dan farklı ama sonucu değiştirmeyen/
  "şanslı" paket üretiyor; istatistiksel olarak tavana eşittir.
- Segmentasyon (tam eşleşme): len128 dahil Py/TR `%96–100`; tek istisna Python `struct` (`%23–71`, tohuma bağlı).
- **Sayılar:** `lit` (eğitim örneklerinin %25'i `0..63` değerli programlar; yürütme/cevap kaybı yok, zaten v4c yalnız-parse) `num`'u `%7,7 / %5,2`'den
  `%96,5 / %97,3`'e (tavan) çıkardı. 16..63 değerleri eğitimde **hiç yürütülmedi**; aritmetiği donmuş çekirdek genelliyor, gövde yalnız rakam okumayı gördü.
- Sert (argmax) kip yumuşakla ±0,4 puan içinde (çağrı kuralı düzeltmesi yumuşak sızıntıyı da kapattı).

## 5. Ön kayıtlı kapılar

Kontrol (G4): `body_aux` v4c, **eşit bütçe** (aynı gövde, aynı veri, aynı 4000 adım, aynı etiketler yardımcı kayıp olarak), tek tohum.
Değerler `summarize.py` ile ham JSON'dan.

| Kapı | v1 (ön kayıtlı ilk koşu) | **v4c, 3 tohum ortalaması (ana sonuç)** |
|---|---|---|
| G1 köprü: Py ve TR IID ≥ 95 | FAIL (67,2 / 68,0) | **PASS** (96,5 / 97,7) |
| G2 uzunluk: ort. len32 ≥ 85 ve len64 ≥ 70 | FAIL (38,1 · 30,9) | **PASS** (89,9 · 80,5) |
| G3 yapı: ort. struct ≥ 75 | FAIL (22,3) | **FAIL** (71,2 — TR 85,9 tavanda; Py 56,5 görülmemiş sözdizimi) |
| G4 kontrol farkı: len32 ve struct ≥ +30 | FAIL (+16,4 · +17,4; eşit bütçeli v1 kontrolü `body_aux` v1, 1500 adım) | **PASS** (+66,7 · +66,1) |
| G5 sayı: lit ort. num ≥ 80 | FAIL (16,2) | **PASS** (96,9) |

Tohum 0 için sert (argmax) kip de aynı 4/5 sonucu verir (SUMMARY.md). **Karne: `PARTIAL` — 4/5 kapı; G3 geçmedi.**

## 6. Python `struct` — aile dökümü (v4c tohum 0, n=512, `diag_family.py`)

| Aile | Sözdizimi eğitimde? | Py seg | Py köprü | Py tavan | TR seg | TR köprü = tavan |
|---|---|---:|---:|---:|---:|---:|
| `parity_acc` | evet (IF/ELSE) | %100 | 88,0 | 88,0 | %100 | 89,4 |
| `countdown_swap` | **hayır** (ELSE'siz IF) | %0 | 86,2 | 92,3 | %100 | 94,8 |
| `running_max` | **hayır** (ELSE'siz IF) | %0 | 10,9 | 91,4 | %100 | 92,4 |
| `nested_clamp` | **hayır** (derinlik-2, çift azalma) | %0 | 22,3 | 47,3 | %100 | 57,5 |

Görülmüş sözdiziminde ve Türkçe'de köprü tavana birebir eşit; kayıp tamamen görülmemiş Python sözdiziminden.

## 7. Keşif v4d — ELSE'siz IF sözdizimi eğitimde (DESIGN Ek A; kapı değil)

v4c + lit + eğitim örneklerinin %50'sinde ELSE dalı çıkarıldı (oracle ile yeniden yürütüldü, gerçek Python ile doğrulandı). Tohum 0, n=512:

| Aile (Python) | v4c seg / köprü | **v4d seg / köprü** | tavan | Ön kayıtlı beklenti |
|---|---:|---:|---:|---|
| `running_max` (ELSE'siz IF, gövde 1 satır) | %0 / 10,9 | **%100 / 91,4** | 91,4 | seg ≥ %90 → **tuttu** |
| `countdown_swap` (ELSE'siz IF, gövde **3 satır**) | %0 / 86,2 | %0 / 86,2 | 92,3 | seg ≥ %90 → **tutmadı** |
| `nested_clamp` (derinlik-2) | %0 / 22,3 | %0 / 7,1 | 47,3 | düşük beklendi → düşük |
| `parity_acc` (görülmüş) | %100 / 88,0 | %100 / 88,0 | 88,0 | — |

Genel (n=256): Py struct `%51,2 → %63,3` (tohum 0), diğer tüm rejimler tavanda kaldı (IID 96,5/97,7, num 96,9/97,3). Türkçe değişmedi (tavan).

**Mekanizma (token düzeyinde görselleştirme: `viz_events.py`):** gövde genel bir *girinti derinliği sayacı* öğrenmedi, eğitim kalıplarını öğrendi:
- `countdown_swap`: eğitimde her IF gövdesi **tam 1 satır**; 3 satırlık gövdeden sonraki girinti azalmasında `ENDIF` hiç üretilmiyor
  ("if'ten iki satır sonra blok biter" kısayolu).
- `nested_clamp`: derinlik-2 girinti ekintok'ta **eğitimde hiç görülmemiş bir token** (`'       '`, 7 boşluk); model bu token'da sahte `ENDIF`
  üretiyor ve çift azalmada iki yerine tek `ENDIF` veriyor.

**Sonuç:** sözdizimi genellemesi kendiliğinden gelmiyor; ya eğitim kapsamı (değişken uzunlukta bloklar, çoklu derinlik) ya da gövdede
yapısal bir önsel gerekiyor. ÇINAR'ın V4 `SoftStack` katmanı girinti derinliğini izlemek için doğal aday (bkz. §9).

## 8. Dürüst sınırlar

1. **5 iterasyon, tek ön kayıt.** Kapılar değişmedi ama eğitim prosedürü 4 kez sonuçlara bakılarak değiştirildi (v1→v4c). Bu yüzden v4c "ön kayıtlı
   başarı" değil, "iterasyonla bulunmuş ve 3 tohumla doğrulanmış" sonuçtur. Değerlendirme rejimleri/tohumları hiç değişmedi.
2. **Hizalama gözetimi ağır.** Token-düzeyi op/yazmaç/sabit etiketleri (yalnız eğitimde) kullanılıyor. Hizalamasız köprü (v1 `noalign`) tamamlanamadı;
   V5-A'da hizalamasız `%15` idi. Çıkarım tamamen etiketsiz.
3. **Sentetik dil.** Python, V5-A ISA'sının bire-bir render'ı (`r0..r7`, `% 64`); gerçek `code_exec` (döngü/liste/negatif) **kapsam dışı** (V5-G2).
4. **Tavan = donmuş çekirdek.** Uzun programlarda (len128 ~%75) sınır köprü değil çekirdeğin hata birikimi. Çekirdek iyileşmeden köprü daha fazla veremez.
5. **Yazmaç OOD** (R8/R16) ölçülmedi (sabit `R_max=8` başları).
6. **Yapısal önseller:** rakam bölme; NOP = kimlik; işlemcinin yalnız `p_NOP<0,5` token'larında adım atması (sert eşik).
7. **Gövde küçük ve göreve özel** (14M, sıfırdan); bu 161M Türkçe LM içinde çalıştığı anlamına gelmez — o V5.2'nin konusu.

## 9. Ne anlama geliyor — V5.2 için

- V5-F'deki `code_exec %4,2` "işlemci LM'ye bağlanamaz" demek değildi: köşegen skaler katman bir işlemci değildi. **Gerçek** çekirdek, bir LM gövdesinden
  düz token akışıyla, kayıpsız sürülebiliyor.
- Uçtan uca gradyanı donmuş keskin çekirdekten geçirmek **zararlı** (v1–v3a): ön-uç eğitilmemiş satırları sömürüyor ve parse sinyali eziliyor.
  Doğru reçete: **yalnız-parse eğitimi + çekirdeğin çağrı kuralına uygun etiketler**.
- Bir sonraki adımlar (öncelik sırasıyla):
  1. **V5.2a:** aynı köprüyü 161M `CinarV5LM` gövdesine tak (gövde donmuş/LoRA), Türkçe BPB'yi koruyarak — gövde zaten Python token'larını tanıyor.
  2. **V5-G2:** ISA'yı `code_exec`'e genişlet (döngü/sayaç, işaretli değerler, liste) + eğitim-içi derleyici (`code_tasks` → ISA izi).
  3. **Çekirdek:** `ELSE/ENDIF` takas kapısı ve uzun-program hata birikimi için çekirdeği yeniden eğit (tavanı yükselt).
