# V6-0 — 161M'den yerel devam eğitimi (A770 XPU, 10 saat) · ÖN KAYIT

_Yazıldı: 2027-01-01, eğitim başlamadan önce. Ölçütler eğitimden sonra değiştirilmez; değişiklik olursa tarihli ek olarak yazılır._

## Amaç
Colab V6 (sıfırdan, ~3 milyar token) öncesinde, mevcut 161M `CinarV5LM`'yi (`cinar_160m_v5.pt`) yeni ve daha geniş Türkçe
veriyle **sıfırdan değil, kaldığı yerden** eğitmek: Türkçeyi daha iyi modelleyen, eski yeteneklerini (NL muhakeme, V3.2 durum
takibi, k_think eğrisi, sabit bellek) koruyan ve köprüleri (öğrenilmiş işlemci) uyarlanmış çalışan bir prototip. Mimari
değişmez (aynı 161,3M parametre, aynı ayar; yalnız `T_max` 512 → 1024, RoPE tablosu kalıcı değil).

## Başlangıç ve veri
- Başlangıç: `E:\cinar_cikti\v5\cinar_160m_v5.pt`, SHA-256 `006c9d0384b45fcb4e1a44bf00ff61359883496f6499f22983348df55e690938`, katı yükleme.
- Veri `E:\cinar_veri\v6_0\` (`manifest.json`, parça başına SHA-256):
  - `train_000..003` = 400M token, `data_v6.py` (FineWeb2-HQ Türkçe + Vikipedi + FineWeb-Edu + FineMath + %2 sentetik durum
    takibi; 438M'de bellek hatasıyla durdu, tamamlanmış ilk 4 parça kullanılır).
  - `train_code` = 20,3M token, `data_code_v6_0.py`: codeparrot/github-code-clean, yalnız izin verici lisanslı (MIT, Apache-2.0,
    BSD, ISC, Unlicense, CC0) Python, tam tekrar ayıklandı.
  - `train_temiz` = 55M token: 161M'nin eski Türkçe verisi (`temiz_tr_egitim.u16`), unutmaya karşı tekrar.
  - Parçalar uzunluğa orantılı örneklenir: yeni web/ansiklopedi/eğitim/matematik %84,2 · eski Türkçe %11,6 · Python %4,3.
  - Doğrulama: `v6_val.u16` (5M, eğitimden ayrı) ve `temiz_tr_val.u16` (161M'nin kanonik doğrulaması). İkisi de eğitimde yok.
- **Tekrar partisi** (her adım bir parti, ağırlık 0,3): 161M'nin kendi eğitim karışımı (`train_v5f_160m.sample_v5_160m_batch`:
  %25 eski Türkçe + %25 V3.2/NL soru-cevap + %50 kod soru-cevap), 16×256, yalnız cevap kaybı, `k_think` ~ U{1..4}
  (161M reçetesi). Üreteçler eğitim üreteçleridir; ölçüm kümeleri sabit tohumlu ayrı kümelerdir (161M ile aynı durum).

## Eğitim reçetesi
- T=1024, mikro-parti 4 × birikim 16 = 65.536 token/adım (+ tekrar partisi 4.096).
- Muon lr 0,006 · AdamW lr 3,6e-4 · Lie/kapı lr 6e-4 (sıfırdan reçetenin 0,3 katı), ısınma 150 adım, WSD (son %20'de doğrusal
  düşüş, taban 0,1), kırpma 1,0, wd 0,01, `aux_v5_loss` açık (161M reçetesi).
- bf16 autocast (XPU), ağırlıklar fp32; son ağırlık fp32 kaydedilir.
- Hız yamaları (matematiksel olarak aynı, öz-denetimli; `bench_xpu.jsonl`):
  - hızlı parçalı delta (Ek 3);
  - **bloklu kayan pencereli dikkat** (`fast_swa.py`): (L,L) skor yerine 64'lük bloklar; tek blokta başvuruyla göreli fark
    4e-7, ikisi de fp64'ten 1e-6. 161M ileri+geri: mb2 2.532 → mb4+bloklu 4.258 tok/s (**1,68×**); mb6/mb8 daha yavaş
    (VRAM sınırı). XPU grafikleri bu kartta desteklenmiyor (`UR_DEVICE_INFO_GRAPH_RECORD_AND_REPLAY_SUPPORT_EXP`).
- Süre: toplam 10 sa bütçe (`--budget_total_h 10`, kopmada kaldığı yerden), 15 dk'da bir kayıt, ara değerlendirme 2 saatte
  bir (300K token alt küme, yalnız izleme). **Ara kayıt seçimi yok: değerlendirilen model son adımdır.**
- Bellek: VRAM ~11–12 GB (1 GB+ pay), sistem RAM'i küçük (memmap); bellek bekçisi yok (kullanıcı isteği).

## 161M taban (bu protokolle, A770, fp32 değerlendirme; `results/v6/v6_0/base_161m_eval.jsonl`, `results/v5_2/v52a/regress_base.json`)
| Ölçüm | 161M |
|---|---|
| temiz_kanonik BPB | 1,6034 |
| temiz_tam256 / temiz_tam1024 | 1,5867 / 1,5756 |
| v6_val256 / v6_val1024 | 1,6602 / 1,6496 |
| NL_OOD ort. (6 alan, n=25) | 29,67 |
| k_curve ort. k0 / k1 / k2 / k4 | 2,67 / 30,67 / 32,0 / 31,33 |
| V3.2 5 nesne k4 (n=24) / parite | 79,17 / 100 |
| V3.2 yazmaç (n=20) | 25,0 |
| P8b nl_vars OOD (köprü, 3 tohum) | 84,57 (88,67 / 83,79 / 81,25) |

## Başarı ölçütleri (son adımdaki model)
| Kod | Ölçüt | Eşik |
|---|---|---|
| **G1** (ana) | Yeni dağılım Türkçesi: v6_val1024 BPB | ≤ 1,600 (−0,05) |
| **G2** | Eski dağılım korunur: temiz_kanonik ve temiz_tam1024 BPB | ≤ 1,6034 ve ≤ 1,5756 (gerileme yok) |
| G2+ | (hedef, kapı değil) temiz_kanonik | ≤ 1,585 |
| **G3** | Yetenek korunur (`regress_v52a.py`, köprü kapalı): NL_OOD ort. | ≥ 26,67 (−3) |
| | V3.2 5 nesne k4 / parite / yazmaç | ≥ 70,83 / ≥ 91,67 / ≥ 15,0 (en çok 2 örnek kayıp) |
| | k_think eğrisi: k2 ort. − k0 ort. | ≥ 20 puan |
| **G4** | Sabit bellek: kesin akış motoru (P9) L=1.024 → 65.536 tepe VRAM | düz (Δ ≤ 5 MB) |
| **G5** | Köprü uyarlaması (3 tohum, sıcak başlangıç): P8b nl_vars OOD ort. | ≥ 81,57 (−3) |

- **Hüküm:** G1–G4 tümü → gövde PASS; G1 tutup G2/G3'ten biri kalırsa PARTIAL (Türkçe kazandı, yetenek bedeli raporlanır);
  G1 kalırsa FAIL. G5 ayrı hüküm (köprü uyumu).
- Kod sınavı (code_iid n=4/alan) ve code_ood yalnız raporlanır (örneklem çok küçük, kapı değil).
- **Teşhis (kapı değil):** eski köprü ağırlıkları yeni gövdede uyarlamasız (G5 öncesi) — gövde kaymasının köprüye etkisi.

## Köprü uyarlaması (G5) planı — sıfırdan değil
Her aşama, 161M gövdedeki karşılık gelen köprü ağırlığından başlar (sıfırdan eğitim yok), yeni gövde donmuş:
A (`train_v52a`) → A+ (`train_v52p`, `core_v2`) → P8b (`train_p8b --symtab 2`, Ek 2 reçetesi), adım sayıları
sıfırdan reçetenin ~1/4'ü; değerlendirme `eval_p8b --part nlvars --n 512` (161M ile aynı). Ayrıntılı adım sayıları eğitim
bittikten sonra, köprü ölçümünden ÖNCE bu dosyaya ek olarak yazılır.

## Kural
Çıkarımda harici araç yok. Başarısız sonuç silinmez. Sayılar ham JSON'dan. V5/V5.2 ağırlıklarına dokunulmaz; çıktılar
`E:\cinar_cikti\v6\v6_0\`, sonuçlar `results/v6/v6_0/`.

## Ek 1 — G5 köprü uyarlamasının ayrıntıları (2027-01-01 ~02:40, eğitim sürerken; köprü ölçümünden önce)
- Kuyruk: `research/v6/run_v6_0_after.sh` (eğitim bitince kendiliğinden başlar; zamanlanmış görev).
- Sıcak başlangıç: `train_p8b.py --warm_dir E:\cinar_cikti\v5_2 --warm_tag _st2`: 161M gövdesinde eğitilmiş Ek 2 köprülerinin
  **tamamı** (ayrıştırıcı + sembol tablosu + okuyucu + arka uç; rastgele işlemci ve işlemcisiz kontroller kendi ağırlıklarından)
  katı yüklenir (yükleyici denetimi: üç tohumda ayrıştırıcı ağırlıkları kayıtla birebir, eğitilebilir 2.432.507, donmuş çekirdek
  2.800). Yeni gövde donmuş. Reçete Ek 2 ile aynı (`--symtab 2`, aynı lr, aynı parti), yalnız **300 adım** (sıfırdan 1.000).
- Değerlendirme: `eval_p8b.py --part nlvars --n 512` (161M ile aynı test kümesi); G5 = köprü OOD 3 tohum ortalaması.
- Teşhis D0 (kapı değil): aynı eski köprüler yeni gövdede **hiç eğitilmeden** (`_w0`) aynı testle.
- G4 için kesin akış motoru, uyarlanmış köprü tohum 0 (`PN:p8b_bridge_w300_s0`) ile, köprü kapalı ve açık.
- Hüküm `research/v6/summarize_v6_0.py` ile yalnız ham JSON'dan; yukarıdaki eşikler değişmedi.

## Ek 2 — Sızıntı denetimi (2027-01-01 ~05:15, eğitim sürerken; kapı değil, yorum güvenliği)
İlk ara ölçüm (adım 406, 26M token, alt küme) beklenmedik büyüklükte düşüş gösterdi (temiz_kanonik 1,6034 → 1,313; v6_val1024
1,6496 → 1,298). Yorumlamadan önce `research/v6/leak_check_v6_0.py` ile bağımsız 13-gram denetimi (`results/v6/v6_0/leak_check.json`):
temiz_val (1M) 13-gramlarının %1,82'si eğitimde geçiyor — %1,68'i 161M'nin de gördüğü eski veriden (`train_temiz`), yeni parçalardan
≤ %0,16; v6_val (2M) %0,79 (yeni parçalar ≤ %0,21). Neredeyse-kopya belge (13-gramlarının ≥ %50'si eğitimde): temiz 29/2.327
(tokenların %0,8'i), v6_val 10/4.119 (%0,37). Bu belgeler tamamen ezberlense bile BPB etkisi < 0,02 → gözlenen düşüş sızıntıyla
açıklanamaz. (data_v6.py zaten iki doğrulama kümesine karşı belge düzeyinde 13-gram süzgeci ve tam-metin tekrar ayıklaması uyguluyor.)

## Ek 3 — D1: eşit ek eğitimli eski-gövde kontrolü (2027-01-01 ~13:30; SONRADAN eklenen teşhis, kapı değil)
G5 tohum 0 sonucu görüldükten sonra yazıldı (yeni gövdede sıcak P8b 300 adım: nl_vars OOD 95,51; eski `_st2` 88,67). Bu fark iki
nedenden gelebilir: (a) yeni gövde, (b) köprünün 300 adım fazladan eğitimi. Ayırmak için aynı betik, aynı tohumlar, aynı 300 adım,
aynı sıcak başlangıç ile **eski 161M gövdede** koşulur (`research/v6/run_v6_0_d1.sh`; ağırlık `E:\cinar_cikti\v6\v6_0\kopru_eski`,
sonuç `results/v6/v6_0/d1_eski_govde/`). Karşılaştırma D1 (eski gövde + 300) ↔ G5 (yeni gövde + 300), 3 tohum ortalaması.
Kapı değildir; hüküm G1–G5'te kalır. "Yeni gövde köprüyü iyileştirdi" ifadesi ancak G5 − D1 ≥ 2 puan (3 tohumda aynı yönde) ise
kullanılır; değilse kazanç "ek köprü eğitimi" olarak raporlanır.

## Ek 4 — G5-uzun: yeni gövdede 1.000 adımlık köprü uyarlaması (2027-01-01 ~15:21, commit öncesi; D1 sonucu görüldükten sonra, kullanıcı onayıyla)
D1 (Ek 3) sonucu: eski gövde + 300 adım 90,62; yeni gövde + 300 adım 88,35 (fark −2,28, çoğu tohum 1'den); köprü tavanı
(bridge@oracle) yeni gövdede 96,36, eskide 98,83. Hipotez: yeni gövdede 300 adımın bir kısmı yeniden alışmaya gidiyor; fark
uyarlama süresinden. Deney: aynı betik, aynı tohumlar (0,1,2), aynı sıcak başlangıç (`_st2`), **1.000 adım** (orijinal P8b Ek 2 ile
aynı adım sayısı), etiket `_w1000`; sonuç `results/v6/v6_0/p8_integrated/p8b_test_nlvars_w1000_s*.json`.
Kural (önceden): 3 tohum ortalaması köprü OOD **≥ 90,62** ise "fark uyarlama süresindendi" denir ve `_w1000` köprüsü V6-0'ın
önerilen köprüsü olur; < 90,62 ise fark "yeni gövde bedeli" olarak raporlanır. Tavan (bridge@oracle) ve kontroller (randproc,
noproc_e2e) ayrıca raporlanır. G5 hükmü (Ek 1, 300 adım) değişmez. Eşit adımlı eski-gövde kontrolü (D1-1000) bu ekte yoktur;
"yeni gövde köprüyü iyileştirdi" iddiası için ayrıca gerekir.

## Ek 5 — Sıcak başlangıç mirası ve doğrulamayla köprü seçimi (2027-01-01 ~18:07, koşu öncesi; Ek 4 sonucu görüldükten sonra)
Ek 4 sonucu: yeni gövde + 1.000 adım 98,44 / 82,03 / 85,74 (ort. 88,74). Bölüm analizi: kayıp yalnız birleşik kaymada (yeni ad +
uzun program), ayrıştırıcının olay seçiminde (seg_ood 96 / 39 / 43). "İyi durum" her koşulda tohum 0'da çıkıyor (eski gövde D1 dahil);
uyarlamada tohum s hem veri sırasını hem sıcak başlangıç kaydını (`_st2_s{s}`) belirlediği için ikisi karışık.
- **Deney:** yeni gövde, `train_p8b.py --warm_seed 0` (sıcak başlangıç HEP `p8b_*_st2_s0`), veri tohumları **3, 4, 5**, 1.000 adım,
  diğer her şey Ek 4 ile aynı; etiket `_ws0`; test `eval_p8b.py --part nlvars --n 512 --tag _ws0 --zeroshot 0` (tohum 3–5'in
  V5.2a+ sıfır-atış kaydı yok; bu değişke kapı değil). Yeni seçenekler varsayılanda eski davranışı değiştirmez.
- **Kural H (önceden):** tohum 3–5'ten **en az 2'si** test köprü OOD **≥ 95,0** ise "iyi OOD durumu sıcak başlangıçtan (tohum 0
  ayrıştırıcısı) miras" denir; en çok 1'i ise "eğitim gidişatı şansı". Ortalama, tavan ve kontroller ayrıca raporlanır.
- **Seçim protokolü (önceden; V6-0 önerilen köprüsü):** yeni gövde 1.000 adımlık 6 köprü {`_w1000` s0–s2, `_ws0` s3–s5} içinden
  **son adım doğrulama OOD'u** (`p8b_train_*.json` → `history[-1].val.bridge.ood`; `nlvars_data` SEED_VAL, n=128, test
  örneklerinden bağımsız) en yüksek olan seçilir (eşitlikte doğrulama IID, sonra küçük tohum). Seçilen köprünün **test** sonucu
  raporlanır; test sayıları seçimde kullanılmaz. Açıklama: `_w1000` s0–s2'nin test sonuçları bu kural yazılmadan önce görüldü;
  kural yalnız eğitim sırasında kaydedilmiş doğrulama sayılarına dayanır. Resmî G5 hükmü (Ek 1, `_w300`) değişmez.

## Ek 7 — Serbest Türkçe biçimler: ayrıştırıcıyı yeni ifade ailelerine genellemek (2027-01-01 ~22:10, koşu ve taban ölçümünden ÖNCE)
**Neden:** V6-0 deneme prototipinde (`research/v6/demo_v6_0.py`, `results/v6/v6_0/demo_ws0_s4.md`) köprü, eğitimdeki tek soru
biçiminde 64/64 doğru; kalıp dışı serbest Türkçe soruda ("x 5 olsun, y 2 olsun. x ile y'nin yerini değiştir…") **hiç komut
bulmadı**. İki neden: (a) ayrıştırıcı yalnız bir biçim gördü; (b) sembol tablosunun SABİT ad önseli (rule 0: alfabetik içeriği 1–2
harf olan her token ad) Türkçe hâl eklerini ('e, 'yı, 'ya), kısa sözcükleri (ve, et) ve sözcük içi tek harfli parçaları (küçül+t)
da ad sayıyor (ekintok ile ölçüldü).
- **Veri** (`research/v6/nlvars_free.py`; testler `tests/test_v6_ek7.py`): aynı anlam (4 değişken; atama / kopya / takas / ±1–2),
  taşma YOK (±d değeri 0..9'da tutacak biçimde seçilir; "x'e 2 ekle" mod 10 demeden doğru olsun diye), 8 ifade ailesi:
  **eğitim F1–F5**, **doğrulama V1** (eğitimde görülmez; köprü seçimi yalnız buradan), **test T1–T2** (eğitimde ve seçimde
  görülmez). Aileler aynı kökleri paylaşabilir (artır / arttıralım, değiştir / değiştirelim); hiçbir alan (tanım, atama, kopya,
  takas, artırma, azaltma, soru) tam aynı kalıbı paylaşmaz (birim testi). Kalıpları ben yazdım; bu "rastgele Türkçe" değil,
  görülmemiş iki ifade ailesine genellemedir. Olay çapaları (yalnız eğitim etiketi): Türkçe fiil sonda olduğundan olay çoğu ailede
  FİİL token'ına çapalanır, sabit Horner mandalında fiile kadar tutulur; azaltma = SET r6,d @ fiil + SUB @ sonraki token.
  Derleme kesinliği: 7 rejimde 21.000 soruda olay programı = cevap (0 hata).
- **Ad önseli rule 1** (`symtab.py`, `--name_rule 1`): ad = alfabetik içeriği TAM 1 harf, kesmeyle başlamayan ve **sözcük başı**
  (ilk karakteri harf değil ya da önceki token harf olmayan karakterle biter; dizi başı dahil) token. Bağlama bağlıdır; akış
  durumu 1 bit taşır (`last_end`). Ad indeksleri/vektörleri rule 0 ile aynı. Orijinal `nl_vars` biçiminde ad kümesi rule 0 ile
  AYNI (test, 2.048 soru). Bu da elle belirlenmiş bir GİRDİ KODLAMA önselidir (yürütücü değil), açıkça belgelenir.
- **Deney:** V6-0 gövdesi (donmuş), sıcak başlangıç `p8b_*_ws0_s4` (önerilen köprü; üç değişke kendi ağırlığından), veri tohumları
  **6, 7, 8**, 1.000 adım, `--symtab 2 --free_frac 0.5 --name_rule 1` (adım başına 32 nl_vars sorusunun 16'sı F1–F5 serbest
  biçim, 16'sı orijinal biçim; +16 V5.2a+ programı, negatifler aynı), diğer her şey Ek 5 ile aynı; etiket `_ek7`. Eğitimde adı ad
  önseline göre tanınmayan serbest sorular atlanır (ör. ' ve o' tek token; ~%2); test süzülmez. Eşit veri, eşit adımlı kontroller
  (randproc, noproc_e2e) aynı koşuda eğitilir.
- **Test** (`research/v6/eval_ek7.py`, n=512 / rejim, `nlvars_free` SEED test / `nlvars_data` SEED_TEST): `ood` (orijinal resmî),
  `free_seen_ood` (F1–F5, adlar p–s, 8–12 işlem), `free_new_iid` (T1–T2, a–d, 2–5), `free_new_ood` (T1–T2, p–s, 8–12; ANA),
  `free_val_ood` (bilgi). Taban: Ek 7 öncesi `_ws0_s4` köprüsü ve yalnız dil modeli aynı sorularda (`--base_only`).
- **Kapılar (3 tohum ortalaması, köprü):**
  G7-1 `free_new_ood` ≥ 80,0 · G7-2 `free_new_ood` − max(randproc, noproc_e2e) ≥ 30 · G7-3 `free_new_iid` ≥ 90,0 ·
  G7-4 `ood` ≥ 95,0 (gerileme yok; Ek 5 98,89) · G7-5 `free_seen_ood` ≥ 95,0.
  **Hüküm:** PASS = hepsi; PARTIAL = G7-4 ve G7-5 tutar ve `free_new_ood` ≥ 50; FAIL = diğer.
- **Seçim (önceden):** üç `_ek7` köprüsünden son adım doğrulama `free_val_ood` (V1, n=128) en yüksek olan (eşitlikte doğrulama
  `ood`, sonra küçük tohum) Ek 7 önerilen köprüsü olur; testi raporlanır, seçimde test kullanılmaz. Seçilen köprüyle P9 sabit bellek
  + akış = tam geçiş tekrarlanır (kapı değil) ve deneme prototipi yeniden koşulur (kapı değil).
- **Teşhis (kapı değil, zaman kalırsa):** `--name_rule 0` ile aynı reçete, tohum 6 (`_ek7r0`): ad önselinin payı.

## Ek 8 — Bileşimsel ifade havuzu (2027-01-01 ~23:26, koşudan ÖNCE; Ek 7'nin hiçbir TEST sonucu görülmeden)
**Neden (yalnız doğrulama teşhisi, `results/v6/v6_0/p8_integrated/ek7_diag_val_ek7_s6.json`, `research/v6/diag_ek7.py`):** Ek 7
tohum 6 doğrulama eğrisi `free_val_ood` 11,7 → 12,5 → 13,3 (250 / 500 / 750. adım; olay seçimi %0), orijinal biçim 98–100. Eğitim
ailelerinde (F1–F5, p–s, 8–12) tanım tespiti %100, işlem geri çağırma %83–100; görülmemiş V1 ailesinde tanım tespiti **%0** ("a 5
ile başlasın"), SET geri çağırma %10,6, ADDI ("büyüt") **%0**, COPY hedefi %13; takas ("yer değiştirsin", F3'e benzer) %100.
Yorum: 5 sabit aileyle ayrıştırıcı yüzey kalıbını ezberliyor. Hipotez: çeşitlilik (bileşimsel havuz) genellemeyi açar.
- **Veri** (`research/v6/nlvars_pool.py`): her soruda giriş, tanım, her işlem cümlesi, her bağlaç ve soru havuzdan BAĞIMSIZ seçilir
  (tanım 12, atama 11, kopya 11, takas 10, artırma 10, azaltma 10, soru 11 kalıp; F1–F5 dahil). V1/T1/T2'nin hiçbir kalıbı ve
  tutulan kökleri (başla-, büyü-, küçül-, aktar-, koy, seç-, eşitle-, kabul) havuzda YOK (birim testi); ortak kökler
  (artır, azalt, değiştir, ekle, çıkar…) paylaşılır. Çapa kuralı, taşmasızlık, ad önseli (rule 1) Ek 7 ile aynı. Derleme
  kesinliği 3.200 eğitim sorusunda 0 hata, 3.200'ü de farklı metin.
- **Deney:** Ek 7 ile AYNI reçete (sıcak başlangıç `_ws0_s4`, tohum 6–8, 1.000 adım, `--free_frac 0.5 --name_rule 1`) + yalnız
  `--free_pool 1`; etiket `_ek8`. Doğrulama (seçim) ve test Ek 7 ile aynı sorular (`nlvars_free` V1 / T1–T2).
- **Kapılar ve hüküm:** G8-1..G8-5 = Ek 7'nin G7-1..G7-5'i ile aynı eşikler (`summarize_ek7.py --tag _ek8`). Seçim kuralı aynı.
- **Kıyas:** Ek 8 − Ek 7 (`free_new_ood`, 3 tohum ortalaması) raporlanır; "çeşitlilik genellemeyi açtı" ifadesi yalnız G8-1
  tutarsa ve fark ≥ 20 puan ise kullanılır.
- **Sıra:** GPU'da tek iş: Ek 7 ana koşuları + `_ek7r0` teşhisi bittikten sonra (`run_v6_0_ek8.sh`, `ek7r0_done.txt` bekler).

## Ek 9 — Sözcük sonu çapası + bileşimsel havuz (2027-01-02 ~00:35, koşudan ÖNCE; Ek 7 tohum 8, Ek 8 ve Ek 9'un hiçbir TEST sonucu görülmeden)
**Neden (yalnız doğrulama teşhisi, kapı değil; `research/v6/probe_ek8.py`, `results/v6/v6_0/p8_integrated/ek8_probe_val*.json`):**
donmuş V6-0 gövdesinin katman özniteliklerine, olay konumlarında doğrusal sınıflayıcı (eğitim: A = Ek 7 aileleri, B = Ek 8 havuzu;
değerlendirme: V1 doğrulama ailesi). Olay, fiilin İLK tokenındayken (Ek 7/8 çapası) V1'in "büyüt" olaylarının **171/171'i "azaltma"**
sınıfına düşüyor (L4–L13; A ve B aynı), "alsın" (kopya) %0–7. Neden: nedensel gövde " büyü" tokenında sözcüğün devamını ("t")
görmemiş. Olay sözcüğün SON tokenına taşınınca (B): kopya L8'de **%98**, artırma ve azaltma L4'te **%100 / %100** (A'da ikisi de %0
kalıyor → hem çeşitlilik hem sözcük sonu gerekli görünüyor). Hipotez: sözcük sonu çapası + havuz, görülmemiş fiillere genellemeyi açar.
- **Veri:** `nlvars_pool.train_items(..., wordend=True)`: her olay (tanım, atama, kopya, takas, artırma, azaltmanın SET'i) çapa
  sözcüğünün son tokenına; azaltmanın SUB'u yine bir sonraki token. Varsayılan (`wordend=False`) Ek 8 verisiyle bayt bayt aynı
  (parmak izi testi). 3.200 soruda derleme 0 hata; olayların %7,2'si sözcük içinde taşındı (ör. kopyala|nsın, değiş|sin, eksil|t,
  çoğal|t). Orijinal biçim yarısı (nlvars_data) ve doğrulama / test soruları DEĞİŞMEZ (Ek 7/8 ile aynı metinler; cevap doğruluğu
  ölçülür; `bridge@oracle` tavanı eski çapa konumlarıyla hesaplanır, yine geçerli bir tavan).
- **Deney:** Ek 8 ile AYNI reçete, yalnız `--free_pool 2`; etiket `_ek9`, tohum 6–8, 1.000 adım, sıcak başlangıç `_ws0_s4`.
- **Kapılar ve hüküm:** G9-1..G9-5 = G7-1..G7-5 ile aynı eşikler (`summarize_ek7.py --tag _ek9`); seçim kuralı aynı (doğrulama).
- **Kıyas:** Ek 9 − Ek 8 ve Ek 9 − Ek 7 (`free_new_ood`, 3 tohum ort.). "Sözcük sonu çapası genellemeyi açtı" ifadesi yalnız G9-1
  tutarsa ve Ek 9 − Ek 8 ≥ 20 puan ise kullanılır.
- **Sıra:** GPU'da tek iş; Ek 8 bittikten sonra (`run_v6_0_ek9.sh`, `ek8_done.txt` bekler).

## Ek 10 — Argüman çerçevesi dilbilgisi + değişken sayısı çeşitliliği + YENİ bağımsız aileler (2027-01-02 ~07:30, commit 3be79d8 koşudan ÖNCE; yeni ailelerin hiçbir sonucu görülmeden)
**Neden (yalnız doğrulama teşhisi, kapı değil):** Ek 7–9 FAIL (görülmemiş aile uzun 9,11 / 31,12 / 25,98). Ek 9'da fiil tanıma
düzeldi ("büyüt" %0 → %53–100), ama rol ataması yanlış: V1'de "p, q'nün değerini alsın" cümlesinde hedef p yerine q (Ek 9 s6: 264 olayın
207'si; Ek 8 s8: 151'in 135'i; `research/v6/diag_roles.py`, `p8_integrated/ek9_roles_val_*.json`). Havuzdaki hiçbir kopya kalıbında
hedef cümle başındaki yalın özne değildi. Ayrıca bütün eğitim ve test sorularında değişken sayısı hep 4; el yazısı 2 değişkenli soru
("x 5 olsun, y 2 olsun…") deneme prototipinde yanlış (`results/v6/v6_0/demo_ek8_s8_free_new_iid.md`). Hipotez: kapsanan argüman
çerçeveleri + değişken sayısı çeşitliliği, görülmemiş fiil / bağlaç / soru biçimlerine genellemeyi açar.
- **Veri** (`research/v6/nlvars_frames.py`, birim testi `tests/test_v6_ek10.py`): her işlem için argüman çerçeveleri (kim hedef /
  kaynak, hangi hal ekiyle, hangi sırada) × elle yazılmış, açık çekimli fiil sözlüğü; kopya için yönelme hedefli, yalın özne hedefli,
  belirtme hedefli, iyelikli ve edilgen çerçeveler. Havuz: atama 28, kopya 58, takas 32, artırma 56, azaltma 33, soru 14 kalıp, tanım
  17. Eğitimde değişken sayısı **2–6** (r0..r5, geçici r6, sembol tablosu K=6), 2–5 işlem, eğitim adları. Çapa: **sözcük sonu**
  (Ek 9 kuralı; Ek 9 doğrulama teşhisinde fiil tanımayı açan kural; Ek 8/9 V1 ortalaması 38,0 / 35,0 gürültü içinde). 3.200 eğitim
  sorusunda derleme 0 hata, 3.200'ü farklı metin.
- **Tutulan sözcükler** (eğitimde HİÇ yok; birim testi): artırma `fazlalaş-`, azaltma `indir` / `insin`, kopya `devral` / `taşı`,
  atama `belirle`; eski tutulanlar (başla, büyü, küçül, aktar, koy, seç, eşitle, kabul) de yok. Not: F5'in bağlacı "Şöyle başlayalım: "
  Ek 7'den beri eğitimde (bağlaç, kalıp değil). V1/T1/T2'nin hiçbir kalıbı eğitim havuzunda yok.
- **Yeni aileler (birim testi: eğitimden, F/V1/T aileleriyle ve birbirinden farklı kalıp + bağlaç):** V2 = doğrulama (seçim),
  T3 + T4 = test (yalnız son ölçüm). Üçü aynı tutulan sözcük sınıfından (standart tutulan-sınıf bölmesi), kalıp/bağlaç/soru biçimleri
  farklı. Değişken sayısı **2–4** (ad a–d, 2–5 işlem = `*_iid`; ad p–s, 8–12 işlem = `*_ood`). Tohumlar: doğrulama 8,65M, test 8,75M.
  **İddia kapsamı:** kapsanan çerçeve TÜRLERİ içinde görülmemiş fiil, bağlaç, soru biçimi ve değişken sayısı; görülmemiş çerçeve türü
  ölçülmez.
- **Deney:** Ek 8/9 ile AYNI reçete (sıcak başlangıç `_ws0_s4`, tohum 6–8, 1.000 adım, `--free_frac 0.5 --name_rule 1 --symtab 2`)
  + `--free_pool 3`; etiket `_ek10` (`research/v6/run_v6_0_ek10.sh`, görev `CINAR_V6_0_EK10`). Değerlendirme
  `research/v6/eval_ek10.py` (n=512/rejim; köprü, doğru-komut tavanı, aynı eğitimli rastgele işlemci ve işlemcisiz kontroller, yalnız
  dil modeli); taban olarak Ek 8'in seçilen köprüsü `_ek8_s8` aynı sorularda (`--base_only`).
- **Kapılar (ANA ölçüt yeni T3–T4, 3 tohum ortalaması; `research/v6/summarize_ek10.py`):** G10-1 `fr_new_ood` ≥ 80 · G10-2
  `fr_new_ood` − max(rastgele işlemci, işlemcisiz) ≥ 30 · G10-3 `fr_new_iid` ≥ 90 · G10-4 resmî `ood` ≥ 95 · G10-5 `free_seen_ood` ≥ 95.
  **Hüküm:** PASS = hepsi; PARTIAL = G10-4 ve G10-5 tutar, `fr_new_ood` ≥ 50 ve `fr_new_iid` ≥ 80; FAIL = diğer.
- **Seçim:** son adım doğrulama `fr_val_ood` (V2; eşitlikte doğrulama `ood`, sonra küçük tohum). Test aileleri hiçbir kararda
  kullanılmaz.
- **İkincil (kapı değil):** eski T1–T2 (`free_new_iid/ood`, 4 değişken; dördüncü ölçüm, yalnız Ek 7–9 ile kıyas), V1, rol teşhisi
  (`diag_roles.py`, V1, sözcük sonu). "Çerçeve kapsaması genellemeyi açtı" ifadesi yalnız PASS'ta kullanılır; PARTIAL'da "kısmen".
- **Sıra:** GPU'da tek iş; `ek9_done.txt` bekler (Ek 9 bitti).

## Ek 10-S — Doğrusal sonda: gövde görülmemiş fiillerin anlamını taşıyor mu? (2027-01-02 ~08:50, commit 334b2e1 koşudan ÖNCE; teşhis, kapı değil)

- **Gerekçe:** Ek 10 tohum 6 doğrulama teşhisi (`research/v6/diag_seq.py`, konumdan bağımsız olay hizalaması, V1/V2):
  görülmemiş kökle kurulan artırma (V1 "büyüt", V2 "fazlalaştır") **%0** bulunuyor; azaltma ("küçült" %50, "indir" %0). Ayrıştırıcı
  işlem türünü yalnız gövde özniteliklerinden okur (ad göstergesi dışında token kimliği girmez). Soru: bilgi gövdede var da
  ayrıştırıcı kullanamıyor mu, yoksa gövdede hiç yok mu?
- **Yöntem (`research/v6/probe_verbs.py`):** V6-0 gövdesinin 14 öznitelik katmanının (gömme, 12 blok, düşünme çıkışı) her biri için,
  işlem fiilinin SON tokenındaki öznitelikten işlem türünü (SET/ADD/SUB/COPY/SWAP; bildirimler hariç) tahmin eden sınıf-dengeli doğrusal
  sonda. Eğitim: Ek 10 eğitim çerçeveleri (yalnız eğitim fiilleri). Değerlendirme: eğitim dağılımından ayrı örnekler (iç kontrol) ve
  YALNIZ doğrulama aileleri V1 (`free_val_ood`) ile V2 (`fr_val_iid`). Test aileleri (T1–T4) kullanılmaz.
- **Önceden yazılan yorum kuralı:** en iyi katmanda V1+V2 ADD ve SUB ortalaması ≥ 70 → "bilgi gövdede var, ayrıştırıcı kullanmıyor"
  (sonraki adım ayrıştırıcı tarafı); < 40 → "gövde bu fiillerin anlamını doğrusal olarak taşımıyor" (sonraki adım veri/gövde);
  arası → "kısmen". Tek tohum, tek koşu; sayılar rapora olduğu gibi yazılır.

### Ek 10-S sonucu ve Ek 10-S2 ön kaydı (2027-01-02 ~08:55, commit 0b227b4 S2 koşudan ÖNCE)

- **Ek 10-S sonucu** (`p8_integrated/ek10s_probe_verbs_val.json`): önceden yazılan kurala göre en iyi katman L2, V1+V2 ADD/SUB ortalaması
  75,5 → "bilgi gövdede var". **Sınırlılık:** her doğrulama ailesinde işlem başına TEK fiil var (V1 büyüt/küçült, V2 fazlalaştır/indir),
  hücreler 0 ya da 100'e yakın; 14 katman içinden en iyisini seçmek bu gürültüyü büyütür. Orta katmanlar (L4–L7) V1'in bütün
  işlemlerini %99–100 ayırırken V2'nin ADD/SUB/SET'ini %0 ayırıyor; V2 ADD yalnız erken katmanlarda (L1–L3) çıkıyor ("fazla-" yüzey
  ipucu olabilir). Ayrıştırıcının öğrenilmiş katman karışımı neredeyse düz (her katman 0,07–0,08; Ek 8 s8, Ek 10 s6, ws0 s4).
- **Ek 10-S2 (daha sağlam ölçüm, `research/v6/probe_loro.py`):** yalnız fiilin ayırt ettiği ORTAK çerçevelerde ("{x.acc} {k} ^V",
  "{x.gen} değerini {k} ^V", "{x} {k} ^V") üretilen en küçük çiftler; sınıflar ADD/SUB/SET. **Kökü-dışarıda-bırak:** 10 eğitim kökünün
  (ADD: art-, yüksel-, çoğal-; SUB: azal-, düş-, eksil-; SET: yap, ayarla, güncelle, ol-) her biri için sonda kalan köklerle eğitilir,
  dışarıdaki kökte ölçülür. Ayrıca bütün eğitim kökleriyle eğitilip V1/V2 kökleri (büyüt, küçült, fazlalaştır, indir, belirle)
  YALNIZ V1/V2'deki çerçevelerle ölçülür. Öznitelik: her katman + ayrıştırıcının gördüğü düz karışım ("mix"); denetim: fiilden
  önceki token (sayı) — bağlam ipucu yoksa şans (~33) beklenir.
- **Önceden yazılan yorum kuralı (ADD+SUB kökleri kökü-dışarıda-bırak ortalaması):** en iyi katman ≥ 70 ve mix ≥ 70 → "bilgi gövdede ve
  karışımda var; darboğaz ayrıştırıcının kendisi"; en iyi katman ≥ 70, mix < 50 → "düz karışım bilgiyi seyreltiyor"; en iyi katman < 40 →
  "gövde fiil sınıfını doğrusal olarak genellemiyor"; diğer → "kısmen". Tek koşu; teşhis, kapı değil; test aileleri kullanılmaz.
- **Ek 10-S2 sonucu** (`p8_integrated/ek10s2_probe_loro.json`): kurala göre **"gövde fiil sınıfını doğrusal olarak genellemiyor"** —
  ADD/SUB kökü-dışarıda-bırak en iyi katman L0 39,6, düz karışım 17,1; fiilden önceki sayı tokenı denetimi 40,6 (yani en iyi katman
  şans düzeyinde; orta/derin katmanlar şansın ALTINDA, 10–20: sonda kalan iki köke özgü ipucuna yaslanıyor). Keşif (ön kayıtsız):
  eski 161M V5 gövdesi aynı ölçümde 42,4 / mix 20,3 / denetim 40,6 — 10 saatlik ek Türkçe eğitim bu yeteneği açmadı. Sınırlılık:
  sınıf başına 3 eğitim kökü (dışarıda bırakılınca 2 kalıyor); köprünün eğitim sözlüğü de bu ölçektedir.

## Ek 10-N — Değişken sayısına göre doğruluk (2027-01-02 ~09:04, commit 7b5cb63 koşudan ÖNCE; ikincil teşhis, kapı değil)

- **Gerekçe:** el ile yazılmış üç 2–3 değişkenli soruda (demo) Ek 8 s8 üçünü de yanlış, Ek 10 s6 üçünü de doğru cevapladı; üç soru
  kanıt değildir. **Ölçüm (`research/v6/eval_nvars.py`, n=128/rejim, yeni tohum tabanı 8_660_000):** eğitim aileleri F1–F5 ve
  doğrulama ailesi V2, adlar p–s'nin ilk k'sı (k = 2, 3, 4), 2–5 işlem; köprüler Ek 8 s8 ve Ek 10 tohumları + yalnız dil modeli.
  Test aileleri kullanılmaz. **Beklenti (önceden yazıldı):** Ek 10, k = 2–3'te Ek 8'den en az 15 puan yüksek; k = 4'te fark küçük.
- **Ek 10-N sonucu** (`p8_integrated/ek10n_nvars_val__ek8s8__ek10s6.json`): **beklenti TUTMADI.** Eğitim aileleri F1–F5, k = 2 / 3 / 4:
  Ek 8 s8 100,0 / 95,31 / 98,44; Ek 10 s6 96,09 / 94,53 / 99,22; yalnız dil modeli 26,56 / 26,56 / 25,78. V2: Ek 8 s8 60,16 / 58,59 /
  51,56; Ek 10 s6 64,84 / 59,38 / 63,28. Eski (hep 4 değişkenli) eğitim 2–3 değişkenli sorularda kırılmıyor. Ek 10 gerekçesindeki
  "2 değişkenli el yazısı soru çöküyor" yorumu yanlış atıftı: demo sorularındaki kalıplar ("x ile y'nin yerini değiştir", "b'nin
  değerini c'ye ata", "m'yi 4 azalt") Ek 10 eğitim çerçevelerinde VAR, Ek 8 havuzunda yok; Ek 10'un bu üç soruyu çözmesi kapsama,
  genelleme değil.

## Ek 10-Ç — Bilinen kök, görülmemiş çekim (2027-01-02 ~09:07, commit 323178e koşudan ÖNCE; ikincil teşhis, kapı değil)

- **Gerekçe:** Ek 10-S2'ye göre gövde görülmemiş KÖKÜ genellemiyor; pratik soru, bilinen kökün görülmemiş ÇEKİMİNİN ("artırıp",
  "azaltıyoruz", "kopyaladık", "artırılır") tanınıp tanınmadığı. **Ölçüm (`research/v6/eval_infl.py`):** doğrulama aileleri V3a–V3d,
  yalnız eğitim kökleri; bildirim ("{x} {k} olsun"), soru (F1) ve bağlaçlar eğitimdeki gibi; yeni olan yalnız çekim (ulaç -ıp,
  şimdiki zaman 1. çoğul, geçmiş zaman 1. çoğul, edilgen geniş zaman). 20 çekimli biçimin hiçbiri Ek 8 / Ek 10 eğitim metinlerinde
  (8.000 örnek + havuz listeleri) geçmiyor (`--check`). n=128, iid (a–d, 2–5 işlem) ve ood (p–s, 8–12 işlem), tohum tabanı 8_670_000;
  köprüler Ek 8 s8 ve Ek 10 tohumları, doğru-komut tavanı, yalnız dil modeli.
- **Önceden yazılan yorum:** köprü iid ≥ 85 → "bilinen kökün çekimleri genelleşiyor (pratik kapsama için kök sözlüğü yeterli)";
  < 50 → "çekim bile genelleşmiyor (her çekim eğitimde görülmeli)"; arası → "kısmen".
- **Ek 10-Ç sonucu** (`p8_integrated/ek10c_infl_val__ek8s8__ek10s6.json`, aile dökümü `ek10c_infl_val_fam__ek8s8__ek10s6.json`,
  n=64/aile): köprü iid / ood — Ek 10 s6 **85,16 / 58,59**, Ek 8 s8 83,59 / 50,78, yalnız dil modeli 17,97 / 10,16, doğru-komut tavanı
  100 / 99–100. Kurala göre (iid ≥ 85) Ek 10 s6 için **"bilinen kökün çekimleri genelleşiyor"** — sınırda ve ortalama bir zayıf
  noktayı saklıyor: aile başına iid (Ek 10 s6 / Ek 8 s8) ulaç -ıp **46,9 / 59,4**, şimdiki zaman 100 / 87,5, geçmiş zaman 67,2 / 98,4,
  edilgen geniş zaman 93,8 / 89,1. En yaygın Türkçe zincirleme biçimi olan ulaç en zayıf çekim; uzun sorularda (8–12 işlem) hatalar
  birikiyor (ood 17–70).

## Ek 11 — Çekim çeşitliliği: bilinen köklerin görülmemiş çekim TÜRLERİNE genelleme (2027-01-02 ~09:16, koşudan ÖNCE)

- **Gerekçe (yalnız doğrulama teşhisleri):** Ek 10-S2 — gövde görülmemiş kökü doğrusal olarak genellemiyor (şans düzeyi), yani kök
  sözlüğü veriyle kapsanmalı. Ek 10-Ç — bilinen kökün görülmemiş çekimi kısmen tanınıyor (Ek 10 s6 iid 85,2 / ood 58,6; ulaç -ıp
  46,9). Eğitim fiilleri neredeyse yalnız emir / istek / -sın biçiminde. **Hipotez:** aynı köklerin birçok çekimi eğitimde görülürse
  ayrıştırıcı kökü çekimden ayırmayı öğrenir ve görülmemiş çekim türlerine genelleşir.
- **Veri (`research/v6/nlvars_infl.py`, çekim yardımcısı `research/v6/tr_inflect.py`, 20 kök × 12 çekim elle denetlendi):** Ek 10 eğitim
  üreteci (2–6 değişken, 2–5 işlem, sözcük sonu çapası) + her işlem cümlesi 0,5 olasılıkla ÇEKİMLİ havuzdan (eğitim kökleri × eğitim
  çekim türleri × işlem çerçeveleri; edilgen türlerde yalın özneli çerçeve). **Çekim türü bölmesi:** eğitim = şimdiki zaman 1. çoğul,
  gelecek 1. çoğul, gereklilik 1. çoğul, geniş zaman 1. çoğul, edilgen şimdiki zaman 3. tekil, ulaç -(y)IncA; doğrulama = ulaç -(y)Ip,
  geçmiş 1. çoğul, edilgen geniş zaman (aileler V3a / V3c / V3d, Ek 10-Ç ile aynı kalıplar); **test = ulaç -(y)ArAk, -DIktAn sonra,
  geçmiş 3. tekil** (aileler T5 / T6 / T7, eğitim kökleri ve eğitim bağlaçları; yalnız son ölçüm). Doğrulama / test çekimli biçimlerinin
  hiçbiri eğitim metinlerinde ve havuzda geçmiyor (`tests/test_v6_ek11.py`, 5/5).
- **İddia kapsamı:** bilinen köklerin görülmemiş çekim türleri. Görülmemiş kök ölçülmez (Ek 10-S2'ye göre beklenmez).
- **Deney:** Ek 10 ile AYNI reçete (sıcak başlangıç `_ws0_s4`, tohum 6–8, 1.000 adım, `--free_frac 0.5 --name_rule 1 --symtab 2`) +
  `--free_pool 4`; etiket `_ek11` (`research/v6/run_v6_0_ek11.sh`, görev `CINAR_V6_0_EK11`, `ek10_done.txt` bekler). Değerlendirme
  `research/v6/eval_ek11.py` (n=512/rejim; köprü, doğru-komut tavanı, aynı eğitimli rastgele işlemci ve işlemcisiz kontroller, yalnız dil
  modeli). **Taban:** Ek 10'un üç köprüsü aynı sorularda (`--base_only --base_tag _ek10`). Aynı reçete + aynı sıcak başlangıç olduğundan
  Ek 11 − Ek 10 farkı çekim verisinin etkisidir.
- **Kapılar (3 tohum ortalaması; `research/v6/summarize_ek11.py`):** G11-1 `ci_new_iid` ≥ 90 · G11-2 `ci_new_ood` ≥ 70 · G11-3
  `ci_new_ood` − max(rastgele işlemci, işlemcisiz) ≥ 30 · G11-4 resmî `ood` ≥ 95 · G11-5 `free_seen_ood` ≥ 95 · G11-6 `ci_new_iid`
  (Ek 11) − `ci_new_iid` (Ek 10 üç köprü ortalaması) ≥ 5. **Hüküm:** PASS = hepsi; PARTIAL = G11-4, G11-5, G11-6 tutar ve
  `ci_new_iid` ≥ 80; FAIL = diğer. "Çekim çeşitliliği genellemeyi açtı" ifadesi yalnız PASS'ta; PARTIAL'da "iyileştirdi".
- **Seçim:** son adım doğrulama `ci_val_ood` (eşitlikte doğrulama `ood`, sonra küçük tohum). Test aileleri hiçbir kararda kullanılmaz.
- **İkincil (kapı değil):** Ek 10 test aileleri T3–T4 (`fr_new_*`; bu kümenin ikinci ölçümü, yalnız Ek 10 ile kıyas).
- **Not (09:20):** `eval_ek11.py` duman testi yanlışlıkla TEST bölmesinde koşuldu (n=16, yalnız taban Ek 10 s6, çıktı scratch dizininde,
  depoya girmedi). Sonuç hiçbir karara girmedi; kapılar, reçete ve seçim kuralı yukarıdaki gibi değişmeden kalır.

## Ek 12 — Geniş fiil sözlüğü (KAPSAMA) + el yazısı soru kümesi H12: deneme prototipi köprüsü (2027-01-02 10:56, commit ec4f60d koşudan ÖNCE; Ek 11'in hiçbir test sonucu görülmeden)

- **Gerekçe (yalnız doğrulama teşhisleri; `REPORT_V6_0.md` §5.9–§5.10):** Ek 10'da kalan hatanın ana kaynağı eğitimde görülmemiş fiil
  kökleri: V2'de fiili yeni olan takas / artırma / çıkarma olayları üç tohumda da %0–6 bulunuyor; kökü-dışarıda-bırak sondası gövdenin
  fiil sınıfını görülmemiş köke doğrusal olarak taşımadığını gösterdi. Görülmemiş kök genellemesi bu gövdeden beklenmiyor. Amaç
  (kullanıcının hedefi: işlevsel bir deneme prototipi) için kökler ve çekimler eğitimde **kapsanmalı**; bu deney bir genelleme deneyi
  değil, **kapsama** deneyidir.
- **Veri (`research/v6/nlvars_lex.py`):** eğitim havuzu = Ek 10 havuzu + Ek 11 çerçeveleri + yeni çerçeveler, BÜTÜN 12 çekim türüyle
  (Ek 11'in doğrulama ve test türleri dahil) + önceki bütün tutulan kökler (V1/T1/T2: başla, büyüt, küçült, aktar, koy, seç, eşitle,
  kabul et; V2/T3/T4: fazlalaştır, indir, in-, devral, taşı, belirle) + önceki ailelerin bağlaç / soru / giriş dizgeleri. Kalıp sayısı:
  atama 156, kopya 223, takas 106, artırma 291, azaltma 198. Ulaç (-Ip, -IncA, -ArAk, -DIktAn sonra) cümle sonunda durmaz; ardından
  virgüllü bağlaç gelir. Ek 10/11 ile aynı üreteç (2–6 değişken, 2–5 işlem, eğitim adları, sözcük sonu çapası, taşmasız derleme).
  **Sonuç: T1–T7 ve V1–V3 artık genelleme ölçümü değil, yalnız kapsama ölçümü; raporda böyle yazılır.**
- **Yeni aileler:** V5 (doğrulama, seçim) ve **T8 / T9 (test, ANA):** işlem kalıpları eğitim havuzunda, ama bağlaç / soru biçimi / tanım
  girişi eğitimde yok ("Bunu takiben", "peşinden", "Hemen ardından", "Hesap bitince … kaç olur?", "Sonuçta … hangi sayıya eşit?" vb.;
  `NEW_STRINGS`). **T10 (kontrol, kapı değil):** yeni TUTULAN kökler (ilerlet, gerilet, sabitle, yansıt, trampa et; eğitimde hiç yok)
  → görülmemiş kök sınırını uçtan uca ölçer; beklenti düşük. Değişken sayısı 2–4, iid a–d 2–5 işlem, ood p–s 8–12 işlem.
- **El yazısı H12 (`research/v6/hand12.py`, 40 soru):** doğal Türkçe, el ile yazıldı ve bu ön kayıtla birlikte sabitlendi (seçme yok).
  Kökler eğitim sözlüğünden, cümleler eğitim kalıplarından bağımsız ("y'yi de 2 artıralım", "en son", "Elimizde m=2 ve n=9 var",
  ulaç zincirleri; 3 soruda görülmemiş adlar p–s). Cevap her soruda ayrıca bağımsız bir işlem dizisiyle (DSL) yazıldı ve
  `simulate` ile doğrulandı (40/40). Puanlama demo ile aynı: serbest açgözlü üretim, dizge eşitliği, kanıt kapısı k=1
  (`research/v6/eval_hand12.py`). **Not:** betiğin duman testi ilk 2 soruyu `_ws0_s4` köprüsüyle koştu (0/2); bundan sonra sözlük
  ve H12 değiştirilmedi.
- **Deney:** Ek 10/11 ile aynı reçete (sıcak başlangıç `_ws0_s4`, tohum 6–8, 1.000 adım, `--free_frac 0.5 --name_rule 1 --symtab 2`)
  + `--free_pool 5`; etiket `_ek12` (`research/v6/run_v6_0_ek12.sh`, görev `CINAR_V6_0_EK12`, `ek11_done.txt` bekler). Eğitim kancası
  `train_p8b.py`'ye Ek 11 tohum 8 başladıktan sonra eklenir. Değerlendirme `research/v6/eval_ek12.py` (n=512/rejim; köprü, doğru-komut
  tavanı, aynı eğitimli rastgele işlemci ve işlemcisiz kontroller, yalnız dil modeli). **Taban:** serbest Türkçe genel köprüsü `_ek8_s8`
  aynı sorularda; H12'de tabanlar `_ek8_s8`, `_ek10_s6`, `_ws0_s4`.
- **Kapılar (3 tohum ortalaması; `research/v6/summarize_ek12.py`):** G12-1 `lx_new_iid` ≥ 90 · G12-2 `lx_new_ood` ≥ 70 · G12-3
  `lx_new_ood` − max(rastgele işlemci, işlemcisiz) ≥ 30 · G12-4 resmî `ood` ≥ 95 · G12-5 `free_seen_ood` ≥ 95 · G12-6 H12 köprü
  ≥ 75 ve H12 köprü − H12 yalnız dil modeli ≥ 30. **Hüküm:** PASS = hepsi; PARTIAL = G12-4 ve G12-5 tutar, `lx_new_iid` ≥ 80 ve
  H12 köprü ≥ 60; FAIL = diğer.
- **İddia kuralı:** PASS'ta bile "görülmemiş köklere genelleme" denmez; iddia "eğitim sözlüğüyle kapsanan fiillerde görülmemiş
  bağlaç / soru biçimine ve el yazısı cümlelere dayanıklılık"tır. T10 ve T1–T7 ayrı başlıklarda (sınır / kapsama) raporlanır.
- **Seçim:** son adım doğrulama `lx_val_ood` (eşitlikte doğrulama `ood`, sonra küçük tohum). Test aileleri ve H12 hiçbir seçimde
  kullanılmaz. Seçilen köprü, yalnız G12-6 tutarsa demonun serbest Türkçe köprüsü olur; aksi halde `_ek8_s8` kalır.

## Ek 13 — Sözcük sonrası çapası: nedensel ayrıştırıcıda kök tokenı belirsizliği (2027-01-02 16:06, commit bbb1f74 koşudan ÖNCE; Ek 12 tohum 8 testi ve H12 görülmeden)

- **Tetikleyen gözlem (dürüstlük notu):** Ek 10–12'nin TEST sonuçlarında görülen ailelerin (F1–F5) uzun sorularda düşmesi
  (`free_seen_ood` 95,31 → 92,64 → 86,5 / 88,5). Bu gözlem test bölmesinden geldi; teşhis ve tasarım YALNIZ doğrulama bölmesi
  ve eğitim üreteçleriyle yapıldı (keşif, ön kayıtsız teşhisler; ham çıktılar `results/v6/v6_0/diag_seen/`):
  - `research/v6/diag_seq.py --regimes free_seen_ood` (görülen aileler, DOĞRULAMA tohumu, 256 soru): F1 artırma kalıbı
    ("r'yi 2 artır;") olay bulunma oranı Ek 8 s8 %100 → Ek 9 s8 83 → Ek 10 s6 67 → Ek 11 s6 / s7 0 / 11 → Ek 12 s6 / s7 **0 / 0**;
    F3 artırma ("s'ye 2 ekle") 97,5 → 55 → 85 → 65–67 → 47,5–55; F5 kopya ("s'yi p'ye yaz") doğru 94 → 99 → 79 → 94 / 56 → 58 / 85.
    Çıkarma (F1 "azalt") her köprüde bulunuyor.
  - `research/v6/diag_wordend.py` (yalnız eğitim üreteçleri): ekintok " artır", " ekle", " yaz", " kopyala", " ata" kök
    tokenları tek başına tam sözcük, ardından ek tokenı da gelebiliyor (" artır" | "ıp"). Sözcük sonu çapasında olay etiketi
    o tokende yalnız kök yalın kullanıldığında var. Yalın kullanım oranı " artır": Ek 8 havuzu %60 → Ek 10 %38 → Ek 11 %12 →
    **Ek 12 %0**; " yaz" 100 → 37 → 17 → 13; " ekle" 59 → 62 → 26 → 15. " azalt" her üreteçte %100 yalın (ekli biçimleri ayrı
    tokenlanıyor) — çıkarmanın bozulmaması bununla tutarlı.
  - **Mekanizma hipotezi:** ayrıştırıcı nedensel (akış halka tamponu, sağ bağlam yok). Sözcük sonu çapasında "bu token sözcüğün
    sonu mu" sorusunun cevabı ancak sonraki tokende görülür; ayrıştırıcı kök tokenında çoğunluk etiketini öğrenir, ekli
    kullanım çoğaldıkça yalın biçimi atlar.
- **Değişiklik (tek değişken):** `research/v6/nlvars_post.py` — Ek 12 üretecinin AYNI rastgele akışı ve AYNI metinleri
  (`tests/test_v6_ek13.py`, 2/2: metinler aynı, bütün olay konumları tam +1, ad / bildirim konumları aynı); olay, çapa sözcüğünün
  son tokenından SONRAKİ tokende. Çıkarmanın ikinci olayı yine bir sonraki tokende. Değerlendirme kümeleri Ek 12 ile aynı
  (`nlvars_lex.eval_items`; köprü olay konumunu kendisi seçer, cevap doğruluğu çapa kuralından bağımsız).
- **Deney:** Ek 12 ile AYNI reçete (sıcak başlangıç `_ws0_s4`, tohum 6–8, 1.000 adım, `--free_frac 0.5 --name_rule 1 --symtab 2`)
  + `--free_pool 6`; etiket `_ek13` (`research/v6/run_v6_0_ek13.sh`, görev `CINAR_V6_0_EK13`, `ek12_done.txt` bekler). Eğitim içi
  doğrulamaya görülen aileler (`free_seen_ood`, doğrulama bölmesi) eklendi. Test `research/v6/eval_ek12.py --tag _ek13`
  (n=512/rejim; köprü, tavan, aynı eğitimli rastgele işlemci ve işlemcisiz kontroller, yalnız dil modeli; çıktı
  `ek12_test_ek13_s*.json`); H12 `eval_hand12.py` (`ek13_hand.json`). **Taban:** Ek 12'nin üç köprüsü, aynı sorular ve aynı H12.
  Aynı metin + aynı reçete olduğundan Ek 13 − Ek 12 farkı çapa kuralının etkisidir.
- **Kapılar (3 tohum ortalaması; `research/v6/summarize_ek13.py`):** G13-1 `free_seen_ood` ≥ 95 (ana) · G13-2 `lx_new_iid` ve
  `lx_new_ood` her biri ≥ Ek 12 ortalaması − 5 · G13-3 resmî `ood` ≥ 95 · G13-4 H12 köprü ≥ Ek 12 H12 ortalaması − 2,5 (40 soruda
  bir soru). **Hüküm:** PASS = hepsi; PARTIAL = G13-1 ve G13-3 tutar, G13-2 / G13-4'ten biri tutmaz; FAIL = G13-1 ya da G13-3
  tutmaz.
- **Mekanizma tahmini (kapı değil, önceden yazıldı):** doğrulama bölmesinde F1 artırma bulunma oranı üç Ek 13 tohumunun her birinde
  ≥ 90 (Ek 12: 0). Tutmazsa hipotez reddedilir (kapılar tutsa bile raporda yazılır).
- **İddia kuralı:** "Sözcük sonrası çapası görülen-aile gerilemesini giderdi" ifadesi yalnız G13-1 ve mekanizma tahmini birlikte
  tutarsa kullanılır.
- **Seçim:** son adım doğrulama ortalaması (`lx_val_ood`, `free_seen_ood`) (eşitlikte doğrulama `ood`, sonra küçük tohum). Test
  aileleri ve H12 hiçbir seçimde kullanılmaz.
- **Prototip köprüsü:** adaylar = Ek 12'nin seçilen köprüsü (yalnız G12-6 tuttuysa, Ek 12 ön kaydı gereği) ve Ek 13'ün seçilen
  köprüsü (yalnız G13-1 ve G13-3 tutarsa). Adaylardan DOĞRULAMA bölmesinde (`eval_ek12.py --split val`; yalnız `lx_val_ood` ve
  `free_seen_ood` kullanılır) ortalaması yüksek olan demonun serbest Türkçe köprüsü olur; aday yoksa `_ek8_s8` kalır.

## Ek 14 — Uyarlanır çapa: olay yalnız belirsiz kök tokenlarında bir token sağa (2027-01-02 20:15, commit b2eedb9 koşudan ÖNCE; Ek 14'ün hiçbir sonucu görülmeden)

- **Tetikleyen gözlem:** Ek 13 FAIL (`REPORT_V6_0.md` §5.14, `EK13_SUMMARY.md`). Test bölmesinde görülen aileler 80,15, resmî 93,42.
  Tasarım YALNIZ doğrulama bölmesi ve eğitim üreteçleriyle yapıldı:
  - `diag_seq.py` (görülen aileler, DOĞRULAMA bölmesi): sözcük sonrası çapası F1 artırmayı 0 → 83–86, F3 artırmayı → 100 yaptı;
    ama F1+F4 bildirim hedefi hatası (sayı) Ek 12'de 27 / 24 / 38 iken Ek 13'te 147 / 178 / 164, F2 çıkarma 100 → 66–73.
  - `diag_nextname.py` (yalnız eğitim üreteçleri, `diag_seen/event_on_name.json`): Ek 13'te çıkarmanın ikinci olayı %74,8,
    bildirim olayları %9,9 oranında bir değişken adının tokenına düşüyor (Ek 12: %0,8 / %0).
  - **Hipotez:** her olayı kaydırmak belirsizliği çözüyor ama olayı sonraki sözcüğe (çoğu kez bir ada) taşıyıp hedef seçimini
    bozuyor. Kaydırmayı yalnız belirsiz tokenlarla sınırlamak iki etkiyi ayırır.
- **Değişiklik (tek değişken, Ek 12'ye göre):** `research/v6/nlvars_adapt.py`. Ek 12 üretecinin AYNI rastgele akışı ve AYNI
  metinleri. Olay, çapa sözcüğünün son tokenı `research/v6/ambig_tokens.json` listesindeyse bir token sağda, değilse Ek 12'deki
  gibi sözcük sonu tokenında. Çıkarmanın ikinci olayı yine ilkinden bir token sonra.
  - Liste `research/v6/make_ambig.py` ile YALNIZ eğitim üretecinden çıkarıldı (Ek 12 üreteci, tohum 6–8, adım 0–199, 19.200 soru).
    Belirsiz = hem bir çapa sözcüğünün son tokenı hem de bir çapa sözcüğünün iç tokenı olarak geçen token; 23 token (" artır",
    " ekle", " yaz", " kopyala", " ata", " ver", " değiş", " belirle", " seç" ...; rakamlar yok).
  - Ön denetim (eğitim üreteci, tohum 6, 30 adım): olayların SET %1,2 / COPY %8,2 / SWAP %8,1 / ADDI %5,2 / SUB %5,0'ı kayıyor;
    ada düşme oranı SET / COPY / SWAP / ADDI %0, SUB %5,0 (Ek 13: %9,9 / 1,7 / 1,2 / 2,8 / 74,8). Metinler Ek 12 ile 960/960 aynı.
  - `tests/test_v6_ek14.py` (3/3): aynı metinler; her olay ya Ek 12 yerinde (o token belirsiz değil) ya da bir token sağda
    (önceki token belirsiz ya da kaymış bir olayın ardılı); " artır" listede, rakamlar listede değil; değerlendirme kümeleri Ek 12
    ile aynı (`nlvars_lex.eval_items`).
- **Deney:** Ek 12 / Ek 13 ile AYNI reçete (sıcak başlangıç `_ws0_s4`, tohum 6–8, 1.000 adım, `--free_frac 0.5 --name_rule 1
  --symtab 2`) + `--free_pool 7`; etiket `_ek14` (`research/v6/run_v6_0_ek14.sh`, görev `CINAR_V6_0_EK14`). Test
  `eval_ek12.py --tag _ek14` (`ek12_test_ek14_s*.json`), H12 `eval_hand12.py` (`ek14_hand.json`), mekanizma `diag_seq.py`
  (doğrulama bölmesi), prototip için `eval_ek12.py --split val`. **Taban:** Ek 12'nin üç köprüsü (aynı sorular, aynı H12).
  Ek 13 yalnız karşılaştırma için raporlanır.
- **Kapılar (3 tohum ortalaması; `research/v6/summarize_ek14.py`):** Ek 13 ile aynı eşikler, taban Ek 12. G14-1 `free_seen_ood`
  ≥ 95 (ana) · G14-2 `lx_new_iid` ve `lx_new_ood` her biri ≥ Ek 12 ortalaması − 5 · G14-3 resmî `ood` ≥ 95 · G14-4 H12 köprü ≥
  Ek 12 H12 ortalaması − 2,5. **Hüküm:** PASS = hepsi; PARTIAL = G14-1 ve G14-3 tutar, G14-2 / G14-4'ten biri tutmaz; FAIL = G14-1
  ya da G14-3 tutmaz.
- **Mekanizma tahminleri (kapı değil, önceden yazıldı; doğrulama bölmesi, görülen aileler):**
  - M14-a: F1 artırma bulunma oranı üç Ek 14 tohumunun her birinde ≥ 90 (belirsizlik çözüldü).
  - M14-b: F1+F4 bildirim hedefi hatası (sayı) 3 tohum ortalaması ≤ 2 × Ek 12 ortalaması (Ek 12: 29,67 → eşik 59,3) VE F2 çıkarma
    bulunma oranı her tohumda ≥ 95 (kayma hedef seçimini bozmadı).
  - İkisi birlikte tutmazsa hipotez reddedilir (kapılar tutsa bile raporda yazılır).
- **İddia kuralı:** "Uyarlanır çapa görülen-aile gerilemesini giderdi" ifadesi yalnız G14-1, M14-a ve M14-b birlikte tutarsa
  kullanılır.
- **Seçim:** Ek 13 ile aynı (son adım doğrulama ortalaması `lx_val_ood`, `free_seen_ood`; eşitlikte doğrulama `ood`, sonra küçük
  tohum). Test aileleri ve H12 hiçbir seçimde kullanılmaz.
- **Prototip köprüsü:** adaylar = Ek 13'ün seçilen köprüsü (yalnız G13-1 ve G13-3 tuttuysa; tutmadı) ve Ek 14'ün seçilen köprüsü
  (yalnız G14-1 ve G14-3 tutarsa). Adaylardan DOĞRULAMA bölmesinde (`lx_val_ood` ve `free_seen_ood` ortalaması) yüksek olan demonun
  serbest Türkçe köprüsü olur; aday yoksa `_ek8_s8` kalır.
