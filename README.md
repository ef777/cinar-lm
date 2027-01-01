![ÇINAR · Bakır gövdeli, turkuaz yapraklı çınar ağacı](assets/cinar.png)

# ÇINAR · İçinde öğrenilmiş bir işlemci taşıyan, sabit bellekli Türkçe dil modeli

ÇINAR, tek bir tüketici ekran kartında (Intel Arc A770, 16 GB) sıfırdan geliştirilen bir dil modeli mimarisi araştırmasıdır.
İki fikir üzerine kurulu:

1. **Sabit boyutlu iç durum.** Model geçmişi büyüyen bir KV önbelleğinde saklamaz. Yakın geçmişi küçük bir pencerede, eskisini
   matematiksel yapısı olan sabit boyutlu bir durumda (Lie grubu dönmeleri, delta belleği, monoid yuvaları, yığın) tutar.
   1.000 token da okusa 65.000 token da okusa bellek aynı kalır.
2. **Modelin içinde öğrenilmiş bir işlemci.** Dil modeli metni okurken küçük bir sinirsel işlemciye kendi komutlarını gönderir
   (`SET`, `COPY`, `SWAP`, `ADD`, `IF`, döngü…). İşlemci hesabı kesin olarak yürütür, cevabı yine dil modeli yazar.
   Çıkarımda harici Python, sembolik çözücü ya da araç çağrısı yoktur.

**Belgeler:** [V5.2 raporu (PDF, TR)](docs/v5_2/CINAR_V5.2_Rapor_TR.pdf) · [V5.2 report (PDF, EN)](docs/v5_2/CINAR_V5.2_Report_EN.pdf) ·
[V5.2 final karnesi](research/v5_2/V5.2_FINAL.md) · [V6 mimari önerisi](research/v5_2/V6_ARCHITECTURE.md) ·
[V6 ön kaydı](research/v6/DESIGN.md) · [**V6-0 raporu**](research/v6/REPORT_V6_0.md) ([PDF TR](docs/v6_0/CINAR_V6-0_Rapor_TR.pdf) · [PDF EN](docs/v6_0/CINAR_V6-0_Report_EN.pdf)) · [Güncel durum](research/v5_2/CURRENT_STATE.md) · [English summary](#english)

> **Bu bir araştırma prototipidir, sohbet modeli değildir.** İşlemci görevleri kontrollü üreteçlerden gelir (program dili,
> şablonlu Türkçe sorular, parametrik matematik). HumanEval / GSM8K gibi genel benchmark iddiası yoktur. Her deneyin başarı
> ölçütü eğitimden önce yazıldı (`DESIGN*.md`), kararlar 3 tohumla ve test kümesinde verildi, başarısız deneyler silinmeden
> raporlandı. Tablolardaki her sayı ham JSON'dan üretilen özet dosyalarına dayanır.

---

## 1 · Nasıl çalışıyor

```text
 metin ──► ekintok (V = 64.064, Türkçe + kod)
              │
              ▼
 ┌─────────────────────────── CinarV5LM · 161,3M parametre (donmuş) ───────────────────────────┐
 │  dar pencereli dikkat (W = 64, halka tampon)       → son 64 token birebir                   │
 │  Anchored HP-SO(6) Lie katmanları                  → sıra / durum takibi (dönme matrisleri)  │
 │  seyrek delta hipokamp                              → eski bilginin sıkıştırılmış özeti      │
 │  monoid yuvaları + SoftStack                        → atama, iç içe yapı                     │
 │  uyarlamalı gizli düşünme (k adım, sabit nokta durması)                                     │
 └──────────────────────────────┬──────────────────────────────────────────────────────────────┘
                                │ gizli durumlar
                                ▼
 ┌─────────────────────────── işlemci köprüsü (V5.2) ──────────────────────────────────────────┐
 │  ayrıştırıcı: küçük SWA + Horner sayı okuyucu + girinti sayacı + sembol tablosu              │
 │      → her token için komut paketi (işlem, yazmaçlar, sabit)                                 │
 │  DONMUŞ öğrenilmiş çekirdek (~2.800 parametre): 4 yazmaç, karşılaştırma, kontrol yığını,     │
 │      öğrenilmiş program sayacı (104 parametre) + program belleği                             │
 │  kanıt kapısı: işlemci bir komut yürütmediyse dil modeline hiçbir şey eklenmez               │
 └──────────────────────────────┬──────────────────────────────────────────────────────────────┘
                                ▼
                  cevap, dil modelinin kendi çıkış başından
```

* Çekirdeğin geçiş ve taşıma matrisleri rastgele başlatılıp öğrenilir; elle yazılmış bir `ADD/IF/döngü` yürütücüsü yoktur.
  Açıkça belgelenen yapısal önseller: 6-bit ikili yazmaç gösterimi, LSB→MSB tarama yönü, ad kimliği vektörü, kanıt kapısı
  kuralı, rakam bölme.
* Bellek: köprü dahil sabit çekirdek durumu **436.736 bayt** (< 500 KB). 65.536 token boyunca tepe VRAM **353,0 MB** ve sabit.
* Sabit durum sınırsız hatırlama demek değildir. Son 64 token birebir, daha eskisi sıkıştırılmış olarak tutulur. Model 256
  token'lık metinlerle eğitildiği için uzun metinde bellek doyuyor (P9-4); V6 bunu 1.024 token'la eğitimle sınayacak.

---

## 2 · V5.2 sonuçları (test kümesi, 3 tohum, Intel Arc A770)

| Soru | Sonuç | Kontrol | Rapor |
|---|---|---|---|
| Dil modeli işlemciyi metinden sürebiliyor mu? (program dili, Python ve Türkçe) | Köprü, doğru komutlarla beslenen işlemcinin tavanına eşit. Eğitime benzer `97,8 / 97,4`; 2× uzun `92,8 / 95,1`; 8× uzun `86,6 / 85,7`; sayılı sorular `96,7 / 96,9` | Rastgele işlemci `5,5 / 7,0` · işlemcisiz `24,6 / 20,2` | [V5.2a+](results/v5_2/v52a_plus/SUMMARY.md) |
| Döngüler: eğitimde en fazla 8 yineleme, testte 63 | 63 yinelemede Py `99,9` / TR `100`; iç içe, dal içi, art arda döngüler ≥ `98,2`; durma `%100` | Program belleği yok `11,2 / 11,1` · işlemci yok `20,7 / 20,7` | [P3b](research/v5_2/p3_program/REPORT_P3b.md) |
| Doğal Türkçe soru: *"Değişkenler: p=3, q=7 … takas(p, s); r = q … Son durumda s kaçtır?"* (görülmemiş adlar, 2–3× uzun) | **`84,6 ± 3,1`** (eğitime benzer `99,8`) | Yalnız LM `20,5` · aynı gözetimli işlemcisiz `26,2` · rastgele işlemci `22,0` · doğru komutla tavan `98,7` | [P8b](research/v5_2/p8_integrated/REPORT_P8b.md) |
| Gerçek kod (V4 `code_exec`, görülmemiş programlar) | `54,0 ± 5,2` (V5'te aynı modelin içinde `4,2` idi) | İşlemcisiz `21,0` · yalnız LM `5,9` | [P3c-b](research/v5_2/p3c/REPORT_b.md) |
| Dil modeli bozuluyor mu? | Hayır. Türkçe BPB `1,6034` (köprü açık) / `1,6035` (P3b); program olmayan sorularda sonuç köprü kapalıyla aynı | — | [V5.2a](research/v5_2/V5.2a_REPORT.md) · [P8a](research/v5_2/p8_integrated/REPORT_P8a.md) |
| Bellek sabit mi? | 1.024 → 65.536 token tepe VRAM `353,0 MB` sabit; kesin akış motoru tam geçişle aynı çıktı (\|Δlogit\| ≤ 3,7e-5) | V5'in akış motoru durumu parçalar arasında taşımıyordu, düzeltildi | [P9](research/v5_2/p9_stream/REPORT_P9.md) |
| Matematik | Doğrusal denklemde büyük katsayılar `%3–8` → `%99,0`; polinomda görülmemiş ifade yapıları `%100` | Kontroller ≤ `7,7` / `52` | [P7](research/v5_2/p7_math/REPORT.md) |
| Ne kadar etiket gerekiyor? | Programların %2'sinin etiketli olması (4.000 program) tam etiketle aynı sonucu veriyor: cevap `94,1`, doğru işlem zinciri `99,8` | Hiç etiket yokken (yalnız cevap) `9,7` = hep aynı cevabı vermek | [P4](research/v5_2/p4_supervision/REPORT.md) |

Python / Türkçe sütunları "Py / TR" sırasıyladır. Uzunluk katları eğitimdeki en uzun programa (16 komut) göredir.

![Doğal Türkçe değişken soruları](docs/v5_2/fig/nlvars_ladder_tr.png)

**Demo** (CPU, gerçek çıktı): *"Değişkenler: p=3, q=7, r=1, s=9. İşlemler: takas(p, s); r = q; q = (q + 2) mod 10; s = r;
takas(q, r); p = 4; s = (s - 1) mod 10; takas(p, q); r = p. Son durumda s kaçtır?"* → yalnız LM `3` (yanlış), LM + işlemci
`6` (doğru). İşlemcinin metinden çıkardığı 14 komutun hepsi doğru.

---

## 3 · Neler tutmadı

| Deney | Karar | Ne oldu |
|---|---|---|
| V5.2a (ilk ön kayıt) | FAIL | Python IID `91,9 < 95`, sayılar `68 / 40`. Düzeltmeler (rakam bölme, yeniden öğrenilen karşılaştırma) ayrı ön kayıtla V5.2a+ oldu |
| Yalnız cevaptan öğrenme (P4 G4-F0) | FAIL | Ayrıştırıcı ara etiketsiz öğrenemiyor. Cevapla doğrulanan sözde etiketler kısa yola çöküyor (doğru cevap, yanlış zincir: `%0` doğru zincir); cevaptan gradyan ayrıştırıcıyı bozuyor |
| Python'da derin iç içe bloklar (V5.2b, iterasyon 2) | FAIL | Türkçede 13 rejimde `%100`; Python derin iç içe `58,6` (tohuma bağlı kısa yol). Kapı gözetimi kısa yolu kaldırdı ama derinde `72,0`'da kaldı |
| İşlemci güvenilirliği (P2) | FAIL / PARTIAL | Kusursuz çekirdek, başlatma başına 4/15. Çözüm: bir kez eğit, kapsamlı testle sertifikala, dondur |
| Bileşim (P5, V5-B) | FAIL | 4 işlemli bileşimde en iyi `%27,8` (kontrol `32,6`); dört denemede de tutmadı, çizgi kapatıldı |
| Öz-denetim (P6 G6-2) | FAIL | Uyarlamalı düşünme işe yarıyor (+28,5), ama modelin kendi cevabını denetlemesi üç denemede tutmadı |
| Uzun metinde bellek (P9-4) | FAIL | 256 token eğitimin ötesinde delta belleği doyuyor |
| Hız | açık | İşlemci döngüsü Python'da: P3b köprüsüyle soru başına `394 → 1.921 ms`; XPU'da adım adım üretim ~4–6 token/sn |

---

## 4 · Faz karnesi

| Faz | Karar | Rapor |
|---|---|---|
| V5.2a köprü (ön kayıtlı) / Faz B ortak eğitim | FAIL / FAIL (Türkçe tekrarla BPB `1,5964`) | [V5.2a_REPORT.md](research/v5_2/V5.2a_REPORT.md) |
| V5.2a+ program dili köprüsü | P1–P6 PASS, C1 FAIL (tohum 1 çekirdeği) | [SUMMARY](results/v5_2/v52a_plus/SUMMARY.md) |
| P1 sözdizimi (girinti sayacı) | ön kayıtlı FAIL; iterasyon 2 PASS (derinlik 3–8 ≥ `%96`) | [REPORT](research/v5_2/p1_syntax/REPORT.md) |
| P2-W genişlik | PASS (6 → 32 bit, 0 hata) | [REPORT](research/v5_2/p2_core/REPORT_width.md) |
| P3a döngü çekirdeği · P3c-a 8-bit ISA | PASS · PASS | [P3a](research/v5_2/p3_program/REPORT.md) · [P3c-a](research/v5_2/p3c/REPORT_a.md) |
| P3c-b 161M + gerçek kod | PARTIAL | [REPORT_b](research/v5_2/p3c/REPORT_b.md) |
| **P3b 161M + döngülü metin** | **PASS** | [REPORT_P3b](research/v5_2/p3_program/REPORT_P3b.md) |
| **P4 gözetim azaltma** | **PASS**; G4-F0 FAIL | [REPORT](research/v5_2/p4_supervision/REPORT.md) |
| P5 bileşim · P6 uyarlamalı | FAIL · PARTIAL | [P5](research/v5_2/p5_compose/REPORT.md) · [P6](research/v5_2/p6_adaptive/REPORT.md) |
| P7a / P7b / P7c matematik-fizik | iterasyon 2 / Ek 1 PASS (ön kayıtlılar PARTIAL / FAIL / FAIL) | [P7](research/v5_2/p7_math/REPORT.md) |
| P8a kanıt kapısı | PASS | [REPORT_P8a](research/v5_2/p8_integrated/REPORT_P8a.md) |
| P8b doğal Türkçe | ön kayıtlı FAIL; Ek 1 FAIL; **Ek 2 PARTIAL** (`84,6`) | [REPORT_P8b](research/v5_2/p8_integrated/REPORT_P8b.md) |
| V5.2b birleşik 161M · iterasyon 2 | FAIL · FAIL | [REPORT](research/v5_2/v52b/REPORT.md) · [REPORT_it2](research/v5_2/v52b/REPORT_it2.md) |
| P9 bellek / akış | P9-1/2/3 PASS, P9-4 FAIL | [REPORT_P9](research/v5_2/p9_stream/REPORT_P9.md) |

Ön kayıtlı ilk denemelerin çoğu FAIL ya da PARTIAL. Başarıların bir kısmı sonraki iterasyonlardan geliyor; her iterasyon kendi
ön kaydıyla, sonuçlara bakılmadan önce yazıldı.

---

## 5 · V6-0 (tamamlandı) ve sırada: V6

V5.2'den çıkan ders şu: işlemci çalışıyor, ama dil gövdesi zayıf. 161M model yalnızca ~55 milyon Türkçe token gördü.

**V6-0 (2027-01-01, A770'te yerel, ön kayıt [DESIGN_V6_0.md](research/v6/DESIGN_V6_0.md), rapor
[REPORT_V6_0.md](research/v6/REPORT_V6_0.md)):** aynı 161M model sıfırdan değil, kaldığı yerden 9,6 saat, 134 milyon token
daha eğitildi (FineWeb2-HQ Türkçe, Vikipedi, eğitim ve matematik metni, izin verici lisanslı GitHub Python, eski verinin tekrarı).
Hız için aynı matematiği koruyan bloklu dikkat kullanıldı (A770'te 1,68×).

| | 161M | V6-0 |
|---|---|---|
| Türkçe BPB, yeni doğrulama kümesi (düşük iyi) | 1,6496 | **1,1350** |
| Türkçe BPB, eski kanonik doğrulama | 1,6034 | **1,1775** |
| Sentetik kod görevleri, görülmemiş (OOD) | 18,75 | **70,83** |
| NL muhakeme OOD / V3.2 5 nesne k4 / yazmaç | 29,67 / 79,17 / 25,0 | 28,33 / 70,83 / 15,0 |
| 65.536 token'da ek bellek | 0 MB | **0 MB** |
| Köprü, doğal Türkçe değişken soruları OOD (3 tohum) | 84,57 | **88,35** (300 adım sıcak uyarlama) |
| Aynı, en iyi köprüden sıcak başlatıp 1.000 adım (Ek 5, 3 veri sırası) | — | **98,89** (doğrulamayla seçilen köprü: 99,02) |

Sızıntı denetimi düşüşü açıklamıyor (< 0,02 BPB). Durum takibi kalemleri ön kayıtlı eşiklerin tam üstünde kaldı, yani biraz
geriledi. Köprü yeni gövdede uyarlamasız çalışmıyor (21,4); 300 adımlık sıcak uyarlama yetiyor. Eşit ek eğitimli eski-gövde
kontrolü 90,62 verdi: **yeni gövde köprüyü iyileştirmedi**. Köprünün asıl darboğazı, yeni adların ve uzun programların bir arada
geldiği sorularda ayrıştırıcının genellemesi ve bu tohuma bağlı (iyi tohum 98,4, diğerleri 82–86). Ek 5 bunu çözdü: uyarlama
her seferinde doğrulamada en iyi köprüden başlatılınca 3 veri sırasının üçü de %98,4–99,2 verdi (tavanla aynı). Yani iyi
genelleme başlangıç köprüsünden miras geçiyor; üçü aynı başlangıçtan olduğu için bu "her başlatmada çalışır" demek değil.
Model hâlâ doymadı.

* **V6-A (hazır, başlatılmadı):** aynı mimariyle 161M modeli Colab A100'de **8 saat** içinde sıfırdan eğitmek. Hazırlanan
  veri ~3 milyar token: FineWeb2-HQ Türkçe, Türkçe Vikipedi, İngilizce eğitim ve matematik metni, %1 sentetik V3.2 durum takibi
  verisi. Veri Colab'da indirilir. Model işlem başlatma yüküyle sınırlı olduğu için 8 saatte bunun bir kısmı görülür (kaba
  tahmin ~1–2 milyar token, bugünkü ~55 milyonun 20–35 katı); matematiği aynı hızlı delta uygulaması adımı A770'te 1,23×
  hızlandırdı (ön kayıt Ek 2–3). Ana ölçüt (K1): Türkçe BPB `1,6034` → `≤ 1,570`. Ayrıca uzun metinde belleğin doymaması (K3),
  sabit bellek (K4) ve V3.2 durum takibinin korunması (K6). Ön kayıt: [research/v6/DESIGN.md](research/v6/DESIGN.md).
* **V6-B (sonra):** işlemci köprüsü donmuş V6 gövdesine takılır (P8b Ek 2 reçetesi, 3 tohum). Bileşen kararları
  [V6_ARCHITECTURE.md](research/v5_2/V6_ARCHITECTURE.md) içinde: öğrenilmiş program sayacı ve program belleği girer, kanıt
  kapısı varsayılan açık, ayrıştırıcı birkaç bin etiketli örnekle yalnızca ayrıştırma hedefiyle eğitilir (cevaptan gradyan
  yok), bileşim modülü girmez.
* 500M ve üstü ölçekleme V6 sonuçlarından sonra değerlendirilecek.

---

## 6 · Tarihçe

| Sürüm | Ne yapıldı | Öne çıkan sonuç |
|---|---|---|
| v1 | Seri korteks → hipokamp bellek | `S3 64 hamle %80,1`, MQAR `%96,8` |
| v2.1–2.7 | Tam matris `SO(5)`, ikili içerik kapısı, ProtoCE | Gerçek Türkçe + `S3` 1–256 hamle `%100` (3 tohum) |
| v3.0 | Krohn–Rhodes, etiketsiz SSL-ProtoCE | Tersinmez program izlemede DeltaProduct'ın 2,3 katı |
| v3.1 | 150M, eşit bütçeli 6 model kıyası | Eşit tokenda Transformer-150M ve DeltaProduct-150M'den iyi BPB, 111× küçük durum |
| v3.2 | Anchored / Polar HP-SO(n+1) | `S5 4.096 hamle %100`, `S6 1.024 hamle %95,6`, 150M'de 5 nesne 4 hamle `%95,8` |
| v4 | Çok cebirli çekirdekler, 160,5M LM + kod | BPB `1,5934`, NL OOD `%30`, kod IID `%82,5` · [özet](research/v4/V4_MASTER_SUMMARY.md) |
| v5 | Öğrenilmiş işlemci (V5-A), uyarlamalı düşünme, 161M entegrasyon | İşlemci tek başına `%98,8`; 161M içinde kod `%4,2` · [özet](research/v5/V5_MASTER_SUMMARY.md) |
| **v5.2** | İşlemci 161M dil modelinin içinden sürülüyor; döngüler, doğal Türkçe, kesin akış | Bu sayfa · [PDF TR](docs/v5_2/CINAR_V5.2_Rapor_TR.pdf) · [PDF EN](docs/v5_2/CINAR_V5.2_Report_EN.pdf) |

v3.x ve v4 ayrıntıları (Qwen-3B / Bilge-9B kıyasları, S5/S6/S7 uzun ufuk): [research/v4 dalı](https://github.com/ef777/cinar-lm/tree/research/v4) ·
[Teknik rapor TR (v4)](docs/CINAR_Teknik_Rapor_TR.pdf) · [Technical report EN (v4)](docs/CINAR_Technical_Report_EN.pdf).

---

## 7 · Çalıştırma

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests              # birim testleri (CPU)

# demo: doğal Türkçe soru, LM tek başına ve LM + işlemci
python research/v5_2/demo/demo_cinar.py --model PN:p8b_bridge_st_s0 --soru "Değişkenler: p=3, q=7, r=1, s=9. İşlemler: ... Son durumda s kaçtır?"

# P8b Ek 2 (doğal Türkçe köprü): eğitim, test, ham JSON'dan kapılar
python research/v5_2/p8_integrated/train_p8b.py --seed 0 --symtab 2 --tag _st2
python research/v5_2/p8_integrated/eval_p8b.py --seed 0 --part nlvars --n 512 --tag _st2
python research/v5_2/p8_integrated/summarize_p8b.py --tag _st2

# P3b, P4 özetleri ve iki dilli PDF rapor
python research/v5_2/p3_program/summarize_p3b.py
python research/v5_2/p4_supervision/summarize_p4.py
python docs/v5_2/build_v52_report.py               # reportlab + matplotlib gerekir
```

* Ortam: PyTorch XPU (Intel Arc A770, Windows). Bu kartta `nn.TransformerEncoder`, çok indeksli `einsum`, geri yayılımda
  boolean / fancy indeksleme ve XPU'da `.nonzero()` sürücü hatası verdiği için kod `gather` / `index_select` / float maske kullanır.
* Tokenizer: EKİN `ekintok` (V = 64.064). Türkçe veri ve 161M ağırlığı yerel dizinlerden okunur; yollar betiklerin başında.
* V6 eğitimi için Colab defteri ve paket: `research/v6/make_colab.py` üretir; adımlar [research/v6/DESIGN.md](research/v6/DESIGN.md).

**Ağırlıklar**

* V5 (161M gövde + 18 çekirdek): [v5.0-research](https://github.com/ef777/cinar-lm/releases/tag/v5.0-research) ·
  `cinar_160m_v5.pt` SHA-256 `006c9d0384b45fcb4e1a44bf00ff61359883496f6499f22983348df55e690938` · [manifest](results/weights_v5_sha256.txt)
* Önceki sürümler: [v4.0-lm-code](https://github.com/ef777/cinar-lm/releases/tag/v4.0-lm-code) ·
  [v3.2-geometri](https://github.com/ef777/cinar-lm/releases/tag/v3.2-geometri) · [v3.1-akil](https://github.com/ef777/cinar-lm/releases/tag/v3.1-akil) ·
  [v3.0-extensions](https://github.com/ef777/cinar-lm/releases/tag/v3.0-extensions) · [v2.7-final](https://github.com/ef777/cinar-lm/releases/tag/v2.7-final) · [docs/WEIGHTS.md](docs/WEIGHTS.md)
* V5.2 köprü ve çekirdek ağırlıkları henüz yayımlanmadı.

**Depo haritası**

```text
research/v5_2/            V5.2 fazları: her biri DESIGN (ön kayıt) + kod + REPORT
  V5.2_FINAL.md           final karne        V6_ARCHITECTURE.md   V6 bileşen kararları
  p1_syntax … p9_stream   fazlar             demo/                demo betiği
research/v6/              V6 ön kaydı, veri hattı, eğitim betiği, Colab üreteci
research/v5/, research/v4/ önceki sürümler (V5-A çekirdeği, V5-C, V5-F 161M, V4 modülleri)
results/v5_2/             ham JSON sonuçları, otomatik özetler, kuyruk günlükleri
docs/v5_2/                iki dilli PDF rapor, şekiller, rapor üreteci
tests/                    birim testleri
```

Dallar: `main` (v3.2), `research/v4`, `research/v5`, `research/v5.2` korunur; bu dal (`research/v6`) V5.2'nin kapanışını, V6
hazırlığını ve V6-0 devam eğitimini içerir.

---

<a id="english"></a>

## English summary

ÇINAR is a from-scratch research language model built on a single Intel Arc A770 (16 GB). Instead of a growing KV cache it keeps
a fixed-size, mathematically structured state (a 64-token local window, Lie-group rotations, a delta memory, monoid slots, a
stack), so memory stays flat from 1K to 65K tokens. **V5.2** puts a small learned neural processor inside the 161M Turkish model:
while reading, the model emits its own instructions; the frozen processor (~2,800 parameters, random-initialised and learned,
no hand-written executor) runs them exactly; the LM's own head writes the answer. No external Python, solver or tool at inference.

Test-set results, 3 seeds:

* **Program language:** the bridge matches the oracle-instruction ceiling: Py/TR IID 97.8/97.4, 2× length 92.8/95.1, 8× length
  86.6/85.7. Random processor 5.5/7.0.
* **Loops (P3b):** trained on ≤ 8 iterations, runs 63-iteration loops at 99.9/100; nested and in-branch loops ≥ 98.2.
  Without program memory the same model gets ~11.
* **Natural Turkish variable questions (P8b Ext. 2):** unseen names, 2–3× longer: **84.6 ± 3.1** vs LM alone 20.5 and an
  equally-supervised no-processor model 26.2.
* **Real code (P3c-b):** V4 `code_exec` OOD 54.0 (was 4.2 in V5).
* **LM preserved:** Turkish BPB 1.6034 with the bridge on; non-program answers unchanged (evidence gate).
* **Labels (P4):** 2% labelled programs (4,000) match full supervision; learning from final answers alone fails (constant
  baseline): answer signals collapse to shortcuts.

What did not work: deep nested Python blocks (seed-dependent), composition, self-checking, long-context memory saturation, and
speed (the core loop runs in Python).

**V6-0 (done, local A770, [report in Turkish](research/v6/REPORT_V6_0.md)):** the same 161M model was trained for 9.6 more hours
(134M tokens: FineWeb2-HQ Turkish, Wikipedia, educational and math text, permissively licensed GitHub Python, replay of the old
data). Turkish BPB 1.6496 → **1.1350** (new validation set) and 1.6034 → **1.1775** (old canonical set); synthetic code OOD
18.75 → 70.83; memory still flat to 65K tokens. State-tracking scores held just above their pre-registered thresholds (a small
regression). The processor bridge needs a short warm re-adaptation on the new body (21.4 without it, 88.35 after 300 steps), and
an equal-extra-training control on the old body (90.62) shows the new body does not improve the bridge; its bottleneck is the
parser generalising to new names and longer programs at once, which is seed-dependent. Warm-starting every adaptation from
the best validation bridge fixes it: three data orders all reach 98.4–99.2 OOD (equal to the oracle ceiling); the
validation-selected bridge scores 99.02 on test. All three share one initial bridge, so this shows inheritance, not
robustness to any initialisation.

**Next: V6**, the same architecture retrained from scratch on a ~3B-token corpus (Colab A100,
8 h, of which roughly 1–2B tokens fit in the budget; pre-registered in `research/v6/DESIGN.md`), then the processor bridge on the stronger body.
Full reports: [PDF EN](docs/v5_2/CINAR_V5.2_Report_EN.pdf) · [PDF TR](docs/v5_2/CINAR_V5.2_Rapor_TR.pdf).
