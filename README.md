![ÇINAR · Bakır gövdeli, turkuaz yapraklı çınar ağacı](assets/cinar.png)

# ÇINAR · Geliştirdiğim ilk özgün yapay zekâ mimarisi

**En fazla sekiz hamleyle eğittim. 256 hamle sonra, 512 yeni sorunun tamamına doğru cevap verdi.**

ÇINAR’ı evimde, tek bir ekran kartıyla geliştirdim. Bir dil modeli geçmişteki her adımı önünde açık tutmadan yüzlerce değişikliğin sonucunu takip edebilir mi?

Üç bardağın yerini değiştirdiğim bir oyunla başladım. Modeli üç kez, farklı başlangıçlarla eğittim. Her seferinde 256 hamlelik aynı 120 soruyu sordum. Üçünde de **120’de 120** yaptı. Sonra kaydettiğim modelleri bu kez işlemcide [512 yeni soruyla](results/cpu_replay_256.json) sınadım. Üçü de yine tek bir dizilişi bile kaçırmadı.

En çok gurur duyduğum kısım, ÇINAR’ın eğitimde gördüğünden **32 kat uzun** bir diziyi takip edebilmesi. Üstelik aynı model bir yandan Türkçe metin tahmin etmeyi de öğreniyordu. Ayrı bir dil deneyinde ÇINAR, dört Türkçe metin grubunun dördünde de tam dikkatli KÖK-G’den küçük farklarla öne geçti.

**English summary** · ÇINAR is my first original AI architecture. I built it on a single Intel Arc A770. Trained on up to eight moves, it tracked three objects through 256 moves on all 120 test sequences and 512 fresh sequences in each of three runs. A separate Turkish language model showed small gains across four text collections.

[Türkçe rapor](docs/CINAR_Teknik_Rapor_TR.pdf) · [English report](docs/CINAR_Technical_Report_EN.pdf) · [English](#en) · [Ölçümler / Results](#results) · [Ağırlıklar / Weights](docs/WEIGHTS.md)

<a id="tr"></a>

## Bir model kaç hamle sonrasını takip edebilir?

Masada soldan sağa A, B ve C yazan üç bardak var. Önce soldaki ikisini, sonra sağdaki ikisini değiştirin. Sıra **BCA** olur. Aynı iki hamleyi ters sırada yaparsanız **CAB** elde edersiniz.

Şimdi bunu 256 kez yaptığınızı düşünün. ÇINAR’a hamleleri sembollerle verdim. Eğitimde her dizinin yalnızca sonundaki doğru cevabı gösterdim. Arada bardakların nerede olduğunu modelin kendisi takip etti.

İlk denemelerde kısa dizilerde iyi sonuç alıyordum. Hamle sayısını artırınca model sık sık sırayı kaybediyordu. Beni ileri taşıyan fikir, aynı dizilişe varan farklı yolları eğitim sırasında karşılaştırmak oldu. Örneğin aynı iki bardağı iki kez değiştirmekle hiç oynatmamak aynı yere çıkar. ÇINAR’ın bu iki durumda benzer bir iç durum oluşturmasını ve diğer beş dizilişi bunlardan ayırmasını istedim.

Bu eğitim yöntemine **ProtoCE** diyorum. Model cevap verirken karşılaştırma örneklerine ihtiyaç duymuyor. Ayrıca bir sorunun ardından 48 tokenlık bir Türkçe metin koyup yeni bir 64 hamlelik soru sordum. Üç eğitim tekrarında da model yeni soruların tamamını doğru yanıtladı.

![256 hamlelik 512 yeni soruda doğru sayıları. ÇINAR 512, DeltaProduct 122, Transformer 90.](assets/replay.svg)

### ÇINAR’ın içinde ne var?

Bir bardak yer değiştirdiğinde, o ana kadar oluşan düzeni küçük matrislerde güncelliyorum. Hamleleri farklı sırada uygulamak bu matrisleri de farklı biçimde değiştiriyor. Modelin yakınındaki kelimeleri okuyan dikkat katmanları ve bilgiyi seçerek saklayan bir belleği var. İki kapı, tuttuğu durumun belleğe ve cevaba ne kadar yansıyacağını belirliyor.

Bu tasarımın bir avantajı, hamleler uzadıkça durum için ayrılan alanın aynı kalması. 256 tokenlık örnekte tam dikkatin tuttuğu her 12,7 sayıya karşılık ÇINAR bir sayı tutuyor. Bu karşılaştırma, yalnızca durum ve dikkat önbelleğini kapsıyor.

### Beş bardağa çıkınca ne oldu?

Üç bardakta altı, beş bardakta 120 farklı diziliş var. Beş bardak için ayrı eğittiğim ÇINAR, 32 hamlede 240 sorunun 220’sini doğru yanıtladı. 64 hamlede bu sayı 126’ya indi. Bu sınavda DeltaProduct tam sırayı daha uzun süre korudu. ÇINAR ise 1.024 hamle sonunda bile dizilişin tek mi çift mi olduğunu çoğunlukla ayırt edebildi. Bu iki beceriyi aşağıda ayrı ayrı gösteriyorum.

<p align="center">
  <img src="assets/cinar_s5_five_cups.png" width="490" alt="Beş bardak deneyinde tam diziliş ve parite sonuçları">
</p>

### Türkçe tarafında ne öğrendim?

Web yazıları, ansiklopedi metinleri, haberler ve yazımı bozulmuş metinlerde bir sonraki parçayı tahmin etmeyi ölçtüm. ÇINAR’ın avantajı küçük, özellikle haberlerde iki model birbirine çok yakın. Doğal Türkçe cümlelerle anlatılan değişiklikleri uzun bir belge boyunca izlemek hâlâ açık bir araştırma sorusu.

> **v2.4 notu** · Önceki çift kapılı sürümde yeni bir soru başladığında eski durumun büyük kısmı korunuyordu. Uzun dizilerde doğruluk şans düzeyine yakındı. v2.7’de son durumları ayırt etmeyi eğitim hedeflerine ekledim ve sorular arasındaki geçişi ayrıca sınadım.

<a id="en"></a>

## How far can a model follow a sequence of moves?

I built ÇINAR to see how much history a language model could carry in a fixed amount of state. Small rotation matrices track changes in order, sparse memory stores selected information, and local attention reads nearby tokens. Two learned gates determine how much of that state reaches memory and the output.

Start with three cups labelled A, B and C. Swap the left pair and then the right pair. You get **BCA**. Reverse the instructions and you get **CAB**. The same moves lead to different answers.

We trained ÇINAR on Turkish text and short, symbolic versions of this game in separate rows of the same batch. Each game gave the model the moves and the final order. It had to work out what happened in between.

What helped was comparing different paths to the same answer. Swapping two cups twice, for example, brings you back to where you started. During training, **ProtoCE** encourages states that end in the same order to cluster together while keeping different outcomes distinguishable. This adds no parameters at inference.

All three runs also got all 512 questions right on a fresh CPU replay at 256 moves. Repeating patterns proved harder. A separate test placed 48 Turkish tokens between a previous game and a new 64-move question. Each run answered all 120 new questions correctly.

With five cups, the number of possible orders rises to 120. In this separate experiment, ÇINAR recovered the full order in 220 of 240 trials at 32 moves. DeltaProduct kept the exact order for longer. ÇINAR retained a simpler property, the parity of the permutation, even after 1,024 moves.

We also trained a separate Turkish language model. It improved slightly on KÖK-G across four text collections. The models differ in size and features, and this comparison used one training seed. Following a chain of updates written in natural Turkish remains an open question.

<a id="results"></a>

## Ölçümler / Results

[Türkçe deney günlüğü](docs/DENEY_GUNLUGU_TR.md) · [Experiment ledger](docs/EXPERIMENTS.md) · [JSON](results/) · [Architecture](docs/ARCHITECTURE.md)

### 1 · Türkçe ve üç bardak / Turkish and three objects (S3)

Her uzunlukta 120 soru. Tabloda tam diziliş doğruluğu (%) ve Türkçe web verisinde bayt başına bit sayısı (BPB) var. Düşük BPB daha iyi. / Each length uses 120 trials. Accuracy is exact match over the full vocabulary. Lower BPB is better.

| Model | BPB ↓ | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [ÇINAR + ProtoCE](results/v27_proto_000_05_t0.json) · seeds [0](results/v27_proto_000_05_t0.json), [1](results/v27_proto_000_05_t1.json), [2](results/v27_proto_000_05_t2.json) | 1.8028 | 100 | 100 | 100 | 100 | 100 | **100** |
| [Hybrid DeltaProduct + ProtoCE · pre-projection](results/v27_dp_proto_durum_t0.json) | 1.8049 | 85.83 | 51.67 | 35.00 | 30.00 | 31.67 | 23.33 |
| [Hybrid DeltaProduct + ProtoCE · block](results/v27_dp_proto_t0.json) | 1.8040 | 15.83 | 16.67 | 19.17 | 17.50 | 15.00 | 10.83 |
| [Hybrid DeltaProduct](results/v27_dp_kontrol_t0.json) | 1.8029 | 21.67 | 15.83 | 13.33 | 19.17 | 17.50 | 13.33 |
| [Transformer + ProtoCE](results/v27_duz_proto_t0.json) | **1.7924** | 22.50 | 14.17 | 16.67 | 20.00 | 16.67 | 0.00 |
| [Transformer](results/v27_duz_kontrol_t0.json) | 1.7963 | 22.50 | 14.17 | 16.67 | 15.83 | 14.17 | 15.00 |

- **Yeni sorular / Fresh CPU replay** · [512 örnekte doğru sayısı / Correct out of 512](results/cpu_replay_256.json) — ÇINAR 512, 512, 512 · DeltaProduct + ProtoCE (pre-projection) 122 · Transformer 90 · Transformer + ProtoCE 0. Same trained weights, new sequences.
- **Tekrarlı diziler / Repeating patterns** · 256 hamlelik ayrı testte üç model sırasıyla 246, 214 ve 229 soruyu doğru yanıtladı (her biri 258 üzerinden). / Mean accuracy on periodic inputs was **89.02%**.
- **Bellek / State** · 256 tokenda 41.360 ve 524.288 sayı (12,7 kat). / Estimated recurrent state plus local KV entries versus full attention at 256 tokens. This excludes weights, working buffers and training memory.
- **Kapsam / Scope** · ÇINAR satırı üç eğitimin ortalaması, diğer satırlar tek eğitim. / Only the first row averages three runs. The auxiliary loss reads different representations across architectures.

### 2 · Beş bardak / Five objects (S5)

Türkçe içermeyen ayrı deney. Eğitimde en fazla 16 hamle. Son sütun tek/çift ayrımını, diğer sütunlar tam dizilişi ölçer. / Separate symbolic models trained on up to 16 moves. Only the last column measures parity. All figures are percentages.

| Model + ProtoCE | 16 | 32 | 64 | 128 | 256 | 512 | 1024 | Parity @ 1024 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [ÇINAR](results/s5_cinar_gen5_t0.json) | 100 | 91.67 | 52.50 | 15.00 | 2.92 | 1.25 | 2.08 | **97.08** |
| [DeltaProduct](results/s5_dp_gen5_t0.json) | 100 | 100 | **99.58** | 93.75 | 83.33 | 55.42 | **15.42** | 53.33 |
| [Transformer](results/s5_duz_gen5_t0.json) | 94.58 | 0.83 | 0.42 | 0.42 | 0.42 | 0.42 | 0.83 | 57.92 |

[120 olası hamle / All 120 moves](results/s5_cinar_tam120_L2_t0.json) · Yalnızca 1–2 hamleyle eğitilen ayrı ÇINAR modelinin son kaydı / Final checkpoint trained on lengths 1–2 only — 4 → 90.83%, 8 → 65.42%, 16 → 42.08%, 32 → 16.25%.

### 3 · Türkçe dil modeli / Turkish language modeling

| Model · BPB ↓ | Web | Wiki | Haber / News | Bozuk / Noisy |
|---|---:|---:|---:|---:|
| [KÖK-G](results/kokg_t0.json) | 1.2126 | 1.2453 | 1.5118 | 2.1203 |
| [ÇINAR](results/cinar_v2_t0.json) | 1.2080 | 1.2420 | 1.5116 | 2.1183 |
| [KÖK-G · fast memory](results/hizli_kokg_t0.json) | 1.1927 | 1.2373 | 1.3606 | 2.0880 |
| [ÇINAR · fast memory](results/hizli_cinar_v2_t0.json) | 1.1891 | 1.2345 | 1.3602 | 2.0855 |

İlk iki ve son iki satırı kendi aralarında karşılaştırın. Hızlı bellek deneyinde ilk 300 bin bayt ayar seçimine ayrılıyor. / Compare rows within each pair. Fast memory reserves a calibration prefix, so its evaluation region differs. Both static baselines for that region are in the reports.

### 4 · Krohn–Rhodes: Tersinir takas + üzerine yazma + koşullu dallanma / Irreversible state & branching

Üç yazmaçlı (`a, b, c ∈ {0,1,2}`, 27 durum, rastgele şans `%3,70`) program izleme sınavı. Komutlar tersinir grup işlemleri (`SWAP`, `INC`), seçici üzerine-yazma (`SET`) ve koşullu dallanmayı (`IF`) birleştirir. Eğitim en fazla **12 komut**, sıfır ara adım etiketi. / 27-state 3-register program tracing combining reversible ops (`SWAP`, `INC`), selective overwrites (`SET`), and conditional branches (`IF`), trained on `L ≤ 12` with zero intermediate labels (`3.70%` chance).

| Model (`max_uz=12`, 3.000 adım) | MIX 12 | MIX 64 | **MIX 256** | **OVR 64** (`A`) | BRN 32 | CARRY 256 |
|---|---:|---:|---:|---:|---:|---:|
| [ÇINAR doğal / native](results/kr_cinar_kontrol_t0.json) | 86.7 | **50.4** | **50.4** | **97.4** (98.9) | 23.0 | 3.3 |
| [ÇINAR + ProtoCE](results/kr_cinar_proto_t0.json) | 78.5 | 44.4 | 34.8 | 95.2 (**100.0**) | 18.9 | 2.6 |
| [DeltaProduct + ProtoCE](results/kr_dp_proto_t0.json) | **97.0** | 48.1 | 21.9 | 87.0 (100.0) | **27.8** | 4.8 |
| [Transformer + ProtoCE](results/kr_duz_proto_t0.json) | 84.1 | 15.9 | 8.9 | 58.9 (100.0) | 10.0 | 3.7 |

ÇINAR `64 → 256` komut arasında bozulmadan `%50,4` sabit kaldı (DeltaProduct'ın 2,3 katı, Transformer'ın 5,7 katı) ve 64 adımlı seçici üzerine-yazmada (`OVR 64`) `%97,4` aldı. Buna karşın kuyrukta hiç `SET` sıfırlaması olmadan 256 adım boyunca iç içe koşullu dallanma (`CARRY 256`) tüm modellerde `%3–5` şans düzeyinde kaldı. / ÇINAR stayed flat at `50.4%` from 64 to 256 instructions (`2.3×` DeltaProduct, `5.7×` Transformer) and reached `97.4%` on 64-step selective overwrite (`OVR 64`). Unreset 256-step nested branching (`CARRY 256`) remained at random chance (`3–5%`) across all four models.

### 5 · Etiketsiz / Görev-işaretsiz `SSL-ProtoCE` / Label-free self-supervised `SSL-ProtoCE`

v2.7'deki `=` işaretçisini ve 6 sınıf kimliğini eğitimden tamamen kaldırdık. Model yalnızca kendi kestirim entropisi düşük (`H_t < 1,95`) konumlarda aynı ham sonraki tokenı tahmin eden iç durumları grupladı (`V = 64.064`, 2.000 adım, 0 çıkarım adaptörü). / Removing the `=` marker and class list entirely, entropy-gated `SSL-ProtoCE` (`H_t < 1.95`) groups states predicting the same raw next token blindly across all 64,064 tokens.

| Kol / Arm (`V=64.064`, 2.000 adım) | Görev işareti / Marker | TR BPB ↓ | 8h | 16h | 64h | **256h** | Dolgu / Filler |
|---|---|---:|---:|---:|---:|---:|---:|
| [Naif kör `SSL-ProtoCE`](results/ssl_nexttok_05_t0.json) | Yok / None | 1.8600 | 35.0 | 32.5 | 0.0 | 18.3 | 12/120 |
| [Entropi-kapılı `0.02<H<1.95`](results/ssl_ent_kapi_t0.json) | Yok / None | 1.8335 | 100.0 | 98.3 | 75.8 | 29.2 | 84/120 |
| [**Entropi-kapılı `H<1.95`**](results/ssl_ent_kapi_tam_t0.json) | **Yok / None** | **1.8346** | **100.0** | **100.0** | **100.0** | **100.0** | 66/120 |
| [Saf Türkçe + `SSL-ProtoCE`](results/ssl_saf_tr_ssl_t0.json) vs [Kontrol](results/ssl_saf_tr_kontrol_t0.json) | Yok / None | 1.7978 vs **1.7505** | — | — | — | — | — |

Entropi-kapılı `SSL-ProtoCE` hiçbir görev işareti olmadan 256 hamlede `%100,0` (120/120) elde etti; ancak Türkçe dolgu sonrası sıfırlamada (`66/120`) gözetimli `ProtoCE`'nin (`120/120`) gerisinde kaldı ve saf Türkçe metinde kapısız `SSL` BPB'yi `+0,047` yükseltti. / Entropy-gated `SSL-ProtoCE` reached `100.0%` at 256 moves with zero task markers or class labels, though Turkish-filler reset (`66/120`) trailed supervised `ProtoCE` (`120/120`) and ungated `SSL` degraded pure Turkish BPB by `+0.047`.

### 6 · Temiz Türkçe ölçeklenme: `ÇINAR-59M` → `ÇINAR-150M` / Clean Turkish scaling & SFT

Tek Intel Arc A770 16GB üzerinde filtrelenmiş `55M` Türkçe Vikipedi/metin derleminden eşit bütçeyle (`14,75M` ön-eğitim tokenı + `1.400` adım Türkçe Soru-Cevap SFT) iki ölçek eğitildi. / Two clean-corpus ÇINAR scales trained under an identical `14.75M`-token pre-training budget + `1,400`-step Turkish Q&A SFT on a single Intel Arc A770 16GB.

| Model | Parametre | Boyut (`d, n, h`) | Sabit `O(1)` durum | Temiz Val BPB ↓ | SFT Val Loss ↓ | Kayıt / Record |
|---|---:|---|---:|---:|---:|---|
| `ÇINAR-Sohbet 59M` | `59,13M` | `512, 8, 8` | `328.480` | `1.4627` | `5.4396` | [JSON](results/cinar_sohbet_59m_ornekler.json) |
| **`ÇINAR-150M`** | **`151,85M`** | **`832, 12, 13`** | **`738.480`** | **`1.4403`** (`-0.0224`) | **`5.2685`** (`-0.1711`) | [JSON](results/cinar_150m_ornekler.json) |

`ÇINAR-150M` yalnızca `3,94 GB` tepe VRAM (`B=6`) ile kararlı biçimde eğitildi ve her kontrol noktasında `59M`'den daha düşük BPB verdi (`T=4096` Tam-Dikkat KV-önbelleğinden **110× küçük** sabit durum). Dürüst not: `14,75M` token (~`0,1` token/parametre) sohbet tonunu ve konu uyumunu kazandırsa da olgusal dünya bilgisi için hâlâ çok küçüktür; bu yüzden canlı soru-cevapta somut tarih/coğrafya olgularında halüsinasyon sürmektedir. / `ÇINAR-150M` trained stably at `3.94 GB` peak VRAM (`B=6`, `110×` smaller fixed state than `T=4096` Full Attention) and beat `59M` monotonically across every checkpoint. Honest caveat: `14.75M` pre-training tokens (~`0.1` tok/param) establish Turkish conversational flow and topic alignment, but remain far too small for reliable world-fact recall (factual hallucinations persist in live Q&A).

## Kod ve ağırlıklar / Code and weights

[Çalıştırma kılavuzu / Guide](docs/RUNNING.md) · [v2.7 Release](https://github.com/ef777/cinar-lm/releases/tag/v2.7-final) · [v3.0 Extensions Release](https://github.com/ef777/cinar-lm/releases/tag/v3.0-extensions) · [SHA-256](results/weights_sha256.txt) · [v3.0 SHA-256](results/weights_v30_sha256.txt)

```bash
python -m pip install -r requirements.txt
python demo.py
python -m unittest discover -s tests -v
```

Demo küçük bir modeli sıfırdan eğitir. Yayımlanan ağırlıkları sınamak için / To replay a published checkpoint on CPU with the original 120 sequences, run

```bash
gh release download v2.7-final -p v27_proto_000_05_t0.pt -D checkpoints
python evaluate_s3.py checkpoints/v27_proto_000_05_t0.pt --lengths 256
python evaluate_s3.py checkpoints/v27_proto_000_05_t0.pt --lengths 256 --split cinar_release_check_01 --count 512
```

[Model](s3_model.py) · [ProtoCE](sinav_v27_proto.py) · [Controls](sinav_v27_bazlar.py) · [S5](sinav_s5_kesin.py) · [Krohn–Rhodes](sinav_krohn_rhodes.py) · [SSL-ProtoCE](sinav_ssl_proto.py) · [59M/150M Sohbet](cinar_sohbet.py) · [Türkçe / Turkish LM](cinar.py) · [Fast memory](hizli_bellek.py)

Türkçe eğitim derlemi ve ek dil tabloları ayrı kaynaklar gerektiriyor. / The original Turkish corpus, tokenizer and lookup tables are external. The S3 replay needs only the checkpoint and the code in this repository.
