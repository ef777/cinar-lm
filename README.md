# ÇINAR v2.7

**Eğitimde en fazla 8 hamle gören ÇINAR, 256 hamlenin sonunda üç bardağın sırasını 120 soruda da doğru buldu.** Modeli üç kez farklı başlangıçlarla eğittik. Aynı soruları her seferinde yeniden sorduk. Sonuç üçünde de aynıydı. Ardından [512 yeni soruyla](results/cpu_replay_256.json) tekrar denedik. Üç model de 512 sorunun 512’sini doğru yanıtladı.

Bu deneyi Türkçe metinlerle birlikte, tek bir Intel Arc A770 ekran kartında yaptık. Ayrı bir Türkçe dil deneyinde de ÇINAR, karşılaştırdığımız tam dikkatli modelden dört metin grubunun dördünde biraz daha iyi tahminler yaptı.

**English summary** · Trained on sequences of up to eight moves, ÇINAR correctly tracked three objects through 256 moves on all 120 test sequences in each of three training runs. A separate Turkish language model showed small gains across four text collections.

[Türkçe rapor](docs/CINAR_Teknik_Rapor_TR.pdf) · [English report](docs/CINAR_Technical_Report_EN.pdf) · [English](#en) · [Ölçümler / Results](#results) · [Ağırlıklar / Weights](docs/WEIGHTS.md)

<a id="tr"></a>

## Bir model kaç hamle sonrasını takip edebilir?

Masada soldan sağa A, B ve C yazan üç bardak var. Önce soldaki ikisini, sonra sağdaki ikisini değiştirin. Sıra **BCA** olur. Aynı iki hamleyi ters sırada yaparsanız **CAB** elde edersiniz.

Şimdi bunu 256 kez yaptığınızı düşünün. Biz ÇINAR’a hamleleri sembollerle verdik. Eğitimde her dizinin yalnızca sonundaki doğru cevabı gösterdik. Arada bardakların nerede olduğunu modelin kendisi takip etti.

İlk denemelerde kısa dizilerde iyi sonuç alıyorduk. Hamle sayısını artırınca model sık sık sırayı kaybediyordu. Bizi ileri taşıyan fikir, aynı dizilişe varan farklı yolları eğitim sırasında karşılaştırmak oldu. Örneğin aynı iki bardağı iki kez değiştirmekle hiç oynatmamak aynı yere çıkar. ÇINAR’ın bu iki durumda benzer bir iç durum oluşturmasını ve diğer beş dizilişi bunlardan ayırmasını istedik.

Bu eğitim yöntemine **ProtoCE** diyoruz. Model cevap verirken karşılaştırma örneklerine ihtiyaç duymuyor. Ayrıca bir sorunun ardından 48 tokenlık bir Türkçe metin koyup yeni bir 64 hamlelik soru sorduk. Üç eğitim tekrarında da model yeni soruların tamamını doğru yanıtladı.

### Beş bardağa çıkınca ne oldu?

Üç bardakta altı, beş bardakta 120 farklı diziliş var. Beş bardak için ayrı eğittiğimiz ÇINAR, 32 hamlede 240 sorunun 220’sini doğru yanıtladı. 64 hamlede bu sayı 126’ya indi. Bu sınavda DeltaProduct tam sırayı daha uzun süre korudu. ÇINAR ise 1.024 hamle sonunda bile dizilişin tek mi çift mi olduğunu çoğunlukla ayırt edebildi. Bu iki beceriyi aşağıda ayrı ayrı gösteriyoruz.

### Türkçe tarafında ne öğrendik?

Web yazıları, ansiklopedi metinleri, haberler ve yazımı bozulmuş metinlerde bir sonraki parçayı tahmin etmeyi ölçtük. ÇINAR’ın avantajı küçük, özellikle haberlerde iki model birbirine çok yakın. Doğal Türkçe cümlelerle anlatılan değişiklikleri uzun bir belge boyunca izlemek hâlâ açık bir araştırma sorusu.

> **v2.4 notu** · Önceki çift kapılı sürümde yeni bir soru başladığında eski durumun büyük kısmı korunuyordu. Uzun dizilerde doğruluk şans düzeyine yakındı. v2.7’de son durumları ayırt etmeyi eğitim hedeflerine ekledik ve sorular arasındaki geçişi ayrıca sınadık.

<a id="en"></a>

## How far can a model follow a sequence of moves?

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

## Kod ve ağırlıklar / Code and weights

[Çalıştırma kılavuzu / Guide](docs/RUNNING.md) · [Model dosyaları / Release](https://github.com/ef777/cinar-lm/releases/tag/v2.7-final) · [SHA-256](results/weights_sha256.txt)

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

[Model](s3_model.py) · [ProtoCE](sinav_v27_proto.py) · [Controls](sinav_v27_bazlar.py) · [S5](sinav_s5_kesin.py) · [Türkçe / Turkish LM](cinar.py) · [Fast memory](hizli_bellek.py)

Türkçe eğitim derlemi ve ek dil tabloları ayrı kaynaklar gerektiriyor. / The original Turkish corpus, tokenizer and lookup tables are external. The S3 replay needs only the checkpoint and the code in this repository.
