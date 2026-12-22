![ÇINAR — a plane tree drawn in copper and turquoise](assets/cinar.png)

# ÇINAR · Türkçe dil modelinde durum takibi

**English summary** — Can a small language model learn Turkish and keep track of an ordered sequence of moves? ÇINAR couples SO(5) rotations, sparse associative memory and local attention. Trained on sequences of up to 8 moves, v2.2 got **91 of 120** final states right at 64 moves. A later dual-gate run improved Turkish prediction but lost this ability. This repository includes both results, the relevant code and a CPU demo. The task uses synthetic symbols. All reported training runs use a single seed.

[Türkçe](#tr) · [English](#en) · [Deneyler / Experiments](docs/EXPERIMENTS.md) · [Architecture](docs/ARCHITECTURE.md) · [JSON](results/)

<a id="tr"></a>

## Türkçe

Üç bardağın üzerinde A, B ve C yazıyor. Önce soldaki iki bardağın, sonra sağdaki ikisinin yerini değiştirirseniz sıra **BCA** olur. Aynı iki işlemi ters sırada yapınca **CAB** elde edersiniz. Modelin doğru cevap verebilmesi için hangi işlemin önce geldiğini hatırlaması gerekir.

ÇINAR'ı bu sorunun daha uzun hâlleriyle ve Türkçe metinlerle birlikte eğittik. Model, hamlelerden sonra yalnızca son dizilimi gördü. Ara durumları etiketlemedik. Türkçe metinler ve semboller aynı eğitim yığınının ayrı satırlarındaydı. Modelden bardaklarla ilgili Türkçe bir paragrafı yorumlamasını istemedik.

### Ne bulduk?

**v2.2**, en fazla 8 hamlelik örneklerden sonra 32 hamlede 117, 64 hamlede 91, 256 hamlede 25 soruyu doğru yanıtladı. Her uzunlukta 120 soru vardı. Altı dizilimden birini rastgele seçmek ortalama 20 doğru verir.

**v2.4'ün ilk çift kapılı koşusunda** Türkçe metin için gereken bit sayısı düştü ama 64 hamlede yalnızca 16 doğru geldi. Aynı ağırlıkları CPU'da 512 yeni soruyla sınadığımızda da 85 doğru aldık. Kapıların başlangıç değerini −1,5’e çıkardığımız ikinci model de aynı 512 soruda 85 doğru yaptı. İki farklı ayarın aynı sonucu vermesi, ilk başarıyı hangi mekanizmanın sağladığı sorusunu açık bırakıyor.

| Eğitim koşusu | Türkçe BPB ↓ | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Tam dikkat](results/lie_s5_lm_s3_t0.json) | 1,7980 | %14,2 | %10,0 | %22,5 | %15,8 | %17,5 | %15,8 |
| [DeltaProduct melez](results/lie_s5_lm_s3_t0.json) | 1,8025 | %15,8 | %18,3 | %14,2 | %18,3 | %17,5 | %16,7 |
| [ÇINAR v2](results/lie_s5_lm_s3_t0.json) | 1,9164 | %100 | %99,2 | %89,2 | %50,8 | %26,7 | %11,7 |
| [ÇINAR v2.1](results/lie_s5_v21_hizli_t0.json) | 1,9808 | %100 | %100 | %93,3 | %72,5 | %39,2 | %16,7 |
| [ÇINAR v2.2](results/v22_tekkapi_adamw_t0.json) | 1,8139 | %100 | %100 | **%97,5** | **%75,8** | %40,8 | %20,8 |
| [v2.4 çift kapı, −3](results/v24_adamw_ikilikapi_t0.json) | 1,7962 | %15,0 | %15,8 | %22,5 | %13,3 | %11,7 | %15,8 |
| [v2.4 çift kapı, −1,5](results/v24_adamw_ikilikapi_b15_t0.json) | 1,7988 | %16,7 | %15,8 | %19,2 | %15,8 | %15,8 | %12,5 |

BPB, modelin gerçek metni tahmin ederken bayt başına harcadığı bit sayısıdır. Düşük değer daha iyidir. Yüzdeler S3 son durum doğruluğunu gösterir. v2.4'te sembol kimlikleri, sözlük boyutu ve test örnekleri değişti. Bu nedenle eski modellerle aradaki küçük BPB farkından üstünlük sonucu çıkarmıyoruz. [Tüm koşular ve sınırlamalar](docs/EXPERIMENTS.md)

![S3 doğruluğunun 8 ile 256 hamle arasında değişimi. v2.2 yüzde 100'den 20,8'e düşüyor.](assets/s3.svg)

### Nasıl çalışıyor?

1. **Durum takibi.** Her sembol beş boyutlu küçük dönmeler üretir. Dönmeleri sırayla uygulamak işlem sırasını koruyabilen bir durum oluşturur.
2. **İlişkisel hafıza.** Model bu durumu seyrek okuma ve yazma yapan hafıza bloğuna iletir. Çift kapılı sürümde iki ayrı sinyal, durumun hafızaya ve doğrudan çıktıya ne kadar katılacağını belirler.
3. **Yerel dikkat.** Aradaki dikkat katmanları yakındaki tokenları işler. Değerlendirme penceresi sekiz tokendır.

[Katmanların matematiği ve sürüm farkları](docs/ARCHITECTURE.md) · [KÖK, EKİN ve DÜŞÜN bağlantıları](docs/RUNNING.md#extras)

### Bilgisayarında dene

Python 3.12 ve CPU ile kontrol edildi. Sanal ortamda aşağıdaki komutları çalıştırabilirsiniz.

```bash
python -m pip install -r requirements.txt
python demo.py
python -m unittest discover -s tests -v
```

Demo, küçük bir modeli 12 adım eğitir ve bir örnek tahmin gösterir. Tahmin yanlış çıkabilir. Kayıtlardaki tam deneyler için [çalıştırma kılavuzuna](docs/RUNNING.md) bakın. Eğitim derlemi, hazır model ağırlıkları ve yerel EKİN dosyaları bu sürümde yer almıyor.

### Henüz neyi bilmiyoruz?

- Türkçe bir belgede rol, yetki veya kural değişimlerini doğru takip edebiliyor mu?
- S3 başarısı farklı eğitim tohumlarında ve ayrılmış sembollerle tekrarlanıyor mu?
- Aynı ağırlıklar hem uzun süreli hatırlama hem durum takibinde başarılı mı? İlk deneylerde bu becerileri ayrı modellerle ölçtük.

Bu sorulardan birini sınarsanız kullandığınız komutu, tohumu, cihazı ve sonuç dosyasını [GitHub Issues](https://github.com/ef777/cinar-lm/issues) üzerinden paylaşabilirsiniz.

---

<a id="en"></a>

## English

### Can a model learn the order of operations?

Start with three cups in order ABC. Swap the left pair, then the right pair. You get BCA. Reverse the two instructions and you get CAB. The operations are the same, but the order changes the answer.

We trained a small language model on Turkish text and synthetic sequences of permutations of three objects, the six elements of S3. Each training batch contained six text rows and two rows of symbolic examples. Each example included the final answer and no intermediate state labels. These are separate tasks sharing a model. The symbolic score does not measure reasoning over Turkish prose.

### Results and interpretation

The [table above](#tr) reports accuracy by number of moves and Turkish web bits per byte (BPB, lower is better). Each length has 120 trials. Uniform guessing among six valid answers gives 16.7%. We score the highest logit over the entire vocabulary.

- **v2.2** reached 97.5% at 32 moves and 75.8% at 64 after training on at most 8. At 256 moves, accuracy fell to 20.8%. Turkish BPB was 1.8139, compared with 1.7980 for the full-attention control.
- **v2.4, two gates initialized at −3**, reached 1.7962 BPB and 13.3% at 64 moves. A [CPU replay](results/cpu_check_double_gate.json) matched the six original scores. On 512 fresh sequences per length the same checkpoint reached 16.6% at 64. [The −1.5 run](results/cpu_check_double_gate_b15.json) also got 85 of those 512 questions right.
- **Interpretation.** The earlier symbol IDs overlapped with the text vocabulary. v2.4 reserves new IDs, changes test examples and changes initialization. The numbers describe individual runs. A matched comparison across seeds is needed to attribute effects to the gates or the optimizer.

### Architecture and reproduction

ÇINAR alternates recurrent memory blocks with local causal attention. Each recurrent block computes a parallel scan of small rotation-based affine updates and passes the result to sparse delta memory. Separate gates can control the path into memory and the direct residual path. [Architecture notes](docs/ARCHITECTURE.md) cover the equations, state accounting and differences between v1 and v2.

Run `python -m pip install -r requirements.txt`, then `python demo.py` and `python -m unittest discover -s tests -v`. The CPU demo uses a tiny vocabulary and trains from scratch. [Running the experiments](docs/RUNNING.md) explains how to supply text, run the full training harness and evaluate checkpoints. Original corpora and weights are excluded. Historical results and later tests are catalogued in the [experiment ledger](docs/EXPERIMENTS.md).

### Related work / İlgili çalışmalar

[Griffin](https://arxiv.org/abs/2402.19427) combines local attention and recurrence. [DeltaProduct](https://arxiv.org/abs/2502.10297) explores products of Householder updates. [Sparse Delta Memory](https://arxiv.org/abs/2607.07386) studies sparse memory addressing. [Lie-SSMs](https://arxiv.org/abs/2610.00329) and [Symmetry in Time](https://arxiv.org/abs/2611.17162) investigate algebraic structure in recurrent memory. We study a particular way to connect these ideas and make no priority or state-of-the-art claim.

[Turkish results graphic](assets/linkedin.png)
