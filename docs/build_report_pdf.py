"""Build both technical reports from paired text and JSON records."""
from pathlib import Path
from statistics import mean
import json
import pymupdf as pdf
from matplotlib import get_data_path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "results"
FONT_DIR = Path(get_data_path()) / "fonts" / "ttf"
FONTS = {key: pdf.Font(fontfile=str(FONT_DIR / (name + ".ttf")))
         for key, name in [("regular", "DejaVuSans"), ("bold", "DejaVuSans-Bold"),
                           ("serif", "DejaVuSerif")]}
INK, TEAL, GRAY, RULE, PALE, COPPER = ("#172B33", "#006758", "#48626A", "#C8D7D6", "#E9F5F1", "#AC4A22")


def color(h):
    return tuple(bytes.fromhex(h[1:])[j] / 255 for j in range(3))


def record(key):
    return json.loads((DATA / (key + ".json")).read_text(encoding="utf-8-sig"))


class Report:
    def __init__(self, tr):
        self.tr = tr
        self.doc = pdf.open()
        self.md = []
        self.doc.set_metadata({"author": "Efe", "title": "ÇINAR v3.0 · " + self.t("Teknik rapor", "Technical report")})

    def t(self, tr, en):
        return tr if self.tr else en

    def num(self, v, digits=2):
        s = f"{v:.{digits}f}"
        return s.replace(".", ",") if self.tr else s

    def text(self, x, y, s, size=10, font="regular", ink=INK, right=False):
        width = FONTS[font].text_length(s, fontsize=size)
        x -= width if right else 0
        assert x >= 35 and x + width <= 560, (s, x, width)
        self.page.insert_text((x, y), s, fontsize=size, fontname=font, color=color(ink))

    def box(self, x, y, w, h, ink):
        self.page.draw_rect((x, y, x+w, y+h), color=None, fill=color(ink))

    def start(self, title):
        p = self.page = self.doc.new_page(width=595, height=842)
        n = len(self.doc)
        for k, font in FONTS.items():
            p.insert_font(fontname=k, fontbuffer=font.buffer)
        self.box(44, 34, 16, 4, TEAL)
        self.text(69, 40, "ÇINAR    /    3.0", 10, "bold", TEAL)
        self.text(551, 40, self.t("TEKNİK RAPOR", "TECHNICAL REPORT") + f"     /     {n:02d}", 9, "bold", GRAY, True)
        self.box(44, 55, 507, .7, RULE)
        self.text(44, 99, title, 23, "serif")
        self.box(44, 787, 507, .7, RULE)
        self.text(44, 806, "Efe    /    " + self.t("Aralık 2026", "December 2026"), 9, ink=GRAY)
        self.text(551, 806, "github.com/ef777/cinar-lm", 9, "bold", TEAL, True)
        p.insert_link({"kind": pdf.LINK_URI, "from": pdf.Rect(380, 790, 551, 815),
                       "uri": "https://github.com/ef777/cinar-lm"})
        self.y = 127
        self.md.append("## " + title)

    def para(self, s, lead=False):
        size = 12.2 if lead else 10.6
        line = ""
        for word in s.split() + [None]:
            candidate = (line + " " + (word or "")).strip()
            if word and FONTS["regular"].text_length(candidate, fontsize=size) < 505:
                line = candidate
            else:
                self.text(44, self.y, line, size, ink=TEAL if lead else INK)
                self.y += size * 1.52
                line = word
        self.y += 10
        self.md.append(s)
        self.check()

    def check(self):
        assert self.y < 801, (len(self.doc), self.y)

    def heading(self, s):
        self.text(44, self.y+6, s, 12.2, "bold")
        self.y += 28
        self.md.append("### " + s)

    def table(self, headers, rows, first=150, highlights=()):
        matrix = [headers] + rows
        width = (507-first)/(len(headers)-1)
        self.y -= 6
        for i, row in enumerate(matrix):
            assert len(row) == len(headers)
            if i == 0 or i in highlights:
                self.box(44, self.y, 507, 23, TEAL if not i else PALE)
            self.box(44, self.y+22.8, 507, .45, RULE)
            for j, cell in enumerate(row):
                font = "bold" if not i or i in highlights else "regular"
                assert FONTS[font].text_length(cell, fontsize=9) < (width if j else first)-8, cell
                self.text(51 if not j else 44+first+j*width-6, self.y+15, cell, 9, font,
                          "#FFFFFF" if not i else INK, bool(j))
            self.y += 23
        self.y += 25
        lines = ["| " + " | ".join(row) + " |" for row in matrix]
        lines.insert(1, "|---|" + "---:|" * (len(headers)-1))
        self.md.append("\n".join(lines))
        self.check()

    def bars(self, pairs, maximum, suffix):
        for i, (name, value) in enumerate(pairs):
            ink = TEAL if i == 0 else COPPER if i == 1 else GRAY
            self.text(44, self.y+2, name, 10, "bold", ink)
            self.box(213, self.y-7, 258, 10, PALE)
            if value:
                self.box(213, self.y-7, 258*value/maximum, 10, ink)
            self.text(551, self.y+2, str(value)+suffix, 10, "bold", ink, True)
            self.y += 25
        self.y += 9
        self.md.append("\n".join("- " + name + " · " + str(value) + suffix for name, value in pairs))
        self.check()

    def finish(self):
        stem = self.t("CINAR_Teknik_Rapor_TR", "CINAR_Technical_Report_EN")
        self.doc.set_toc([[1, part[3:], i] for i, part in enumerate(
            [s for s in self.md if s.startswith("## ")], 1)])
        self.doc.subset_fonts()
        self.doc.save(str(HERE / (stem + ".pdf")), garbage=4, deflate=True)
        self.doc.close()
        title = self.t("ÇINAR v3.0 · Deney günlüğü", "ÇINAR v3.0 · Experiment ledger")
        links = f"[README](../README.md) · [PDF]({stem}.pdf) · [JSON](../results/) · [Model](ARCHITECTURE.md) · [Code](RUNNING.md) · [Weights](WEIGHTS.md) · [CPU](../results/audit/) · [Q&A](ANSWERS.md)"
        archive = self.t("Önceki deneylerin arşivi", "Historical experiment notes")
        history = f"[{archive}](https://github.com/ef777/cinar-lm/tree/e9b3c41/docs)"
        md = "\n\n".join(["# " + title, links] + self.md + [history])
        (HERE / self.t("DENEY_GUNLUGU_TR.md", "EXPERIMENTS.md")).write_text(md+"\n", encoding="utf-8", newline="\n")


def build(tr=False):
    r = Report(tr)
    t, f = r.t, r.num
    p, h = r.para, r.heading
    seeds = [record("v27_proto_000_05_t" + str(i)) for i in range(3)]
    replay = record("cpu_replay_256")
    assert all(set(s["s3_test"].values()) == {100} for s in seeds)
    assert all(x["s3"]["256"]["correct"] == 512 for x in replay[:3])
    r.start(t("Sekiz hamleden 256 hamleye", "From eight moves to 256"))
    p(t("ÇINAR, üç nesnenin yerini 256 hamle boyunca izledi. Üç ayrı eğitimde de aynı 120 sorunun tamamını doğru yanıtladı. Yeni 512 soruda da her üç model tam puan aldı.",
        "ÇINAR tracked three objects through 256 moves. Each of three training runs got all 120 test sequences right. A fresh CPU evaluation produced the same result on 512 new sequences."), True)
    h(t("Sırayı bilmek neden önemli?", "Why does order matter?"))
    p(t("A, B ve C yazılı üç bardak düşünün. Soldaki iki bardağı, ardından sağdaki ikisini değiştirirseniz BCA elde edersiniz. Hamleleri ters sırada yaparsanız sonuç CAB olur. Modelin işi, yalnızca hamleleri görerek altı olası dizilişten doğru olanı bulmak.",
        "Take three cups labelled A, B and C. Swapping the left pair and then the right pair gives BCA. Reversing the instructions gives CAB. Given the moves, the model must predict which of six orders remains at the end."))
    p(t("Eğitimde en uzun soru sekiz hamleydi. Ara dizilişlere etiket vermedik. Her eğitim grubunda altı satır Türkçe metin, iki satır sembolik soru vardı. Model iki işi aynı ağırlıklarla öğrendi. Bardakların hareketleri özel sembollerle yazıldı.",
        "Training sequences contained at most eight moves. Only the final order was labelled. Each batch contained six rows of Turkish text and two rows of symbolic questions. The same weights learned both tasks. Special tokens represented the moves."))
    h(t("Yeni sorular · 256 hamlede doğru tahmin sayısı", "Fresh questions · correct predictions at 256 moves"))
    names = [t("ÇINAR · her tekrar", "ÇINAR · each run"), "DeltaProduct + ProtoCE", "Transformer", "Transformer + ProtoCE"]
    r.bars([(n, replay[i]["s3"]["256"]["correct"]) for n, i in zip(names,[0,3,4,5])], 512, " / 512")
    p(t("DeltaProduct için çıkış izdüşümünden önceki okumayı kullandık. Karşılaştırma modelleri birer kez eğitildi. Cevap, 64.064 seçenek içindeki en yüksek puanla belirlendi. Altı geçerli cevaptan rastgele seçimin başarı olasılığı %16,67.",
        "The DeltaProduct variant uses a pre-projection readout. Each comparison model has one training run. We score the highest logit over 64,064 tokens. Choosing randomly among the six valid answers would give 16.67% accuracy."))
    h(t("Sonucun kapsamı", "Scope of the result"))
    p(t("Tekrarlanan hamle örüntülerinde başarı ortalama %89,02’ye indi. Beş nesne ve Türkçe dil kalitesi için ayrıca eğitilen modelleri sonraki bölümlerde inceliyoruz. Tüm eğitimler bir Intel Arc A770 üzerinde yapıldı.",
        "Average accuracy fell to 89.02% on repeated move patterns. The five-object and Turkish language experiments below used separately trained models. Training ran on one Intel Arc A770."))
    r.page.insert_image(pdf.Rect(138,610,457,770), filename=str(HERE.parent / "assets" / "cinar.png"))
    r.start(t("ÇINAR durumu nasıl saklıyor?", "How ÇINAR stores state"))
    p(t("İki farklı hamle dizisi aynı sonuca ulaşabilir. Eğitimde bu dizilerin iç durumlarını birbirine yaklaştırmak tek başına yetmedi. Farklı sonuçları da birbirinden ayırmak gerekiyordu.",
        "Different sequences can end in the same order. Training similar outcomes to have similar states was insufficient. The model also needed a reason to separate different outcomes."), True)
    h(t("Dönme, sıfırlama ve okuma", "Rotation, reset and readout"))
    p(t("Dört katmanlı S3 modelinde iki bellek katmanı yerel dikkatle dönüşümlü çalışıyor. Her bellek katmanında sekiz küçük matris var. Her giriş, matris başına on açı ve bir tutma katsayısı üretiyor. Beş turda uygulanan on düzlem dönmesi Q matrisini oluşturuyor.",
        "The four-layer S3 model alternates two memory blocks with local attention. Each memory block keeps eight small matrices. Every input produces ten angles and a retention coefficient per matrix. Ten plane rotations in five rounds form Q."))
    p("P(t) = λ(t) Q(t) P(t−1) + (1 − λ(t)) I      ·      Q(t) ∈ SO(5)      ·      P(0) = I", True)
    p(t("Katsayı sıfıra yaklaşınca durum birim matrise döner. Q uzunluğu korur. Sıfırlama devreye girdiğinde birikmiş P matrisi bu özelliği kaybedebilir. İki kapı, durumun seyrek belleğe ve doğrudan çıktıya katkısını ayrı ayrı ayarlar.",
        "As retention approaches zero the state returns to identity. Q preserves length. With reset enabled the accumulated P can lose that property. Two gates regulate the contributions to sparse memory and the direct output independently."))
    h(t("ProtoCE · yalnızca eğitimde", "ProtoCE · training only"))
    p(t("İlk bellek katmanının eşittir işaretindeki 200 sayısını alıyoruz. Her cevap için o gruptaki örneklerin ortalamasını hesaplıyoruz. Bir örneği kendi grubuyla karşılaştırırken örneğin kendisini ortalamadan çıkarıyoruz. İkiden az örneği olan gruplar bu kayba katılmıyor.",
        "We read 200 values from the first memory block at each equals sign. For each answer, we average the states in the batch. When comparing a query with its own group, we remove that query from the average. Classes with fewer than two examples are excluded from this loss."))
    p(t("Ortalama kare uzaklığın negatifini 0,04’e bölüp sınıf puanı olarak kullanıyoruz. Sonraki token kaybına bu puanların çapraz entropisinin yarısını ekliyoruz. Çıkarımda ek parametre gerekmiyor. Tam çöküşte gradyan sıfıra yaklaşabildiğinden başarıyı deneyle sınamak gerekiyor.",
        "The score is negative mean squared distance divided by 0.04. We add half the cross-entropy of these scores to next-token loss. No extra inference parameters are required. At exact collapse the gradient can vanish, so state separation needs empirical checks."))
    h(t("Durum belleğinin hesabı", "Counting state entries"))
    p(t("256 tokenda iki seyrek bellek 32.768, dönme matrisleri 400, yerel anahtar ve değerler 8.192 sayı tutar. Toplam 41.360. Tam dikkatte 524.288 sayı gerekir. 12,7 katlık oran yalnızca bu hesap içindir. Eğitim belleği ve gerçek GPU kullanımı ayrıca ölçülmelidir.",
        "At 256 tokens, sparse memory contributes 32,768 values, rotation matrices 400 and local keys and values 8,192. This gives 41,360 entries against 524,288 for full attention. The 12.7× ratio covers those entries only. Training memory and actual GPU use require separate measurements."))

    h(t("Hesaplama maliyeti", "Computational cost"))
    p(t("Taramada ardışık iki güncellemeyi tek bir dönüşüm olarak birleştiriyoruz. T uzunluğunda paralel derinlik logaritmik, toplam iş O(T log T). Yayımlanan dikkat kodu yoğun bir maske oluşturuyor. Sabit boyutlu durum, tek başına sabit çalışma belleği veya hızlanma garantisi vermiyor.",
        "The scan composes consecutive affine updates. For length T the parallel depth is logarithmic and the implementation performs O(T log T) work. The released attention code constructs a dense mask. Fixed state size alone gives no guarantee of constant working memory or faster inference."))
    r.start(t("Üç bardak ve Türkçe metin", "Three objects and Turkish text"))
    p(t("En iyi sonuç, son cevap için fazladan ağırlık kullanmadan elde edildi. Üç modelin web metnindeki ortalama kaybı bayt başına 1,8028 bit oldu. Türkçe metin tahmininde en düşük kayıp, ProtoCE kullanan Transformer’a aitti.",
        "The strongest state tracking came without extra weight on the final answer. The three runs averaged 1.8028 bits per byte on Turkish web text. The Transformer with ProtoCE had the lowest text loss."), True)
    h(t("Tam diziliş doğruluğu (%) ve dil kaybı (BPB)", "Exact order accuracy (%) and language loss (BPB)"))
    rows = []
    for name, key in [("ÇINAR + ProtoCE", None), ("DeltaProduct + P (R)", "dp_proto_durum"),
                      ("DeltaProduct + P (B)", "dp_proto"), ("DeltaProduct", "dp_kontrol"),
                      ("Transformer + P", "duz_proto"), ("Transformer", "duz_kontrol")]:
        j = record("v27_" + key + "_t0") if key else seeds[0]
        bpb = j["bpb"] if key else mean(x["bpb"] for x in seeds)
        rows.append([name, f(bpb, 4)] + [f(j["s3_test"][n]) for n in ("8", "16", "32", "64", "128", "256")])
    r.table(["Model", "BPB", "8", "16", "32", "64", "128", "256"], rows, 139, (1,))
    p(t("P, ProtoCE kaybını gösterir. DeltaProduct melez modelinde kaybı iki noktada denedik. R izdüşümden önceki okumayı, B ilk blok çıkışını gösteriyor. Transformer için de blok çıkışını kullandık. 256 hamlede %15 alan Transformer ek kayıp kullanmadı.",
        "P denotes ProtoCE. On the hybrid DeltaProduct model we tried two loss locations. R reads the state before projection and B reads the first block output. Transformer uses block output. The Transformer that scored 15% at 256 moves used no auxiliary loss."))
    h(t("Aynı üç modelin farklı sınavları", "The same three models under stress"))
    r.table([t("Tohum","Seed"), "BPB", t("256 hamle","256 moves"), t("Tekrarlı","Periodic"), t("Türkçe sonrası","After text")],
            [[str(j["tohum"]), f(j["bpb"],4), "120 / 120", str(j["s3_stres"]["periyodik_256"]["dogru"])+" / 258", "120 / 120"] for j in seeds], 73)
    p(t("Tekrarlı sınavda bir, iki veya üç hamlelik kalıpları 256 adıma uzattık. Başarı ortalama %89,02 oldu. Diğer sınavda önceki sorudan sonra 48 Türkçe token ve yeni bir 64 hamlelik soru verdik. Bu deney, metinde anlatılan olayları anlamayı ölçmüyor.",
        "We repeated patterns of one, two or three moves to length 256. Mean accuracy was 89.02%. The other test placed 48 Turkish tokens between a previous game and a new 64-move game. This tests a change of context. Understanding events described in prose remains untested."))
    p(t("Eğitim 2.000 adım sürdü. Her uzunluk için son testte aynı 120 soruyu kullandık. Geliştirme örnekleri ayrıydı. Türkçe BPB ilk 40.960 hedef token üzerinden hesaplandı. Kontrol modellerinde yalnızca tohum 0 kullanıldı.",
        "Training lasted 2,000 steps. All models shared the same 120 final questions per length, separate from development examples. Web BPB covers the first 40,960 targets. Controls used seed 0 only."))
    r.start(t("Beş nesne, 120 olası sıralama", "Five objects, 120 possible orders"))
    p(t("Beş bardakta iki farklı sorunun cevabını aradık. Bardakların tam sırası nedir? Bu sıraya ulaşmak için gereken ikili takas sayısı tek mi çift mi? İkinci sorunun cevabını bilmek ilkini çözmeye yetmiyor.",
        "We asked two questions. What is the exact order of the five objects? Is the number of swaps needed to reach that order odd or even? Knowing the second answer leaves many possible orders."), True)
    h(t("Tam sıra ve parite (%)", "Exact order and parity (%)"))
    models = [record("s5_" + k + "_gen5_t0")["son"]["res"] for k in ("cinar","dp","duz")]
    labels = ["ÇINAR", "DeltaProduct", "Transformer"]
    r.table([t("Hamle", "Moves")] + labels + [t("ÇINAR tek/çift","ÇINAR parity")],
            [[str(n)] + [f(m[str(n)]["tam"]) for m in models] + [f(models[0][str(n)]["parite"])]
             for n in (16,32,64,128,256,512,1024)], 76, (2,7))
    p(t("Ayrı modelleri Türkçe metin olmadan, dört komşu takas ve bir değişiklik yapmama hamlesiyle eğittik. İlk 800 adımda en fazla 4, kalan 3.200 adımda en fazla 16 hamle verdik. Üç model de ProtoCE kullandı. Deney tek tohumla yapıldı.",
        "Separate models trained without Turkish text on four adjacent swaps and an identity move. The first 800 steps used up to four moves, followed by 3,200 steps with up to 16. All three models used ProtoCE and one training seed."))
    p(t("Tam sıra için tüm sözlüğü kullandık. Pariteyi 120 geçerli cevap içindeki en yüksek puanlı tahminden hesapladık. 1.024 hamlede DeltaProduct %53,33, Transformer %57,92 parite doğruluğu aldı. DeltaProduct uzun dizilerde tam sırayı daha iyi korudu.",
        "Exact match uses the whole vocabulary. Parity uses the best of 120 valid outputs. At 1,024 moves DeltaProduct reached 53.33% parity and Transformer 57.92%. DeltaProduct retained the exact order more reliably at long lengths."))
    h(t("120 farklı hamle, eğitimde en fazla iki adım", "All 120 moves, trained on one or two steps"))
    a = record("s5_cinar_tam120_L2_t0")["son"]["res"]
    ns = ["4","8","16","32","64","256","1024"]
    r.table([t("Hamle","Moves")] + ns, [["ÇINAR (%)"] + [f(a[n]["tam"]) for n in ns]], 100)
    p(t("Tablo 3.000. adımdaki son ağırlıkları gösteriyor. Her uzunlukta 240 örnek sınandı. 14.400 olası işlem çiftinin tümü taranmadı. Ara ölçümlerdeki en yüksek değerleri son modelin başarısı olarak kullanmadık.",
        "These are the final weights at step 3,000. Evaluation sampled 240 examples per length. The 14,400 possible pairs were not exhaustively scored. Intermediate peaks are excluded from this comparison."))
    r.start(t("Türkçe tahminindeki fark", "Predicting Turkish text"))
    p(t("ÇINAR dört metin grubunda da KÖK-G’den biraz daha az bit kullandı. Fark web metinlerinde en yüksek, haberlerde en düşüktü. İki model de aynı sayıda eğitim tokenı gördü.",
        "ÇINAR used slightly fewer bits per byte than KÖK-G on all four collections. The gap was largest on web text and smallest on news. Both models saw the same number of training tokens."), True)
    names = ["KÖK-G","ÇINAR"]
    ks = ["kokg_t0","cinar_v2_t0"]
    domains = ["web","wiki","haber","bozuk"]
    hdr = ["BPB", "Web", "Wiki", t("Haber","News"), t("Bozuk","Noisy")]
    h(t("Dört metin grubu · düşük değer daha iyi", "Four collections · lower is better"))
    r.table(hdr, [[name] + [f(record(key)["bpb"][d],4) for d in domains] for name,key in zip(names,ks)],120,(2,))
    p(t("Bu deneyde KÖK-G 20,28 milyon, ÇINAR 21,41 milyon parametreye sahipti. Her biri 1.500 adımda 6.144.000 token gördü. ÇINAR ayrıca biçimbilimsel önbellek ve sürpriz sinyali kullandı. Bu yüzden küçük farkları tek bir katmana bağlayamıyoruz.",
        "KÖK-G had 20.28 million parameters and ÇINAR 21.41 million. Each saw 6,144,000 tokens over 1,500 steps. ÇINAR also used a morphology cache and a surprise signal. The small differences cannot be assigned to any single layer."))
    h(t("Ağırlıkları değiştirmeden belleği güncellemek", "Updating memory with frozen weights"))
    rows = []
    for name,key in zip(names,ks):
        data = record("hizli_"+key)["setler"]
        for suffix,field in [(t("durağan","static"),"duragan_bpb"),(t("hızlı","fast"),"hizli_delta_bpb")]:
            rows.append([name+" · "+suffix]+[f(data[d][field],4) for d in domains])
    r.table(hdr,rows,136,(2,4))
    p(t("Hızlı belleği ilk 300 bin baytta ayarladık. Kalan bölümde her iki modeli aynı metinlerde bellek açık ve kapalı ölçtük. ÇINAR için iyileşme %0,82 ile %1,43 arasındaydı. İlk tablonun metin aralığı farklı olduğu için kazanç hesabında yalnızca ikinci tabloyu kullandık.",
        "We selected fast-memory settings on the first 300,000 bytes and scored the remaining region with and without adaptation. ÇINAR improved by 0.82% to 1.43%. Because the top table covers a different region, we calculate the gains only within this second table."))
    h(t("Modelin tuttuğu durum", "State accounting"))
    p(t("Üç bellek katmanı 49.752 sayı tutuyor. Yerel dikkat için 12.672 anahtar ve değer eklenince toplam 62.424 oluyor. Tam dikkat 256 tokenda 589.824, 1.024 tokenda 2.359.296 sayı tutar. Harici sayım tabloları ile belge ve hızlı bellek bu hesapta yok.",
        "Three memory layers hold 49,752 entries. Local attention adds 12,672 keys and values for a total of 62,424. Full attention stores 589,824 entries at 256 tokens and 2,359,296 at 1,024. This excludes external count tables, document caches and fast memory."))
    r.start(t("Deneyleri yeniden sınamak", "Rechecking the results"))
    p(t("En iyi sonucu veren üç modeli yeniden eğitmeden kontrol ettik. İşlemcide her birine yalnızca eşittir işaretine kadar olan kısmı verdik. Doğru cevabın bulunduğu token girdide yoktu.",
        "We checked the three leading models on CPU without retraining. Each input stopped at the equals sign. The model never received the answer token during this replay."), True)
    h(t("Hangi değişiklik ne sağladı?", "What changed across experiments?"))
    p(t("İlk prototipte durum takibi ve ilişkisel hatırlama için ayrı modeller eğitildi. ÇINAR v1, 64 hamlede %80,1 ve 64 anahtar-değer çiftini hatırlamada %96,8 aldı. DeltaProduct aynı görevlerde %35,9 ve %73,4 aldı. Bu ölçümler iki yeteneğin aynı ağırlıklarda birleştiğini göstermiyor.",
        "The first prototype used separate runs for state tracking and associative recall. ÇINAR v1 reached 80.1% at 64 moves and 96.8% on recall with 64 key-value pairs. DeltaProduct scored 35.9% and 73.4%. These separate trainings do not establish both skills in a single checkpoint."))
    p(t("v2.4’te görev sembolleri için ayrı kimlikler kullandık. Çift kapılı model sorular arasında eski durumu yeterince silemedi. v2.6’da yalnızca sınıf içi uzaklığı küçültmek farklı cevapların birbirine benzemesine yol açtı. v2.7’de cevap sınıflarını karşılaştırmaya başladık.",
        "We reserved separate symbol IDs in v2.4. The dual-gate model retained substantial state between questions. In v2.6, minimizing only within-class distance allowed distinct answers to converge. In v2.7 the loss also compares across answer classes."))
    h(t("Yeniden üretim", "Reproduction"))
    p(t("S3 için v27_proto_000_05_t0.pt, t1 ve t2 ağırlıklarını kullanın. evaluate_s3.py ile 256 hamlelik sınavı çalıştırın. Yeni sınavın örnek anahtarı cinar_release_check_01, soru sayısı 512. Altı modelin sonuçları cpu_replay_256.json dosyasında.",
        "Use the v27_proto_000_05 checkpoints with suffixes t0, t1 and t2. Run evaluate_s3.py at length 256. For the fresh trial set the split to cinar_release_check_01 and the count to 512. The six replay records are in cpu_replay_256.json."))
    p(t("Ağırlıkları SHA-256 kayıtlarıyla karşılaştırmak için verify_weights.py dosyasını çalıştırın. Model ayrıntıları docs/ARCHITECTURE.md, komutlar docs/RUNNING.md içinde. Türkçe eğitimin birebir tekrarı için ayrıca derlem, sözlük ve sayım tabloları gerekiyor.",
        "Run verify_weights.py to compare the release files with the SHA-256 manifest. See docs/ARCHITECTURE.md for the model and docs/RUNNING.md for commands. Exact Turkish training requires the external corpus, tokenizer and count tables."))
    h(t("Bir sonraki deney", "Next experiment"))
    p(t("Uzun Türkçe belgelerde bir kural değiştiğinde model eski kararı bırakıp hâlâ geçerli istisnayı koruyabiliyor mu? Bunu sınamak için doğal belgeler, yeni eğitim tekrarları ve aynı bütçeyle eğitilmiş karşılaştırma modelleri gerekiyor.",
        "Can the model replace an old rule while preserving a valid exception in a long Turkish document? Testing this requires natural documents, additional training seeds and controls with matched budgets."))
    h(t("Kod ve deney kayıtları", "Code and experiment records"))
    p(t("Ortak model s3_model.py dosyasında. sinav_v27_proto.py eğitim kaybını, sinav_v27_bazlar.py karşılaştırma modellerini, sinav_s5_kesin.py beş nesne sınavını tanımlar. Türkçe metin deneyleri cinar.py ve hizli_bellek.py dosyalarında yer alır.",
        "The shared model is in s3_model.py. See sinav_v27_proto.py for training, sinav_v27_bazlar.py for controls and sinav_s5_kesin.py for the five-object task. The Turkish text experiments use cinar.py and hizli_bellek.py."))
    for i, (label, url) in enumerate([("GitHub   /   ef777/cinar-lm", ""), ("JSON   /   results", "/tree/main/results"), ("Release   /   v2.7-final", "/releases/tag/v2.7-final")]):
        x = 44 + i*174
        r.text(x, 754, label, 9, "bold", TEAL)
        r.page.insert_link({"kind":pdf.LINK_URI, "from":pdf.Rect(x,740,x+152,760),
                            "uri":"https://github.com/ef777/cinar-lm" + url})

    def data(name):
        return record("audit/" + name)

    r.start(t("Program izleme ve dil deneyleri", "Program tracing and language trials"))
    p(t("Üç yazmaçta 27 olası durum var. Model en fazla 12 komutla eğitildi. Son durumda üç değerin de doğru olmasını istedik. Eğitim sırasında ara durumlar verilmedi.",
        "Three registers admit 27 states. Training used at most 12 instructions and only final answers. A correct prediction must recover all three register values."), True)
    h(t("İlk deney · tam durum doğruluğu (%)", "Original runs · exact state accuracy (%)"))
    names = ["cinar_kontrol", "cinar_proto", "dp_proto", "duz_proto"]
    models = ["ÇINAR", "ÇINAR + P", "DeltaProduct + P", "Transformer + P"]
    rows = []
    for name, label in zip(names, models):
        j = record("kr_" + name + "_t0")["son"]
        modes = [("mixed", 12), ("mixed", 64), ("mixed", 256), ("overwrite", 64),
                 ("branch", 32), ("carry", 256)]
        rows.append([label] + [f(100*j[k][str(n)]["dogru"]/270,1) for k,n in modes])
    r.table(["Model", "MIX 12", "MIX 64", "MIX 256", "OVR 64", "BRN 32", "CARRY 256"], rows, 116, (1,))
    p(t("P, ProtoCE’yi gösterir. MIX karışık komutlar, OVR seçici üzerine yazma, BRN yoğun dallanma, CARRY ise ilk üç atamadan sonra yeni atama olmadan durum takibidir. Her hücrede 270 program var. İlk betik örnekleri Python sürecine göre seçebiliyordu. Sonraki sayfa sabit örneklerle tekrarı gösteriyor.",
        "P denotes ProtoCE. MIX combines operations, OVR tests selective overwrites, BRN emphasizes branching and CARRY allows no new assignments after initialization. Each cell covers 270 programs. Original sampling depended on Python process hashing. The next page uses fixed samples."))
    h(t("Entropi eşiği · ilk deneyler", "Entropy thresholds · original runs"))
    rows = []
    for k, label in [("nexttok_05", "SSL τ = 0.04"), ("nexttok_tau08", "SSL τ = 0.08"),
                     ("ent_kapi", "0.02 < H < 1.95"), ("ent_kapi_tam", "H < 1.95")]:
        d = record("ssl_" + k + "_t0")["son"]
        rows.append([label, f(d["tr_bpb"],4)] + [f(100*d["s3"][n],1) for n in ("8","16","64","256")]
                    + [str(d["dolgu_64h"]) + "/120"])
    r.table([t("Yöntem","Method"),"BPB","8 (%)","16 (%)","64 (%)","256 (%)","96 + 64"], rows,124,(4,))
    p(t("Son sütun, 96 Türkçe tokendan sonra sorulan 64 hamlelik soruları gösteriyor. Her uzunlukta 120 örnek var. v2.7’de farklı bir sınav kullanılmıştı. Önce bir başka soru, sonra 48 Türkçe token ve yeni soru geliyordu.",
        "The final column scores 64 moves after 96 Turkish tokens. There are 120 trials per length. The original v2.7 evaluation used a different context, with a previous question followed by 48 Turkish tokens and a new question."))
    h(t("Ölçek deneyi · tek eğitim tekrarı", "Scaling experiment · one run per size"))
    chats = [record(n+"_ornekler") for n in ("cinar_sohbet_59m", "cinar_150m")]
    r.table(["Model",t("Parametre","Parameters"),t("Durum","State"),"BPB","SFT loss"],
            [[label, str(j["param"]),str(j["durum_O1"]),f(j["base_gecmis"][-1]["val_bpb"],4),
              f(j["sft_gecmis"][-1]["val_loss"],4)] for label,j in zip(["59M","150M"],chats)],90)
    p(t("Durum sütunu saklanan sayıların tahminidir. SFT kaybı, soru-cevap eğitimi sırasında izlenen doğrulama örneğine aittir. Ayrı kontrol ve veri örtüşmesi son iki sayfada.",
        "State counts estimated entries. SFT loss uses the monitored validation sample. The final two pages cover separate checks and prompt overlap."))
    kr=data('kr_270')
    pair=data('ilk_komut')
    ssl=data('ssl_120')
    trial=data('isaret_120')
    r.start(t('İlk komutun izini sürmek','Tracing the first instruction'))
    p(t('İlk komut A yazmacını 0, 1 veya 2 yapıyor. Arkasından gelen 255 komutu hiç değiştirmeden üç programı da çalıştırdık. ÇINAR + ProtoCE, 90 grubun 71’inde üç programın da tüm yazmaçlarını doğru buldu.',
        'We changed only the first assignment to register A, setting it to 0, 1 or 2. The next 255 commands stayed identical within each group. ÇINAR with ProtoCE recovered all three registers for all three variants in 71 of 90 groups.'),True)
    h(t('256 komut · 90 üçlü, 270 program','256 commands · 90 triplets, 270 programs'))
    krnames=['kr_cinar_proto_t0','kr_cinar_kontrol_t0','kr_dp_proto_t0','kr_duz_proto_t0']
    klabs=['ÇINAR + ProtoCE','ÇINAR','DeltaProduct + ProtoCE','Transformer + ProtoCE']
    r.table(['Model','A / 270','ABC / 270','3 × A / 90','3 × ABC / 90'],
            [[n]+[str(pair['256'][k][a]) for a in ('A','ABC','A_triplets','ABC_triplets')] for k,n in zip(krnames,klabs)],168,(1,))
    p(t('İlk komuttan sonra yalnız B ve C üzerinde işlem yapılıyor. A sütunu ilk değeri hatırlamayı, ABC üç yazmacı birlikte ölçüyor. Sağdaki iki sütunda puan alabilmek için aynı devam dizisinin üç başlangıcında da doğru cevap gerekiyor.',
        'Only B and C change after the first instruction. Column A tests retention. ABC requires all three registers. The last two columns count groups for which all three starting assignments were answered correctly.'))
    h(t('Ayrı CPU sınavı · her sütunda 270 program','Separate CPU evaluation · 270 programs per column'))
    r.table(['Model','MIX 64','MIX 256','OVR 64','BRN 32','CARRY 256'],
            [[n]+[str(kr[k][a]) for a in ('mixed64','mixed256','overwrite64','branch32','carry256')] for k,n in zip(krnames,klabs)],161,(2,))
    p(t('ÇINAR ek kayıp olmadan karışık programlarda ve 64 komutluk seçici yazmada önde. 256 komutluk ilk değer deneyinde ise ProtoCE’li sürüm daha iyi. Dallanma ağırlıklı kısa programlarda DeltaProduct önde. Başlangıçtan sonra yeni atama yapılmayan CARRY sınavında modellerin tümü zorlanıyor.',
        'ÇINAR without the auxiliary loss led on mixed programs and selective writes at 64 commands. ProtoCE helped on the separate 256-command first-value test. DeltaProduct led on short branching programs. All struggled on CARRY without reassignments after initialization.'))
    p(t('Karışık programların 219/270’inde son 32 komut, 27 olası başlangıcın tamamını tek sonuca götürdü. Bu nedenle yüksek MIX doğruluğu tek başına uzun süreli belleği kanıtlamaz. Bu kontrol gerçek komut tablosunu kullandı.',
        'For 219 of 270 mixed programs, the last 32 instructions mapped all 27 possible incoming states to the same outcome. MIX accuracy alone is weak evidence of long retention. This diagnostic used the exact transition table.'))
    r.start(t('Entropi kapısı neyi değiştiriyor?','What does the entropy gate change?'))
    p(t('Yardımcı kayıp, eşittir işaretini veya altı sınıfın listesini aramadan çalışıyor. Modelin eğitim dizileri ise hâlâ özel hamle simgelerini, eşittir işaretini ve doğru cevap tokenını içeriyor.',
        'The auxiliary loss does not look up the equals sign or a list of six classes. The training sequences still contain special move symbols, the equals sign and the correct answer token.'),True)
    h(t('Aynı sorular · 120 üzerinden doğru sayısı','Matched questions · correct out of 120'))
    keys=['ssl_ent_kapi_tam_t0','ssl_ent_kapi_t0','v27_proto_000_05_t0','v26_kontrol_0_0_t0']
    labels=['H < 1.95','0.02 < H < 1.95','ProtoCE v2.7', t('Kontrol','Control')]
    r.table([t('Koşul','Condition'),'L64','48 + 64','96 + 64','L256'],
            [[n]+[str(ssl[k][a]) for a in ('L64_web0','L64_web48','L64_web96','L256_web0')] for k,n in zip(keys,labels)],143,(1,3))
    p(t('Ön ekli sütunlarda sorunun hemen önüne 48 veya 96 Türkçe token koyduk. Önceki yayın koşularından farklı olarak tüm modellere aynı hamleleri verdik. Model cevabı görmeden tam sözlük üzerinden tahmin yaptı. Her model için yalnızca eğitim tohumu 0 kullanıldı.',
        'The prefix columns add 48 or 96 Turkish tokens before a 64-move sequence. Unlike the earlier separate protocols, all models received the same moves. We withheld the answer and decoded over the full vocabulary. Each checkpoint used training seed 0.'))
    h(t('256 hamlede giriş biçimini değiştirmek','Changing the input format at 256 moves'))
    r.table([t('Model','Model'),t('Standart','Standard'),t('96 ön ek','96 prefix'),t('“=” yok','No “=”'),t('Altı seçenek','Six choices')],
        [[n]+[str(trial[k][a][i]) for a,i in [('full',0),('prefix96',0),('no_equal',0),('no_equal',1)]] for k,n in [(keys[0],labels[0]),(keys[2],labels[2])]],114)
    p(t('Son iki sütun, eşittir işareti kaldırıldığında son hamle konumunda yapılan okumadır. Son sütunda çıktı altı cevapla sınırlandı. İşareti kaldırmak modelin beklediği sonraki tokenı değiştiriyor. Bu müdahale iç durumun tamamen kaybolduğunu göstermez.',
        'The final two columns read the last move after removing the equals sign. Only the last column restricts decoding to six valid answers. Removing the delimiter changes the expected next token. This intervention cannot establish loss of the internal state.'))
    h(t('Dil tahmini ve yorum sınırı','Language prediction and scope'))
    p(t('Orijinal ölçümlerde entropi alt sınırını kaldırınca 256 hamle doğruluğu 35/120’den 120/120’ye çıktı. Türkçe ön ekli 64 hamle ise 84/120’den 66/120’ye indi. Web BPB 1,8335’ten 1,8346’ya yükseldi. Saf Türkçede denenen kapısız yardımcı kayıp da BPB’yi 1,7505’ten 1,7978’e yükseltti. Bu farkların nedeni henüz ayrıştırılmadı.',
        'In the original runs, removing the lower entropy threshold raised 256-move accuracy from 35/120 to 120/120, while prefixed 64-move accuracy fell from 84/120 to 66/120. Web BPB rose from 1.8335 to 1.8346. The ungated loss on Turkish alone also increased BPB from 1.7505 to 1.7978. The causes remain open.'))
    r.start(t('59 milyon ve 152 milyon parametre','59 million and 152 million parameters'))
    p(t('Ön eğitimde aynı sayıda hedef token işleyen iki modelden büyük olanı, kaydedilen altı kontrol noktasında da daha düşük doğrulama BPB değerine ulaştı. Tek eğitim tekrarı ve iki boyut, genel bir ölçeklenme yasası çıkarmak için yeterli değil.',
        'At equal training token counts, the larger model achieved lower validation BPB at all six recorded steps. One run per size and two sizes are insufficient to infer a general scaling law.'), True)
    h(t('Ön eğitim · bayt başına bit, düşük değer daha iyi','Pretraining · bits per byte, lower is better'))
    r.table([t('Adım','Step'),'59.13M','151.85M',t('Fark','Difference')],
        [[str(a['adim']),f(a['val_bpb'],4),f(b['val_bpb'],4),f(b['val_bpb']-a['val_bpb'],4)] for a,b in zip(chats[0]["base_gecmis"],chats[1]["base_gecmis"])],115,(6,))
    p(t('Her koşuda 2.400 × 24 × 256 = 14.745.600 hedef token işlendi. Her adımda 24 satırın biri soru-cevap verisinden geldi. Büyük modelde parametre başına 0,097 token düşüyor. İki modelin öğrenme ayarları da değiştiği için farkın tamamını boyuta bağlayamayız.',
        'Each run processed 2,400 × 24 × 256 = 14,745,600 target tokens. One of 24 rows per step came from question-answer data. The larger model received 0.097 tokens per parameter. Optimization settings also changed, so size alone cannot explain the entire gap.'))
    h(t('Ayrı kontrol · 96 doğrulama sorusu','Separate check · 96 validation questions'))
    names=['cinar_sohbet_59m','cinar_150m']
    runs=[]
    for name in names:
        before,after=[data(name+'_'+stage+'_val96') for stage in ['base','sft']]
        assert before['validation_ids']==after['validation_ids']
        runs.append([name, before,after])
    assert runs[0][1]['validation_ids']==runs[1][1]['validation_ids']
    r.table(['Model',t('Önce','Before SFT'),t('Sonra','After SFT'),t('Fark','Difference')],
        [[size,f(a['nll'],4),f(b['nll'],4),f(b['nll']-a['nll'],4)] for size,(_,a,b) in zip(['59M','150M'],runs)],100)
    p(t('Aynı 4.662 cevap tokenında ortalama negatif log olasılığı ölçtük. Eğitimde veya ara doğrulamada sorusu birebir görülen örnekleri çıkardık. Bu ölçüm cevap üretiminin doğruluğunu değerlendirmiyor. Ön eğitim derlemindeki benzer cümleler taranmadı.',
        'We measured mean negative log likelihood on the same 4,662 answer tokens after excluding questions seen verbatim in training or monitored validation. This score does not evaluate factual accuracy. Similar passages in the pretraining corpus were not screened.'))
    p(t('Büyük modelin hesaplanan durumu 738.480 sayıdır. Konum tablosu 512, üretim penceresi 480 tokenla sınırlıdır. 4.096 tokenlık belleğe ilişkin oran teorik bir karşılaştırmadır. Gerçek bellek kullanımı ve uzun bağlam performansı ayrıca ölçülmelidir.',
        'The larger model has an estimated 738,480 state entries. The position table spans 512 tokens and generation uses up to 480. The 4,096-token comparison is theoretical. Device memory and performance at long contexts require separate measurements.'))
    r.start(t('Sohbet örneklerini nasıl okumalı?','How to read the chat samples'))
    p(t('Önceki 12 sorunun 11’i eğitim dosyasında birebir geçiyor. Bunları gösterim örneği olarak ayırdık. Yeni 12 sorunun hiçbirini soru-cevap eğitim veya doğrulama bölümlerinde birebir bulmadık.',
        'Eleven of the original twelve prompts occur verbatim in the training file. We treat them as demonstrations. None of the twelve new questions had an exact match in either the training or validation question sets.'),True)
    overlap = data("sft_ortusme")
    assert sum(n > 0 for _,n,_ in overlap['sorular_egitim_val']) == 11
    p(t("Doğrulamadaki 1.466 sorudan 27’si eğitimde de geçiyordu. İlk 160 doğrulama çekiminde bunlardan biri seçildi. Tekrarlanan sorular sayfa 10’daki 96 örneğe dahil edilmedi.",
        "Of 1,466 validation entries, 27 had a training question match. One was drawn in the first 160 validation draws. The separate 96-example check on page 10 excluded overlapping questions."))
    h(t('İlk üç yeni soru · Türkçe çıktıların başlangıcı','First three fresh questions · excerpts in Turkish'))
    replies=[data(n+'_sft_yeni12') for n in names]
    for a,b in list(zip(*replies))[:3]:
        assert a['soru']==b['soru']
        h(a['soru'])
        for tag,d in [('59M',a),('150M',b)]:
            text=' '.join(d['yanit'].split())
            p(tag+'  /  '+(text[:113]+'…' if len(text)>113 else text or '∅'))
    h(t('Sonuçların kapsamı','Scope of these results'))
    p(t('İki modelde de her adımda en olası tokenı, 1,10 tekrar cezasını, üçlü tekrar engelini ve 40 token sınırını kullandık. Yeni sorular küçük bir nitel inceleme sağlar. Tam yanıtlar ve beklenen kısa cevaplar docs/ANSWERS.md dosyasındadır.',
        'Both models used greedy decoding with a 1.10 repetition penalty, trigram blocking and a 40-token limit. The small prompt set is qualitative. See docs/ANSWERS.md for full outputs and short reference answers.'))
    p(t('Bu sonuçlar sınırlı token bütçesinde Türkçe dil tahminini ve sentetik program takibini ayrı modellerde inceliyor. Büyük modelin sembolik testlerde aynı puanı alıp almadığı ve güvenilir bir sohbet asistanı olarak çalışıp çalışmadığı ayrıca sınanmalıdır.',
        'These results explore Turkish text prediction at a limited token budget and synthetic program tracking in separate models. The larger model still needs its own symbolic evaluation and broader tests of conversational reliability.'))
    r.start(t("150M muhakeme: Qwen-3B ve Bilge-9B", "150M reasoning: Qwen-3B & Bilge-9B"))
    p(t("Doğal Türkçe durum takibi ve mantık sorularını sıfır-CoT (ara adım yazmadan doğrudan yanıt) protokolüyle ölçtük. 151,85M ÇINAR-150M-Akıl v1/v2 ile 20 kat büyük Qwen2.5-3B (3,09B) ve 60 kat büyük TÜBİTAK Bilge-9B-Talimat (9,0B) aynı 7 kategorilik sınavdan geçirildi.",
        "We evaluated natural-language Turkish state tracking and logic under an identical zero-CoT direct-answer protocol, comparing 151.85M ÇINAR-150M-Akıl v1/v2 directly against 20x larger Qwen2.5-3B (3.09B) and 60x larger TÜBİTAK Bilge-9B-Talimat (9.0B) across seven zero-overlap batteries."), True)
    ak1 = record("muhakeme_150m_akil_rapor")
    ak2 = record("muhakeme_150m_akil_v2_rapor")
    qw3 = record("muhakeme_qwen25_3b_rapor")
    bl9 = record("muhakeme_bilge_9b_rapor")
    h(t("Doğal Türkçe sıfır-CoT muhakeme · % doğruluk", "Natural Turkish zero-CoT reasoning · % accuracy"))
    m_rows = [
        [t("3-Nesne 1/2/4/16h", "3-Obj 1/2/4/16h"),
         f"{f(ak1['t1_3nesne']['uzunluklar']['1']['zorunlu_oran']*100,0)}/{f(ak1['t1_3nesne']['uzunluklar']['2']['zorunlu_oran']*100,0)}/{f(ak1['t1_3nesne']['uzunluklar']['4']['zorunlu_oran']*100,0)}/{f(ak1['t1_3nesne']['uzunluklar']['16']['zorunlu_oran']*100,0)}",
         f"{f(ak2['t1_3nesne']['uzunluklar']['1']['zorunlu_oran']*100,0)}/{f(ak2['t1_3nesne']['uzunluklar']['2']['zorunlu_oran']*100,0)}/{f(ak2['t1_3nesne']['uzunluklar']['4']['zorunlu_oran']*100,0)}/{f(ak2['t1_3nesne']['uzunluklar']['16']['zorunlu_oran']*100,0)}",
         f"{f(qw3['t1_3nesne']['1']['oran']*100,0)}/{f(qw3['t1_3nesne']['2']['oran']*100,0)}/{f(qw3['t1_3nesne']['4']['oran']*100,0)}/{f(qw3['t1_3nesne']['16']['oran']*100,0)}",
         f"{f(bl9['t1_3nesne']['1']['oran']*100,0)}/{f(bl9['t1_3nesne']['2']['oran']*100,0)}/{f(bl9['t1_3nesne']['4']['oran']*100,0)}/{f(bl9['t1_3nesne']['16']['oran']*100,0)}"],
        [t("5-Nesne 1/2/4/8h", "5-Obj 1/2/4/8h"),
         f"{f(ak1['t2_5nesne']['uzunluklar']['1']['zorunlu_oran']*100,0)}/{f(ak1['t2_5nesne']['uzunluklar']['2']['zorunlu_oran']*100,0)}/{f(ak1['t2_5nesne']['uzunluklar']['4']['zorunlu_oran']*100,0)}/{f(ak1['t2_5nesne']['uzunluklar']['8']['zorunlu_oran']*100,0)}",
         f"{f(ak2['t2_5nesne']['uzunluklar']['1']['zorunlu_oran']*100,0)}/{f(ak2['t2_5nesne']['uzunluklar']['2']['zorunlu_oran']*100,0)}/{f(ak2['t2_5nesne']['uzunluklar']['4']['zorunlu_oran']*100,0)}/{f(ak2['t2_5nesne']['uzunluklar']['8']['zorunlu_oran']*100,0)}",
         "0/0/0/0",
         f"{f(bl9['t2_5nesne']['1']['oran']*100,0)}/0/0/0"],
        [t("OOD 5-Nesne 16h", "OOD 5-Obj 16h"),
         f"{f(ak1['t7_ood_uzun']['ood_5nesne_16h']['oran']*100,1)} (P:100)",
         f"{f(ak2['t7_ood_uzun']['ood_5nesne_16h']['oran']*100,1)} (P:100)",
         f"{f(qw3['t2_5nesne']['16']['oran']*100,1)}",
         f"{f(bl9['t2_5nesne']['16']['oran']*100,1)}"],
        [t("Yazmaç 3-adım", "Register 3-step"),
         f(ak1["t3_yazmac"]["zorunlu_oran"]*100,1), f(ak2["t3_yazmac"]["zorunlu_oran"]*100,1),
         f(qw3["t3_yazmac"]["oran"]*100,1), f(bl9["t3_yazmac"]["oran"]*100,1)],
        [t("Sıralama 3 / 5 kişi", "Ordering 3 / 5"),
         f"{f(ak1['t4_siralama']['zorunlu_oran']*100,1)} / {f(ak1['t7_ood_uzun']['ood_siralama_5kisi']['oran']*100,0)}",
         f"{f(ak2['t4_siralama']['zorunlu_oran']*100,1)} / {f(ak2['t7_ood_uzun']['ood_siralama_5kisi']['oran']*100,0)}",
         f"{f(qw3['t4_siralama_3k']['oran']*100,1)} / {f(qw3['t4_ood_siralama_5k']['oran']*100,0)}",
         f"{f(bl9['t4_siralama_3k']['oran']*100,1)} / {f(bl9['t4_ood_siralama_5k']['oran']*100,0)}"],
        [t("Kıyas / Mantık", "Syllogism / Logic"),
         f(ak1["t5_kiyas"]["zorunlu_oran"]*100,1), f(ak2["t5_kiyas"]["zorunlu_oran"]*100,1),
         f(qw3["t5_kiyas"]["oran"]*100,1), f(bl9["t5_kiyas"]["oran"]*100,1)],
        [t("Aritmetik 2 / 4 adım", "Arithmetic 2 / 4"),
         f"{f(ak1['t6_aritmetik']['zorunlu_oran']*100,0)} / {f(ak1['t7_ood_uzun']['ood_aritmetik_4adim']['oran']*100,0)}",
         f"{f(ak2['t6_aritmetik']['zorunlu_oran']*100,0)} / {f(ak2['t7_ood_uzun']['ood_aritmetik_4adim']['oran']*100,0)}",
         f"{f(qw3['t6_aritmetik_2a']['oran']*100,0)} / {f(qw3['t6_ood_aritmetik_4a']['oran']*100,0)}",
         f"{f(bl9['t6_aritmetik_2a']['oran']*100,0)} / {f(bl9['t6_ood_aritmetik_4a']['oran']*100,0)}"],
    ]
    r.table([t("Görev", "Task"), "Akıl v1", "Akıl v2", "Qwen-3B", "Bilge-9B"], m_rows, 130, (1, 2, 3, 4))
    p(t("60 kat büyük Bilge-9B ve 20 kat büyük Qwen2.5-3B, ara adım yazmadan 5-nesne 2–16h’de %0’a ve yazmaçta %5–25’e çöktü. ÇINAR-150M-Akıl v2 ise dikkat-sonrası b[2]+b[4] SO(5) ile 5-nesne 4h’de %79,2 (serbest 6/6), 8h’de %20,8 (%100 parite) ve 1,4019 temiz Türkçe BPB aldı; v1 ise yazmaçta %90’a ulaştı.",
        "Without CoT, 60x larger Bilge-9B and 20x larger Qwen2.5-3B collapsed to 0% on 5-object (2–16h) and 5–25% on 3-step registers. With post-attention b[2]+b[4] SO(5), ÇINAR-150M-Akıl v2 reached 79.2% at 4h (6/6 free gen), 20.8% at 8h (100% parity) and 1.4019 clean Turkish BPB, while v1 reached 90.0% on register tracing."))
    h(t("Dürüst ödünleşim ve sınırlar", "Honest trade-off and limits"))
    p(t("İki katmanda küresel H<1,95 SSL-ProtoCE uygulamak (v2) permütasyon takibini ve Türkçe BPB’yi yükseltirken yazmaç (%90->%30) ve aritmetiği (%30->%0) baskıladı. Öte yandan genel dil anlayışı gerektiren kıyas (%87,5–93,8) ve sıralama (%66,7–90,0) testlerinde 3B–9B modeller belirgin öndedir.",
        "Applying global H<1.95 SSL-ProtoCE across two layers (v2) boosted permutation tracking and Turkish BPB while compressing register (90%->30%) and arithmetic (30%->0%) scores. Meanwhile 3B–9B models clearly lead on verbal syllogisms (87.5–93.8%) and ordering (66.7–90.0%)."))
    r.finish()


if __name__ == "__main__":
    build()
    build(True)
