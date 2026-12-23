"""6 sayfalık Türkçe ÇINAR Teknik Raporu PDF üreticisi (docs/CINAR_Teknik_Rapor_TR.pdf)."""
import os
import textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle, FancyBboxPatch

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PDF = os.path.join(REPO_DIR, "docs", "CINAR_Teknik_Rapor_TR.pdf")
PREVIEW_DIR = r"C:\Users\efe\.gemini\antigravity-cli\brain\889dbb8d-8d82-4974-abd5-c8f63d3c22a6\scratch\pdf_pages_tr"
os.makedirs(PREVIEW_DIR, exist_ok=True)

INK = "#14181D"
GREEN = "#0B5D44"
BLUE = "#255BB5"
AMBER = "#C97A12"
GRAY = "#4B5563"
MUTED = "#6B7280"
RULE = "#D1D5DB"
BG_SOFT = "#F8FAFC"


def new_page(page_no):
    fig = plt.figure(figsize=(8.27, 11.69), dpi=150, facecolor="#FFFFFF")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="#FFFFFF")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 141.4)
    ax.axis("off")
    if page_no > 1:
        ax.text(8, 136.0, "ÇINAR Teknik Raporu (v2.7 · Türkçe)", fontsize=8.5, color=MUTED, fontfamily="DejaVu Sans")
        ax.text(92, 136.0, "github.com/ef777/cinar-lm", fontsize=8.5, color=MUTED, ha="right", fontfamily="DejaVu Sans")
        ax.plot([8, 92], [134.5, 134.5], color=RULE, lw=0.8)
    ax.plot([8, 92], [6.5, 6.5], color=RULE, lw=0.8)
    ax.text(50, 4.0, f"— {page_no} —", fontsize=8.5, color=MUTED, ha="center", fontfamily="DejaVu Sans")
    return fig, ax


def add_para(ax, x, y, text, width=96, fs=8.6, color=INK, lh=2.15, bold=False, italic=False, family="DejaVu Sans"):
    lines = []
    for raw in text.split("\n"):
        if raw.strip() == "":
            lines.append("")
        else:
            lines.extend(textwrap.wrap(raw, width=width))
    for ln in lines:
        if ln:
            ax.text(x, y, ln, fontsize=fs, color=color, fontfamily=family,
                    fontweight=("bold" if bold else "normal"),
                    fontstyle=("italic" if italic else "normal"), va="top")
        y -= lh
    return y


def add_heading(ax, x, y, title, fs=11.3):
    ax.text(x, y, title, fontsize=fs, fontweight="bold", fontfamily="Georgia", color=GREEN, va="top")
    ax.plot([x, 92], [y - 2.3, y - 2.3], color=RULE, lw=0.8)
    return y - 4.0


def add_table(ax, x0, y0, col_ws, headers, rows, fs=7.0, row_h=3.1, aligns=None, bold_rows=()):
    if aligns is None:
        aligns = ["left"] + ["right"] * (len(headers) - 1)
    total_w = sum(col_ws)
    ax.plot([x0, x0 + total_w], [y0, y0], color=INK, lw=1.2)
    ax.add_patch(Rectangle((x0, y0 - row_h - 0.5), total_w, row_h + 0.5, facecolor=BG_SOFT, edgecolor="none"))
    cx = x0
    for hd, w, al in zip(headers, col_ws, aligns):
        tx = cx + 0.6 if al == "left" else cx + w - 0.6
        ax.text(tx, y0 - (row_h + 0.5) / 2, hd, fontsize=fs, fontweight="bold",
                fontfamily="DejaVu Sans", color=INK, ha=al, va="center")
        cx += w
    y = y0 - row_h - 0.5
    ax.plot([x0, x0 + total_w], [y, y], color=INK, lw=0.8)
    for r_i, row in enumerate(rows):
        is_b = r_i in bold_rows
        if is_b:
            ax.add_patch(Rectangle((x0, y - row_h), total_w, row_h, facecolor="#ECFDF5", edgecolor="none"))
        elif r_i % 2 == 1:
            ax.add_patch(Rectangle((x0, y - row_h), total_w, row_h, facecolor="#FAFAFB", edgecolor="none"))
        cx = x0
        for j, (val, w, al) in enumerate(zip(row, col_ws, aligns)):
            tx = cx + 0.6 if al == "left" else cx + w - 0.6
            ax.text(tx, y - row_h / 2, str(val), fontsize=fs,
                    fontweight=("bold" if is_b else "normal"),
                    fontfamily="DejaVu Sans", color=(GREEN if (is_b and j == 0) else INK),
                    ha=al, va="center")
            cx += w
        y -= row_h
    ax.plot([x0, x0 + total_w], [y, y], color=INK, lw=1.2)
    return y - 2.0


def build():
    pages = []

    # ============================================================
    # SAYFA 1: BAŞLIK, ÖZET, KATKILAR, GİRİŞ
    # ============================================================
    fig, ax = new_page(1)
    ax.text(50, 133.0,
            "ÇINAR: Tam-Matris SO(5) Paralel Grup Taraması ve\n"
            "Çöküşsüz Leave-One-Out Prototip Çapraz Entropisi ile\n"
            "Sabit Bellekli Hibrit Türkçe Dil Modelleme ve Durum Takibi",
            fontsize=13.8, fontweight="bold", fontfamily="Georgia", color=INK,
            ha="center", va="top", linespacing=1.32)
    ax.text(50, 118.6, "Bağımsız Araştırma Teknik Raporu (v2.7) · Efe · Aralık 2026",
            fontsize=9.2, fontfamily="DejaVu Sans", color=GRAY, ha="center", va="top")
    ax.text(50, 115.6, "Kod ve 34 JSON Kaydı: github.com/ef777/cinar-lm  ·  Ağırlıklar (22 Dosya): Release v2.7-final",
            fontsize=8.2, fontfamily="DejaVu Sans", color=GREEN, ha="center", va="top")
    ax.plot([8, 92], [113.0, 113.0], color=RULE, lw=1.0)

    ax.add_patch(FancyBboxPatch((8, 70.6), 84, 40.4, boxstyle="round,pad=0,rounding_size=1.2",
                                facecolor=BG_SOFT, edgecolor=RULE, lw=0.9))
    ax.text(10.5, 109.2, "Özet", fontsize=10.2, fontweight="bold", fontfamily="Georgia", color=GREEN, va="top")
    ozet = (
        "Modern Transformer dil modelleri iki temel mimari darboğazla karşılaşır: bağlam uzunluğuyla doğrusal büyüyen "
        "KV-önbellek belleği ve eğitim uzunluğunun ötesinde değişmeli olmayan (non-abelian) durum takibinde çöküş. "
        "Bu çalışmada tek bir tüketici ekran kartında (Intel Arc A770 16GB, ~20M–21.4M parametre) geliştirilen ve "
        "doğrulanan sabit bellekli hibrit mimari ÇINAR sunulmaktadır. ÇINAR dört bileşeni birleştirir: (1) 256+ adımda "
        "izometrik gradyan akışı sağlayan Tam-Matris SO(5) Givens Paralel Taraması (katman başına 200 float), "
        "(2) doğal Türkçe metinde Haar dönüş gürültüsünü kesip mantık okumada açılan İkili İçerik Kapısı, (3) 20.911 "
        "köklü sıfır-sızıntılı morfolojik önbellek + sürpriz kapılı seyrek Hipokamp + gradyansız hızlı bellek ve "
        "(4) çıkarımda sıfır ek parametre/adaptör bırakan çöküşsüz Leave-One-Out Prototip Çapraz Entropisi (ProtoCE).\n"
        "Temiz 64.064 sözlüklü Türkçe + yalnız son-cevap S3 ortak eğitiminde (eğitim <=8 hamle) ÇINAR 3 bağımsız "
        "tohumda 1..256 hamlenin tamamında %100.0 +/- 0.0 (360/360) ve Türkçe web dolgu sonrası 360/360 doğruluk elde "
        "ederken (12.7x küçük bellek, Türkçe BPB 1.8028 +/- 0.0007), ham durumuna aynı ProtoCE bağlanan DeltaProduct "
        "256 hamlede %23.3'e erir ve Tam-Dikkat Transformer %15.0'te kalır. Resmi 4 Türkçe test setinde (web, wiki, "
        "haber, bozuk) birleşik ÇINAR-v2 eşit bütçeli Tam-Dikkat KÖK-G'yi 4/4 sette hem durağan hem gradyansız hızlı "
        "bellekle 9.5x–37.8x küçük sabit O(1) bellekle geçer. Son olarak 120 durumlu NC1-tam S5 grubunda (Barrington "
        "Teoremi, şans %0.83, sıfır ara etiket) ProtoCE genel bir buluş olduğunu kanıtlar: ÇINAR 16h %100, 32h %91.7, "
        "64h %52.5 ve 1.024h %97.1 pariteye ulaşır; yalnız L<=2 gören 120x120 sıfır-atışta 4h %97.5 / 8h %80.0 verir; "
        "DeltaProduct+ProtoCE saf S5'te 1..32h %100 / 256h %83.3 yaparken Transformer+ProtoCE 32h'de %0.83'e çöker."
    )
    add_para(ax, 10.5, 106.1, ozet, width=108, fs=7.25, color=INK, lh=1.74)

    y = add_heading(ax, 8, 68.0, "1. Giriş ve Temel Bilimsel Katkılar")
    y = add_para(ax, 8, y,
        "Sabit derinlikli Transformer modelleri TC0 devre sınıfında yer alır ve ara adım (Chain-of-Thought) yazmadan "
        "Barrington Teoremi gereği NC1-tam olan 120 durumlu S5 gibi çözülemez grupları takip edemez. Öte yandan "
        "DeltaProduct gibi yoğun yinelemeli bellekler, doğal dil modelleme ile durum takibi aynı anahtar-değer "
        "matrisini paylaştığında girişim yaşar ve Householder katsayısı beta in (0, 2) tam yansımadan saptığında üstel erir.\n"
        "Bu rapor ÇINAR'ın v1'den v2.7'ye tam deneysel yolculuğunu; başarısız hipotezler (v2.4 tek başına kapı, v2.5 "
        "pi-ölçekleme yanlışlaması, v2.6 saf within çöküşü), hakem kontrollü ablasyonlar, 3 tohum doğrulaması, 4 resmi "
        "Türkçe dil seti ve 120 durumlu S5 mekanistik ağırlık incelemesiyle birlikte şeffafça belgelemektedir.",
        width=98, fs=8.0, lh=1.96)

    y -= 0.9
    katkilar = [
        ("K1 · Tam-Matris SO(5) + İkili İçerik Kapısı:",
         "Householder det=0 gradyan ölümünü giderir (T=256 gradyan oranı 0.988–1.009) ve Haar dönüş gürültüsünün "
         "bozduğu Türkçe BPB açığını %100 kapatır (1.9808 -> 1.7962, 12.7x küçük bellekle Tam-Dikkat 1.7980'i geçer)."),
        ("K2 · Çöküşsüz Leave-One-Out ProtoCE (Sıfır Çıkarım Adaptörü):",
         "Saf sınıf-içi varyans kaybının yol açtığı lam(=)=0.0070 -> I5 çöküşünü teşhis edip ortadan kaldırır. Gerçek "
         "64K Türkçe LM içinde 1..256 hamlede 360/360 (%100) sağlar ve sıfır ara etiketle 120 durumlu S5'e genellenir."),
        ("K3 · Birleşik Türkçe Morfolojik Gövde + Gradyansız Hızlı Bellek:",
         "Toplamı tam 1.0000000 doğrulanan 20.911 köklü morfolojik önbellek, sürpriz kapılı seyrek Hipokamp ve "
         "0-backward hızlı bellekle resmi 4 Türkçe test setinin tamamında Tam-Dikkat KÖK-G'yi geçer."),
        ("K4 · Açık Tekrarlanabilirlik ve Tam Ağırlık Yayını:",
         "Tüm 34 JSON deney kaydı, katı nedensellik testleri (0.00e+00 sızıntı) ve SHA256 doğrulamalı 22 eğitilmiş "
         "PyTorch ağırlığı (2.37 GB) github.com/ef777/cinar-lm üzerinden herkese açık yayınlanmıştır."),
    ]
    for tc, bc in katkilar:
        ax.text(9.5, y, tc, fontsize=8.3, fontweight="bold", fontfamily="DejaVu Sans", color=GREEN, va="top")
        y = add_para(ax, 11.5, y - 2.1, bc, width=90, fs=8.0, color=INK, lh=1.98)
        y -= 0.7

    pages.append(fig)

    # ============================================================
    # SAYFA 2: MİMARİ VE MATEMATİKSEL FORMÜLASYON
    # ============================================================
    fig, ax = new_page(2)
    y = add_heading(ax, 8, 131.5, "2. Mimari ve Matematiksel Formülasyon")

    ax.text(8, y, "2.1 Tam-Matris SO(5) Givens Paralel Grup Taraması (lie_tarama.py)", fontsize=9.3, fontweight="bold", fontfamily="DejaVu Sans", color=INK, va="top")
    y = add_para(ax, 8, y - 2.6,
        "Erken tek-sütunlu vektör durumu s_t = P_t e_0 in R^5, e_0'ı sabitleyen S4 alt-grubu yüzünden 120 durumlu S5'i "
        "5 duruma çökertir. ÇINAR bunun yerine hg paralel baş boyunca tam 5x5 dik matris P_t in SO(5) tutar (hg=8 için "
        "yalnız 200 float/katman — DeltaProduct'tan 82x, T=256 tam dikkatten 655x küçük). S5 grubu 4 boyutlu standart "
        "indirgenemez temsil + 1 boyutlu parite işareti doğrudan toplamıyla SO(5) içine birebir gömülür (tüm 120 elemanda "
        "det = +1). Her token 10 Givens açısı (5 ayrık düzlem çifti) ve 1 sıfırlama kapısı üretir:",
        width=96, fs=8.2, lh=2.1)

    ax.add_patch(FancyBboxPatch((10, y - 8.6), 80, 8.0, boxstyle="round,pad=0,rounding_size=0.8",
                                facecolor=BG_SOFT, edgecolor=RULE, lw=0.8))
    ax.text(50, y - 2.4, r"$Q_t = \prod_{r=1}^{5} G_r(\theta_{t,2r-1}, \theta_{t,2r}) \in SO(5), \qquad P_t = \lambda_t Q_t P_{t-1} + (1 - \lambda_t) I_5, \quad P_{-1} = I_5$",
            fontsize=8.9, ha="center", va="center", color=INK)
    ax.text(50, y - 6.0, r"İlişkisel $O(\log_2 T)$ paralel önek taraması:  $(M_2, C_2) \circ (M_1, C_1) = (M_2 M_1,\; M_2 C_1 + C_2)$",
            fontsize=8.3, ha="center", va="center", color=GREEN)
    y -= 10.4
    y = add_para(ax, 8, y,
        "CPU/XPU doğrulaması: tekil değerler [0.999999, 1.000000]; paralel vs sıralı maksimum fark 5.07e-07; T=256 "
        "üzerinden geri yayılım gradyan oranı ||dL/dx_0|| / ||dL/dx_255|| = 0.988–1.009 (det=0 geçen O(4) için 0.0000).",
        width=96, fs=8.1, lh=2.08)

    y -= 1.2
    ax.text(8, y, "2.2 İçerik-Duyarlı İkili Kapı (Haar Gürültüsü ve Gizli Gradyan Sızıntısı Çözümü)", fontsize=9.3, fontweight="bold", fontfamily="DejaVu Sans", color=INK, va="top")
    y = add_para(ax, 8, y - 2.6,
        "Doğal Türkçe metinde rastgele SO(5) dönüşlerinin çarpımı artık akışa Haar beyaz gürültüsü basar (v2.1 BPB=1.9808). "
        "v2.2'de yalnız ana çıkışa kapı koymak, Hipokamp'a giden durum_ek yolunda ikinci kapısız geçit bırakmıştı "
        "(ana kapı sıfırken durum_ek gradyanı 0.1724). ÇINAR v2.4+ iki yolu da kapalı başlayan (-3.0 -> 0.047) ve RNG "
        "kayması sıfır olan bağımsız içerik kapılarıyla denetler:",
        width=96, fs=8.2, lh=2.1)

    ax.add_patch(FancyBboxPatch((10, y - 7.4), 80, 6.8, boxstyle="round,pad=0,rounding_size=0.8",
                                facecolor=BG_SOFT, edgecolor=RULE, lw=0.8))
    ax.text(50, y - 2.1, r"$g_{\mathrm{cik}} = \sigma(W_{\mathrm{cik}}\,\mathrm{Norm}(x) + b_{\mathrm{cik}}), \qquad g_{\mathrm{hipo}} = \sigma(W_{\mathrm{hipo}}\,\mathrm{Norm}(x) + b_{\mathrm{hipo}})$",
            fontsize=8.7, ha="center", va="center", color=INK)
    ax.text(50, y - 5.2, r"$y = \mathrm{Hipokamp}\!\left(x + g_{\mathrm{hipo}} \odot W_{\mathrm{durum}}\,\mathrm{vec}(P)\right) + g_{\mathrm{cik}} \odot W_{\mathrm{lie}}\,\mathrm{vec}(P)$",
            fontsize=8.7, ha="center", va="center", color=GREEN)
    y -= 9.2
    y = add_para(ax, 8, y,
        "Sıfır sızıntı testi: her iki bias -100 iken |grad(W_lie)| = 0.00e+00 ve |grad(W_durum)| = 0.00e+00. Eğitilmiş "
        "v2.7 modellerinde kapılar Türkçe metinde kapalı kalır (0.137 / 0.102) ve S3 '=' konumunda açılır (0.204 / 0.254).",
        width=96, fs=8.1, lh=2.08)

    y -= 1.2
    ax.text(8, y, "2.3 Çöküşsüz Leave-One-Out Prototip Çapraz Entropisi (ProtoCE)", fontsize=9.3, fontweight="bold", fontfamily="DejaVu Sans", color=INK, va="top")
    y = add_para(ax, 8, y - 2.6,
        "v2.6'da yalnız sınıf-içi varyans (within) cezası uygulandığında paralel W=8 dikkat katmanları 1..5 hamleyi "
        "tek başına çözerken LieTarama lam(=)=0.0070 yaparak tüm 6 sınıfı I_5'e çökertti (between=0.000000). Bu kestirmeyi "
        "döngüsüz, tamamen yoğun cebirsel Leave-One-Out metrik softmax ile kalıcı olarak kapattık:",
        width=96, fs=8.2, lh=2.1)

    ax.add_patch(FancyBboxPatch((10, y - 10.0), 80, 9.4, boxstyle="round,pad=0,rounding_size=0.8",
                                facecolor=BG_SOFT, edgecolor=RULE, lw=0.8))
    ax.text(50, y - 2.4, r"$c_k = \frac{1}{n_k}\sum_{m: y_m=k} h_m, \qquad h_m - c_{y_m}^{(-m)} = \frac{n_{y_m}}{n_{y_m} - 1}(h_m - c_{y_m})$",
            fontsize=8.9, ha="center", va="center", color=INK)
    ax.text(50, y - 6.6, r"$\mathcal{L}_{\mathrm{ProtoCE}} = -\frac{1}{|S|}\sum_{m \in S} \log \frac{\exp(-\tilde{d}^2(h_m, c_{y_m}^{(-m)}) / \tau)}{\sum_{k:\,n_k \geq 2} \exp(-\tilde{d}^2(h_m, c_k) / \tau)}, \qquad \tau = 0.04$",
            fontsize=8.7, ha="center", va="center", color=GREEN)
    y -= 11.8
    y = add_para(ax, 8, y,
        "Özellikler: (1) Çöküşte (h_m -> I_5) tüm mesafeler sıfırlandığı için ProtoCE = ln(K) olur (çöküşe sıfır ödül); "
        "(2) Doğal çapraz entropi ölçeği NLL ile uyumludur; (3) Tamamen yoğun tensör işlemleri (XPU-güvenli); "
        "(4) Yalnız eğitimde takılır, çıkarımda sökülür (0 ek parametre, '=' dışı gradyan = 0.00e+00).",
        width=96, fs=8.1, lh=2.08)

    y -= 1.2
    ax.text(8, y, "2.4 Morfolojik Kök-Ek Önbelleği, Sürpriz Kapılı Hipokamp ve Gradyansız Hızlı Bellek", fontsize=9.3, fontweight="bold", fontfamily="DejaVu Sans", color=INK, va="top")
    add_para(ax, 8, y - 2.6,
        "Türkçe dil modelinde (cinar.py) 64.000 sözlük parçası 20.911 ayrık kök sınıfına ayrılır (morfo.py, sınıf-içi "
        "sapma 7.77e-16) ve c=0,1,2 derecelerinde tam olasılık dağılımı (sum_y p(y) = 1.0000000, y=0 sızıntısız) oluşturur. "
        "4-kafa Top-8 seyrek Hipokamp yazma hızını nedensel sürpriz skoru u_t = -log p_WB(x_t|x_<t) ile ayarlar. Test "
        "aşamasında hizli_bellek.py 0 türevle sürpriz-ağırlıklı delta önbelleği uygular (300 KB ayar / 1.7 MB tutulan test).",
        width=96, fs=8.1, lh=2.08)

    pages.append(fig)

    # ============================================================
    # SAYFA 3: 64K TÜRKÇE + S3 (3 TOHUM & 2x3 FAKTÖRİYEL)
    # ============================================================
    fig, ax = new_page(3)
    y = add_heading(ax, 8, 131.5, "3. Gerçek 64K Türkçe + S3 Ortak Eğitimi (3 Tohum & 2x3 Faktöriyel)")

    add_para(ax, 8, y,
        "Protokol (V = 64.064, Türkçe 0..63.999 ile 0 çakışma): 4 katman d=256 modeller 2.000 adım eğitildi (B=8, T=256: "
        "6 Türkçe web satırı + 2 son-cevap S3 satırı, uzunluk 1..8, ara adım etiketi YOK). Değerlendirme ayrı dev/test "
        "tohumları, tüm 64.064 token üzerinde top-1 argmax (şans %16.7), 1..3 hamle tam tarama, Türkçe web BPB (40.960 "
        "hedef), 258 periyodik 256-hamle ve 120 Türkçe-dolgu + 64-hamle sıfırlama testini içerir.",
        width=96, fs=8.2, lh=2.1)

    ax_f1 = fig.add_axes([0.11, 0.50, 0.80, 0.28])
    lengths = [1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64, 128, 256]
    cinar_3s = [100] * 13
    dp_raw = [100, 100, 100, 98.33, 94.17, 90.0, 87.5, 85.83, 51.67, 35.0, 30.0, 31.67, 23.33]
    dp_ctl = [100, 100, 75.83, 62.5, 40.0, 32.5, 21.67, 21.67, 15.83, 13.33, 19.17, 17.5, 13.33]
    cinar_no = [100, 100, 84.17, 49.17, 31.67, 38.33, 28.33, 33.33, 25.0, 12.5, 16.67, 20.83, 11.67]
    trf_ctl = [19.17, 21.67, 11.67, 13.33, 12.5, 15.0, 15.83, 22.5, 14.17, 16.67, 15.83, 14.17, 15.0]

    ax_f1.axvspan(1, 8, color="#ECFDF5", alpha=0.75, label="Eğitim bölgesi (L <= 8)")
    ax_f1.axhline(16.67, color="#9CA3AF", ls=":", lw=1.1, label="Rastgele 6-sınıf şansı (%16.7)")
    ax_f1.plot(lengths, cinar_3s, "-o", color=GREEN, lw=2.4, ms=4.5, label="ÇINAR SO(5) + ProtoCE (3 tohum: 360/360)")
    ax_f1.plot(lengths, dp_raw, "-s", color=AMBER, lw=1.8, ms=4.0, label="DeltaProduct + ProtoCE (ham q^T S kancası)")
    ax_f1.plot(lengths, dp_ctl, "--^", color="#94A3B8", lw=1.3, ms=3.5, label="DeltaProduct kontrol (ProtoCE yok)")
    ax_f1.plot(lengths, cinar_no, "--v", color=BLUE, lw=1.3, ms=3.5, label="ÇINAR SO(5) kontrol (ProtoCE yok)")
    ax_f1.plot(lengths, trf_ctl, ":d", color="#64748B", lw=1.3, ms=3.5, label="Tam-Dikkat Transformer (524K bellek)")
    ax_f1.set_xscale("log", base=2)
    ax_f1.set_xticks([1, 2, 4, 8, 16, 32, 64, 128, 256])
    ax_f1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_f1.set_ylim(-3, 108)
    ax_f1.set_xlabel("Dizi Uzunluğu (S3 Hamle Sayısı, log2 ölçek)", fontsize=8.2, color=INK)
    ax_f1.set_ylabel("Tam Top-1 Doğruluk (%)", fontsize=8.2, color=INK)
    ax_f1.set_title("Şekil 1: 64K Türkçe LM + S3 Dış-Değerleme (1..256 Hamle, Sıfır Çıkarım Adaptörü)", fontsize=8.9, fontweight="bold", color=INK, pad=6)
    ax_f1.grid(True, alpha=0.25, lw=0.6)
    ax_f1.legend(loc="lower left", fontsize=6.7, frameon=True, facecolor="#FFFFFF", framealpha=0.92, ncol=2)
    ax_f1.spines["top"].set_visible(False); ax_f1.spines["right"].set_visible(False)

    ax.text(8, 63.0, "Tablo 1: Kontrollü 2x3 Faktöriyel ve 3-Tohum Doğrulaması (V = 64.064, 2.000 adım, A770 XPU)",
            fontsize=8.5, fontweight="bold", fontfamily="DejaVu Sans", color=INK, va="top")
    headers1 = ["Model / Kol", "Bellek", "TR BPB", "8h", "16h", "32h", "64h", "128h", "256h", "TR Dolgu+64h"]
    col_ws1 = [22.0, 7.6, 7.8, 5.4, 5.4, 5.4, 5.4, 5.8, 5.8, 13.4]
    rows1 = [
        ["Transformer (v27_duz_kontrol)", "524,288", "1.7963", "22.5", "14.2", "16.7", "15.8", "14.2", "15.0", "—"],
        ["Transformer + ProtoCE", "524,288", "1.7924", "22.5", "14.2", "16.7", "20.0", "16.7", "0.0", "—"],
        ["DeltaProduct NH=2 (kontrol)", "40,960", "1.8029", "21.7", "15.8", "13.3", "19.2", "17.5", "13.3", "—"],
        ["DeltaProduct + ProtoCE (blok)", "40,960", "1.8040", "15.8", "16.7", "19.2", "17.5", "15.0", "10.8", "—"],
        ["DeltaProduct + ProtoCE (ham q^TS)", "40,960", "1.8049", "85.8", "51.7", "35.0", "30.0", "31.7", "23.3", "—"],
        ["ÇINAR SO(5) (ProtoCE yok, v26)", "41,360", "1.7970", "33.3", "25.0", "12.5", "16.7", "20.8", "11.7", "—"],
        ["ÇINAR v2.6 saf-within (çöküş)", "41,360", "1.7993", "44.2", "17.5", "13.3", "15.0", "13.3", "13.3", "—"],
        ["ÇINAR v2.7 (aw=0.15, tohum 0)", "41,360", "1.7999", "100.0", "100.0", "100.0", "100.0", "100.0", "97.5", "100.0 (120/120)"],
        ["ÇINAR v2.7 (aw=0.0, tohum 0)", "41,360", "1.8038", "100.0", "100.0", "100.0", "100.0", "100.0", "100.0", "100.0 (120/120)"],
        ["ÇINAR v2.7 (aw=0.0, tohum 1)", "41,360", "1.8022", "100.0", "100.0", "100.0", "100.0", "100.0", "100.0", "100.0 (120/120)"],
        ["ÇINAR v2.7 (aw=0.0, tohum 2)", "41,360", "1.8025", "100.0", "100.0", "100.0", "100.0", "100.0", "100.0", "100.0 (120/120)"],
        ["ÇINAR v2.7 3-Tohum Ort.", "41,360", "1.8028", "100.0", "100.0", "100.0", "100.0", "100.0", "100.0", "100.0 (360/360)"],
    ]
    y_t1 = add_table(ax, 8, 60.5, col_ws1, headers1, rows1, fs=6.7, row_h=3.0, bold_rows=(11,))

    add_para(ax, 8, y_t1,
        "Özet Tanı: (1) Ara etiketli saf-S3 sağlık testi DeltaProduct kodumuzda beta in [0.004, 1.991] aralığının ve "
        "yansıma mekanizmasının hatasız olduğunu doğruladı (4h %100, 16h %93.3). (2) Ham durum q^T S kancasında ProtoCE "
        "DeltaProduct'ı 8h'de %21.7 -> %85.8'e çıkarsa da 64K Türkçe ortak eğitiminde 256h'de %23.3'e erir; ÇINAR ise "
        "3 bağımsız tohumda 360/360 (%100.0) ve periyodik-256'da %89.02 +/- 5.06 sağlar.",
        width=98, fs=8.0, lh=2.05)

    pages.append(fig)

    # ============================================================
    # SAYFA 4: 120-DURUMLU S5 (NC1-TAM) & MEKANİSTİK ANALİZ
    # ============================================================
    fig, ax = new_page(4)
    y = add_heading(ax, 8, 131.5, "4. 120 Durumlu S5 (NC1-Tam, Barrington Teoremi) ve Mekanistik Analiz")

    add_para(ax, 8, y,
        "S3 çözülebilir bir gruptur (TC0); Barrington Teoremi gereği ilk NC1-tam permütasyon grubu S5'tir (120 durum, "
        "içinde 60 elemanlı basit A5 grubu; rastgele şans %0.83). Çakışma garantili sınıf-eşli LOO ProtoCE (L=16'da "
        "120/120 sınıf, Cayley çapı=10 üstünde) ile ÇINAR SO(5), DeltaProduct ve Transformer sıfır ara etiketle kıyaslandı; "
        "ek olarak yalnız L<=2 ile 120x120 sıfır-atış homomorfizma testi (cinar_tam120_L2) çalıştırıldı.",
        width=96, fs=8.2, lh=2.08)

    ax_l = fig.add_axes([0.10, 0.525, 0.39, 0.255])
    ax_r = fig.add_axes([0.55, 0.525, 0.39, 0.255])
    s5_L = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    c_acc = [100, 100, 100, 100, 100, 91.67, 52.5, 15.0, 2.92, 1.25, 2.08]
    d_acc = [100, 100, 100, 100, 100, 100, 99.58, 93.75, 83.33, 55.42, 15.42]
    t_acc = [100, 100, 100, 100, 94.58, 0.83, 0.42, 0.42, 0.42, 0.42, 0.83]
    z_acc = [100, 100, 90.83, 65.42, 42.08, 16.25, 7.5, 3.33, 4.17, 1.67, 3.75]

    c_par = [100, 100, 100, 100, 100, 100, 99.17, 97.08, 96.67, 96.67, 97.08]
    d_par = [100, 100, 100, 100, 100, 100, 100, 96.25, 88.75, 68.33, 53.33]
    t_par = [100, 100, 100, 100, 94.58, 47.5, 47.08, 48.75, 51.67, 47.92, 57.92]

    ax_l.axvspan(1, 16, color="#ECFDF5", alpha=0.65)
    ax_l.axhline(0.83, color="#9CA3AF", ls=":", lw=1.0)
    ax_l.plot(s5_L, d_acc, "-s", color=AMBER, lw=2.0, ms=3.8, label="DeltaProduct + ProtoCE")
    ax_l.plot(s5_L, c_acc, "-o", color=GREEN, lw=2.2, ms=4.0, label="ÇINAR SO(5) + ProtoCE")
    ax_l.plot(s5_L, z_acc, "--^", color=BLUE, lw=1.5, ms=3.5, label="ÇINAR 120x120 (yalnız L<=2!)")
    ax_l.plot(s5_L, t_acc, ":d", color="#64748B", lw=1.5, ms=3.5, label="Transformer + ProtoCE")
    ax_l.set_xscale("log", base=2); ax_l.set_xticks([1, 4, 16, 64, 256, 1024])
    ax_l.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_l.set_ylim(-3, 108); ax_l.set_xlabel("Hamle Sayısı (log2)", fontsize=7.8); ax_l.set_ylabel("Tam 120-Durum Doğruluk (%)", fontsize=7.8)
    ax_l.set_title("Şekil 2a: Saf 120-Durumlu S5 Doğruluğu", fontsize=8.3, fontweight="bold", color=INK)
    ax_l.grid(True, alpha=0.25, lw=0.6); ax_l.legend(fontsize=6.3, loc="lower left", framealpha=0.92)
    ax_l.spines["top"].set_visible(False); ax_l.spines["right"].set_visible(False)

    ax_r.axvspan(1, 16, color="#ECFDF5", alpha=0.65)
    ax_r.axhline(50.0, color="#9CA3AF", ls=":", lw=1.0, label="Rastgele parite (%50)")
    ax_r.plot(s5_L, c_par, "-o", color=GREEN, lw=2.2, ms=4.0, label="ÇINAR SO(5) (1024h: %97.1!)")
    ax_r.plot(s5_L, d_par, "-s", color=AMBER, lw=1.8, ms=3.8, label="DeltaProduct (1024h: %53.3)")
    ax_r.plot(s5_L, t_par, ":d", color="#64748B", lw=1.5, ms=3.5, label="Transformer (32h: %47.5)")
    ax_r.set_xscale("log", base=2); ax_r.set_xticks([1, 4, 16, 64, 256, 1024])
    ax_r.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_r.set_ylim(40, 104); ax_r.set_xlabel("Hamle Sayısı (log2)", fontsize=7.8); ax_r.set_ylabel("Parite Doğruluğu (%)", fontsize=7.8)
    ax_r.set_title("Şekil 2b: Uzun Ufuk Parite (1..1.024 Hamle)", fontsize=8.3, fontweight="bold", color=INK)
    ax_r.grid(True, alpha=0.25, lw=0.6); ax_r.legend(fontsize=6.3, loc="lower left", framealpha=0.92)
    ax_r.spines["top"].set_visible(False); ax_r.spines["right"].set_visible(False)

    ax.text(8, 66.5, "Tablo 2: Saf 120-Durumlu S5 (NC1-Tam, Sıfır Ara Adım Etiketi, Şans = %0.83)",
            fontsize=8.5, fontweight="bold", fontfamily="DejaVu Sans", color=INK, va="top")
    headers2 = ["Koşu", "Protokol", "16h", "32h", "64h", "128h", "256h", "512h", "1024h", "1024h Par"]
    col_ws2 = [16.5, 16.5, 6.0, 6.0, 6.0, 6.2, 6.2, 6.2, 6.2, 8.2]
    rows2 = [
        ["duz_gen5", "Transformer (L<=16)", "94.6", "0.8", "0.4", "0.4", "0.4", "0.4", "0.8", "%57.9"],
        ["cinar_gen5", "ÇINAR SO(5) (L<=16)", "100.0", "91.7", "52.5", "15.0", "2.9", "1.3", "2.1", "%97.1"],
        ["dp_gen5", "DeltaProduct (L<=16)", "100.0", "100.0", "99.6", "93.8", "83.3", "55.4", "15.4", "%53.3"],
        ["cinar_tam120_L2", "ÇINAR 120x120 (L<=2)", "42.1*", "16.3", "7.5", "3.3", "4.2", "1.7", "3.8", "%59.2"],
    ]
    y_t2 = add_table(ax, 8, 64.0, col_ws2, headers2, rows2, fs=7.0, row_h=3.1, bold_rows=(1, 2))
    ax.text(8, y_t2 + 0.8, "*cinar_tam120_L2 tepe değerleri: 4h %97.5, 8h %80.0, 16h %50.8 (sıfır-atış; yalnız L=1,2 gördü).",
            fontsize=7.2, fontstyle="italic", color=MUTED, va="top")

    y_m = add_heading(ax, 8, y_t2 - 2.6, "4.1 Mekanistik Ağırlık Analizi ve İki Tamamlayıcı Buluş", fs=10.2)
    add_para(ax, 8, y_m,
        "Kaydedilen s5_cinar_gen5_t0.pt ağırlıklarının CPU incelemesi SO(5) LieTarama'nın S5'in Coxeter ilişkilerini "
        "yalnız son cevap etiketinden kendiliğinden keşfettiğini doğruladı (tüm takaslarda lam = 1.0000):\n"
        "  • İnvolüsyon ilişkisi Q(s_i)^2 = I_5: 16 kafanın 10'u 0.0022–0.0048 RMS hatasına indi; bu nedenle parite "
        "1.024 ardışık çarpımda (eğitimin 64 katı!) %97.08 doğrulukla korunmaktadır.\n"
        "  • Örgü (Braid) ilişkisi (Q(s_i) Q(s_{i+1}))^3 = I_5: 4. kafa 0.0728 RMS'e inerek L=16 (%100) ve L=32'de "
        "(%91.7) 120 durumu temiz ayırmaktadır.\n"
        "  • İki Ayrı Katkı: (1) Leave-One-Out ProtoCE genel bir NC1 eğitim kaybıdır — saf S5'te DeltaProduct'ı da "
        "1..32h %100, 64h %99.6, 256h %83.3 ve 512h %55.4'e taşır (Transformer+ProtoCE 32h %0.83'te çöker). "
        "(2) Buna karşın DeltaProduct 1.024h paritede %53.3'e ve gerçek 64K Türkçe ortak eğitimde %23.3'e çökerken "
        "ÇINAR'ın ayrıştırılmış 200-float SO(5) + ikili kapı mimarisi gerçek dil modelinde %100'ü korur.",
        width=102, fs=7.8, lh=1.95)

    pages.append(fig)

    # ============================================================
    # SAYFA 5: RESMİ 4 TÜRKÇE SET + HIZLI BELLEK + V1 MQAR
    # ============================================================
    fig, ax = new_page(5)
    y = add_heading(ax, 8, 131.5, "5. Resmi 4-Set Türkçe Dil Modeli ve Gradyansız Hızlı Bellek")

    add_para(ax, 8, y,
        "Birleşik ÇINAR-v2 (cinar_v2_t0: ikili kapılı SO(5) + 4-kafa sürprizli Hipokamp + SWAX dar pencere + 20.911 "
        "köklü morfolojik önbellek; 21.41M param, 62.424 sabit O(1) durum) ile eşit bütçeli Tam-Dikkat KÖK-G (kokg_t0; "
        "20.28M param, T=256'da 589.824 / T=1024'te 2.359.296 KV) 1.500 adımda (6.14M parça) 4 resmi sette kıyaslandı.",
        width=96, fs=8.2, lh=2.1)

    ax_3l = fig.add_axes([0.10, 0.525, 0.44, 0.25])
    ax_3r = fig.add_axes([0.60, 0.525, 0.34, 0.25])

    sets = ["web", "wiki", "haber", "bozuk"]
    x_i = np.arange(len(sets))
    w_b = 0.20
    k_st = [1.2032, 1.2488, 1.3802, 2.1152]
    c_st = [1.1988, 1.2455, 1.3798, 2.1131]
    k_fm = [1.1927, 1.2373, 1.3606, 2.0880]
    c_fm = [1.1891, 1.2345, 1.3602, 2.0855]

    ax_3l.bar(x_i - 1.5 * w_b, k_st, w_b, color="#CBD5E1", label="KÖK-G durağan")
    ax_3l.bar(x_i - 0.5 * w_b, c_st, w_b, color="#6EE7B7", label="ÇINAR-v2 durağan")
    ax_3l.bar(x_i + 0.5 * w_b, k_fm, w_b, color="#64748B", label="KÖK-G + Hızlı")
    ax_3l.bar(x_i + 1.5 * w_b, c_fm, w_b, color=GREEN, label="ÇINAR-v2 + Hızlı")
    ax_3l.set_xticks(x_i); ax_3l.set_xticklabels(sets, fontsize=8.3)
    ax_3l.set_ylim(1.05, 2.25); ax_3l.set_ylabel("Tutulan Test BPB (düşük iyi)", fontsize=7.8)
    ax_3l.set_title("Şekil 3a: 4 Set Türkçe LM + 0-Backward Hızlı Bellek", fontsize=8.0, fontweight="bold")
    ax_3l.grid(axis="y", alpha=0.25, lw=0.6); ax_3l.legend(fontsize=6.2, loc="upper left", ncol=2)
    ax_3l.spines["top"].set_visible(False); ax_3l.spines["right"].set_visible(False)

    ctx = [256, 512, 1024, 2048, 4096]
    kv_trf = [6 * 2 * c * 192 / 1e6 for c in ctx]
    kv_cin = [62424 / 1e6 for _ in ctx]
    ax_3r.plot(ctx, kv_trf, "-s", color="#64748B", lw=2.0, ms=4.0, label="Tam-Dikkat KÖK-G O(T)")
    ax_3r.plot(ctx, kv_cin, "-o", color=GREEN, lw=2.4, ms=4.5, label="ÇINAR-v2 Sabit O(1)")
    ax_3r.set_xscale("log", base=2); ax_3r.set_xticks(ctx)
    ax_3r.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_3r.set_xlabel("Bağlam Uzunluğu T (log2)", fontsize=7.8); ax_3r.set_ylabel("Çıkarım Durumu (M float)", fontsize=7.8)
    ax_3r.set_title("Şekil 3b: 9.5x – 151x Küçük Bellek", fontsize=8.1, fontweight="bold")
    ax_3r.annotate("37.8x küçük\n(T=1024)", xy=(1024, 0.062), xytext=(420, 3.3),
                   arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.0), fontsize=7.0, fontweight="bold", color=GREEN)
    ax_3r.grid(True, alpha=0.25, lw=0.6); ax_3r.legend(fontsize=6.4, loc="upper left")
    ax_3r.spines["top"].set_visible(False); ax_3r.spines["right"].set_visible(False)

    ax.text(8, 66.0, "Tablo 3: Resmi 4-Set Türkçe LM Sonuçları (d=192, n=6, 6.14M parça, 0-backward Hızlı Bellek 1.7 MB test)",
            fontsize=8.0, fontweight="bold", fontfamily="DejaVu Sans", color=INK, va="top")
    headers3 = ["Test Seti", "KÖK-G Tam", "ÇINAR Tam", "KÖK-G Temiz", "ÇINAR Temiz", "KÖK-G +HB", "ÇINAR +HB", "HB Kazanç"]
    col_ws3 = [12.0, 10.5, 10.5, 10.8, 10.8, 10.0, 10.4, 9.0]
    rows3 = [
        ["web", "1.2126", "1.2080", "1.2209", "1.2162", "1.1927", "1.1891", "-%0.82"],
        ["wiki", "1.2453", "1.2420", "1.2625", "1.2592", "1.2373", "1.2345", "-%0.88"],
        ["haber", "1.5118", "1.5116", "1.5118", "1.5116", "1.3606", "1.3602", "-%1.43"],
        ["bozuk", "2.1203", "2.1183", "2.1204", "2.1184", "2.0880", "2.0855", "-%1.30"],
        ["Morfo / Bel.", "Uyum %99.74", "Uyum %99.60", "Ek %99.83", "Ek %99.88", "589K-2.36M", "62.4K O(1)", "9.5x-37.8x"],
    ]
    y_t3 = add_table(ax, 8, 63.5, col_ws3, headers3, rows3, fs=6.9, row_h=3.2, bold_rows=(4,))

    ax.text(8, y_t3 - 1.5, "Tablo 4: v1 Algoritmik Seri Bağlantı (Korteks->Hipokamp c_to_h) — S3 ve MQAR",
            fontsize=8.2, fontweight="bold", fontfamily="DejaVu Sans", color=INK, va="top")
    headers4 = ["Mimari (Tur 1)", "Durum (S3 / MQAR)", "S3 16h", "S3 32h", "S3 64h", "S3 128h", "MQAR 16", "MQAR 32", "MQAR 64"]
    col_ws4 = [22.0, 14.0, 6.8, 6.8, 6.8, 7.2, 6.8, 6.8, 6.8]
    rows4 = [
        ["Seyrek Hipokamp (hipo)", "32,768 / 65,536", "%25.0", "%18.8", "%18.8", "%18.4", "%99.4", "%99.2", "%97.8"],
        ["Yoğun DeltaProduct (NH=2)", "32,768 / 65,536", "%99.6", "%84.0", "%35.9", "%18.4", "%99.6", "%97.2", "%73.4"],
        ["ÇINAR v1 (Korteks->Hipo)", "24,576 / 49,152 (-%25)", "%100.0", "%100.0", "%80.1", "%32.0", "%99.6", "%99.0", "%96.8"],
    ]
    y_t4 = add_table(ax, 8, y_t3 - 4.0, col_ws4, headers4, rows4, fs=6.9, row_h=3.2, bold_rows=(2,))

    add_para(ax, 8, y_t4,
        "Birleşik ÇINAR-v2 4/4 resmi Türkçe derleminde hem durağan hem gradyansız hızlı bellekle Tam-Dikkat KÖK-G'yi "
        "geçerken, çıkarım belleğini T=256'da 9.5x, T=1024'te 37.8x küçültmektedir. Tur 1 ise seri c_to_h köprüsünün "
        "%25 daha az bellekle hatırlama vs durum-takibi ödünleşimini çözdüğünü kanıtlamaktadır.",
        width=96, fs=8.1, lh=2.1)

    pages.append(fig)

    # ============================================================
    # SAYFA 6: DÜRÜST SINIRLAR, KAYNAKÇA, TEKRARLANABİLİRLİK
    # ============================================================
    fig, ax = new_page(6)
    y = add_heading(ax, 8, 131.5, "6. Dürüst Sınırlar ve Gelecek Çalışmalar")

    lims = [
        ("1. Model ve Veri Ölçeği:",
         "Tüm deneyler tek Intel Arc A770 16GB üzerinde ~20M–21.4M parametre (6.14M–15M token) ölçeğinde yürütülmüştür. "
         "Eşit bütçeli kontroller kesin olsa da 125M–7B ölçeğinde ölçekleme ve sohbet ince ayarı (SFT) sıradaki adımdır."),
        ("2. ProtoCE Denetim Kapsamı:",
         "ProtoCE ara adım etiketi istemez ve çıkarımda 0 ek parametre/adaptör bırakır; ancak eğitimde '=' konumundaki "
         "son sınıf etiketini kullanır. Etiketsiz serbest kod ve doğal metin için öz-denetimli SSL-ProtoCE geliştirilmektedir."),
        ("3. Sembolik vs Doğal Dil Akıl Yürütmesi:",
         "S3 (256 hamle) ve S5 (16–32 hamle) başarısı gerçek dil modeli içinde cebirsel durum takibini kanıtlar; "
         "genel Türkçe okuduğunu anlama veya dünya bilgisi kanıtı değildir."),
        ("4. Krohn–Rhodes Tamamlaması (Tersinir Olmayan Durumlar):",
         "S3 ve S5 tersinir permütasyon gruplarıdır. Gerçek yazılım kodu tersinir takasların yanında üzerine yazma "
         "(x = 5, if/else, flip-flop monoid) içerir; ÇINAR'ın bu birleşik duvarı sınaması sıradaki deneydir."),
    ]
    for lt, lb in lims:
        ax.text(8, y, lt, fontsize=8.6, fontweight="bold", fontfamily="DejaVu Sans", color=INK, va="top")
        y = add_para(ax, 10, y - 2.2, lb, width=92, fs=8.2, color=GRAY, lh=2.05)
        y -= 0.8

    y = add_heading(ax, 8, y - 1.5, "7. İlgili Çalışmalar")
    refs = [
        "[1] Barrington, D. A. (1989). Bounded-width polynomial-size branching programs recognize exactly those languages in NC1. JCSS.",
        "[2] De et al. (2024). Griffin: Mixing Gated Linear Recurrences with Local Attention for Efficient Language Models. arXiv:2402.19427.",
        "[3] Siems et al. (2025). DeltaProduct: Improving State-Tracking in Linear RNNs via Householder Products. arXiv:2502.10297.",
        "[4] Sparse Delta Memory (2026). Sparse key-value memory addressing in recurrent neural networks. arXiv:2607.07386.",
        "[5] Lie-SSMs (2026) & Symmetry in Time (2026). Algebraic & Lie-group structure in recurrent state tracking. arXiv:2610.00329, 2611.17162.",
    ]
    for rf in refs:
        y = add_para(ax, 8, y, rf, width=98, fs=7.9, color=INK, lh=1.95)
        y -= 0.4

    y = add_heading(ax, 8, y - 2.0, "8. Tekrarlanabilirlik, Doğrulama ve Yayınlanan Ağırlıklar")
    y = add_para(ax, 8, y,
        "Donanım: Intel Arc A770 16GB (PyTorch 2.15.0+xpu, VRAM sınırı 0.55), Ryzen 5 5500 CPU. Tüm çekirdek birim "
        "testleri (SO(5) diklik, paralel-sıralı tarama eşliği, ikili kapı 0.00e+00 sızıntı, nedensellik) CPU'da 1.35 sn'de "
        "geçer:  python -m unittest discover -s tests -v",
        width=96, fs=8.1, lh=2.1)

    ax.add_patch(FancyBboxPatch((8, y - 16.0), 84, 15.0, boxstyle="round,pad=0,rounding_size=0.8",
                                facecolor=BG_SOFT, edgecolor=RULE, lw=0.8))
    cmds = (
        "# 1) 3-tohum 64K Türkçe + S3 (1..256 hamlede 360/360, sıfır adaptör)\n"
        "python sinav_v27_proto.py --kollar v27_proto_000_05 --tohumlar 0,1,2 --adim 2000 --cihaz xpu\n"
        "# 2) 2x3 Faktöriyel Kontroller (DeltaProduct ham durum kancası & Transformer)\n"
        "python sinav_v27_bazlar.py --kollar v27_dp_proto_durum,v27_dp_kontrol,v27_duz_proto,v27_duz_kontrol\n"
        "# 3) 120-Durumlu S5 (NC1-tam) + 1.024 hamle parite & sıfır-atış L<=2\n"
        "python sinav_s5_kesin.py --ad cinar_gen5 --kume gen5 --omurga cinar --adim 4000 --max_uz 16\n"
        "# 4) Resmi 4-Set Türkçe Dil Modeli + Gradyansız Hızlı Bellek\n"
        "python cinar.py cinar_v2_t0 --omurga cinar_v2 --morfo_onb 3 --surpriz 1 --katla 0 --adim 1500\n"
        "python hizli_bellek.py cinar_v2_t0 --cihaz xpu"
    )
    ax.text(10, y - 1.4, cmds, fontsize=6.7, fontfamily="DejaVu Sans Mono", color=INK, va="top", linespacing=1.35)
    y -= 17.8

    add_para(ax, 8, y,
        "Yayınlanan Ağırlıklar (github.com/ef777/cinar-lm · Release v2.7-final): Toplam 22 eğitilmiş PyTorch ağırlığı "
        "(2.37 GB; 3-tohum v27_proto_000_05_t{0,1,2}.pt, cinar_v2_t0.pt, kokg_t0.pt, s5_cinar_gen5_t0.pt, "
        "s5_cinar_tam120_L2_t0.pt, s5_dp_gen5_t0.pt, s5_duz_gen5_t0.pt ve tüm kontrol bazları) SHA256 özetleriyle "
        "docs/WEIGHTS.md ve results/weights_sha256.txt dosyalarında sunulmuştur.",
        width=96, fs=8.1, lh=2.1)

    pages.append(fig)

    with PdfPages(OUT_PDF) as pdf:
        for idx_p, f in enumerate(pages, 1):
            pdf.savefig(f, dpi=150)
            f.savefig(os.path.join(PREVIEW_DIR, f"page_{idx_p}.png"), dpi=110)
            plt.close(f)

    print(f"GENERATED {len(pages)}-PAGE TR PDF:", OUT_PDF, "Size:", round(os.path.getsize(OUT_PDF) / 1024, 1), "KB")


if __name__ == "__main__":
    build()
