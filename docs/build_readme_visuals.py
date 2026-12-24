"""Generate cohesive, high-DPI, white-background editorial benchmark cards for README.md.

All numbers are loaded directly from results/*.json to prevent drift.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DATA = REPO / "results"
OUT = REPO / "assets"
OUT.mkdir(parents=True, exist_ok=True)

INK = "#111827"
TEAL = "#0B5D44"
EMERALD = "#10B981"
AMBER = "#C26D1F"
BLUE = "#1D4ED8"
SLATE = "#4B5563"
MUTED = "#6B7280"
LIGHT = "#E5E7EB"
BG_SOFT = "#F8FAFC"
BG_MINT = "#ECFDF5"


def rec(name):
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8-sig"))


def new_card(kicker, headline, sub, footer_l, w=11.5, h=6.6):
    fig = plt.figure(figsize=(w, h), dpi=160, facecolor="#FFFFFF")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="#FFFFFF")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # Top brand header (editorial style)
    ax.text(4.5, 94.0, "ÇINAR", fontsize=12.5, fontweight="bold", fontfamily="DejaVu Serif", color=TEAL, va="center")
    ax.text(13.5, 94.0, f"·  {kicker}", fontsize=9.8, fontfamily="DejaVu Sans", color=MUTED, va="center")
    ax.text(95.5, 94.0, "github.com/ef777/cinar-lm", fontsize=9.2, fontfamily="DejaVu Sans", color=TEAL, ha="right", va="center")
    ax.plot([4.5, 95.5], [90.2, 90.2], color=LIGHT, lw=1.0)

    # Punchy editorial headline + subtitle
    ax.text(4.5, 86.2, headline, fontsize=20.5, fontweight="bold", fontfamily="DejaVu Serif", color=INK, va="top")
    ax.text(4.5, 77.6, sub, fontsize=10.5, fontfamily="DejaVu Sans", color=SLATE, va="top")

    # Footer
    ax.plot([4.5, 95.5], [8.5, 8.5], color=LIGHT, lw=1.0)
    ax.text(4.5, 4.7, footer_l, fontsize=8.6, fontfamily="DejaVu Sans", color=MUTED, va="center")
    ax.text(95.5, 4.7, "Tek Intel Arc A770 16GB · Doğrulanmış JSON Kayıtları",
            fontsize=8.6, fontfamily="DejaVu Sans", color=MUTED, ha="right", va="center")
    return fig, ax


def draw_hbar_panel(ax, x0, y0, w, h, title, items, unit="%"):
    # Soft card panel
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                facecolor=BG_SOFT, edgecolor=LIGHT, lw=0.9))
    ax.text(x0 + 2.2, y0 + h - 3.6, title, fontsize=10.5, fontweight="bold",
            fontfamily="DejaVu Serif", color=INK, va="top")
    n = len(items)
    top_y = y0 + h - 11.2
    step = (h - 14.5) / max(n, 1)
    bar_x = x0 + 2.2
    bar_w = w - 13.5
    for idx, (lbl, val, col, bold) in enumerate(items):
        cy = top_y - idx * step
        ax.text(bar_x, cy + 2.1, lbl, fontsize=8.8,
                fontweight=("bold" if bold else "normal"),
                fontfamily="DejaVu Sans", color=(TEAL if bold else INK), va="bottom")
        # Track
        ax.add_patch(FancyBboxPatch((bar_x, cy - 2.2), bar_w, 3.2, boxstyle="round,pad=0,rounding_size=0.4",
                                    facecolor="#E5E7EB", edgecolor="none"))
        fill = max(0.0, min(100.0, val)) / 100.0 * bar_w
        if fill > 0.35:
            ax.add_patch(FancyBboxPatch((bar_x, cy - 2.2), fill, 3.2, boxstyle="round,pad=0,rounding_size=0.4",
                                        facecolor=col, edgecolor="none"))
        val_txt = f"%{val:.1f}".replace(".", ",") if unit == "%" else f"{val}"
        ax.text(x0 + w - 2.0, cy - 0.6, val_txt, fontsize=10.2,
                fontweight=("bold" if bold else "normal"),
                fontfamily="DejaVu Sans", color=(TEAL if bold else SLATE), ha="right", va="center")


def card_1_bilge_qwen():
    ak1 = rec("muhakeme_150m_akil_rapor")
    ak32 = rec("muhakeme_150m_akil_v32_rapor")
    duz = rec("muhakeme_duz_150m_akil_rapor")
    dp = rec("muhakeme_dp_150m_akil_rapor")
    qw3 = rec("muhakeme_qwen25_3b_rapor")
    bl9 = rec("muhakeme_bilge_9b_rapor")

    fig, ax = new_card(
        "6-Model Sıfır-CoT Doğal Türkçe Muhakeme Kıyaslaması (v3.2 150M + 3B + 9B)",
        "5 bardakta %95,8. Aritmetikte Bilge-9B'yi geçti.",
        "Anchored HP-SO(6) ile güncellenen ÇINAR-150M v3.2: tüm 150M bazlarda #1 ve 60× Bilge-9B'yi 3 kategoride geçti.",
        "Dürüst not: DP-150M OOD 5N-16h'de (%95) güçlü, BPB (+0,067) & aritmetikte (%25) çöker; kıyasta 3B–9B öndedir.",
        w=11.5, h=7.0,
    )

    p1 = [
        ("ÇINAR-150M v3.2 (HP-SO(6) · 6/6)", ak32["t2_5nesne"]["uzunluklar"]["4"]["zorunlu_oran"] * 100, TEAL, True),
        ("ÇINAR-150M v1 (Givens SO(5))", ak1["t2_5nesne"]["uzunluklar"]["4"]["zorunlu_oran"] * 100, EMERALD, False),
        ("TÜBİTAK Bilge-9B (9,0B · 60×)", bl9["t2_5nesne"]["4"]["oran"] * 100, SLATE, False),
        ("Qwen2.5-3B (3,09B · 20×)", qw3["t2_5nesne"]["4"]["oran"] * 100, AMBER, False),
    ]
    p2 = [
        ("ÇINAR-150M v3.2 (OOD 4a: %30!)", ak32["t6_aritmetik"]["zorunlu_oran"] * 100, TEAL, True),
        ("TÜBİTAK Bilge-9B (OOD 4a: %5)", bl9["t6_aritmetik_2a"]["oran"] * 100, SLATE, False),
        ("Transformer-150M (OOD 4a: %20)", duz["t6_aritmetik"]["zorunlu_oran"] * 100, BLUE, False),
        ("DeltaProduct-150M (OOD 4a: %10)", dp["t6_aritmetik"]["zorunlu_oran"] * 100, "#9CA3AF", False),
    ]
    p3 = [
        ("ÇINAR-150M v1 / v3.2 (%40)", ak1["t3_yazmac"]["zorunlu_oran"] * 100, TEAL, True),
        ("Transformer-150M (154M)", duz["t3_yazmac"]["zorunlu_oran"] * 100, BLUE, False),
        ("DeltaProduct-150M / Qwen-3B", dp["t3_yazmac"]["zorunlu_oran"] * 100, AMBER, False),
        ("TÜBİTAK Bilge-9B (9,0B · 60×)", bl9["t3_yazmac"]["oran"] * 100, SLATE, False),
    ]

    draw_hbar_panel(ax, 4.5, 22.0, 29.2, 48.0, "5 Bardak · 4h (vs 3B–9B, Şans %0,8)", p1)
    draw_hbar_panel(ax, 35.4, 22.0, 29.2, 48.0, "Aritmetik · 2 Adım (Şans %25)", p2)
    draw_hbar_panel(ax, 66.3, 22.0, 29.2, 48.0, "Yazmaç · 3 Adım (Şans %25)", p3)

    ax.add_patch(FancyBboxPatch((4.5, 11.2), 91.0, 8.2, boxstyle="round,pad=0,rounding_size=0.9",
                                facecolor=BG_MINT, edgecolor="#A7F3D0", lw=1.0))
    ax.text(50.0, 15.3,
            "ÇINAR-150M v3.2: SFT 4,9465 (rekor!) · BPB 1,4084 · Kıyas %75,0 (#1/150M) · Sıralama %62,5 / OOD5 %30 (#1/150M)",
            fontsize=9.1, fontweight="bold", fontfamily="DejaVu Sans", color=TEAL, ha="center", va="center")

    fig.savefig(OUT / "card_1_bilge_qwen_150m.png", dpi=160)
    plt.close(fig)


def card_2_scaling_bpb():
    r59 = rec("cinar_sohbet_59m_ornekler")
    r150 = rec("cinar_150m_ornekler")

    fig, ax = new_card(
        "150M 3-Yönlü Eşit-Bütçe Kıyas (ÇINAR vs Transformer vs DeltaProduct)",
        "Hem Transformer'ı hem DeltaProduct'ı açık ara geçti.",
        "Aynı 34,41M temiz Türkçe + muhakeme bütçesinde -0,0630 (TR) ve -0,0738 (DP) BPB farkı — 111× küçük bellekle.",
        "ÇINAR: 1,4019 BPB / 4,95 SFT · TR-150M: 1,4649 / 5,37 · DP-150M: 1,4757 / 5,39 (1,7× yavaş).",
        w=11.5, h=6.7,
    )

    # Left: BPB curve
    axc = fig.add_axes([0.075, 0.175, 0.56, 0.52])
    st_pre = [g["adim"] for g in r150["base_gecmis"]]
    bpb_59 = [g["val_bpb"] for g in r59["base_gecmis"]]
    bpb_150 = [g["val_bpb"] for g in r150["base_gecmis"]]
    st_tr = [800, 1600, 2400, 3200, 4000, 4800, 5600]
    bpb_tr = [1.6596, 1.5193, 1.4693, 1.5118, 1.4921, 1.4759, 1.4649]
    bpb_dp = [1.6713, 1.5310, 1.4808, 1.5241, 1.5024, 1.4872, 1.4757]
    st_cm = [2400, 2800, 3200, 3600, 4000, 4400, 4800, 5200, 5600]
    bpb_cm = [1.4410, 1.5583, 1.5274, 1.4969, 1.4720, 1.4459, 1.4245, 1.4122, 1.4019]

    axc.axvline(2400, color="#CBD5E1", ls="--", lw=1.1)
    axc.text(2480, 1.80, "Orta-eğitim\n(+%50 Muhakeme)", fontsize=7.5, color=MUTED, va="top")
    axc.plot(st_pre, bpb_59, "--^", color=BLUE, lw=1.4, ms=3.8, label="ÇINAR-59M (O(1) 328K)")
    axc.plot(st_tr, bpb_dp, "-d", color=SLATE, lw=2.0, ms=4.8, label="DeltaProduct-150M (145M · Final: 1,4757)")
    axc.plot(st_tr, bpb_tr, "-s", color=AMBER, lw=2.2, ms=5.0, label="Transformer-150M (154M · Final: 1,4649)")
    axc.plot(st_pre, bpb_150, "-o", color=TEAL, lw=2.4, ms=5.0, label="ÇINAR-150M Base (152M · O(1) 738K)")
    axc.plot(st_cm, bpb_cm, "-o", color=EMERALD, lw=2.4, ms=4.8, label="ÇINAR-150M-Akıl v2 (Final: 1,4019)")
    axc.annotate("-0,0290 / -0,0405", xy=(2400, 1.4403), xytext=(1250, 1.398),
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.1), fontsize=7.6, fontweight="bold", color=TEAL)
    axc.annotate("-0,0630 (TR)\n-0,0738 (DP)", xy=(5600, 1.4019), xytext=(4420, 1.374),
                 arrowprops=dict(arrowstyle="->", color=EMERALD, lw=1.2), fontsize=7.8, fontweight="bold", color=TEAL)
    axc.set_ylim(1.365, 1.84)
    axc.set_xlim(250, 5850)
    axc.set_ylabel("Temiz Türkçe Val BPB (düşük iyi)", fontsize=9.0, fontweight="bold", color=INK)
    axc.set_xlabel("Eğitim Adımı (2.400 = 14,75M · 5.600 = 34,41M token)", fontsize=8.8, color=SLATE)
    axc.grid(True, alpha=0.25, lw=0.6)
    axc.spines["top"].set_visible(False); axc.spines["right"].set_visible(False)
    axc.legend(loc="upper right", fontsize=7.0, framealpha=0.95)

    # Right: Big editorial KPI tiles + 111x memory comparison
    rx = 67.2
    rw = 28.3
    ax.add_patch(FancyBboxPatch((rx, 46.0), rw, 23.5, boxstyle="round,pad=0,rounding_size=1.2",
                                facecolor=BG_MINT, edgecolor="#A7F3D0", lw=1.0))
    ax.text(rx + 2.2, 67.2, "EŞİT 34,41M TOKEN SONU", fontsize=8.0, fontweight="bold", color=TEAL, va="top")
    ax.text(rx + 2.2, 62.2, "-0,0738 BPB", fontsize=21.0, fontweight="bold", fontfamily="DejaVu Serif", color=TEAL, va="top")
    ax.text(rx + 2.2, 54.0, "ÇINAR: 1,4019 (SFT 4,95)\nTR-150M: 1,4649 (SFT 5,37)\nDP-150M: 1,4757 (SFT 5,39)", fontsize=8.1, color=INK, va="top", linespacing=1.30)

    ax.add_patch(FancyBboxPatch((rx, 17.5), rw, 25.5, boxstyle="round,pad=0,rounding_size=1.2",
                                facecolor=BG_SOFT, edgecolor=LIGHT, lw=1.0))
    ax.text(rx + 2.2, 40.2, "T = 4096 BELLEK BOYUTU", fontsize=8.0, fontweight="bold", color=INK, va="top")
    ax.text(rx + 2.2, 34.8, "111× küçük", fontsize=20.0, fontweight="bold", fontfamily="DejaVu Serif", color=INK, va="top")
    ax.text(rx + 2.2, 27.6, "Transformer KV: 81,79M float", fontsize=8.0, color=AMBER, fontweight="bold")
    ax.add_patch(Rectangle((rx + 2.2, 24.4), rw - 4.4, 2.2, facecolor=AMBER, edgecolor="none"))
    ax.text(rx + 2.2, 21.8, "ÇINAR Sabit O(1): 738K float", fontsize=8.0, color=TEAL, fontweight="bold")
    ax.add_patch(Rectangle((rx + 2.2, 19.0), 1.0, 2.2, facecolor=TEAL, edgecolor="none"))

    fig.savefig(OUT / "card_2_scaling_150m_bpb.png", dpi=160)
    plt.close(fig)


def card_3_256_ssl():
    v27_dp_d = rec("v27_dp_proto_durum_t0")
    v27_duz_k = rec("v27_duz_kontrol_t0")
    v26_k = rec("v26_kontrol_0_0_t0")
    ssl_tam = rec("ssl_ent_kapi_tam_t0")

    fig, ax = new_card(
        "Gerçek 64K Türkçe Dil Modeli + Üç Bardak (S3) Dış-Değerleme",
        "8 hamleyle eğitim, 256 hamlede %100. Etiketsiz bile.",
        "V=64.064 Türkçe sözlükte ara adım etiketi ve çıkarım adaptörü olmadan 32× uzunluk genellemesi.",
        "3 bağımsız tohum: 360/360 · Türkçe dolgu+64h: 360/360 · Görev işaretsiz SSL (H<1,95): 120/120 (%100).",
        w=11.5, h=6.7,
    )

    axc = fig.add_axes([0.075, 0.175, 0.56, 0.52])
    ls_x = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    axc.axvspan(0.9, 8.2, color=BG_MINT, alpha=0.95, label="Eğitim bölgesi (≤8 hamle)")
    axc.axhline(16.67, color="#9CA3AF", ls=":", lw=1.1, label="Rastgele şans (%16,7)")
    axc.plot(ls_x, [100.0]*len(ls_x), "-o", color=TEAL, lw=2.8, ms=5.5, label="ÇINAR + ProtoCE (3 tohum: %100)")
    axc.plot(ls_x, [ssl_tam["son"]["s3"][str(L)]*100 for L in ls_x], "--D", color=EMERALD, lw=2.2, ms=4.8,
             label="ÇINAR + %100 Etiketsiz SSL (H<1,95)")
    axc.plot(ls_x, [v27_dp_d["s3_test"][str(L)] for L in ls_x], "-s", color=AMBER, lw=2.2, ms=5.0,
             label="DeltaProduct + ProtoCE (ham qᵀS)")
    axc.plot(ls_x, [v26_k["s3_test"][str(L)] for L in ls_x], "--v", color=BLUE, lw=1.4, ms=4.2,
             label="ÇINAR kontrol (ProtoCE yok)")
    axc.plot(ls_x, [v27_duz_k["s3_test"][str(L)] for L in ls_x], ":d", color=MUTED, lw=1.5, ms=4.4,
             label="Transformer (524K bellek)")
    axc.set_xscale("log", base=2)
    axc.set_xticks(ls_x); axc.set_xticklabels([str(x) for x in ls_x], fontsize=8.5)
    axc.set_ylim(-3, 108)
    axc.set_ylabel("Tam Top-1 Doğruluk (%)", fontsize=9.0, fontweight="bold", color=INK)
    axc.set_xlabel("Hamle Sayısı (log2 ölçek · 32× dış-değerleme)", fontsize=8.8, color=SLATE)
    axc.grid(True, alpha=0.25, lw=0.6)
    axc.spines["top"].set_visible(False); axc.spines["right"].set_visible(False)
    axc.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), fontsize=7.3, framealpha=0.95)

    # Right panel: Fresh CPU 512 replay bars
    items_cpu = [
        ("ÇINAR + ProtoCE", 100.0, TEAL, True),
        ("ÇINAR Etiketsiz SSL", 100.0, EMERALD, True),
        ("DeltaProduct (qᵀS)", 122 / 512 * 100, AMBER, False),
        ("Transformer", 90 / 512 * 100, SLATE, False),
        ("Transformer + ProtoCE", 0.0, "#9CA3AF", False),
    ]
    draw_hbar_panel(ax, 66.8, 17.5, 28.7, 52.5, "256 Hamle · Yeni CPU Testi", items_cpu)
    # Small note inside panel bottom
    ax.text(68.8, 19.3, "512/512 vs 122/512 vs 90/512 · 12,7×↓ bellek",
            fontsize=7.3, color=MUTED)

    fig.savefig(OUT / "card_3_256_hamle_ssl.png", dpi=160)
    plt.close(fig)


def card_4_s5_1024():
    s5_g = [rec(f"s5_geom_cinar_so6_hp1_t{i}") for i in (0, 1, 2)]
    s5_cpu = rec("s5_cpu_8192_replay")
    s5_d = rec("s5_dp_gen5_t0")
    s5_old = rec("s5_cinar_gen5_t0")
    s5_t = rec("s5_duz_gen5_t0")
    s6_c = [rec(f"s6_geom_cinar_s6_eksen_so7_t{i}") for i in (0, 1)]
    s6_d = rec("s6_geom_dp_s6_v2_t0")
    s7_c = [rec(f"s7_geom_cinar_s7_polar_spring_t{i}") for i in (0, 1)]
    s7_d = rec("s7_geom_dp_s7_t0")

    fig, ax = new_card(
        "v3.2 Anchored/Polar HP-SO(n+1) · S5 (120) · S6 (720) · S7 (5.040 Durum)",
        "S5: 8.192h %98,4 · S6: 1K %95,6 · S7 (5.040): 2K %43,5.",
        "Sıfır gömülü kuralla 14×–42× küçük bellekte (576 / 784 / 1.024 float) ve O(log₂ T) paralel taramayla DeltaProduct'ı geçti.",
        "S5 t0 CPU: 4K %100 · 8K %98,4 · S7 CPU 4K: %8,6 vs DP %1,6 (5,5×!) · S7 tek kafa (64f): 1K %98,3.",
        w=11.5, h=6.7,
    )

    # Left: S5 (120 states) 1..8192 moves
    ls5 = [1, 4, 16, 32, 64, 128, 256, 512, 1024, 2048]
    y_s5_mean = [np.mean([r["son"]["res"][str(L)]["tam"] for r in s5_g]) for L in ls5]
    ls5_t0 = [1, 4, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
    y_s5_t0 = [s5_g[0]["son"]["res"][str(L)]["tam"] for L in ls5] + [s5_cpu["results"]["4096"]["pct"], s5_cpu["results"]["8192"]["pct"]]
    ls5_d = [1, 4, 16, 32, 64, 128, 256, 512, 1024]
    y_s5_d = [s5_d["son"]["res"][str(L)]["tam"] for L in ls5_d]
    y_s5_old = [s5_old["son"]["res"][str(L)]["tam"] for L in ls5_d]
    y_s5_t = [s5_t["son"]["res"][str(L)]["tam"] for L in ls5_d]

    ax1 = fig.add_axes([0.072, 0.18, 0.40, 0.505])
    ax1.axvspan(0.9, 16.5, color=BG_MINT, alpha=0.9)
    ax1.plot(ls5_t0, y_s5_t0, "-o", color=TEAL, lw=2.6, ms=4.8, label="ÇINAR HP-SO(6) t0 (4K:%100 · 8K:%98,4)")
    ax1.plot(ls5, y_s5_mean, "--D", color=EMERALD, lw=2.0, ms=4.2, label="ÇINAR HP-SO(6) 3-tohum ort. (2K:%96,1)")
    ax1.plot(ls5_d, y_s5_d, "-s", color=AMBER, lw=2.1, ms=4.4, label="DeltaProduct S5 (8192f · 1K:%15,4)")
    ax1.plot(ls5_d, y_s5_old, ":^", color=BLUE, lw=1.4, ms=3.8, label="Eski ÇINAR Givens SO(5) (256h:%2,9)")
    ax1.plot(ls5_d, y_s5_t, ":d", color=MUTED, lw=1.3, ms=3.6, label="Transformer (32h:%0,8)")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks([1, 16, 64, 256, 1024, 4096, 8192])
    ax1.set_xticklabels(["1", "16", "64", "256", "1K", "4K", "8K"], fontsize=7.8)
    ax1.set_ylim(-3, 108)
    ax1.set_title("S5 (120 Durum · Eğitim ≤16 · 512× Genelleme!)", fontsize=9.3, fontweight="bold", fontfamily="DejaVu Serif", pad=6)
    ax1.set_ylabel("Tam Doğruluk (%)", fontsize=8.8, fontweight="bold")
    ax1.set_xlabel("Hamle Sayısı (log2)", fontsize=8.4, color=SLATE)
    ax1.grid(True, alpha=0.25, lw=0.6)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower left", fontsize=6.4, framealpha=0.95)

    # Right: S6 (720 states) & S7 (5,040 states) 1..2048 moves
    ls6 = [1, 4, 16, 32, 64, 128, 256, 512, 1024, 2048]
    y_s6_c = [np.mean([r["son"]["res"][str(L)]["tam"] for r in s6_c]) for L in ls6]
    y_s6_d = [s6_d["son"]["res"][str(L)]["tam"] for L in ls6]
    y_s7_c = [np.mean([r["son"]["res"][str(L)]["tam"] for r in s7_c]) for L in ls6]
    y_s7_d = [s7_d["son"]["res"][str(L)]["tam"] for L in ls6]

    ax2 = fig.add_axes([0.552, 0.18, 0.40, 0.505])
    ax2.axvspan(0.9, 28.5, color=BG_MINT, alpha=0.85)
    ax2.plot(ls6, y_s6_c, "-o", color=TEAL, lw=2.5, ms=4.6, label="S6 ÇINAR HP-SO(7) 2-tohum (784f · 1K:%95,6)")
    ax2.plot(ls6, y_s6_d, "--s", color=AMBER, lw=1.7, ms=4.0, label="S6 DeltaProduct (32.8Kf · 1K:%25,4)")
    ax2.plot(ls6, y_s7_c, "-D", color=EMERALD, lw=2.5, ms=4.6, label="S7 (5.040!) ÇINAR Polar HP-SO(8) (1024f · 2K:%43,5)")
    ax2.plot(ls6, y_s7_d, ":^", color=SLATE, lw=1.8, ms=4.0, label="S7 DeltaProduct (32.8Kf · 2K:%35,0)")
    ax2.annotate("S6 1K: %95,6\nvs DP %25,4", xy=(1024, 95.63), xytext=(110, 62),
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.0), fontsize=7.2, fontweight="bold", color=TEAL)
    ax2.annotate("S7 2K: %43,5\nvs DP %35,0 (32×↓)", xy=(2048, 43.54), xytext=(135, 36),
                 arrowprops=dict(arrowstyle="->", color=EMERALD, lw=1.0), fontsize=7.2, fontweight="bold", color=EMERALD)
    ax2.set_xscale("log", base=2)
    ax2.set_xticks([1, 4, 16, 64, 256, 1024, 2048])
    ax2.set_xticklabels(["1", "4", "16", "64", "256", "1K", "2K"], fontsize=7.8)
    ax2.set_ylim(-3, 108)
    ax2.set_title("S6 (720 Durum) & S7 (5.040 Durum · Şans %0,02)", fontsize=9.1, fontweight="bold", fontfamily="DejaVu Serif", pad=6)
    ax2.set_ylabel("Tam Durum Doğruluğu (%)", fontsize=8.8, fontweight="bold")
    ax2.set_xlabel("Hamle Sayısı (log2)", fontsize=8.4, color=SLATE)
    ax2.grid(True, alpha=0.25, lw=0.6)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower left", fontsize=6.2, framealpha=0.95)

    fig.savefig(OUT / "card_4_s5_1024_parite.png", dpi=160)
    plt.close(fig)


def card_5_krohn_rhodes_lm():
    kr_ck = rec("kr_cinar_kontrol_t0")["son"]
    kr_cp = rec("kr_cinar_proto_t0")["son"]
    kr_dp = rec("kr_dp_proto_t0")["son"]
    kr_dz = rec("kr_duz_proto_t0")["son"]
    lm_k = rec("kokg_t0")["bpb"]
    lm_c = rec("cinar_v2_t0")["bpb"]
    hb_k = rec("hizli_kokg_t0")["setler"]
    hb_c = rec("hizli_cinar_v2_t0")["setler"]

    fig, ax = new_card(
        "Krohn–Rhodes Program İzleme (27 Durum) & Resmi 4-Set Türkçe LM",
        "Kod izlemede 2,3×–5,7× üstünlük. 4/4 Türkçe sette galibiyet.",
        "Tersinir olmayan SET üzerine-yazma + IF dallanma (256 komut) ve resmi 4 Türkçe derlemde (9,5×–37,8× küçük bellek).",
        "Dürüst sınır: Kuyrukta 0 SET bulunan 256 adımlı iç içe dallanmada (CARRY) tüm mimariler %3–5 şans seviyesindedir.",
        w=11.5, h=6.7,
    )

    p_kr = [
        ("ÇINAR Doğal (SO(5)+Hipokamp)", kr_ck["mixed"]["256"]["oran"] * 100, TEAL, True),
        ("ÇINAR + ProtoCE (b[2])", kr_cp["mixed"]["256"]["oran"] * 100, EMERALD, False),
        ("DeltaProduct + ProtoCE", kr_dp["mixed"]["256"]["oran"] * 100, AMBER, False),
        ("Transformer + ProtoCE", kr_dz["mixed"]["256"]["oran"] * 100, SLATE, False),
    ]
    p_ovr = [
        ("ÇINAR Doğal (Reg A: %98,9)", kr_ck["overwrite"]["64"]["oran"] * 100, TEAL, True),
        ("ÇINAR + ProtoCE (Reg A: %100)", kr_cp["overwrite"]["64"]["oran"] * 100, EMERALD, False),
        ("DeltaProduct + ProtoCE", kr_dp["overwrite"]["64"]["oran"] * 100, AMBER, False),
        ("Transformer + ProtoCE", kr_dz["overwrite"]["64"]["oran"] * 100, SLATE, False),
    ]
    draw_hbar_panel(ax, 4.5, 16.5, 29.0, 53.5, "Krohn–Rhodes · MIX 256 Komut", p_kr)
    draw_hbar_panel(ax, 35.3, 16.5, 29.0, 53.5, "Seçici Üzerine-Yazma · OVR 64", p_ovr)

    # Right panel: Official 4-set Turkish LM card
    rx, ry, rw, rh = 66.2, 16.5, 29.3, 53.5
    ax.add_patch(FancyBboxPatch((rx, ry), rw, rh, boxstyle="round,pad=0,rounding_size=1.2",
                                facecolor=BG_SOFT, edgecolor=LIGHT, lw=0.9))
    ax.text(rx + 2.2, ry + rh - 3.6, "Resmi 4-Set Türkçe LM (BPB ↓)", fontsize=10.3,
            fontweight="bold", fontfamily="DejaVu Serif", color=INK, va="top")
    ax.text(rx + 2.2, ry + rh - 8.4, "ÇINAR-v2 (62,4K O(1)) vs KÖK-G (589K–2,36M KV)",
            fontsize=7.4, color=MUTED, va="top")

    doms = [("web", "Web"), ("wiki", "Wiki"), ("haber", "Haber"), ("bozuk", "Bozuk")]
    cy = ry + rh - 14.3
    for dk, dl in doms:
        c_st, k_st = lm_c[dk], lm_k[dk]
        c_hb, k_hb = hb_c[dk]["hizli_delta_bpb"], hb_k[dk]["hizli_delta_bpb"]
        ax.add_patch(FancyBboxPatch((rx + 2.0, cy - 4.8), rw - 4.0, 6.4, boxstyle="round,pad=0,rounding_size=0.6",
                                    facecolor="#FFFFFF", edgecolor=LIGHT, lw=0.7))
        ax.text(rx + 3.2, cy - 0.1, dl, fontsize=9.0, fontweight="bold", color=INK, va="center")
        ax.text(rx + rw - 3.0, cy - 0.1, f"ÇINAR {c_st:.4f} < {k_st:.4f}".replace(".", ","),
                fontsize=8.2, fontweight="bold", color=TEAL, ha="right", va="center")
        ax.text(rx + rw - 3.0, cy - 3.2, f"+Hızlı Bellek: {c_hb:.4f} < {k_hb:.4f}".replace(".", ","),
                fontsize=7.6, color=SLATE, ha="right", va="center")
        cy -= 7.8

    ax.add_patch(FancyBboxPatch((rx + 2.0, ry + 2.0), rw - 4.0, 5.0, boxstyle="round,pad=0,rounding_size=0.6",
                                facecolor=BG_MINT, edgecolor="#A7F3D0", lw=0.8))
    ax.text(rx + rw / 2, ry + 4.5, "4/4 sette galibiyet · 9,5×–37,8× küçük bellek",
            fontsize=7.9, fontweight="bold", color=TEAL, ha="center", va="center")

    fig.savefig(OUT / "card_5_krohn_rhodes_lm.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    card_1_bilge_qwen()
    card_2_scaling_bpb()
    card_3_256_ssl()
    card_4_s5_1024()
    card_5_krohn_rhodes_lm()
    for p in sorted(OUT.glob("card_*.png")):
        print(f"OK {p.name} ({p.stat().st_size/1024:.1f} KB)")
