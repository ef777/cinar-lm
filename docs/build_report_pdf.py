"""Generate the 6-page English ÇINAR Technical Report PDF (docs/CINAR_Technical_Report_EN.pdf)."""
import os
import textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle, FancyBboxPatch

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PDF = os.path.join(REPO_DIR, "docs", "CINAR_Technical_Report_EN.pdf")
PREVIEW_DIR = r"C:\Users\efe\.gemini\antigravity-cli\brain\889dbb8d-8d82-4974-abd5-c8f63d3c22a6\scratch\pdf_pages"
os.makedirs(PREVIEW_DIR, exist_ok=True)

INK = "#14181D"
GREEN = "#0B5D44"
GREEN_MID = "#2D8A6B"
BLUE = "#255BB5"
AMBER = "#C97A12"
GRAY = "#4B5563"
MUTED = "#6B7280"
RULE = "#D1D5DB"
BG_SOFT = "#F8FAFC"


def new_page(page_no):
    fig = plt.figure(figsize=(8.27, 11.69), dpi=150, facecolor="#FFFFFF")  # A4 portrait
    ax = fig.add_axes([0, 0, 1, 1], facecolor="#FFFFFF")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 141.4)
    ax.axis("off")
    if page_no > 1:
        ax.text(8, 136.0, "ÇINAR Technical Report (v2.7)", fontsize=8.5, color=MUTED, fontfamily="DejaVu Sans")
        ax.text(92, 136.0, "github.com/ef777/cinar-lm", fontsize=8.5, color=MUTED, ha="right", fontfamily="DejaVu Sans")
        ax.plot([8, 92], [134.5, 134.5], color=RULE, lw=0.8)
    ax.plot([8, 92], [6.5, 6.5], color=RULE, lw=0.8)
    ax.text(50, 4.0, f"— {page_no} —", fontsize=8.5, color=MUTED, ha="center", fontfamily="DejaVu Sans")
    return fig, ax


def add_para(ax, x, y, text, width=96, fs=9.0, color=INK, lh=2.3, bold=False, italic=False, family="DejaVu Sans"):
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


def add_heading(ax, x, y, title, fs=11.5):
    ax.text(x, y, title, fontsize=fs, fontweight="bold", fontfamily="Georgia", color=GREEN, va="top")
    ax.plot([x, 92], [y - 2.3, y - 2.3], color=RULE, lw=0.8)
    return y - 4.0


def add_table(ax, x0, y0, col_ws, headers, rows, fs=7.2, row_h=3.1, aligns=None, bold_rows=()):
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
    # PAGE 1: TITLE, ABSTRACT, CONTRIBUTIONS, INTRODUCTION
    # ============================================================
    fig, ax = new_page(1)
    ax.text(50, 133.0,
            "ÇINAR: Constant-Memory Hybrid Language Modeling and\n"
            "Collapse-Free Algebraic State Tracking via Full-Matrix SO(5)\n"
            "Parallel Scans and Leave-One-Out Prototype Cross-Entropy",
            fontsize=14.2, fontweight="bold", fontfamily="Georgia", color=INK,
            ha="center", va="top", linespacing=1.32)
    ax.text(50, 118.6, "Independent Research Technical Report (v2.7) · Efe · December 2026",
            fontsize=9.2, fontfamily="DejaVu Sans", color=GRAY, ha="center", va="top")
    ax.text(50, 115.6, "Code & 34 JSON Records: github.com/ef777/cinar-lm  ·  Weights (22 Checkpoints): Release v2.7-final",
            fontsize=8.3, fontfamily="DejaVu Sans", color=GREEN, ha="center", va="top")
    ax.plot([8, 92], [113.0, 113.0], color=RULE, lw=1.0)

    ax.add_patch(FancyBboxPatch((8, 72.2), 84, 38.6, boxstyle="round,pad=0,rounding_size=1.2",
                                facecolor=BG_SOFT, edgecolor=RULE, lw=0.9))
    ax.text(10.5, 109.0, "Abstract", fontsize=10.2, fontweight="bold", fontfamily="Georgia", color=GREEN, va="top")
    abstract = (
        "Modern Transformer language models face two coupled architectural bottlenecks: linearly growing KV-cache "
        "memory and systematic failure on long-horizon non-abelian state tracking beyond training lengths. We introduce "
        "ÇINAR, a constant-memory hybrid architecture verified on a single consumer GPU (Intel Arc A770 16GB, ~20M–21.4M "
        "parameters). ÇINAR unifies (1) a Full-Matrix SO(5) Givens Parallel Scan (200 floats/layer) with isometric gradient "
        "flow across 256+ steps, (2) Dual Content-Aware Gating silencing Haar rotation noise on natural prose, (3) a "
        "20,911-stem zero-leakage morphological cache + surprise-gated sparse Hippocampus + zero-backward fast memory, and "
        "(4) a training-only, collapse-free Leave-One-Out Prototype Cross-Entropy (ProtoCE) loss adding zero inference "
        "parameters or adapters.\n"
        "Across 3 seeds on joint 64,064-vocab Turkish LM + final-answer-only S3 (train <=8 moves), ÇINAR achieves "
        "100.0% +/- 0.0% (360/360) across lengths 1..256 (32x extrapolation) and 360/360 after Turkish web filler with "
        "12.7x smaller state and matched Turkish BPB (1.8028 +/- 0.0007), while raw-state DeltaProduct+ProtoCE decays to "
        "23.3% and Transformer stays at 15.0%. On official 4-set Turkish LM (web, wiki, haber, bozuk), unified ÇINAR-v2 "
        "beats equal-budget Full-Attention KÖK-G on 4/4 sets statically and with zero-backward fast memory using 9.5x–37.8x "
        "less fixed O(1) memory. On 120-state NC1-complete S5 (chance 0.83%, zero intermediate labels), ProtoCE proves "
        "general: ÇINAR reaches 100% (16h), 91.7% (32h), 52.5% (64h), 97.1% parity (1,024h), and zero-shot L<=2 reaches "
        "97.5% (4h) / 80.0% (8h) across 120x120 pairs; DeltaProduct+ProtoCE hits 100% (1..32h) / 83.3% (256h) on isolated "
        "S5 while Transformer+ProtoCE collapses to 0.83% at 32 moves."
    )
    add_para(ax, 10.5, 105.8, abstract, width=108, fs=7.4, color=INK, lh=1.80)

    y = add_heading(ax, 8, 69.2, "1. Introduction and Core Contributions")
    y = add_para(ax, 8, y,
        "Constant-depth Transformers reside within TC0 and cannot compose non-abelian finite groups such as S5 "
        "(NC1-complete by Barrington's Theorem) without chain-of-thought intermediate scratchpads. Conversely, dense "
        "recurrent state-space models such as DeltaProduct suffer from capacity interference when natural language modeling "
        "and symbolic state tracking share the same key-value matrix, and from eigenvalue drift when Householder step sizes "
        "beta in (0, 2) deviate from exact reflections.\n"
        "This report documents the complete, audited progression of ÇINAR from v1 through v2.7, including negative results "
        "(v2.4 gating alone, v2.5 pi-angle falsification, v2.6 pure-within collapse), controlled reviewer ablations, "
        "3-seed verification, official 4-set Turkish LM evaluation, and 120-state S5 mechanistic analysis.",
        width=98, fs=8.0, lh=1.95)

    y -= 1.0
    contribs = [
        ("C1 · Full-Matrix SO(5) + Dual Content Gating:",
         "Eliminates the det=0 Householder gradient bottleneck (T=256 gradient ratio 0.988–1.009) while closing 100% of "
         "the Turkish BPB gap caused by Haar rotation noise (1.9808 -> 1.7962, beating Full Attention 1.7980 with 12.7x less state)."),
        ("C2 · Collapse-Free Leave-One-Out ProtoCE (Zero Inference Adapters):",
         "Diagnoses and eliminates reset-gate collapse (lam(=)=0.0070 -> I5) observed with pure within-class variance losses. "
         "Unlocks 100.0% (360/360) 1..256-move S3 extrapolation in real 64K Turkish LM and generalizes to 120-state S5 across "
         "both SO(5) and DeltaProduct with zero intermediate labels."),
        ("C3 · Unified Turkish Morphological LM + Zero-Backward Fast Memory:",
         "Combines a verified sum-to-1 (1.0000000) 20,911-stem morphological cache, surprise-gated sparse Hippocampus, and "
         "zero-backward surprise-weighted fast memory to beat Full-Attention KÖK-G on all 4 official Turkish corpora."),
        ("C4 · Open Reproducibility & Full Artifact Release:",
         "All 34 machine-readable JSON logs, strict causality tests (0.00e+00 leak), and all 22 trained PyTorch checkpoints "
         "(2.37 GB, SHA256-verified) are publicly released at github.com/ef777/cinar-lm."),
    ]
    for title_c, body_c in contribs:
        ax.text(9.5, y, title_c, fontsize=8.4, fontweight="bold", fontfamily="DejaVu Sans", color=GREEN, va="top")
        y = add_para(ax, 11.5, y - 2.2, body_c, width=90, fs=8.1, color=INK, lh=2.02)
        y -= 0.7

    pages.append(fig)

    # ============================================================
    # PAGE 2: ARCHITECTURE & MATHEMATICAL FORMULATION
    # ============================================================
    fig, ax = new_page(2)
    y = add_heading(ax, 8, 131.5, "2. Architecture and Mathematical Formulation")

    ax.text(8, y, "2.1 Full-Matrix SO(5) Givens Parallel Group Scan (lie_tarama.py)", fontsize=9.4, fontweight="bold", fontfamily="DejaVu Sans", color=INK, va="top")
    y = add_para(ax, 8, y - 2.6,
        "An earlier single-column vector state s_t = P_t e_0 in R^5 collapses the 120-element group S5 into 5 orbits "
        "because the stabilizer S4 fixes e_0. ÇINAR instead maintains the full 5x5 orthogonal matrix P_t in SO(5) across "
        "hg parallel heads (hg=8 => 200 floats/layer, 82x smaller than DeltaProduct and 655x smaller than T=256 full attention). "
        "S5 embeds faithfully into SO(5) via its 4D standard irreducible representation direct-summed with the 1D parity sign "
        "representation (det = sgn(pi)*sgn(pi) = +1 for all 120 permutations). Each token projects to 10 Givens angles "
        "(5 disjoint plane pairs) and 1 reset gate:",
        width=96, fs=8.3, lh=2.12)

    ax.add_patch(FancyBboxPatch((10, y - 8.6), 80, 8.0, boxstyle="round,pad=0,rounding_size=0.8",
                                facecolor=BG_SOFT, edgecolor=RULE, lw=0.8))
    ax.text(50, y - 2.4, r"$Q_t = \prod_{r=1}^{5} G_r(\theta_{t,2r-1}, \theta_{t,2r}) \in SO(5), \qquad P_t = \lambda_t Q_t P_{t-1} + (1 - \lambda_t) I_5, \quad P_{-1} = I_5$",
            fontsize=8.9, ha="center", va="center", color=INK)
    ax.text(50, y - 6.0, r"Associative $O(\log_2 T)$ parallel prefix scan:  $(M_2, C_2) \circ (M_1, C_1) = (M_2 M_1,\; M_2 C_1 + C_2)$",
            fontsize=8.4, ha="center", va="center", color=GREEN)
    y -= 10.4
    y = add_para(ax, 8, y,
        "CPU/XPU verification: singular values lie in [0.999999, 1.000000]; parallel vs. sequential max discrepancy is "
        "5.07e-07; and backprop gradient ratio ||dL/dx_0|| / ||dL/dx_255|| across T=256 is 0.988–1.009 (vs 0.0000 for "
        "unconstrained O(4) Householder reflections crossing det=0).",
        width=96, fs=8.2, lh=2.1)

    y -= 1.2
    ax.text(8, y, "2.2 Dual Content-Aware Gating (Solving Haar Noise & Hidden Leakage)", fontsize=9.4, fontweight="bold", fontfamily="DejaVu Sans", color=INK, va="top")
    y = add_para(ax, 8, y - 2.6,
        "On natural Turkish prose, multiplying random SO(5) rotations injects Haar white noise into the residual stream "
        "(degrading v2.1 BPB to 1.9808). In v2.2, gating only the direct residual path left a second ungated path into the "
        "Hippocampus (durum_ek gradient = 0.1724 even when the main gate was identically zero). ÇINAR v2.4+ gates both paths "
        "independently with zero-RNG-drift parameters initialized closed (bias = -3.0 => sigmoid = 0.047):",
        width=96, fs=8.3, lh=2.12)

    ax.add_patch(FancyBboxPatch((10, y - 7.4), 80, 6.8, boxstyle="round,pad=0,rounding_size=0.8",
                                facecolor=BG_SOFT, edgecolor=RULE, lw=0.8))
    ax.text(50, y - 2.1, r"$g_{\mathrm{out}} = \sigma(W_{\mathrm{out}}\,\mathrm{Norm}(x) + b_{\mathrm{out}}), \qquad g_{\mathrm{hip}} = \sigma(W_{\mathrm{hip}}\,\mathrm{Norm}(x) + b_{\mathrm{hip}})$",
            fontsize=8.8, ha="center", va="center", color=INK)
    ax.text(50, y - 5.2, r"$y = \mathrm{Hippocampus}\!\left(x + g_{\mathrm{hip}} \odot W_{\mathrm{state}}\,\mathrm{vec}(P)\right) + g_{\mathrm{out}} \odot W_{\mathrm{lie}}\,\mathrm{vec}(P)$",
            fontsize=8.8, ha="center", va="center", color=GREEN)
    y -= 9.2
    y = add_para(ax, 8, y,
        "Verified dual-gate isolation: when both biases are set to -100, |grad(W_lie)| = 0.00e+00 and |grad(W_state)| = 0.00e+00. "
        "On trained v2.7 models, gates remain quietly closed on Turkish text (0.137 / 0.102) and selectively open at S3 '=' "
        "readout positions (0.204 / 0.254).",
        width=96, fs=8.2, lh=2.1)

    y -= 1.2
    ax.text(8, y, "2.3 Collapse-Free Leave-One-Out Prototype Cross-Entropy (ProtoCE)", fontsize=9.4, fontweight="bold", fontfamily="DejaVu Sans", color=INK, va="top")
    y = add_para(ax, 8, y - 2.6,
        "In v2.6, attaching a pure within-class variance penalty (FinalStateLoss) directly to b[0].lie caused catastrophic "
        "representation collapse: because parallel W=8 local attention layers solved 1..5-move examples to lower final_ce, "
        "LieTarama cheated the spread loss by driving lam(=) = 0.0070, resetting all 6 classes to I_5 (dist(h, I_5) = 0.0042, "
        "between_var = 0.000000). We eliminate this shortcut via an exact, loop-free algebraic Leave-One-Out metric softmax:",
        width=96, fs=8.3, lh=2.12)

    ax.add_patch(FancyBboxPatch((10, y - 10.0), 80, 9.4, boxstyle="round,pad=0,rounding_size=0.8",
                                facecolor=BG_SOFT, edgecolor=RULE, lw=0.8))
    ax.text(50, y - 2.4, r"$c_k = \frac{1}{n_k}\sum_{m: y_m=k} h_m, \qquad h_m - c_{y_m}^{(-m)} = \frac{n_{y_m}}{n_{y_m} - 1}(h_m - c_{y_m})$",
            fontsize=8.9, ha="center", va="center", color=INK)
    ax.text(50, y - 6.6, r"$\mathcal{L}_{\mathrm{ProtoCE}} = -\frac{1}{|S|}\sum_{m \in S} \log \frac{\exp(-\tilde{d}^2(h_m, c_{y_m}^{(-m)}) / \tau)}{\sum_{k:\,n_k \geq 2} \exp(-\tilde{d}^2(h_m, c_k) / \tau)}, \qquad \tau = 0.04$",
            fontsize=8.8, ha="center", va="center", color=GREEN)
    y -= 11.8
    y = add_para(ax, 8, y,
        "Properties: (1) Under collapse (h_m -> I_5), all distances vanish so ProtoCE = ln(K) (zero reward for collapse); "
        "(2) Natural cross-entropy scale matching NLL without balancing conflicting pull/push weights; (3) Pure dense matrix "
        "operations (XPU-safe, zero scatter backward); (4) Hooked strictly during training and detached at eval/inference "
        "(0 extra inference parameters, 0.00e+00 gradient leakage outside '=' positions).",
        width=96, fs=8.2, lh=2.1)

    y -= 1.2
    ax.text(8, y, "2.4 Morphological Stem Cache, Surprise-Gated Hippocampus & Zero-Backward Fast Memory", fontsize=9.4, fontweight="bold", fontfamily="DejaVu Sans", color=INK, va="top")
    y = add_para(ax, 8, y - 2.6,
        "For Turkish language modeling (cinar.py), ÇINAR partitions all 64,000 vocabulary pieces into 20,911 disjoint stem "
        "classes (morfo.py) with Laplace-smoothed within-stem priors q(v|r) (max sum error 7.77e-16), yielding a strictly causal "
        "document stem-transfer cache with exact sum_{y=0..63999} p(y) = 1.0000000 across orders c=0,1,2 (verified against "
        "y=0 boundary leakage). A 4-head Top-8 sparse Hippocampus modulates write speed beta_h by causal prediction surprise "
        "u_t = -log p_WB(x_t | x_<t). At test time, hizli_bellek.py applies a zero-backward surprise-weighted delta cache "
        "w_{t,i} ~ exp(theta <z_t, z_i> - (t-i)/tau) * (1 - p(y_i))^gamma tuned on 300 KB and evaluated on 1.7 MB held-out text.",
        width=96, fs=8.2, lh=2.1)

    pages.append(fig)

    # ============================================================
    # PAGE 3: JOINT 64K TURKISH LM + S3 (3 SEEDS & 2x3 FACTORIAL)
    # ============================================================
    fig, ax = new_page(3)
    y = add_heading(ax, 8, 131.5, "3. Joint 64K Turkish LM + S3 State Tracking (3 Seeds & 2x3 Factorial)")

    add_para(ax, 8, y,
        "Protocol (V = 64,064, zero token collision with 0..63,999 Turkish vocab): 4-layer d=256 models trained for 2,000 steps "
        "(batch=8, T=256: 6 Turkish web rows + 2 packed final-answer-only S3 rows of length 1..8, zero intermediate labels). "
        "Evaluation uses separate dev/test RNG seeds, exact top-1 argmax over all 64,064 tokens (random 6-class chance = 16.7%), "
        "exhaustive 1..3-move scans (6+36+216), Turkish web BPB (40,960 targets), 258 periodic 256-move sequences, and 120 "
        "cross-context reset trials (previous S3 question + 48 Turkish web tokens + new 64-move S3 question).",
        width=96, fs=8.3, lh=2.1)

    ax_f1 = fig.add_axes([0.11, 0.50, 0.80, 0.28])
    lengths = [1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64, 128, 256]
    cinar_3s = [100] * 13
    dp_raw = [100, 100, 100, 98.33, 94.17, 90.0, 87.5, 85.83, 51.67, 35.0, 30.0, 31.67, 23.33]
    dp_ctl = [100, 100, 75.83, 62.5, 40.0, 32.5, 21.67, 21.67, 15.83, 13.33, 19.17, 17.5, 13.33]
    cinar_no = [100, 100, 84.17, 49.17, 31.67, 38.33, 28.33, 33.33, 25.0, 12.5, 16.67, 20.83, 11.67]
    trf_ctl = [19.17, 21.67, 11.67, 13.33, 12.5, 15.0, 15.83, 22.5, 14.17, 16.67, 15.83, 14.17, 15.0]

    ax_f1.axvspan(1, 8, color="#ECFDF5", alpha=0.75, label="Training regime (L <= 8)")
    ax_f1.axhline(16.67, color="#9CA3AF", ls=":", lw=1.1, label="Random 6-class chance (16.7%)")
    ax_f1.plot(lengths, cinar_3s, "-o", color=GREEN, lw=2.4, ms=4.5, label="ÇINAR SO(5) + ProtoCE (3 seeds: 360/360)")
    ax_f1.plot(lengths, dp_raw, "-s", color=AMBER, lw=1.8, ms=4.0, label="DeltaProduct + ProtoCE (raw q^T S hook)")
    ax_f1.plot(lengths, dp_ctl, "--^", color="#94A3B8", lw=1.3, ms=3.5, label="DeltaProduct control (no ProtoCE)")
    ax_f1.plot(lengths, cinar_no, "--v", color=BLUE, lw=1.3, ms=3.5, label="ÇINAR SO(5) control (no ProtoCE)")
    ax_f1.plot(lengths, trf_ctl, ":d", color="#64748B", lw=1.3, ms=3.5, label="Full-Attention Transformer (524K state)")
    ax_f1.set_xscale("log", base=2)
    ax_f1.set_xticks([1, 2, 4, 8, 16, 32, 64, 128, 256])
    ax_f1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_f1.set_ylim(-3, 108)
    ax_f1.set_xlabel("Sequence Length (Number of S3 Moves, log2 scale)", fontsize=8.3, color=INK)
    ax_f1.set_ylabel("Exact Top-1 Accuracy (%)", fontsize=8.3, color=INK)
    ax_f1.set_title("Figure 1: Joint 64K Turkish LM + S3 Extrapolation (1..256 Moves, Zero Inference Adapters)", fontsize=9.0, fontweight="bold", color=INK, pad=6)
    ax_f1.grid(True, alpha=0.25, lw=0.6)
    ax_f1.legend(loc="lower left", fontsize=6.8, frameon=True, facecolor="#FFFFFF", framealpha=0.92, ncol=2)
    ax_f1.spines["top"].set_visible(False)
    ax_f1.spines["right"].set_visible(False)

    ax.text(8, 63.0, "Table 1: Controlled 2x3 Factorial and 3-Seed Verification (V = 64,064, 2,000 steps, A770 XPU)",
            fontsize=8.6, fontweight="bold", fontfamily="DejaVu Sans", color=INK, va="top")
    headers1 = ["Model / Arm", "State", "TR BPB", "8h", "16h", "32h", "64h", "128h", "256h", "TR Filler+64h"]
    col_ws1 = [22.0, 7.6, 7.8, 5.4, 5.4, 5.4, 5.4, 5.8, 5.8, 13.4]
    rows1 = [
        ["Transformer (v27_duz_kontrol)", "524,288", "1.7963", "22.5", "14.2", "16.7", "15.8", "14.2", "15.0", "—"],
        ["Transformer + ProtoCE", "524,288", "1.7924", "22.5", "14.2", "16.7", "20.0", "16.7", "0.0", "—"],
        ["DeltaProduct NH=2 (kontrol)", "40,960", "1.8029", "21.7", "15.8", "13.3", "19.2", "17.5", "13.3", "—"],
        ["DeltaProduct + ProtoCE (block)", "40,960", "1.8040", "15.8", "16.7", "19.2", "17.5", "15.0", "10.8", "—"],
        ["DeltaProduct + ProtoCE (raw q^TS)", "40,960", "1.8049", "85.8", "51.7", "35.0", "30.0", "31.7", "23.3", "—"],
        ["ÇINAR SO(5) (no ProtoCE, v26)", "41,360", "1.7970", "33.3", "25.0", "12.5", "16.7", "20.8", "11.7", "—"],
        ["ÇINAR v2.6 pure-within (collapse)", "41,360", "1.7993", "44.2", "17.5", "13.3", "15.0", "13.3", "13.3", "—"],
        ["ÇINAR v2.7 (aw=0.15, seed 0)", "41,360", "1.7999", "100.0", "100.0", "100.0", "100.0", "100.0", "97.5", "100.0 (120/120)"],
        ["ÇINAR v2.7 (aw=0.0, seed 0)", "41,360", "1.8038", "100.0", "100.0", "100.0", "100.0", "100.0", "100.0", "100.0 (120/120)"],
        ["ÇINAR v2.7 (aw=0.0, seed 1)", "41,360", "1.8022", "100.0", "100.0", "100.0", "100.0", "100.0", "100.0", "100.0 (120/120)"],
        ["ÇINAR v2.7 (aw=0.0, seed 2)", "41,360", "1.8025", "100.0", "100.0", "100.0", "100.0", "100.0", "100.0", "100.0 (120/120)"],
        ["ÇINAR v2.7 3-Seed Mean", "41,360", "1.8028", "100.0", "100.0", "100.0", "100.0", "100.0", "100.0", "100.0 (360/360)"],
    ]
    y_t1 = add_table(ax, 8, 60.5, col_ws1, headers1, rows1, fs=6.7, row_h=3.0, bold_rows=(11,))

    add_para(ax, 8, y_t1,
        "Key Diagnostic Takeaways: (1) Pure-S3 dense-label health check confirmed our DeltaProduct implementation has exact "
        "beta in [0.004, 1.991] subset (0,2) and solves dense-label S3 (4h: 100%, 16h: 93.3%). (2) Attaching ProtoCE to "
        "DeltaProduct's raw q^T S readout proves ProtoCE helps DeltaProduct too (8h: 21.7% -> 85.8%, 16h: 15.8% -> 51.7%), "
        "yet under joint 64K Turkish LM interference DeltaProduct still decays exponentially to 23.3% at 256 moves, while "
        "ÇINAR's decoupled SO(5) + dual-gate branch achieves 360/360 (100.0%) across 3 seeds (periodic-256 mean: 89.02 +/- 5.06%).",
        width=98, fs=8.0, lh=2.05)

    pages.append(fig)

    # ============================================================
    # PAGE 4: 120-STATE S5 (NC1-COMPLETE) & MECHANISTIC AUDIT
    # ============================================================
    fig, ax = new_page(4)
    y = add_heading(ax, 8, 131.5, "4. Breaking the 120-State S5 (NC1-Complete) Barrier Without Intermediate Labels")

    add_para(ax, 8, y,
        "S3 is a solvable group (TC0); the first NC1-complete permutation group by Barrington's Theorem is S5 (120 states, "
        "containing the 60-element simple group A5; random chance = 0.83%). Using class-matched batching (guaranteed n_y >= 2 "
        "for all 120 reachable states at L=16, exceeding the Cayley diameter 10 of the 4 adjacent-swap generators gen5), "
        "we evaluate ÇINAR SO(5), DeltaProduct, and Full-Attention Transformer under identical zero-intermediate-label ProtoCE, "
        "plus a zero-shot homomorphism induction test (cinar_tam120_L2) trained strictly on L <= 2 across all 120x120 pairs.",
        width=96, fs=8.3, lh=2.1)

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
    ax_l.plot(s5_L, z_acc, "--^", color=BLUE, lw=1.5, ms=3.5, label="ÇINAR 120x120 (L<=2 only!)")
    ax_l.plot(s5_L, t_acc, ":d", color="#64748B", lw=1.5, ms=3.5, label="Transformer + ProtoCE")
    ax_l.set_xscale("log", base=2); ax_l.set_xticks([1, 4, 16, 64, 256, 1024])
    ax_l.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_l.set_ylim(-3, 108); ax_l.set_xlabel("Moves (log2)", fontsize=7.8); ax_l.set_ylabel("Exact 120-State Acc (%)", fontsize=7.8)
    ax_l.set_title("Fig 2a: Isolated 120-State S5 Accuracy", fontsize=8.4, fontweight="bold", color=INK)
    ax_l.grid(True, alpha=0.25, lw=0.6); ax_l.legend(fontsize=6.4, loc="lower left", framealpha=0.92)
    ax_l.spines["top"].set_visible(False); ax_l.spines["right"].set_visible(False)

    ax_r.axvspan(1, 16, color="#ECFDF5", alpha=0.65)
    ax_r.axhline(50.0, color="#9CA3AF", ls=":", lw=1.0, label="Random parity (50%)")
    ax_r.plot(s5_L, c_par, "-o", color=GREEN, lw=2.2, ms=4.0, label="ÇINAR SO(5) (1024h: 97.1%!)")
    ax_r.plot(s5_L, d_par, "-s", color=AMBER, lw=1.8, ms=3.8, label="DeltaProduct (1024h: 53.3%)")
    ax_r.plot(s5_L, t_par, ":d", color="#64748B", lw=1.5, ms=3.5, label="Transformer (32h: 47.5%)")
    ax_r.set_xscale("log", base=2); ax_r.set_xticks([1, 4, 16, 64, 256, 1024])
    ax_r.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_r.set_ylim(40, 104); ax_r.set_xlabel("Moves (log2)", fontsize=7.8); ax_r.set_ylabel("Parity Accuracy (%)", fontsize=7.8)
    ax_r.set_title("Fig 2b: Long-Horizon Parity (1..1,024 Moves)", fontsize=8.4, fontweight="bold", color=INK)
    ax_r.grid(True, alpha=0.25, lw=0.6); ax_r.legend(fontsize=6.4, loc="lower left", framealpha=0.92)
    ax_r.spines["top"].set_visible(False); ax_r.spines["right"].set_visible(False)

    ax.text(8, 66.5, "Table 2: Isolated 120-State S5 (NC1-Complete, Zero Intermediate Labels, Chance = 0.83%)",
            fontsize=8.6, fontweight="bold", fontfamily="DejaVu Sans", color=INK, va="top")
    headers2 = ["Run", "Protocol", "16h", "32h", "64h", "128h", "256h", "512h", "1024h", "1024h Par"]
    col_ws2 = [16.5, 16.5, 6.0, 6.0, 6.0, 6.2, 6.2, 6.2, 6.2, 8.2]
    rows2 = [
        ["duz_gen5", "Transformer (L<=16)", "94.6", "0.8", "0.4", "0.4", "0.4", "0.4", "0.8", "57.9%"],
        ["cinar_gen5", "ÇINAR SO(5) (L<=16)", "100.0", "91.7", "52.5", "15.0", "2.9", "1.3", "2.1", "97.1%"],
        ["dp_gen5", "DeltaProduct (L<=16)", "100.0", "100.0", "99.6", "93.8", "83.3", "55.4", "15.4", "53.3%"],
        ["cinar_tam120_L2", "ÇINAR 120x120 (L<=2)", "42.1*", "16.3", "7.5", "3.3", "4.2", "1.7", "3.8", "59.2%"],
    ]
    y_t2 = add_table(ax, 8, 64.0, col_ws2, headers2, rows2, fs=7.0, row_h=3.1, bold_rows=(1, 2))
    ax.text(8, y_t2 + 0.8, "*cinar_tam120_L2 peaked at 4h: 97.5%, 8h: 80.0%, 16h: 50.8% (zero-shot; trained strictly on L=1,2).",
            fontsize=7.3, fontstyle="italic", color=MUTED, va="top")

    y_m = add_heading(ax, 8, y_t2 - 2.6, "4.1 Mechanistic Weight Audit & Two Complementary Scientific Discoveries", fs=10.2)
    add_para(ax, 8, y_m,
        "Direct CPU inspection of saved checkpoint s5_cinar_gen5_t0.pt confirms that SO(5) LieTarama spontaneously discovers "
        "the Coxeter presentation of S5 from final-answer labels alone (lam = 1.0000 across all swaps):\n"
        "  • Involution relation Q(s_i)^2 = I_5: 10 of 16 heads converge to 0.0022–0.0048 RMS error, explaining why parity "
        "remains 97.08% accurate across 1,024 consecutive group multiplications (64x training length).\n"
        "  • Non-abelian braid relation (Q(s_i) Q(s_{i+1}))^3 = I_5: Head 4 reaches 0.0728 RMS error, cleanly separating all "
        "120 S5 states at L=16 (100%) and L=32 (91.7%) while slow angular drift explains the gradual decay beyond L=64.\n"
        "  • Two Distinct Contributions Revealed by Controls: (1) Leave-One-Out ProtoCE is a general zero-intermediate-label "
        "NC1 training method — it unlocks DeltaProduct (dp_gen5) to 1..32h 100%, 64h 99.6%, 256h 83.3%, and 512h 55.4% on "
        "isolated S5 while Transformer+ProtoCE fails completely (32h = 0.83%). (2) Conversely, DeltaProduct loses parity at "
        "1,024 moves (53.3% vs ÇINAR 97.1%) and collapses under joint 64K Turkish LM training (256h: 23.3% vs ÇINAR 100.0%), "
        "proving that ÇINAR's decoupled 200-float SO(5) + dual-gate architecture is uniquely suited to real language models.",
        width=102, fs=7.9, lh=1.95)

    pages.append(fig)

    # ============================================================
    # PAGE 5: OFFICIAL 4-SET TURKISH LM + FAST MEMORY + V1 MQAR
    # ============================================================
    fig, ax = new_page(5)
    y = add_heading(ax, 8, 131.5, "5. Official 4-Set Turkish Language Modeling & Zero-Backward Fast Memory")

    add_para(ax, 8, y,
        "We compare unified ÇINAR-v2 (cinar_v2_t0: dual-gated SO(5) + 4-head surprise-gated sparse Hippocampus + SWAX narrow "
        "attention + 20,911-stem morphological cache; 21.41M params, 62,424 fixed O(1) inference state) against an equal-budget "
        "Full-Attention baseline (kokg_t0: 6 quadratic attention layers + standard KÖK 8-gram + surface cache; 20.28M params, "
        "589,824 KV state at T=256 / 2,359,296 at T=1024) for 1,500 steps (6.14M tokens) on all 4 official Turkish corpora.",
        width=96, fs=8.3, lh=2.1)

    ax_3l = fig.add_axes([0.10, 0.525, 0.44, 0.25])
    ax_3r = fig.add_axes([0.60, 0.525, 0.34, 0.25])

    sets = ["web", "wiki", "haber", "bozuk"]
    x_i = np.arange(len(sets))
    w_b = 0.20
    k_st = [1.2032, 1.2488, 1.3802, 2.1152]
    c_st = [1.1988, 1.2455, 1.3798, 2.1131]
    k_fm = [1.1927, 1.2373, 1.3606, 2.0880]
    c_fm = [1.1891, 1.2345, 1.3602, 2.0855]

    ax_3l.bar(x_i - 1.5 * w_b, k_st, w_b, color="#CBD5E1", label="KÖK-G static")
    ax_3l.bar(x_i - 0.5 * w_b, c_st, w_b, color="#6EE7B7", label="ÇINAR-v2 static")
    ax_3l.bar(x_i + 0.5 * w_b, k_fm, w_b, color="#64748B", label="KÖK-G + FastMem")
    ax_3l.bar(x_i + 1.5 * w_b, c_fm, w_b, color=GREEN, label="ÇINAR-v2 + FastMem")
    ax_3l.set_xticks(x_i); ax_3l.set_xticklabels(sets, fontsize=8.3)
    ax_3l.set_ylim(1.05, 2.25); ax_3l.set_ylabel("Held-Out BPB (lower is better)", fontsize=7.8)
    ax_3l.set_title("Fig 3a: 4-Set Turkish LM + Zero-Backward FastMem", fontsize=8.2, fontweight="bold")
    ax_3l.grid(axis="y", alpha=0.25, lw=0.6); ax_3l.legend(fontsize=6.3, loc="upper left", ncol=2)
    ax_3l.spines["top"].set_visible(False); ax_3l.spines["right"].set_visible(False)

    ctx = [256, 512, 1024, 2048, 4096]
    kv_trf = [6 * 2 * c * 192 / 1e6 for c in ctx]
    kv_cin = [62424 / 1e6 for _ in ctx]
    ax_3r.plot(ctx, kv_trf, "-s", color="#64748B", lw=2.0, ms=4.0, label="Full-Attn KÖK-G O(T)")
    ax_3r.plot(ctx, kv_cin, "-o", color=GREEN, lw=2.4, ms=4.5, label="ÇINAR-v2 Fixed O(1)")
    ax_3r.set_xscale("log", base=2); ax_3r.set_xticks(ctx)
    ax_3r.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_3r.set_xlabel("Context Length T (log2)", fontsize=7.8); ax_3r.set_ylabel("Inference State (M floats)", fontsize=7.8)
    ax_3r.set_title("Fig 3b: 9.5x to 151x Smaller State", fontsize=8.2, fontweight="bold")
    ax_3r.annotate("37.8x smaller\n(T=1024)", xy=(1024, 0.062), xytext=(420, 3.3),
                   arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.0), fontsize=7.0, fontweight="bold", color=GREEN)
    ax_3r.grid(True, alpha=0.25, lw=0.6); ax_3r.legend(fontsize=6.5, loc="upper left")
    ax_3r.spines["top"].set_visible(False); ax_3r.spines["right"].set_visible(False)

    ax.text(8, 66.0, "Table 3: Official 4-Set Turkish LM Results (d=192, n=6, 6.14M tokens, 0-backward Fast Memory on 1.7 MB held-out)",
            fontsize=8.0, fontweight="bold", fontfamily="DejaVu Sans", color=INK, va="top")
    headers3 = ["Test Corpus", "KÖK-G Full", "ÇINAR-v2 Full", "KÖK-G Clean", "ÇINAR Clean", "KÖK-G +FM", "ÇINAR +FM", "FM Gain"]
    col_ws3 = [12.0, 10.5, 11.0, 10.5, 10.5, 10.0, 10.5, 9.0]
    rows3 = [
        ["web", "1.2126", "1.2080", "1.2209", "1.2162", "1.1927", "1.1891", "-0.82%"],
        ["wiki", "1.2453", "1.2420", "1.2625", "1.2592", "1.2373", "1.2345", "-0.88%"],
        ["haber", "1.5118", "1.5116", "1.5118", "1.5116", "1.3606", "1.3602", "-1.43%"],
        ["bozuk (noisy)", "2.1203", "2.1183", "2.1204", "2.1184", "2.0880", "2.0855", "-1.30%"],
        ["Morph / Mem", "Uyum 99.74%", "Uyum 99.60%", "Ek 99.83%", "Ek 99.88%", "589K-2.36M", "62.4K O(1)", "9.5x-37.8x"],
    ]
    y_t3 = add_table(ax, 8, 63.5, col_ws3, headers3, rows3, fs=6.9, row_h=3.2, bold_rows=(4,))

    ax.text(8, y_t3 - 1.5, "Table 4: v1 Algorithmic Coupling Benchmark — Serial Cortex->Hippocampus (c_to_h) on S3 & MQAR",
            fontsize=8.2, fontweight="bold", fontfamily="DejaVu Sans", color=INK, va="top")
    headers4 = ["Architecture (Tur 1)", "State (S3 / MQAR)", "S3 16h", "S3 32h", "S3 64h", "S3 128h", "MQAR 16", "MQAR 32", "MQAR 64"]
    col_ws4 = [22.0, 14.0, 6.8, 6.8, 6.8, 7.2, 6.8, 6.8, 6.8]
    rows4 = [
        ["Sparse Hippocampus (hipo)", "32,768 / 65,536", "25.0%", "18.8%", "18.8%", "18.4%", "99.4%", "99.2%", "97.8%"],
        ["Dense DeltaProduct (NH=2)", "32,768 / 65,536", "99.6%", "84.0%", "35.9%", "18.4%", "99.6%", "97.2%", "73.4%"],
        ["ÇINAR v1 (Cortex->Hippo)", "24,576 / 49,152 (-25%)", "100.0%", "100.0%", "80.1%", "32.0%", "99.6%", "99.0%", "96.8%"],
    ]
    y_t4 = add_table(ax, 8, y_t3 - 4.0, col_ws4, headers4, rows4, fs=6.9, row_h=3.2, bold_rows=(2,))

    add_para(ax, 8, y_t4,
        "ÇINAR-v2 outperforms Full-Attention KÖK-G on 4/4 official Turkish corpora both statically and after zero-backward "
        "fast memory, with 99.88% suffix-order accuracy and 9.5x–37.8x smaller constant inference memory. Meanwhile, Tur 1 "
        "demonstrates that serially conditioning sparse Hippocampus queries on algebraic Cortex states (c_to_h) resolves the "
        "recall-vs-state-tracking tradeoff with 25% less memory (+44.2 pts on 64-move S3, +23.4 pts on MQAR kv64 over DeltaProduct).",
        width=96, fs=8.1, lh=2.1)

    pages.append(fig)

    # ============================================================
    # PAGE 6: LIMITATIONS, RELATED WORK, REPRODUCIBILITY & ARTIFACTS
    # ============================================================
    fig, ax = new_page(6)
    y = add_heading(ax, 8, 131.5, "6. Honest Limitations and Future Directions")

    lims = [
        ("1. Model & Data Scale:",
         "All models were trained on a single consumer Intel Arc A770 16GB at ~20M–21.4M parameters (6.14M–15M tokens). "
         "While equal-budget controls are rigorous, verifying scaling laws at 125M–7B parameters and instruction-tuned chat "
         "capability remains future work."),
        ("2. Task-Aware Training Supervision of ProtoCE:",
         "ProtoCE requires zero intermediate labels and adds zero inference parameters/adapters, but uses the final answer "
         "class label at '=' positions during training to form batch prototypes. Extending geometric state discipline to "
         "unlabeled natural prose and free-form code pre-training (self-supervised ProtoCE) is an open research frontier."),
        ("3. Synthetic Algebraic vs. Natural-Language Reasoning:",
         "100% accuracy on S3 (256 moves) and S5 (16–32 moves) proves non-abelian group state tracking inside a real LM, "
         "not general Turkish reading comprehension or world knowledge."),
        ("4. Krohn–Rhodes Completion (Irreversible State Updates):",
         "S3 and S5 are reversible permutation groups. Real software execution and natural discourse combine reversible swaps "
         "with irreversible overwrites/resets (flip-flop monoids, e.g., x = 5, if/else). Benchmarking ÇINAR's reset-gated "
         "SO(5) + sparse Hippocampus on hybrid variable-tracing workloads is our immediate next research step."),
    ]
    for lt, lb in lims:
        ax.text(8, y, lt, fontsize=8.6, fontweight="bold", fontfamily="DejaVu Sans", color=INK, va="top")
        y = add_para(ax, 10, y - 2.2, lb, width=92, fs=8.2, color=GRAY, lh=2.05)
        y -= 0.8

    y = add_heading(ax, 8, y - 1.5, "7. Related Work")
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

    y = add_heading(ax, 8, y - 2.0, "8. Reproducibility, Verification & Released Checkpoints")
    y = add_para(ax, 8, y,
        "Hardware & Determinism: Intel Arc A770 16GB (PyTorch 2.15.0+xpu, memory fraction 0.55), Ryzen 5 5500 CPU. "
        "All core unit tests (exact SO(5) orthogonality, parallel-vs-sequential scan parity, zero dual-gate gradient leak, "
        "zero future-token causality leak) pass on CPU in 1.35s via:  python -m unittest discover -s tests -v",
        width=96, fs=8.1, lh=2.1)

    ax.add_patch(FancyBboxPatch((8, y - 16.0), 84, 15.0, boxstyle="round,pad=0,rounding_size=0.8",
                                facecolor=BG_SOFT, edgecolor=RULE, lw=0.8))
    cmds = (
        "# 1) 3-seed Joint 64K Turkish + S3 (360/360 at 1..256 moves, zero adapter)\n"
        "python sinav_v27_proto.py --kollar v27_proto_000_05 --tohumlar 0,1,2 --adim 2000 --cihaz xpu\n"
        "# 2) 2x3 Factorial Controls (DeltaProduct raw-state hook & Transformer)\n"
        "python sinav_v27_bazlar.py --kollar v27_dp_proto_durum,v27_dp_kontrol,v27_duz_proto,v27_duz_kontrol\n"
        "# 3) 120-State S5 (NC1-complete) + 1,024-move parity & zero-shot L<=2\n"
        "python sinav_s5_kesin.py --ad cinar_gen5 --kume gen5 --omurga cinar --adim 4000 --max_uz 16\n"
        "# 4) Official 4-Set Turkish LM + Zero-Backward Fast Memory\n"
        "python cinar.py cinar_v2_t0 --omurga cinar_v2 --morfo_onb 3 --surpriz 1 --katla 0 --adim 1500\n"
        "python hizli_bellek.py cinar_v2_t0 --cihaz xpu"
    )
    ax.text(10, y - 1.4, cmds, fontsize=6.7, fontfamily="DejaVu Sans Mono", color=INK, va="top", linespacing=1.35)
    y -= 17.8

    add_para(ax, 8, y,
        "Released Artifacts (github.com/ef777/cinar-lm · Release v2.7-final): All 22 trained PyTorch checkpoints (2.37 GB "
        "total, including 3-seed v27_proto_000_05_t{0,1,2}.pt, cinar_v2_t0.pt, kokg_t0.pt, s5_cinar_gen5_t0.pt, "
        "s5_cinar_tam120_L2_t0.pt, s5_dp_gen5_t0.pt, s5_duz_gen5_t0.pt, and all v2.4/v2.6/v2.7 controls) are hosted with "
        "SHA256 checksums in docs/WEIGHTS.md and results/weights_sha256.txt, alongside all 34 machine-readable JSON logs.",
        width=96, fs=8.1, lh=2.1)

    pages.append(fig)

    with PdfPages(OUT_PDF) as pdf:
        for idx_p, f in enumerate(pages, 1):
            pdf.savefig(f, dpi=150)
            f.savefig(os.path.join(PREVIEW_DIR, f"page_{idx_p}.png"), dpi=110)
            plt.close(f)

    print(f"GENERATED {len(pages)}-PAGE PDF:", OUT_PDF, "Size:", round(os.path.getsize(OUT_PDF) / 1024, 1), "KB")


if __name__ == "__main__":
    build()
