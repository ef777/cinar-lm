r"""ÇINAR V5.2 iki dilli rapor üreteci (TR + EN PDF ve Markdown) — tüm ana sayılar ham JSON'dan okunur.

Çalıştırma (reportlab + matplotlib gereken yorumlayıcı):  C:\Python314\python.exe docs/v5_2/build_v52_report.py
Çıktılar: docs/v5_2/CINAR_V5.2_Rapor_TR.pdf, docs/v5_2/CINAR_V5.2_Report_EN.pdf, docs/v5_2/RAPOR_V5.2_TR.md,
          docs/v5_2/REPORT_V5.2_EN.md, docs/v5_2/fig/*.png
Ham kaynaklar: results/v5_2/** (her tablonun altında dosya adı verilir). Ön kayıtlı kapı kararları fazların kendi REPORT
dosyalarından gelir; bu belge özetler, karar değiştirmez.
"""
from __future__ import annotations

import json
import re
import statistics as st
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,  # noqa: E402
                                TableStyle)

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
R = REPO / "results" / "v5_2"
FIG = HERE / "fig"
FIG.mkdir(exist_ok=True)

# ---------------------------------------------------------------- yazı tipleri / renkler (dataviz referans paleti, açık mod)
FONT_DIR = Path(r"C:\Windows\Fonts")
pdfmetrics.registerFont(TTFont("DV", str(FONT_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DVB", str(FONT_DIR / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DVI", str(FONT_DIR / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DVB", italic="DVI", boldItalic="DVB")
S1, S2, S3 = "#257de0", "#f47230", "#00b894"        # kategorik 1-3 (doğrulanmış komşu çiftler)
GRAY, INK, INK2, RULE = "#9aa3ad", "#191919", "#666666", "#d5dbe1"


def jl(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else None


def sd(xs):
    xs = [x for x in xs if x is not None]
    return st.pstdev(xs) if len(xs) > 1 else 0.0


# ---------------------------------------------------------------- veri (ham JSON)
def load():
    D = {}
    # V5.2a+ program dili köprüsü (test, 3 tohum)
    regs = ("iid", "len32", "len64", "len128", "struct", "num_arith", "num_held")
    vp = [jl(R / "v52a_plus" / f"v52p_A_s{s}_test.json")["results"] for s in range(3)]
    va = [jl(R / "v52a" / f"v52a_A_s{s}_test.json")["results"] for s in range(3)]
    D["v52p"] = {}
    for r in regs:
        for name, src, key in (("bridge", vp, "bridge"), ("oracle", vp, "bridge@oracle"), ("randproc", vp, "randproc"),
                               ("v52a_bridge", va, "bridge"), ("v52a_noproc", va, "noproc")):
            for f in ("python", "turkish"):
                D["v52p"][(name, r, f)] = mean([x[key][f"{f}_{r}"] for x in src])
    D["v52p_regs"] = regs
    # LM gerileme (A6) + akış (A7)
    base = jl(R / "v52a" / "regress_base.json")
    rA = [jl(R / "v52a" / f"regress_A_s{s}.json") for s in range(3)]
    D["a6"] = {"bpb_base": base["bpb_canon"], "bpb_A": mean([x["bpb_canon"] for x in rA]),
               "nl_base": base["nl_ood"]["avg"], "nl_A": mean([x["nl_ood"]["avg"] for x in rA]),
               "code_iid_base": base["code_iid"]["avg"], "code_iid_A": mean([x["code_iid"]["avg"] for x in rA]),
               "fixed_core": base["memory_profile_256"]["fixed_core_bytes"]}
    s7 = jl(R / "v52a" / "v52a_stream_s0.json")
    D["a7"] = s7
    # Faz B (B1): ortak eğitim + Türkçe tekrar, 3 tohum; tekrarsız kontrol 1 tohum
    rB = [jl(R / "v52a" / f"regress_v52a_B_replay_s{s}.json") for s in range(3)]
    rN = jl(R / "v52a" / "regress_v52a_B_noreplay_s0.json")
    tB = [jl(R / "v52a" / f"v52a_B_replay_s{s}_test.json")["results"] for s in range(3)]
    v32m = lambda r: mean(list(r["v32"].values()))
    D["b1"] = {"bpb_B": mean([x["bpb_canon"] for x in rB]), "bpb_N": rN["bpb_canon"],
               "nl_B": mean([x["nl_ood"]["avg"] for x in rB]), "v32_B": mean([v32m(x) for x in rB]), "v32_base": v32m(base),
               "code_B": mean([x["code_iid"]["avg"] for x in rB]),
               "py_iid": mean([x["bridge"]["python_iid"] for x in tB]), "tr_iid": mean([x["bridge"]["turkish_iid"] for x in tB]),
               "py_iid_or": mean([x["bridge@oracle"]["python_iid"] for x in tB])}
    # P8a (kanıt kapısı)
    D["p8a"] = {}
    for fam in ("P",):
        for s in range(3):
            off_on = jl(R / "p8_integrated" / f"diag_false_act_{fam}{s}.json")["summary"]
            gated = jl(R / "p8_integrated" / f"diag_false_act_{fam}{s}_ev1.json")["summary"]
            for d in ("nl_perm", "nl_vars", "nl_arith", "nl_bool", "nl_geom", "nl_graph"):
                D["p8a"].setdefault(d, {"off": [], "on": [], "gated": []})
                D["p8a"][d]["off"].append(off_on[d]["acc_off"])
                D["p8a"][d]["on"].append(off_on[d]["acc_on"])
                D["p8a"][d]["gated"].append(gated[d]["acc_on"])
    # P8b ailesi (doğal-dil nl_vars, test n=512)
    D["p8b"] = {}
    for tag, lab in (("", "P8b"), ("_st", "Ek1"), ("_st2", "Ek2")):
        rows = [R / "p8_integrated" / f"p8b_test_nlvars{tag}_s{s}.json" for s in range(3)]
        rows = [jl(p)["results"] for p in rows if p.exists()]
        D["p8b"][lab] = {"n_seeds": len(rows)}
        for v in ("bridge", "bridge@oracle", "randproc", "noproc_e2e", "lm_only", "v52p_zeroshot"):
            for r in ("iid", "ood", "ood_len", "ood_name"):
                xs = [x[v][r] for x in rows if v in x]
                D["p8b"][lab][(v, r)] = (mean(xs), sd(xs))
        offi = []
        for s in range(3):
            for suf in ("_ev1", ""):
                p = R / "p8_integrated" / f"diag_false_act_PNp8b_bridge{tag}_s{s}{suf}.json"
                if p.exists():
                    sm = jl(p)["summary"]["nl_vars"]
                    offi.append((s, suf, sm["acc_off"], sm["acc_on"]))
                    break
        D["p8b"][lab]["official"] = offi
        sp = R / "p8_integrated" / f"SUMMARY_P8b{tag}.md"
        m = re.search(r"\*\*Karar: (\w+)\*\*", sp.read_text(encoding="utf-8")) if sp.exists() else None
        D["p8b"][lab]["decision"] = m.group(1) if m else None
    # P9
    D["p9_exact"] = jl(R / "p9_stream" / "p9_exact_161m.json")
    D["p9_xpu"] = jl(R / "p9_stream" / "p9_xpu.json")
    D["p9_cpu"] = jl(R / "p9_stream" / "p9_cpu_decode_profile.json")
    # V5.2b, it2, P3b, P4 — özet JSON'ları (onlar da ham JSON'dan otomatik: summarize_*.py)
    D["v52b"] = jl(R / "v52b" / "SUMMARY.json")
    D["it2"] = jl(R / "v52b" / "SUMMARY_it2_test2.json")
    D["p3b"] = jl(R / "p3_program" / "p3b" / "SUMMARY_P3b.json")
    D["p4"] = jl(R / "p4_supervision" / "SUMMARY_P4.json")
    D["regL"] = jl(R / "v52a" / "regress_L_s0.json")
    D["built"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    return D


# ---------------------------------------------------------------- şekiller
def fig_nlvars(D, tr):
    _TR[0] = tr
    e1, e2, p0 = D["p8b"]["Ek1"], D["p8b"]["Ek2"], D["p8b"]["P8b"]
    lab = (lambda a, b: a if tr else b)
    rows = [
        (lab("Yalnız LM (161M)", "LM only (161M)"), e1[("lm_only", "ood")][0], GRAY),
        (lab("Rastgele işlemci", "Random processor"), e1[("randproc", "ood")][0], GRAY),
        (lab("İşlemcisiz, eşit gözetim", "No processor, equal supervision"), e1[("noproc_e2e", "ood")][0], GRAY),
        (lab("P8b köprü (sembol tablosuz)", "P8b bridge (no symbol table)"), p0[("bridge", "ood")][0], S1),
        (lab("Ek 1: sembol tablosu", "Ext. 1: symbol table"), e1[("bridge", "ood")][0], S1),
        (lab(f"Ek 2: ad-sırası işaretçisi ({e2['n_seeds']} tohum)", f"Ext. 2: name-rank pointer ({e2['n_seeds']} seed{'s' if e2['n_seeds'] > 1 else ''})"),
         e2[("bridge", "ood")][0], S1),
        (lab("Tavan: doğru komutlarla", "Ceiling: oracle packets"), e2[("bridge@oracle", "ood")][0], INK2),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 3.3), dpi=200)
    y = list(range(len(rows)))[::-1]
    for yi, (name, v, c) in zip(y, rows):
        ax.barh(yi, v, height=0.62, color=c, edgecolor="white", linewidth=2)
        ax.text(v + 1.2, yi, f1(v), va="center", ha="left", fontsize=8.5, color=INK, family="DejaVu Sans")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.5, family="DejaVu Sans", color=INK)
    ax.axvline(80, color=S2, lw=1.4, ls=(0, (4, 3)))
    ax.text(80.8, len(rows) - 0.45, lab("ön kayıtlı eşik 80", "pre-registered gate 80"), fontsize=7.5, color=INK2,
            family="DejaVu Sans", va="center")
    ax.set_xlim(0, 108)
    ax.set_xlabel(lab("Doğruluk % — resmî OOD (görülmemiş adlar p–s + 8–12 işlem), TEST n=512",
                      "Accuracy % — official OOD (unseen names p–s + 8–12 ops), TEST n=512"), fontsize=8, color=INK2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(RULE)
    ax.spines["bottom"].set_color(RULE)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="x", color=RULE, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    p = FIG / f"nlvars_ladder_{'tr' if tr else 'en'}.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_v52p(D, tr):
    _TR[0] = tr
    regs = D["v52p_regs"]
    lab = (lambda a, b: a if tr else b)
    series = [("bridge", lab("V5.2a+ köprü", "V5.2a+ bridge"), S1), ("v52a_bridge", lab("V5.2a köprü", "V5.2a bridge"), S2),
              ("v52a_noproc", lab("İşlemcisiz kontrol", "No-processor control"), S3)]
    fig, ax = plt.subplots(figsize=(7.2, 3.0), dpi=200)
    w = 0.26
    for i, (k, name, c) in enumerate(series):
        vals = [mean([D["v52p"][(k, r, "python")], D["v52p"][(k, r, "turkish")]]) for r in regs]
        xs = [j + (i - 1) * (w + 0.02) for j in range(len(regs))]
        ax.bar(xs, vals, width=w, color=c, label=name, edgecolor="white", linewidth=1)
        if k == "bridge":
            for x, v in zip(xs, vals):
                ax.text(x, v + 1.5, f1(v, 0), ha="center", fontsize=7, color=INK, family="DejaVu Sans")
    ax.set_xticks(range(len(regs)))
    ax.set_xticklabels(list(regs), fontsize=8, color=INK)
    ax.set_ylim(0, 110)
    ax.set_ylabel(lab("Doğruluk % (Py/TR ort., 3 tohum)", "Accuracy % (Py/TR mean, 3 seeds)"), fontsize=8, color=INK2)
    ax.legend(fontsize=7.5, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(RULE)
    ax.spines["bottom"].set_color(RULE)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=RULE, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    p = FIG / f"v52p_regimes_{'tr' if tr else 'en'}.png"
    fig.savefig(p)
    plt.close(fig)
    return p


# ---------------------------------------------------------------- içerik (blok listesi: ("h1"/"h2"/"p"/"b"/"tbl"/"img"/"note", ...))
_TR = [True]


def f1(x, d=1):
    """Sayı biçimi: TR sürümde ondalık virgül."""
    if x is None:
        return "—"
    s_ = f"{x:.{d}f}"
    return s_.replace(".", ",") if _TR[0] else s_


def ni(x):
    """Tam sayı, binlik ayırıcı (TR nokta / EN virgül)."""
    s_ = f"{int(x):,}"
    return s_.replace(",", ".") if _TR[0] else s_


def gate_lists(G):
    """Kapı adlarının ilk sözcüğünü PASS/FAIL'e göre ayırır (ör. 'R1 R2 R7 PASS; R3 R4 R5 R6 FAIL')."""
    ok = [k.split()[0] for k, v in G.items() if v["status"] == "PASS"]
    bad = [k.split()[0] for k, v in G.items() if v["status"] == "FAIL"]
    return " ".join(ok) + " PASS; " + " ".join(bad) + " FAIL"


def deep_py(G):
    v = next(v["values"] for k, v in G.items() if k.startswith("R3"))
    m = re.search(r"python: deep ([0-9.]+)", v)
    return float(m.group(1)) if m else float("nan")


def content(D, tr):
    _TR[0] = tr
    T = (lambda a, b: a if tr else b)
    e1, e2, p0 = D["p8b"]["Ek1"], D["p8b"]["Ek2"], D["p8b"]["P8b"]
    n2 = e2["n_seeds"]
    off_e1 = [x for x in e1["official"]]
    off_e2 = [x for x in e2["official"]]
    a6, a7 = D["a6"], D["a7"]
    p9e, p9x, p9c = D["p9_exact"], D["p9_xpu"], D["p9_cpu"]
    peak1, peak65 = p9x["exact_bridge_on"]["1024"]["peak_vram_mb"], p9x["exact_bridge_on"]["65536"]["peak_vram_mb"]
    sb = p9x["exact_bridge_on"]["65536"]["state_bytes"]
    nonkv = sb["total"] - sb["lm_swa_kv"] - sb["parser_kv"]
    ek2_status = (T(f"<b>{n2}/3 tohum tamamlandı</b>; kalan tohumlar GPU'da — nihai karar 3 tohum sonunda verilir.",
                    f"<b>{n2}/3 seeds complete</b>; remaining seeds are running on the GPU — the final verdict uses all 3 seeds.")
                  if n2 < 3 else T(f"3/3 tohum; ön kayıtlı karar <b>{e2['decision']}</b> (G8b-1..4 geçti; G8b-5: işlemci boştayken graf "
                                   f"sorularında 50 soruda 2 soru kaybı, kanıt kapısı kapalı ölçümde).",
                                   f"3/3 seeds; pre-registered verdict <b>{e2['decision']}</b> (G8b-1..4 passed; G8b-5: with the processor idle, "
                                   f"2 of 50 graph questions lost, measured with the evidence gate off)."))
    B = []
    B.append(("title", T("ÇINAR V5.2 — Dil Modelinin İçinde Öğrenilmiş Bir Sinirsel İşlemci",
                          "ÇINAR V5.2 — A Learned Neural Processor Inside a Language Model")))
    B.append(("sub", T(f"Araştırma raporu · dal research/v5.2 · üretildi {D['built']} · Intel Arc A770 16 GB · tüm ana sayılar ham JSON'dan",
                        f"Research report · branch research/v5.2 · built {D['built']} · Intel Arc A770 16 GB · all headline numbers read from raw JSON")))
    # --- özet
    B.append(("h1", T("Özet", "Abstract")))
    B.append(("p", T(
        "ÇINAR, tek bir tüketici ekran kartında sıfırdan eğitilen 161M parametrelik bir Türkçe dil modelinin içine küçük, öğrenilmiş bir "
        "<b>sinirsel işlemci</b> takar. Model metni okurken işlemciye kendi komutlarını gönderir (SET, COPY, SWAP, ADD, IF, …); işlemci "
        "sabit boyutlu bir yazmaç durumunda hesabı yürütür; cevap yine dil modelinin kendi çıkış başından üretilir. Çıkarımda harici Python, "
        "ayrıştırıcı, sembolik çözücü veya oracle <b>yoktur</b>.",
        "ÇINAR plugs a small, learned <b>neural processor</b> into a 161M-parameter Turkish language model trained from scratch on a "
        "single consumer GPU. While reading text the model emits its own instructions to the processor (SET, COPY, SWAP, ADD, IF, …); "
        "the processor executes them in a fixed-size register state; the answer is still produced by the language model's own output "
        "head. At inference there is <b>no</b> external Python, parser, symbolic solver or oracle.")))
    B.append(("b", [
        T(f"<b>Program dili (V5.2a+, test, 3 tohum):</b> köprü, doğru komutlarla elde edilen tavana eşit — IID Py/TR "
          f"{f1(D['v52p'][('bridge','iid','python')])}/{f1(D['v52p'][('bridge','iid','turkish')])}, sayısal "
          f"{f1(D['v52p'][('bridge','num_arith','python')])}/{f1(D['v52p'][('bridge','num_arith','turkish')])}; rastgele işlemci "
          f"{f1(D['v52p'][('randproc','iid','python')])}/{f1(D['v52p'][('randproc','iid','turkish')])}.",
          f"<b>Program language (V5.2a+, test, 3 seeds):</b> the bridge matches the oracle-packet ceiling — IID Py/TR "
          f"{f1(D['v52p'][('bridge','iid','python')])}/{f1(D['v52p'][('bridge','iid','turkish')])}, numeric "
          f"{f1(D['v52p'][('bridge','num_arith','python')])}/{f1(D['v52p'][('bridge','num_arith','turkish')])}; random processor "
          f"{f1(D['v52p'][('randproc','iid','python')])}/{f1(D['v52p'][('randproc','iid','turkish')])}."),
        T(f"<b>Doğal Türkçe değişken soruları (P8b → Ek 1 → Ek 2):</b> resmî OOD (görülmemiş adlar + 2–3 kat uzun) "
          f"{f1(p0[('bridge','ood')][0])} → {f1(e1[('bridge','ood')][0])} → <b>{f1(e2[('bridge','ood')][0])}</b> "
          f"(yalnız LM {f1(e1[('lm_only','ood')][0])}; eşit gözetimli işlemcisiz {f1(e2[('noproc_e2e','ood')][0])}). {ek2_status}",
          f"<b>Natural-Turkish variable questions (P8b → Ext. 1 → Ext. 2):</b> official OOD (unseen names + 2–3× longer) "
          f"{f1(p0[('bridge','ood')][0])} → {f1(e1[('bridge','ood')][0])} → <b>{f1(e2[('bridge','ood')][0])}</b> "
          f"(LM only {f1(e1[('lm_only','ood')][0])}; equal-supervision no-processor {f1(e2[('noproc_e2e','ood')][0])}). {ek2_status}"),
        T(f"<b>Dil modeli korunur:</b> köprü açıkken Türkçe BPB {f1(a6['bpb_A'], 4)} (taban {f1(a6['bpb_base'], 4)}); kanıt kapısıyla program "
          f"olmayan sorulara karışma sıfır.",
          f"<b>The language model is preserved:</b> Turkish BPB with the bridge on {f1(a6['bpb_A'], 4)} (base {f1(a6['bpb_base'], 4)}); with the "
          f"evidence gate, interference on non-program questions is zero."),
        T(f"<b>Sabit bellek:</b> kesin akış motoruyla L=1.024 → 65.536 token tepe VRAM {f1(peak1)} → {f1(peak65)} MB; KV dışı durum "
          f"{ni(nonkv)} B (< 500 KB).",
          f"<b>Constant memory:</b> with the exact streaming engine, peak VRAM {f1(peak1)} → {f1(peak65)} MB from L=1,024 to 65,536 tokens; "
          f"non-KV state {ni(nonkv)} B (< 500 KB)."),
    ]))
    B.append(("note", T("Bu bir araştırma prototipidir; görevler sentetik/parametriktir, genel benchmark (HumanEval, GSM8K) iddiası yoktur. "
                        "Başarısız ön kayıtlı deneyler silinmeden raporlanır.",
                        "This is a research prototype; tasks are synthetic/parametric and no general-benchmark (HumanEval, GSM8K) claim is "
                        "made. Failed pre-registered experiments are reported, not deleted.")))
    # --- mimari
    B.append(("h1", T("1. Mimari", "1. Architecture")))
    B.append(("b", [
        T("<b>Gövde:</b> CinarV5LM 161,3M (d=832, 12 blok): çift bloklar Lie SO(5)/HP-SO(6) taramalı + Hipokamp delta bellekli S3 hafıza, "
          "tek bloklar W=64 kayan pencereli dikkat; monoid yuva ve SoftStack katmanları. Ağırlıklar V5.2 boyunca DONMUŞ (SHA-256 doğrulanır).",
          "<b>Body:</b> CinarV5LM 161.3M (d=832, 12 blocks): even blocks are S3 memory with Lie SO(5)/HP-SO(6) scans + hippocampal delta "
          "memory, odd blocks are W=64 sliding-window attention; monoid slot and SoftStack layers. Weights stay FROZEN throughout V5.2 "
          "(SHA-256 verified)."),
        T("<b>Ayrıştırıcı:</b> 14 katman özelliğinin karışımı + 2 bloklu SWA (d=256) + Horner sayı okuyucu; her token'da bir komut paketi "
          "(op, hedef, kaynak, sabit). Paket etiketleri yalnız eğitimde kullanılır.",
          "<b>Parser:</b> a mix of 14 layer features + 2-block SWA (d=256) + Horner number reader; one instruction packet per token "
          "(op, destination, source, immediate). Packet labels are used only in training."),
        T("<b>İşlemci:</b> öğrenilmiş tensör otomatı (V5-A, 2.813 parametre; çekirdek v2), görevlerde 4 yazmaç × 6 bit (0–63), donmuş; yalnız modelin seçtiği "
          "olay token'larında adım atar. Okuma katmanı yazmaç değerini LM'nin gizli durumuna kapılı olarak enjekte eder.",
          "<b>Processor:</b> a learned tensor automaton (V5-A, 2,813 parameters; core v2), 4 registers × 6 bits (0–63) in these tasks, frozen; it steps only on the "
          "event tokens the model selects. A readout injects the queried register into the LM hidden state through a gate."),
        T("<b>Sembol tablosu (P8b Ek 1/2):</b> öğrenilen, sabit bellekli ad → yazmaç bağlaması; tek sabit önsel 'ad kimliği' (1–2 harfli "
          "alfabetik token → sabit rastgele vektör). Ek 2'de işaretçi adın token biçimine değil 'kaçıncı en yakın ad' olduğuna bakar.",
          "<b>Symbol table (P8b Ext. 1/2):</b> a learned constant-memory name → register binding; the only fixed prior is 'name identity' "
          "(1–2 letter alphabetic token → fixed random vector). In Ext. 2 the pointer looks at 'which nearest name' rather than the token form."),
        T("<b>Kanıt kapısı (P8a):</b> işlemci en az bir komut yürütmediyse enjeksiyon kapalı (elle tasarlanmış, belgeli kural).",
          "<b>Evidence gate (P8a):</b> injection is off until the processor has executed at least one instruction (hand-designed, documented rule)."),
    ]))
    # --- program dili
    B.append(("h1", T("2. Program dilinde hesap (V5.2a / V5.2a+)", "2. Computation in a program language (V5.2a / V5.2a+)")))
    B.append(("img", fig_v52p(D, tr), 16.5))
    hdr = [T("Model (Py / TR)", "Model (Py / TR)")] + list(D["v52p_regs"])
    rows = [hdr]
    for k, name in (("bridge", T("V5.2a+ köprü", "V5.2a+ bridge")), ("oracle", T("doğru komut tavanı", "oracle-packet ceiling")),
                    ("randproc", T("rastgele işlemci", "random processor")), ("v52a_bridge", T("V5.2a köprü", "V5.2a bridge")),
                    ("v52a_noproc", T("işlemcisiz", "no processor"))):
        rows.append([name] + [f"{f1(D['v52p'][(k, r, 'python')])}/{f1(D['v52p'][(k, r, 'turkish')])}" for r in D["v52p_regs"]])
    B.append(("tbl", rows, T("Test n=256/rejim, 3 tohum ortalaması. Kaynak: results/v5_2/v52a_plus/v52p_A_s*_test.json, results/v5_2/v52a/v52a_A_s*_test.json.",
                             "Test n=256/regime, mean of 3 seeds. Source: results/v5_2/v52a_plus/v52p_A_s*_test.json, results/v5_2/v52a/v52a_A_s*_test.json.")))
    B.append(("p", T(
        "V5.2a (ön kayıtlı) A1 (Python IID ≥ 95) ve A4 (sayılar ≥ 80) kapılarında FAIL oldu; teşhis iki darboğaz gösterdi: donmuş çekirdeğin "
        "uzun programdaki hata birikimi ve bağlama bağlı sayı okuma. Ayrı ön kayıtlı V5.2a+ (çekirdek v2 + Horner okuyucu + ondalık çıkış) "
        "köprüyü tavana taşıdı; ancak C1 (üç çekirdek tohumunun her biri kusursuz) FAIL kaldı: tohum 1 çekirdeği eşitlik karşılaştırmasında "
        "kusurlu — tablodaki büyük std'lerin kaynağı.",
        "V5.2a (pre-registered) FAILED gates A1 (Python IID ≥ 95) and A4 (numbers ≥ 80); diagnosis showed two bottlenecks: error accumulation "
        "of the frozen core on long programs and context-dependent number reading. The separately pre-registered V5.2a+ (core v2 + Horner "
        "reader + decimal output) brought the bridge to the ceiling; but C1 (each of three core seeds flawless) remained FAIL: the seed-1 core "
        "is imperfect on equality comparison — the source of the large stds.")))
    # --- doğal dil
    B.append(("h1", T("3. Doğal Türkçe değişken soruları (P8b)", "3. Natural-Turkish variable questions (P8b)")))
    B.append(("p", T(
        "Görev (V4 nl_vars): \"Değişkenler: p=3, q=7, r=1, s=9. İşlemler: takas(p, s); r = q; q = (q + 2) mod 10; … Son durumda s kaçtır?\" "
        "Resmî OOD: eğitimde hiç görülmemiş adlar (p, q, r, s) ve 8–12 işlem (eğitim 2–5).",
        "Task (V4 nl_vars): \"Değişkenler: p=3, q=7, r=1, s=9. İşlemler: takas(p, s); r = q; q = (q + 2) mod 10; … Son durumda s kaçtır?\" "
        "(Turkish: variables, operations, swap, final value of s?). Official OOD: names never seen in training (p, q, r, s) and 8–12 "
        "operations (training 2–5).")))
    B.append(("img", fig_nlvars(D, tr), 16.5))
    rows = [[T("varyant", "variant"), "iid", "ood", "ood_len", "ood_name", T("tohum", "seeds")]]
    for lab_, dd, v in ((T("P8b köprü", "P8b bridge"), p0, "bridge"), (T("Ek 1 köprü", "Ext. 1 bridge"), e1, "bridge"),
                        (T("Ek 2 köprü", "Ext. 2 bridge"), e2, "bridge"), (T("Ek 2 doğru komut tavanı", "Ext. 2 oracle ceiling"), e2, "bridge@oracle"),
                        (T("Ek 2 rastgele işlemci", "Ext. 2 random processor"), e2, "randproc"),
                        (T("Ek 2 işlemcisiz (eşit gözetim)", "Ext. 2 no processor (equal supervision)"), e2, "noproc_e2e"),
                        (T("yalnız LM", "LM only"), e1, "lm_only")):
        rows.append([lab_] + [f"{f1(dd[(v, r)][0])}" + (f" ± {f1(dd[(v, r)][1])}" if dd["n_seeds"] > 1 else "")
                              for r in ("iid", "ood", "ood_len", "ood_name")] + [str(dd["n_seeds"])])
    B.append(("tbl", rows, T("TEST n=512/rejim. Kaynak: results/v5_2/p8_integrated/p8b_test_nlvars{,_st,_st2}_s*.json.",
                             "TEST n=512/regime. Source: results/v5_2/p8_integrated/p8b_test_nlvars{,_st,_st2}_s*.json.")))
    o1 = ", ".join(f"{a:.0f}→{b:.0f}" for _, _, a, b in off_e1) + (f" (ort. {f1(mean([x[3] for x in off_e1]))})" if tr else f" (mean {f1(mean([x[3] for x in off_e1]))})")
    o2 = ", ".join(f"{a:.0f}→{b:.0f}" for _, _, a, b in off_e2) or T("ölçülüyor", "being measured")
    B.append(("b", [
        T(f"<b>Resmî 50 soruluk NL_OOD nl_vars</b> (161M'nin eski değerlendirmesi; köprü kapalı → açık, kanıt kapılı): Ek 1 {o1}; Ek 2 {o2}.",
          f"<b>Official 50-question NL_OOD nl_vars</b> (the 161M model's legacy evaluation; bridge off → on, evidence-gated): Ext. 1 {o1}; Ext. 2 {o2}."),
        T("<b>P8b (ön kayıtlı):</b> FAIL — ayrıştırıcı ne yapılacağını kusursuz buluyor, ama ad → yazmaç bağlaması zayıf (dst %79, src1 %50).",
          "<b>P8b (pre-registered):</b> FAIL — the parser finds what to do perfectly but name → register binding is weak (dst 79%, src1 50%)."),
        T("<b>Ek 1 (sembol tablosu):</b> FAIL (G8b-1/2/5), OOD 57,4 — kalan hata tokenizer'ın adı bağlama göre farklı bölmesinden: "
          "'(a' tek token, '(' 'k' iki token, ', s' birleşik. İşaretçi takaslarda yanlış ada bakıyor, uzun programlarda COPY kaçıyor.",
          "<b>Ext. 1 (symbol table):</b> FAIL (G8b-1/2/5), OOD 57.4 — the remaining error comes from the tokenizer splitting a name "
          "differently by context: '(a' one token, '(' 'k' two tokens, ', s' merged. The pointer looks at the wrong name in swaps and misses COPYs in long programs."),
        T(f"<b>Ek 2 (ad-sırası işaretçisi, P8b çizgisinin son hipotezi):</b> anahtar = 'kaçıncı en yakın ad'; OOD {f1(e2[('bridge','ood')][0])}. {ek2_status}",
          f"<b>Ext. 2 (name-rank pointer, the last hypothesis of the P8b line):</b> key = 'which nearest name'; OOD {f1(e2[('bridge','ood')][0])}. {ek2_status}"),
    ]))
    B.append(("p", T(
        "Demo (CPU, Ek 1 modeli): yukarıdaki 9 işlemli soruda LM tek başına '3' (yanlış), LM + işlemci '6' (doğru); işlemcinin metinden "
        "kendi çıkardığı 14 komutun hepsi doğru. Komut: python research/v5_2/demo/demo_cinar.py --model PN:p8b_bridge_st_s0 --soru \"…\"",
        "Demo (CPU, Ext. 1 model): on the 9-operation question above the LM alone answers '3' (wrong), LM + processor '6' (correct); all 14 "
        "instructions the processor extracted from the text are correct. Command: python research/v5_2/demo/demo_cinar.py --model PN:p8b_bridge_st_s0 --soru \"…\"")))
    # --- korunma
    B.append(("h1", T("4. Dil modeli korunur, işlemci boşta karışmaz (A6, P8a)", "4. The LM is preserved and an idle processor does not interfere (A6, P8a)")))
    rows = [[T("alan", "domain"), T("köprü kapalı", "bridge off"), T("açık", "on"), T("açık + kanıt kapısı", "on + evidence gate")]]
    for d in ("nl_perm", "nl_vars", "nl_arith", "nl_bool", "nl_geom", "nl_graph"):
        x = D["p8a"][d]
        rows.append([d, f1(mean(x["off"])), f1(mean(x["on"])), f1(mean(x["gated"]))])
    B.append(("tbl", rows, T("V5.2a+ köprüsü, 6 NL alanı × 50 soru, 3 tohum, CPU fp32. Kaynak: results/v5_2/p8_integrated/diag_false_act_P{0,1,2}{,_ev1}.json.",
                             "V5.2a+ bridge, 6 NL domains × 50 questions, 3 seeds, CPU fp32. Source: results/v5_2/p8_integrated/diag_false_act_P{0,1,2}{,_ev1}.json.")))
    B.append(("p", T(
        f"A6 (köprü açık, 3 tohum): Türkçe BPB {f1(a6['bpb_A'], 4)} (taban {f1(a6['bpb_base'], 4)}); NL_OOD ort. {f1(a6['nl_A'])} (taban {f1(a6['nl_base'])}); "
        f"kod IID {f1(a6['code_iid_A'])} (taban {f1(a6['code_iid_base'])}); V3.2 dokuz metrik birebir — PASS. Kaynak: results/v5_2/v52a/regress_*.json.",
        f"A6 (bridge on, 3 seeds): Turkish BPB {f1(a6['bpb_A'], 4)} (base {f1(a6['bpb_base'], 4)}); NL_OOD mean {f1(a6['nl_A'])} (base {f1(a6['nl_base'])}); "
        f"code IID {f1(a6['code_iid_A'])} (base {f1(a6['code_iid_base'])}); V3.2 nine metrics identical — PASS. Source: results/v5_2/v52a/regress_*.json.")))
    # --- bellek
    B.append(("h1", T("5. Bellek ve akış (P9, A7)", "5. Memory and streaming (P9, A7)")))
    ex = p9e["engines"]
    B.append(("p", T(
        f"<b>Düzeltme:</b> V5-F'deki 'sabit bellekli akış' bellekte doğruydu ama hafıza/monoid/yığın durumlarını parçalar arasında taşımıyordu: "
        f"adım adım üretimde BPB {f1(ex['old_C1']['bpb_engine'], 4)} vs tam geçiş {f1(ex['old_C1']['bpb_full'], 4)}, max |Δlogit| {f1(ex['old_C1']['max_abs_dlogit'], 2)}. "
        f"V5.2 kesin motoru: BPB {f1(ex['exact_C1']['bpb_engine'], 4)}, max |Δlogit| {ex['exact_C1']['max_abs_dlogit']:.1e} (P9-1 PASS).",
        f"<b>Correction:</b> V5-F's 'constant-memory streaming' was correct in memory but did not carry memory/monoid/stack states across chunks: "
        f"token-by-token BPB {f1(ex['old_C1']['bpb_engine'], 4)} vs full pass {f1(ex['old_C1']['bpb_full'], 4)}, max |Δlogit| {f1(ex['old_C1']['max_abs_dlogit'], 2)}. "
        f"The V5.2 exact engine: BPB {f1(ex['exact_C1']['bpb_engine'], 4)}, max |Δlogit| {ex['exact_C1']['max_abs_dlogit']:.1e} (P9-1 PASS).")))
    rows = [["L", T("tepe VRAM MB (köprü açık, kesin)", "peak VRAM MB (bridge on, exact)"), T("önek tok/s", "prefill tok/s"), T("üretim tok/s", "decode tok/s")]]
    for L in ("1024", "4096", "16384", "65536"):
        r = p9x["exact_bridge_on"][L]
        rows.append([ni(int(L)), f1(r['peak_vram_mb']), f1(r['prefill_tok_s'], 0), f1(r['decode_tok_s'], 2)])
    B.append(("tbl", rows, T(f"XPU {p9x['device']}, torch {p9x['torch']}, bf16 LM + fp32 köprü, C={p9x['chunk']}. Kaynak: results/v5_2/p9_stream/p9_xpu.json.",
                             f"XPU {p9x['device']}, torch {p9x['torch']}, bf16 LM + fp32 bridge, C={p9x['chunk']}. Source: results/v5_2/p9_stream/p9_xpu.json.")))
    B.append(("b", [
        T(f"KV dışı sabit durum {ni(nonkv)} B (P9-3 PASS); bellek 65K'da sabit (P9-2 PASS); köprülü akış cevapları tam geçişle birebir ama bf16 logit farkı "
          f"toleransı aştı (P9-4 FAIL).",
          f"Non-KV fixed state {ni(nonkv)} B (P9-3 PASS); memory flat at 65K (P9-2 PASS); bridged streaming answers identical to the full pass but the "
          f"bf16 logit difference exceeded tolerance (P9-4 FAIL)."),
        T("Sabit pencere/sabit durum sınırsız hatırlama demek değildir: eğitim uzunluğu 256 token; 16K–65K önekte BPB bozuluyor.",
          "A fixed window / fixed state does not mean unlimited recall: training length is 256 tokens; BPB degrades for 16K–65K prefixes."),
        T(f"XPU adım adım üretim (köprü açık ≈4–5 tok/s) CPU'dan yavaş ({f1(p9c['old']['decode_tok_s'])} tok/s, 4 iş parçacığı, fp32): token başına {ni(p9c['old']['python_calls_per_tok'])} Python çağrısı — darboğaz çekirdek başlatma, matematik değil.",
          f"XPU token-by-token decoding (bridge on ≈4–5 tok/s) is slower than CPU ({f1(p9c['old']['decode_tok_s'])} tok/s, 4 threads, fp32): {ni(p9c['old']['python_calls_per_tok'])} Python calls per token — the bottleneck is kernel launch, not math."),
    ]))
    # --- diğer fazlar
    B.append(("h1", T("6. Diğer fazların karnesi", "6. Scorecard of the other phases")))
    rows = [[T("faz", "phase"), T("karar", "verdict"), T("öne çıkan", "highlight"), T("rapor", "report")]]
    sc = [
        ("P1 " + T("sözdizimi", "syntax"), T("ön kayıtlı FAIL; it-2 PASS", "pre-reg FAIL; it-2 PASS"),
         T("öğrenilen girinti sayacı derinlik 3–8'e (eğitim ≤2) ≥ %96; düz SWA %0", "learned indent counter to depth 3–8 (train ≤2) ≥ 96%; plain SWA 0%"), "p1_syntax/REPORT.md"),
        ("P2-W " + T("genişlik", "width"), "PASS", T("donmuş 6-bit çekirdek 6→32 bit 0 hata + marj sertifikası", "frozen 6-bit core 6→32 bits 0 errors + margin certificate"), "p2_core/REPORT_width.md"),
        ("P2 / P2-R " + T("güvenilirlik", "reliability"), "FAIL / PARTIAL", T("kusursuz çekirdek başlatma başına 4/15; doğrula-ve-dondur gerekli", "flawless core 4/15 per init; verify-and-freeze needed"), "p2_core/REPORT_reliability.md"),
        ("P3a " + T("döngü", "loops"), "PASS", T("104 parametrelik öğrenilmiş PC: ≤8 yineleme → 63, iç içe %100", "104-param learned PC: ≤8 iterations → 63, nested 100%"), "p3_program/REPORT.md"),
        ("P3c-a ISA-8", "PASS", T("V4 code_exec doğru komutlarla IID+OOD %100", "V4 code_exec with oracle packets IID+OOD 100%"), "p3c/REPORT_a.md"),
        ("P5 " + T("bileşim", "composition"), "FAIL", T("C4 %27,8 (kontrol 32,6) — çizgi kapatıldı", "C4 27.8% (control 32.6) — line closed"), "p5_compose/REPORT.md"),
        ("P6 " + T("uyarlamalı", "adaptive"), "PARTIAL", T("eşit bütçeli sabitten +28,5; öz-denetim FAIL", "+28.5 over equal-budget fixed; self-check FAIL"), "p6_adaptive/REPORT.md"),
        ("P7a " + T("doğrusal denklem", "linear eq."), T("ön kayıtlı PARTIAL; it-2 PASS", "pre-reg PARTIAL; it-2 PASS"), T("ood_coeff %3–8 → 99,0", "ood_coeff 3–8% → 99.0"), "p7_math/REPORT.md"),
        ("P7b " + T("polinom", "polynomial"), T("FAIL; Ek 1 PASS", "FAIL; Ext. 1 PASS"), T("görülmemiş ağaç %100 (kontrol 52)", "unseen tree 100% (control 52)"), "p7_math/REPORT_P7b.md"),
        ("P7c " + T("fizik", "physics"), T("FAIL; Ek 1 PASS", "FAIL; Ext. 1 PASS"), T("birim önseli: sarkaç hata 1,21 → 0,006 (önsel, keşif değil)", "unit prior: pendulum error 1.21 → 0.006 (a prior, not discovery)"), "p7_math/REPORT_P7c.md"),
        ("P8a", "PASS", T("kanıt kapısı NL kaybını sıfırladı", "evidence gate removed NL loss"), "p8_integrated/REPORT_P8a.md"),
        ("P9", "1/2/3 PASS, 4 FAIL", T("kesin akış motoru", "exact streaming engine"), "p9_stream/REPORT_P9.md"),
        ("V5.2a " + T("Faz B (ortak eğitim)", "Phase B (joint training)"), "FAIL",
         T(f"Türkçe tekrarla BPB {f1(D['b1']['bpb_B'], 4)} (taban {f1(D['a6']['bpb_base'], 4)}, tekrarsız {f1(D['b1']['bpb_N'], 4)}); "
           f"tutmayan tek ölçüt Py IID {f1(D['b1']['py_iid'])} = çekirdek tavanı {f1(D['b1']['py_iid_or'])}",
           f"with Turkish replay BPB {f1(D['b1']['bpb_B'], 4)} (base {f1(D['a6']['bpb_base'], 4)}, no replay {f1(D['b1']['bpb_N'], 4)}); "
           f"only failing criterion Py IID {f1(D['b1']['py_iid'])} = core ceiling {f1(D['b1']['py_iid_or'])}"), "V5.2a_REPORT.md"),
        ("P3c-b 161M + V4 code_exec", "PARTIAL", T("ham metinden OOD %54,0 (işlemcisiz kontrol 21,0; LM tek başına 5,9); IID 77,4 < 90 (F1 ayrıştırma)", "from raw text OOD 54.0% (no-processor control 21.0; LM alone 5.9); IID 77.4 < 90 (F1 parsing)"), "p3c/REPORT_b.md"),
        ("V5.2b " + T("birleşik 161M", "unified 161M"), "FAIL (" + gate_lists(D["v52b"]["gates"]) + T("; R6 FAIL, R7 PASS)", "; R6 FAIL, R7 PASS)"),
         T(f"Türkçe 13 rejimde %100; Python derin iç içe {f1(deep_py(D['v52b']['gates']))} (tohuma bağlı sayım kapısı kısa yolu)",
           f"Turkish 100% in 13 regimes; Python deep nesting {f1(deep_py(D['v52b']['gates']))} (seed-dependent count-gate shortcut)"), "v52b/REPORT.md"),
        ("V5.2b it-2 " + T("(kapı gözetimi)", "(gate supervision)"), "FAIL (" + gate_lists(D["it2"]["gates"]) + T("; R6 PASS sınırda, R7 PASS)", "; R6 borderline PASS, R7 PASS)"),
         T(f"kısa yol elendi ama Python derin {f1(deep_py(D['it2']['gates']))} < 90; kapı gerçek derin kapanışlarda yarı açık",
           f"shortcut removed but Python deep {f1(deep_py(D['it2']['gates']))} < 90; gate half-open at true deep closures"), "v52b/REPORT_it2.md"),
        ("P3b 161M + " + T("döngülü metin", "loop text"), D["p3b"]["verdict"] + T(" (B1–B6, 3 tohum)", " (B1–B6, 3 seeds)"),
         T(f"eğitim ≤ 8 yineleme → 63 yinelemede Py {f1(D['p3b']['means']['bridge']['python_it63'])} / TR {f1(D['p3b']['means']['bridge']['turkish_it63'])}; "
           f"programsız {f1(D['p3b']['means']['noprog']['python_it32'])}, işlemcisiz {f1(D['p3b']['means']['noproc']['python_it32'])} (it32 Py); BPB {f1(D['regL']['bpb_canon'], 4)}",
           f"train ≤ 8 iterations → at 63 iterations Py {f1(D['p3b']['means']['bridge']['python_it63'])} / TR {f1(D['p3b']['means']['bridge']['turkish_it63'])}; "
           f"no-program {f1(D['p3b']['means']['noprog']['python_it32'])}, no-processor {f1(D['p3b']['means']['noproc']['python_it32'])} (it32 Py); BPB {f1(D['regL']['bpb_canon'], 4)}"),
         "p3_program/REPORT_P3b.md"),
        ("P4 " + T("gözetim azaltma", "supervision reduction"), D["p4"]["gates"]["P4"]["status"] + "; G4-F0 " + D["p4"]["gates"]["G4-F0"]["status"],
         T(f"4.000 etiketli program (f=0,02) tam gözetime eşit: cevap {f1(D['p4']['curve']['002']['lab'][0])}, doğru zincir {f1(D['p4']['curve']['002']['lab'][1])}; "
           f"yalnız cevap {f1(D['p4']['curve']['000']['evst'][0])} = sabit taban; cevap sinyali kısa yol (zincir %0)",
           f"4,000 labelled programs (f=0.02) match full supervision: answer {f1(D['p4']['curve']['002']['lab'][0])}, correct chain {f1(D['p4']['curve']['002']['lab'][1])}; "
           f"answer-only {f1(D['p4']['curve']['000']['evst'][0])} = constant baseline; answer signal yields shortcuts (chain 0%)"),
         "p4_supervision/REPORT.md"),
    ]
    rows += [[a, b, c, d] for a, b, c, d in sc]
    B.append(("tbl", rows, T("Kararlar fazların ön kayıtlı kapılarıdır (research/v5_2/**/DESIGN*.md); sayılar o raporlardan.",
                             "Verdicts are each phase's pre-registered gates (research/v5_2/**/DESIGN*.md); numbers from those reports.")))
    # --- sınırlar
    B.append(("h1", T("7. Dürüst sınırlar", "7. Honest limitations")))
    B.append(("b", [
        T("Ara etiket gerekli ama az: 4.000 etiketli program tam gözetime eşit (P4); yalnız nihai cevaptan öğrenme yok (G4-F0 FAIL) — cevapla sözde etiket ve cevap gradyanı kısa yola çöküyor.",
          "Intermediate labels are needed but few: 4,000 labelled programs match full supervision (P4); no learning from final answers alone (G4-F0 FAIL) — answer-verified pseudo-labels and answer gradients collapse to shortcuts."),
        T("Python'da derin iç içe blok tohuma bağlı (V5.2b, it-2 FAIL); P3b köprüsüyle soru başına gecikme ~4,9× (394 → 1.921 ms; çekirdek döngüsü Python'da).",
          "Deep nested Python blocks are seed-dependent (V5.2b, it-2 FAIL); with the P3b bridge per-question latency is ~4.9× (394 → 1,921 ms; core loop in Python)."),
        T("Görev dilleri sentetik/parametrik; 161M'nin kendi doğal-dil yeteneği zayıf (NL_OOD ort. ≈ %30).", "Task languages are synthetic/parametric; the 161M model's own NL ability is weak (NL_OOD mean ≈ 30%)."),
        T("Çekirdek eğitimi başlatmaya hassas; ürün protokolü: bir kez eğit, 0..63 kapsamlı + uzun program sertifikasıyla doğrula, dondur.",
          "Core training is sensitive to initialization; production protocol: train once, certify on exhaustive 0..63 + long programs, freeze."),
        T("Bileşim (C4) ve öz-denetim çözülemedi; ilgili çizgiler kapatıldı.", "Composition (C4) and self-checking were not solved; those lines are closed."),
        T("Yapısal önseller açıkça belgelenir: 6-bit ikili yazmaç, ad kimliği vektörü, kanıt kapısı kuralı, rakam bölme, birim önseli (P7c).",
          "Structural priors are documented: 6-bit binary registers, name-identity vectors, the evidence-gate rule, digit splitting, unit prior (P7c)."),
        T("XPU eğitimi deterministik değil; kararlar 3 tohumla verilir. İki kuyruk aksaklığı (eşzamanlı GPU işi, yanlış bekleme yolu) loglarda kayıtlı.",
          "XPU training is non-deterministic; verdicts use 3 seeds. Two queue incidents (concurrent GPU job, wrong wait path) are recorded in the logs."),
    ]))
    # --- V6
    B.append(("h1", T("8. V6 / 500M — durum", "8. V6 / 500M — status")))
    B.append(("p", T(
        "V6 (500M) eğitimi BAŞLATILMADI ve kullanıcı onayı olmadan başlatılmayacak. Asgari koşullar (ajan belgesi §14): gerçek doğal-dil görevinde "
        "işlemci katkısı (P8b Ek 2 ile kanıtlanmaya en yakın), tekrarlanabilir yürütme (doğrula-ve-dondur protokolü), eski yeteneklerin korunması "
        "(donmuş gövdeyle evet; ortak eğitimde Türkçe tekrarla evet, Faz B), 65K akış (kesin motorla evet). Bileşim modülü V6 dışında kalmalı. Asıl darboğaz "
        "veri: 161M yalnız ~55M Türkçe token gördü; 500M için ~5–10B temizlenmiş token gerekir. Ayrıntılı plan: research/v5_2/V5.2_FINAL.md; bileşen kararları: research/v5_2/V6_ARCHITECTURE.md.",
        "V6 (500M) training has NOT been started and will not be without the user's approval. Minimum conditions (agent brief §14): processor "
        "contribution on a real natural-language task (closest to proven with P8b Ext. 2), reproducible execution (verify-and-freeze protocol), "
        "preservation of old abilities (yes with a frozen body; with Turkish replay also under joint training, Phase B), 65K streaming (yes with the exact engine). The "
        "composition module should stay out of V6. The real bottleneck is data: the 161M model saw only ~55M Turkish tokens; 500M needs "
        "~5–10B cleaned tokens. Detailed plan: research/v5_2/V5.2_FINAL.md; component decisions: research/v5_2/V6_ARCHITECTURE.md.")))
    # --- yeniden üretim
    B.append(("h1", T("9. Yeniden üretim", "9. Reproduction")))
    B.append(("code", [
        "E:\\code\\turkce_llm\\.venv\\Scripts\\python.exe -m unittest discover -s tests          # 121/121",
        "python research/v5_2/p8_integrated/train_p8b.py --seed 0 --symtab 2 --tag _st2          # Ext. 2, A770 ~50 min",
        "python research/v5_2/p8_integrated/eval_p8b.py --seed 0 --part nlvars --n 512 --tag _st2",
        "python research/v5_2/p8_integrated/summarize_p8b.py --tag _st2                          # gates from raw JSON",
        "python research/v5_2/demo/demo_cinar.py --model PN:p8b_bridge_st_s0 --soru \"...\"",
        "C:\\Python314\\python.exe docs/v5_2/build_v52_report.py                                  # this report",
    ]))
    B.append(("note", T("Canlı durum: research/v5_2/CURRENT_STATE.md · faz raporları: research/v5_2/**/REPORT*.md · ham sonuçlar: results/v5_2/**. "
                        "Ağırlıklar (E:\\cinar_cikti\\v5_2\\) bu sürümde GitHub'a yüklenmedi.",
                        "Live status: research/v5_2/CURRENT_STATE.md · phase reports: research/v5_2/**/REPORT*.md · raw results: results/v5_2/**. "
                        "Weights (E:\\cinar_cikti\\v5_2\\) are not uploaded to GitHub in this revision.")))
    return B


# ---------------------------------------------------------------- PDF
def styles():
    base = dict(fontName="DV", textColor=colors.HexColor(INK))
    return {
        "title": ParagraphStyle("title", fontName="DVB", fontSize=17, leading=21, spaceAfter=6, textColor=colors.HexColor(INK)),
        "sub": ParagraphStyle("sub", fontName="DVI", fontSize=8.5, leading=11, spaceAfter=10, textColor=colors.HexColor(INK2)),
        "h1": ParagraphStyle("h1", fontName="DVB", fontSize=12.5, leading=16, spaceBefore=10, spaceAfter=5, keepWithNext=1, textColor=colors.HexColor("#0b3d6b")),
        "p": ParagraphStyle("p", fontSize=9.2, leading=13, spaceAfter=5, **base),
        "b": ParagraphStyle("b", fontSize=9.2, leading=13, leftIndent=12, bulletIndent=2, spaceAfter=3, **base),
        "note": ParagraphStyle("note", fontName="DVI", fontSize=8, leading=11, spaceBefore=3, spaceAfter=6, textColor=colors.HexColor(INK2)),
        "cap": ParagraphStyle("cap", fontName="DVI", fontSize=7.5, leading=10, spaceAfter=8, textColor=colors.HexColor(INK2)),
        "cell": ParagraphStyle("cell", fontName="DV", fontSize=7.6, leading=9.6, textColor=colors.HexColor(INK)),
        "cellb": ParagraphStyle("cellb", fontName="DVB", fontSize=7.6, leading=9.6, textColor=colors.HexColor(INK)),
        "code": ParagraphStyle("code", fontName="DV", fontSize=7.2, leading=9.6, leftIndent=6, textColor=colors.HexColor("#0b3d6b")),
    }


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<b>", "\x01").replace("</b>", "\x02").replace("<", "&lt;").replace(">", "&gt;") \
        .replace("\x01", "<b>").replace("\x02", "</b>")


def build_pdf(B, out: Path, tr: bool):
    S = styles()
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=1.6 * cm,
                            title=B[0][1], author="ÇINAR research (ef777/cinar-lm)")
    W = A4[0] - 3.6 * cm
    story = []
    for blk in B:
        k = blk[0]
        if k in ("title", "sub", "h1", "p", "note"):
            story.append(Paragraph(esc(blk[1]), S[k]))
        elif k == "b":
            for it in blk[1]:
                story.append(Paragraph(esc(it), S["b"], bulletText="•"))
            story.append(Spacer(1, 3))
        elif k == "img":
            from PIL import Image as PI
            w_cm = blk[2]
            iw, ih = PI.open(blk[1]).size
            story.append(Image(str(blk[1]), width=w_cm * cm, height=w_cm * cm * ih / iw))
            story.append(Spacer(1, 4))
        elif k == "tbl":
            rows, cap = blk[1], blk[2]
            data = [[Paragraph(esc(str(c)), S["cellb" if i == 0 else "cell"]) for c in r] for i, r in enumerate(rows)]
            ncol = len(rows[0])
            first = 0.17 if ncol >= 8 else (0.26 if ncol > 4 else 0.22)
            cw = [W * first] + [W * (1 - first) / (ncol - 1)] * (ncol - 1)
            if ncol == 4 and len(rows) > 8:          # karne tablosu
                cw = [W * 0.18, W * 0.15, W * 0.40, W * 0.27]
            if ncol >= 8:                            # geniş tablo: küçük yazı
                data = [[Paragraph(esc(str(c)), ParagraphStyle("c8", parent=S["cellb" if i == 0 else "cell"], fontSize=7.0, leading=9))
                         for c in r] for i, r in enumerate(rows)]
            t = Table(data, colWidths=cw, repeatRows=1)
            t.setStyle(TableStyle([
                ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor("#0b3d6b")),
                ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor(RULE)),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f6f8fa")]),
                ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
            ]))
            story.append(KeepTogether([t, Paragraph(esc(cap), S["cap"])]))
        elif k == "code":
            for line in blk[1]:
                story.append(Paragraph(esc(line), S["code"]))
            story.append(Spacer(1, 6))

    def deco(canvas, doc_):
        canvas.saveState()
        canvas.setFont("DV", 7.5)
        canvas.setFillColor(colors.HexColor(INK2))
        canvas.drawString(1.8 * cm, 1.0 * cm, "ÇINAR V5.2 · github.com/ef777/cinar-lm (research/v5.2)")
        canvas.drawRightString(A4[0] - 1.8 * cm, 1.0 * cm, f"{'sayfa' if tr else 'page'} {doc_.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=deco, onLaterPages=deco)


def build_md(B, out: Path):
    L = []
    import re
    strip = lambda s: re.sub(r"</?b>", "**", s)  # noqa: E731
    for blk in B:
        k = blk[0]
        if k == "title":
            L += [f"# {blk[1]}", ""]
        elif k == "sub":
            L += [f"_{blk[1]}_", ""]
        elif k == "h1":
            L += [f"## {blk[1]}", ""]
        elif k == "p":
            L += [strip(blk[1]), ""]
        elif k == "note":
            L += [f"> {strip(blk[1])}", ""]
        elif k == "b":
            L += [f"* {strip(x)}" for x in blk[1]] + [""]
        elif k == "img":
            L += [f"![]({Path(blk[1]).relative_to(out.parent).as_posix()})", ""]
        elif k == "tbl":
            rows = blk[1]
            L.append("| " + " | ".join(str(c) for c in rows[0]) + " |")
            L.append("|" + "---|" * len(rows[0]))
            L += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows[1:]]
            L += ["", f"_{blk[2]}_", ""]
        elif k == "code":
            L += ["```"] + blk[1] + ["```", ""]
    out.write_text("\n".join(L), encoding="utf-8")


def main():
    D = load()
    for tr, pdf, md in ((True, "CINAR_V5.2_Rapor_TR.pdf", "RAPOR_V5.2_TR.md"), (False, "CINAR_V5.2_Report_EN.pdf", "REPORT_V5.2_EN.md")):
        B = content(D, tr)
        build_pdf(B, HERE / pdf, tr)
        build_md(B, HERE / md)
        print("yazıldı", pdf, md)
    print("Ek 2 tohum sayısı:", D["p8b"]["Ek2"]["n_seeds"])


if __name__ == "__main__":
    main()
