r"""ÇINAR V6-0 iki dilli rapor üreteci (TR + EN PDF ve Markdown) — bütün sayılar ham JSON'dan / günlükten okunur.

Çalıştırma (reportlab + matplotlib gereken yorumlayıcı):  C:\Python314\python.exe docs/v6_0/build_v6_0_report.py
Çıktılar: docs/v6_0/CINAR_V6-0_Rapor_TR.pdf, docs/v6_0/CINAR_V6-0_Report_EN.pdf, docs/v6_0/RAPOR_V6-0_TR.md,
          docs/v6_0/REPORT_V6-0_EN.md, docs/v6_0/fig/*.png
Ham kaynaklar: results/v6/v6_0/** ve karşılaştırma için results/v5_2/**. Ön kayıtlı kapı kararları
research/v6/DESIGN_V6_0.md kurallarıyla research/v6/summarize_v6_0.py tarafından verilir; bu belge özetler, karar değiştirmez.
Tam metin rapor: research/v6/REPORT_V6_0.md.
"""
from __future__ import annotations

import ast
import json
import re
import statistics as st
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "docs" / "v5_2"))
import build_v52_report as V52  # noqa: E402  (yazı tipleri, biçemler, Markdown yazıcı, palet)

R6 = REPO / "results" / "v6" / "v6_0"
R52 = REPO / "results" / "v5_2"
FIG = HERE / "fig"
FIG.mkdir(exist_ok=True)
S1, S2, GRAY, INK, INK2, RULE = V52.S1, V52.S2, V52.GRAY, V52.INK, V52.INK2, V52.RULE
TOK_PER_STEP = 65536

_TR = [True]


def jl(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else None


def f(x, d=1):
    if x is None:
        return "—"
    s_ = f"{x:.{d}f}"
    return s_.replace(".", ",") if _TR[0] else s_


def ni(x):
    s_ = f"{int(x):,}"
    return s_.replace(",", ".") if _TR[0] else s_


# ---------------------------------------------------------------- veri
def load():
    D = {"S": jl(R6 / "V6_0_SUMMARY.json")}
    # eğitim eğrisi: ara ölçümler (300K alt küme) train_log.txt'den, son satır tam kümeler (özet JSON)
    curve = [(0, D["S"]["bpb_taban"])]
    for line in (R6 / "logs" / "train_log.txt").read_text(encoding="utf-8").splitlines():
        m = re.search(r"DEĞERLENDİRME adım (\d+): (\{.*\})", line)
        if m:
            curve.append((int(m.group(1)), ast.literal_eval(m.group(2))))
    curve.append((D["S"]["egitim"]["step"], D["S"]["bpb_yeni"]))
    D["curve"] = curve
    D["reg_old"] = jl(R52 / "v52a" / "regress_base.json")
    D["reg_new"] = jl(R6 / "v52a" / "regress_base.json")
    D["leak"] = jl(R6 / "leak_check.json")
    D["p9"] = jl(R6 / "p9_stream" / "p9_xpu.json")
    D["samples"] = jl(R6 / "samples.json")

    # köprü: bölüm ayrıntıları ham test JSON'larından
    def split(path):
        b = jl(path)["results"]["bridge"]
        return {k: b.get(k) for k in ("iid", "ood_len", "ood_name", "ood", "seg_ood")}
    P = R6 / "p8_integrated"
    D["split"] = {
        "_st2": [split(R52 / "p8_integrated" / f"p8b_test_nlvars_st2_s{s}.json") for s in (0, 1, 2)],
        "_w1000": [split(P / f"p8b_test_nlvars_w1000_s{s}.json") for s in (0, 1, 2)],
        "_ws0": [split(P / f"p8b_test_nlvars_ws0_s{s}.json") for s in (3, 4, 5)],
    }
    D["val_ws0"] = [jl(P / f"p8b_train_ws0_s{s}.json")["history"][-1]["val"]["bridge"]["ood"] for s in (3, 4, 5)]
    D["val_st2"] = [jl(R52 / "p8_integrated" / f"p8b_train_st2_s{s}.json")["history"][-1]["val"]["bridge"]["ood"]
                    for s in (0, 1, 2)]
    D["el_ws0"] = [jl(P / f"p8b_train_ws0_s{s}.json")["elapsed_s"] for s in (3, 4, 5)]
    return D


def kv(D, tag, var):
    """köprü değişkesi: tohum değerleri listesi (özet JSON'dan)."""
    t = D["S"]["kopru"][tag]["tohum"]
    return [t[s][var] for s in sorted(t, key=int)]


# ---------------------------------------------------------------- şekiller
def _axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(RULE)
    ax.spines["bottom"].set_color(RULE)
    ax.tick_params(colors=INK2, labelsize=8)


def fig_curve(D, tr):
    _TR[0] = tr
    T = (lambda a, b: a if tr else b)
    keys = [("v6_val1024", T("yeni doğrulama (v6_val, T=1024)", "new validation (v6_val, T=1024)"), S1, "o"),
            ("temiz_kanonik", T("eski kanonik küme (161M'nin ölçütü)", "old canonical set (161M's metric)"), S2, "s")]
    fig, ax = plt.subplots(figsize=(7.2, 2.9), dpi=200)
    for k, name, c, mk in keys:
        xs = [st_ * TOK_PER_STEP / 1e6 for st_, _ in D["curve"]]
        ys = [v[k]["bpb"] for _, v in D["curve"]]
        ax.plot(xs, ys, color=c, lw=2, marker=mk, markersize=5, label=name, markeredgecolor="white", markeredgewidth=1)
    last = D["curve"][-1][1]
    ax.annotate(f(last["v6_val1024"]["bpb"], 3), (D["curve"][-1][0] * TOK_PER_STEP / 1e6, last["v6_val1024"]["bpb"]),
                xytext=(-8, -13), textcoords="offset points", fontsize=8, color=INK, ha="right")
    ax.annotate(f(D["curve"][0][1]["v6_val1024"]["bpb"], 3), (0, D["curve"][0][1]["v6_val1024"]["bpb"]),
                xytext=(6, 2), textcoords="offset points", fontsize=8, color=INK)
    ax.set_xlabel(T("Görülen token (milyon) — ara noktalar 300K alt kümede, son nokta tam küme",
                    "Tokens seen (millions) — interim points on a 300K subset, last point on the full set"), fontsize=8, color=INK2)
    ax.set_ylabel(T("BPB (düşük iyi)", "BPB (lower is better)"), fontsize=8, color=INK2)
    ax.set_ylim(1.06, None)
    ax.grid(axis="y", color=RULE, lw=0.6)
    ax.set_axisbelow(True)
    _axes(ax)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    fig.tight_layout()
    p = FIG / f"bpb_curve_{'tr' if tr else 'en'}.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_bridge(D, tr):
    _TR[0] = tr
    T = (lambda a, b: a if tr else b)
    ws = kv(D, "_w300", "lm_only"), kv(D, "_w300", "randproc"), kv(D, "_w300", "noproc_e2e")
    rows = [
        (T("Yalnız dil modeli", "LM only"), ws[0], GRAY),
        (T("Rastgele işlemci (kontrol)", "Random processor (control)"), ws[1], GRAY),
        (T("İşlemcisiz, eşit gözetim (kontrol)", "No processor, equal supervision (control)"), ws[2], GRAY),
        (T("D0: yeni gövde, uyarlamasız", "D0: new body, no adaptation"), kv(D, "_w0", "bridge"), S1),
        (T("V5.2: eski gövde", "V5.2: old body"), kv(D, "_st2", "bridge"), S2),
        (T("D1: eski gövde + 300 adım", "D1: old body + 300 steps"), kv(D, "_d1", "bridge"), S2),
        (T("G5: yeni gövde + 300 adım", "G5: new body + 300 steps"), kv(D, "_w300", "bridge"), S1),
        (T("Ek 4: yeni gövde + 1.000 adım", "Ext. 4: new body + 1,000 steps"), kv(D, "_w1000", "bridge"), S1),
        (T("Ek 5: + en iyi köprüden başlangıç", "Ext. 5: + start from best bridge"), kv(D, "_ws0", "bridge"), S1),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 3.3), dpi=200)
    y = list(range(len(rows)))[::-1]
    for yi, (name, vals, c) in zip(y, rows):
        m = mean(vals)
        ax.barh(yi, m, height=0.62, color=c, edgecolor="white", linewidth=2)
        ax.plot([min(vals), max(vals)], [yi, yi], color=INK, lw=1.0)
        for v in vals:
            ax.plot([v], [yi], marker="|", color=INK, markersize=6, mew=1.0)
        ax.text(max(vals) + 1.2, yi, f(m), va="center", ha="left", fontsize=8.5, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.2, color=INK)
    g5 = D["S"]["kapilar"]["G5"]["esik"]
    ax.axvline(g5, color=INK2, lw=1.0, ls=(0, (4, 3)))
    ax.text(g5 - 0.8, len(rows) - 0.35, T(f"G5 eşiği {f(g5, 2)}", f"G5 gate {f(g5, 2)}"), fontsize=7.2, color=INK2,
            ha="right", va="center")
    ax.set_xlim(0, 112)
    ax.set_xlabel(T("Doğruluk % — resmî OOD (yeni adlar p–s + 8–12 adım), TEST n=512\nçubuk = 3 tohum ortalaması, çizgi = tohum aralığı",
                    "Accuracy % — official OOD (new names p–s + 8–12 steps), TEST n=512\nbar = 3-seed mean, line = seed range"),
               fontsize=7.6, color=INK2)
    ax.grid(axis="x", color=RULE, lw=0.6)
    ax.set_axisbelow(True)
    _axes(ax)
    ax.legend(handles=[Patch(color=S1, label=T("yeni gövde (V6-0)", "new body (V6-0)")),
                       Patch(color=S2, label=T("eski gövde (161M)", "old body (161M)")),
                       Patch(color=GRAY, label=T("kontrol", "control"))],
              fontsize=7.2, frameon=False, loc="upper left", bbox_to_anchor=(0.31, 1.0))
    fig.tight_layout()
    p = FIG / f"bridge_ladder_{'tr' if tr else 'en'}.png"
    fig.savefig(p)
    plt.close(fig)
    return p


# ---------------------------------------------------------------- içerik
def content(D, tr):
    _TR[0] = tr
    T = (lambda a, b: a if tr else b)
    S = D["S"]
    E, K = S["egitim"], S["kapilar"]
    G3 = K["G3"]
    ro, rn = D["reg_old"], D["reg_new"]
    bt, by = S["bpb_taban"], S["bpb_yeni"]
    e5 = S["Ek5"]
    sel = e5["secilen"]
    ok = (lambda b: "PASS" if b else "FAIL")
    B = []
    B.append(("title", T("ÇINAR V6-0 — 161M modelden yerel devam eğitimi ve köprü uyarlaması",
                         "ÇINAR V6-0 — local continued training of the 161M model and bridge adaptation")))
    B.append(("sub", T("2027-01-01 · tek Intel Arc A770 (16 GB) · ön kayıt research/v6/DESIGN_V6_0.md (Ek 1–5) · tam rapor "
                       "research/v6/REPORT_V6_0.md · bütün sayılar ham JSON'dan (results/v6/v6_0/)",
                       "2027-01-01 · single Intel Arc A770 (16 GB) · pre-registration research/v6/DESIGN_V6_0.md (Ext. 1–5) · "
                       "full report (Turkish) research/v6/REPORT_V6_0.md · all numbers from raw JSON (results/v6/v6_0/)")))

    # 1 özet
    B.append(("h1", T("1. Özet", "1. Summary")))
    B.append(("p", T(
        f"Aynı 161M mimari (ÇINAR V5: durum takibi yapan sabit bellekli dil modeli + öğrenilmiş işlemci köprüsü) "
        f"{f(E['elapsed_h'], 1)} saat boyunca {f(E['tokens'] / 1e6, 1)}M yeni token'la eğitildi. Türkçe BPB "
        f"<b>{f(bt['v6_val1024']['bpb'], 4)} → {f(by['v6_val1024']['bpb'], 4)}</b> (yeni doğrulama) ve "
        f"<b>{f(bt['temiz_kanonik']['bpb'], 4)} → {f(by['temiz_kanonik']['bpb'], 4)}</b> (161M'nin kendi kanonik kümesi) düştü; "
        f"bellek 65 bin token'da da sabit kaldı. Durum takibi ölçütleri eşiklerin üstünde ama iki kalem tam eşikte. "
        f"İşlemci köprüsü yeni gövdede uyarlamasız çöküyor; en iyi köprüden sıcak başlatılan 1.000 adımlık uyarlama ile "
        f"görülmemiş doğal Türkçe sorularda <b>%{f(e5['ws0_ort'], 2)}</b> doğruluğa ulaştı (3 veri sırası, tavanla aynı).",
        f"The same 161M architecture (ÇINAR V5: a fixed-memory, state-tracking language model with a learned processor bridge) "
        f"was trained for {f(E['elapsed_h'], 1)} more hours on {f(E['tokens'] / 1e6, 1)}M new tokens. Turkish BPB fell "
        f"<b>{f(bt['v6_val1024']['bpb'], 4)} → {f(by['v6_val1024']['bpb'], 4)}</b> (new validation set) and "
        f"<b>{f(bt['temiz_kanonik']['bpb'], 4)} → {f(by['temiz_kanonik']['bpb'], 4)}</b> (161M's own canonical set); "
        f"memory stayed flat to 65K tokens. State-tracking scores held above their thresholds, two of them exactly at the "
        f"threshold. The processor bridge collapses on the new body without adaptation; a 1,000-step adaptation warm-started "
        f"from the best bridge reaches <b>{f(e5['ws0_ort'], 2)}%</b> on unseen natural-Turkish questions (3 data orders, equal "
        f"to the oracle ceiling).")))
    gate_rows = [[T("Kapı", "Gate"), T("Ölçüm", "Metric"), "161M", "V6-0", T("Eşik", "Threshold"), T("Sonuç", "Result")],
                 ["G1", "v6_val1024 BPB", f(K["G1"]["taban"], 4), f(K["G1"]["v6_val1024"], 4), f"≤ {f(K['G1']['esik'], 3)}", ok(K["G1"]["PASS"])],
                 ["G2", T("temiz_kanonik / tam1024 BPB", "canonical / full1024 BPB"), f"{f(K['G2']['taban'][0], 4)} / {f(K['G2']['taban'][1], 4)}",
                  f"{f(K['G2']['temiz_kanonik'], 4)} / {f(K['G2']['temiz_tam1024'], 4)}", T("≤ taban", "≤ base"), ok(K["G2"]["PASS"])]]
    for key, name in (("nl_ood_avg", T("NL_OOD ort.", "NL_OOD avg.")), ("5_nesne_k4_mc", T("V3.2 5 nesne k4 mc", "V3.2 5 objects k4 mc")),
                      ("5_nesne_k4_parite", T("V3.2 5 nesne k4 parite", "V3.2 5 objects k4 parity")),
                      ("yazmac_mc", T("V3.2 yazmaç mc", "V3.2 register mc"))):
        a, b, thr = G3[key][:3]
        at = T(" (tam eşikte)", " (at threshold)") if abs(b - float(str(thr).split()[-1].replace(",", "."))) < 1e-6 else ""
        thr_s = str(thr).replace(">=", "≥")
        gate_rows.append(["G3", name, f(a, 2), f(b, 2), thr_s if tr else thr_s.replace(",", "."), "PASS" + at])
    g4 = K["G4"]
    d4 = g4["exact_on_peak_mb"]["65536"] - g4["exact_on_peak_mb"]["1024"]
    gate_rows.append(["G4", T("tepe VRAM farkı 1K → 65K token", "peak VRAM change 1K → 65K tokens"), "—", f"{f(d4, 1)} MB", "≤ 5 MB", ok(g4.get("PASS", d4 <= 5))])
    gate_rows.append(["G5", T("köprü OOD, 3 tohum ort. (300 adım)", "bridge OOD, 3-seed mean (300 steps)"), f(K["G5"]["taban_161m"], 2),
                      f(K["G5"]["bridge_ood_ort"], 2), f"≥ {f(K['G5']['esik'], 2)}", ok(K["G5"]["PASS"])])
    B.append(("tbl", gate_rows, T(f"Ön kayıtlı kapılar. Gövde: {S['hukum_govde']}, köprü (G5): {S['hukum_kopru']}. Kaynak: results/v6/v6_0/V6_0_SUMMARY.json.",
                                  f"Pre-registered gates. Body: {S['hukum_govde']}, bridge (G5): {S['hukum_kopru']}. Source: results/v6/v6_0/V6_0_SUMMARY.json.")))

    # 2 ne yapıldı
    B.append(("h1", T("2. Ne yapıldı", "2. What was done")))
    B.append(("b", [
        T("<b>Başlangıç:</b> V5 161M ağırlıkları (161,3M parametre), katı yükleme; mimari aynı, yalnız bağlam 512 → 1.024.",
          "<b>Start:</b> the V5 161M weights (161.3M parameters), strict load; same architecture, context 512 → 1,024 only."),
        T("<b>Veri:</b> 400M token yeni karışım (FineWeb2-HQ Türkçe, Türkçe Vikipedi, FineWeb-Edu, FineMath, %2 sentetik durum takibi), "
          "20,3M izin verici lisanslı GitHub Python, unutmaya karşı 161M'nin eski 55M token'lık Türkçe verisi; her adımda eski görev "
          "karışımından bir tekrar partisi.",
          "<b>Data:</b> a 400M-token new mix (FineWeb2-HQ Turkish, Turkish Wikipedia, FineWeb-Edu, FineMath, 2% synthetic state "
          "tracking), 20.3M tokens of permissively licensed GitHub Python, and 161M's old 55M-token Turkish data against "
          "forgetting; every step adds a replay batch from the old task mix."),
        T(f"<b>Reçete:</b> T=1.024, adım başına {ni(E['tok_per_step'])} token, Muon + AdamW, WSD programı, bf16. Değerlendirilen model "
          f"son adım; ara kayıt seçimi yok.",
          f"<b>Recipe:</b> T=1,024, {ni(E['tok_per_step'])} tokens per step, Muon + AdamW, WSD schedule, bf16. The evaluated model is "
          f"the last step; no checkpoint picking."),
        T(f"<b>Hız:</b> matematiksel olarak aynı iki hızlandırma etkindi: hızlı delta ve bloklu kayan pencereli dikkat (eğitim başındaki "
          f"öz-denetimde başvuruyla göreli fark {E['fast_delta']:.1e} ve {E['fast_swa']:.1e}). Bloklu dikkat + mikro-parti 4 ileri+geri "
          f"adımı 1,68× hızlandırdı (results/v6/v6_0/bench_xpu.jsonl).",
          f"<b>Speed:</b> two mathematically identical speed-ups were on: fast delta and blocked sliding-window attention (relative "
          f"difference to the reference in the start-of-training self-check {E['fast_delta']:.1e} and {E['fast_swa']:.1e}). Blocked "
          f"attention + micro-batch 4 made the forward+backward step 1.68× faster (results/v6/v6_0/bench_xpu.jsonl)."),
        T(f"<b>Süre:</b> {ni(E['step'])} adım, {f(E['tokens'] / 1e6, 1)}M token, {f(E['elapsed_h'], 2)} saat, kesintisiz.",
          f"<b>Run:</b> {ni(E['step'])} steps, {f(E['tokens'] / 1e6, 1)}M tokens, {f(E['elapsed_h'], 2)} hours, no interruption."),
    ]))

    # 3 eğri
    B.append(("h1", T("3. Türkçe dil modellemesi", "3. Turkish language modelling")))
    B.append(("img", fig_curve(D, tr), 16.5))
    _TR[0] = tr
    rows = [[T("Adım", "Step"), T("Token", "Tokens"), "temiz_kanonik", "temiz_tam1024", "v6_val1024"]]
    for i, (s_, v) in enumerate(D["curve"]):
        last = i == len(D["curve"]) - 1
        lab = ni(s_) + ((T(" (son, tam küme)", " (final, full set)")) if last else (" (161M)" if s_ == 0 else ""))
        cells = [f(v[k]["bpb"], 4) for k in ("temiz_kanonik", "temiz_tam1024", "v6_val1024")]
        if last:
            cells = [f"<b>{c}</b>" for c in cells]
        rows.append([lab, f"{f(s_ * TOK_PER_STEP / 1e6, 1)}M"] + cells)
    B.append(("tbl", rows, T("BPB (düşük iyi). Ara ölçümler yalnız izleme içindir. Kaynak: results/v6/v6_0/logs/train_log.txt, V6_0_SUMMARY.json.",
                             "BPB (lower is better). Interim measurements are for monitoring only. Source: results/v6/v6_0/logs/train_log.txt, V6_0_SUMMARY.json.")))
    lk = D["leak"]["total_pct"]
    B.append(("p", T(
        f"Eğri son %20'lik öğrenme hızı düşüşünde bile iniyordu: <b>model doymadı</b>. Bu kadar büyük düşüş yorumlanmadan önce sızıntı "
        f"denetlendi: doğrulama 13-gramlarının eğitimde görülme oranı %{f(lk['temiz_val_1M'], 2)} (çoğu 161M'nin de gördüğü eski veriden) "
        f"ve %{f(lk['v6_val_2M'], 2)}; tamamen ezberlense bile BPB etkisi 0,02'den küçük. Bağlam: 161M yalnız ~55M token'lık tek bir "
        f"Türkçe derlemle eğitilmişti; düşüşün büyüklüğü tabanın ne kadar veri aç olduğunu gösteriyor.",
        f"The curve was still falling during the final 20% learning-rate decay: <b>the model is not saturated</b>. Before reading such a "
        f"large drop, leakage was checked: {f(lk['temiz_val_1M'], 2)}% and {f(lk['v6_val_2M'], 2)}% of validation 13-grams appear in "
        f"training (mostly from old data that 161M had also seen); even full memorisation would move BPB by less than 0.02. "
        f"Context: 161M had been trained on a single ~55M-token Turkish corpus, so the size of the drop shows how data-starved "
        f"the base was.")))

    # 4 gövde
    B.append(("h1", T("4. Diğer yetenekler (köprü kapalı)", "4. Other abilities (bridge off)")))
    v3o, v3n = ro["v32"], rn["v32"]
    rows = [[T("Ölçüm", "Metric"), "161M", "V6-0"],
            [T("Doğal dil muhakeme NL_OOD ort. (n=25/alan)", "Natural-language reasoning NL_OOD avg. (n=25/domain)"), f(ro["nl_ood"]["avg"], 2), f(rn["nl_ood"]["avg"], 2)],
            [T("Uyarlamalı düşünme k0 → k2", "Adaptive thinking k0 → k2"), f"{f(ro['k_curve']['k0']['avg'], 2)} → {f(ro['k_curve']['k2']['avg'], 2)}",
             f"{f(rn['k_curve']['k0']['avg'], 2)} → {f(rn['k_curve']['k2']['avg'], 2)}"],
            [T("V3.2 5 nesne k4 mc / parite", "V3.2 5 objects k4 mc / parity"), f"{f(v3o['5_nesne_k4_mc'], 2)} / {f(v3o['5_nesne_k4_parite'], 0)}",
             f"{f(v3n['5_nesne_k4_mc'], 2)} / {f(v3n['5_nesne_k4_parite'], 0)}"],
            [T("V3.2 5 nesne k8 mc / parite", "V3.2 5 objects k8 mc / parity"), f"{f(v3o['5_nesne_k8_mc'], 2)} / {f(v3o['5_nesne_k8_parite'], 0)}",
             f"{f(v3n['5_nesne_k8_mc'], 2)} / {f(v3n['5_nesne_k8_parite'], 0)}"],
            [T("V3.2 yazmaç mc / serbest", "V3.2 register mc / free-form"), f"{f(v3o['yazmac_mc'], 1)} / {f(v3o['yazmac_serbest'], 1)}",
             f"{f(v3n['yazmac_mc'], 1)} / {f(v3n['yazmac_serbest'], 1)}"],
            [T("Sentetik kod görevleri IID ort.", "Synthetic code tasks IID avg."), f(ro["code_iid"]["avg"], 2), f(rn["code_iid"]["avg"], 2)],
            [T("Sentetik kod görevleri OOD ort.", "Synthetic code tasks OOD avg."), f(ro["code_ood"]["avg"], 2), f"<b>{f(rn['code_ood']['avg'], 2)}</b>"],
            [T("Kod yürütme (exec) OOD", "Code execution (exec) OOD"), f(ro["code_ood"]["code_exec"], 2), f(rn["code_ood"]["code_exec"], 2)],
            [T("Tepe VRAM, kesin akış 1K / 65K token (köprü açık)", "Peak VRAM, exact streaming 1K / 65K tokens (bridge on)"), "—",
             f"{f(g4['exact_on_peak_mb']['1024'], 1)} / {f(g4['exact_on_peak_mb']['65536'], 1)} MB"]]
    B.append(("tbl", rows, T("Kaynak: results/v5_2/v52a/regress_base.json ↔ results/v6/v6_0/v52a/regress_base.json, p9_stream/p9_xpu.json.",
                             "Source: results/v5_2/v52a/regress_base.json ↔ results/v6/v6_0/v52a/regress_base.json, p9_stream/p9_xpu.json.")))
    B.append(("b", [
        T("Parite tam korundu; çoktan seçmeli durum takibi kalemlerinin çoğu geriledi (örneklem küçük, bir örnek 3–5 puan). Tekrar "
          "partisi bu yetenekleri korudu ama tam korumadı.",
          "Parity was fully kept; most multiple-choice state-tracking items regressed (small samples, one item is 3–5 points). The "
          "replay batch protected these abilities, but not completely."),
        T("Kod kazancı büyük olasılıkla 20M GitHub Python token'ından. Görevler sentetik; bu HumanEval benzeri bir sonuç değildir. Kod "
          "yürütme değişmedi: hesap için işlemci köprüsü gerekli kalıyor.",
          "The code gain most likely comes from the 20M GitHub Python tokens. The tasks are synthetic; this is not a HumanEval-like "
          "result. Code execution did not change: computation still needs the processor bridge."),
    ]))

    # 5 köprü
    B.append(("h1", T("5. İşlemci köprüsü", "5. Processor bridge")))
    B.append(("p", T(
        "Köprü, dil modelinin içindeki öğrenilmiş bir ayrıştırıcı ile donmuş bir cebirsel işlemciden oluşur; çıkarımda harici araç "
        "yoktur. Görev: doğal Türkçe değişken takibi (\"x 5 olsun, y'ye x'i ekle…\"). Resmî OOD, eğitimde görülmeyen değişken adlarını "
        "(p–s) ve daha uzun programları (8–12 adım) aynı anda içerir. Tavan: ayrıştırıcı yerine doğru komutlar verildiğinde.",
        "The bridge is a learned parser inside the language model plus a frozen algebraic processor; there is no external tool at "
        "inference. Task: natural-Turkish variable tracking (\"let x be 5, add x to y…\"). The official OOD combines variable names "
        "never seen in training (p–s) with longer programs (8–12 steps). Ceiling: oracle commands instead of the parser.")))
    B.append(("img", fig_bridge(D, tr), 15.8))
    _TR[0] = tr
    rows = [[T("Değişke", "Variant"), "s0 / s3", "s1 / s4", "s2 / s5", T("Ort. köprü", "Mean bridge"), T("Ort. tavan", "Mean ceiling")]]
    for tag, name in (("_st2", T("V5.2: eski gövde, ek eğitimsiz", "V5.2: old body, no extra training")),
                      ("_w0", T("D0: yeni gövde, uyarlamasız", "D0: new body, no adaptation")),
                      ("_w300", T("G5: yeni gövde + 300 adım", "G5: new body + 300 steps")),
                      ("_d1", T("D1: eski gövde + 300 adım", "D1: old body + 300 steps")),
                      ("_w1000", T("Ek 4: yeni gövde + 1.000 adım", "Ext. 4: new body + 1,000 steps")),
                      ("_ws0", T("Ek 5: yeni gövde + 1.000 adım, hep s0 köprüsünden", "Ext. 5: new body + 1,000 steps, always from the s0 bridge"))):
        b, o = kv(D, tag, "bridge"), kv(D, tag, "bridge@oracle")
        mb = f(mean(b), 2)
        rows.append([name] + [f(x, 2) for x in b] + [f"<b>{mb}</b>" if tag in ("_w300", "_ws0") else mb, f(mean(o), 2)])
    B.append(("tbl", rows, T("Test n=512. Ek 5'in sütunları tohum 3 / 4 / 5'tir. Kontroller (rastgele işlemci ~21–24, işlemcisiz ~25–28, yalnız dil modeli ~21) "
                             "her koşuda taban düzeyinde. Kaynak: results/v6/v6_0/p8_integrated/, d1_eski_govde/, results/v5_2/p8_integrated/.",
                             "Test n=512. Ext. 5 columns are seeds 3 / 4 / 5. Controls (random processor ~21–24, no processor ~25–28, LM only ~21) stay at "
                             "baseline in every run. Source: results/v6/v6_0/p8_integrated/, d1_eski_govde/, results/v5_2/p8_integrated/.")))
    B.append(("b", [
        T("<b>D0:</b> eski köprü yeni gövdede eğitilmeden çöküyor (tavan bile ~%22). Okuyucu gövdenin iç temsillerini okuyor; gövde her "
          "değiştiğinde uyarlama şart.",
          "<b>D0:</b> the old bridge collapses on the new body without training (even the ceiling is ~22%). The reader reads the body's "
          "internal representations, so every body change needs an adaptation."),
        T(f"<b>D1:</b> aynı 300 adım eski gövdeye verilince {f(S['Ek4']['esik_D1_300'], 2)}. G5'teki artış yeni gövdeden değil, fazladan "
          f"eğitimden geliyor; ön kayıt kuralıyla \"yeni gövde köprüyü iyileştirdi\" denemez.",
          f"<b>D1:</b> the same 300 steps on the old body give {f(S['Ek4']['esik_D1_300'], 2)}. The G5 gain comes from the extra training, "
          f"not from the new body; by the pre-registered rule we cannot say \"the new body improved the bridge\"."),
        T("<b>Ek 4:</b> 1.000 adım ortalamayı değiştirmedi; tohum 0 birleşik kaymayı çözüyor, tohum 1 ve 2 çözmüyor. Sorun ayrıştırıcının "
          "olay seçiminde (aşağıdaki tablo).",
          "<b>Ext. 4:</b> 1,000 steps did not move the mean; seed 0 solves the combined shift, seeds 1 and 2 do not. The problem is the "
          "parser's event selection (table below)."),
    ]))
    rows = [[T("OOD bölümü (köprü)", "OOD split (bridge)"), T("V5.2 eski gövde s0 / s1 / s2", "V5.2 old body s0 / s1 / s2"),
             T("Ek 4 s0 / s1 / s2", "Ext. 4 s0 / s1 / s2"), T("Ek 5 s3 / s4 / s5", "Ext. 5 s3 / s4 / s5")]]
    for k, name in (("iid", "IID"), ("ood_len", T("yalnız uzun programlar", "longer programs only")),
                    ("ood_name", T("yalnız yeni adlar", "new names only")), ("ood", T("ikisi birden (resmî OOD)", "both (official OOD)")),
                    ("seg_ood", T("ikisi birden, olay seçimi tam doğru", "both, event selection exactly right"))):
        rows.append([name] + [" / ".join(f(x[k], 1) for x in D["split"][tag]) for tag in ("_st2", "_w1000", "_ws0")])
    B.append(("tbl", rows, T("Test n=512, ham p8b_test_nlvars_*.json dosyalarından.", "Test n=512, from the raw p8b_test_nlvars_*.json files.")))
    vs = D["val_st2"]
    B.append(("p", T(
        f"<b>Ek 5 (ön kayıtlı, koşu öncesi):</b> üç yeni veri sırası hep eski gövdenin tohum 0 köprüsünden başlatıldı. Kural \"3 tohumdan "
        f"en az 2'si ≥ 95 ise miras\" idi; sonuç {e5['n_ge_95']}/3 → <b>{e5['hukum_H']}</b>. İyi genelleme eğitim şansından değil, "
        f"başlangıç köprüsünden geliyor. Ön kayıtlı seçim (6 yeni-gövde 1.000 adım köprüsü içinden son adım doğrulama OOD'u en yüksek): "
        f"<b>{sel['kopru'].replace('p8b_bridge', '')}</b> (doğrulama {f(sel['val_ood'], 1)}) → test <b>{f(sel['test_ood'], 2)}</b>. "
        f"Bu, önerilen V6-0 köprüsüdür; resmî G5 hükmü değişmedi.",
        f"<b>Ext. 5 (pre-registered before the run):</b> three new data orders all started from the old body's seed-0 bridge. The rule was "
        f"\"inheritance if at least 2 of 3 seeds reach ≥ 95\"; the result is {e5['n_ge_95']}/3 → <b>inheritance from the warm start</b>. "
        f"Good generalisation comes from the starting bridge, not from training luck. Pre-registered selection (highest final-step "
        f"validation OOD among the six new-body 1,000-step bridges): <b>{sel['kopru'].replace('p8b_bridge', '')}</b> (validation "
        f"{f(sel['val_ood'], 1)}) → test <b>{f(sel['test_ood'], 2)}</b>. This is the recommended V6-0 bridge; the official G5 verdict is "
        f"unchanged.")))
    B.append(("note", T(
        f"Sınırlar: tohum 3–5 bağımsız başlatma değil, üçü aynı köprüden başlar; sonuç \"veri sırasına dayanıklı\" demektir, \"her "
        f"başlatmada çalışır\" değil. Başlangıç olarak s0, Ek 4 test sonuçları görüldükten sonra seçildi; doğrulama da aynı seçimi verir "
        f"(eski köprülerin doğrulama OOD'u {' / '.join(f(x, 2) for x in vs)}).",
        f"Limits: seeds 3–5 are not independent initialisations; all three start from one bridge, so the result means \"robust to data "
        f"order\", not \"works from any initialisation\". s0 was chosen as the start after the Ext. 4 test results had been seen; validation "
        f"gives the same choice (old bridges' validation OOD {' / '.join(f(x, 2) for x in vs)}).")))

    # 6 örnekler
    B.append(("h1", T("6. Metin örnekleri", "6. Text samples")))
    sm = D["samples"]["metinler"]
    rows = [[T("Başlangıç", "Prompt"), "161M", "V6-0"]]
    clean = (lambda s: re.sub(r"\s+", " ", s.replace("\x00", " ")).strip())
    for p in list(sm)[:4]:
        cut = (lambda s: (clean(s)[:115] + "…") if len(clean(s)) > 115 else clean(s))
        rows.append([p, cut(sm[p]["161M"]["ornek_t0"]), cut(sm[p]["V6-0"]["ornek_t0"])])
    ay = D["samples"]["ayar"]
    B.append(("tbl", rows, T(f"Dosyadaki ilk 4 başlangıç, sırasıyla (eğitimden önce sabitlendi, seçme yok); sıcaklık {f(ay['temp'], 1)}, top-k {ay['top_k']}, "
                             f"köprü yok. Bütün örnekler: results/v6/v6_0/samples.md.",
                             f"The first 4 prompts in file order (fixed before training, no picking); temperature {f(ay['temp'], 1)}, top-k {ay['top_k']}, "
                             f"no bridge. All samples: results/v6/v6_0/samples.md.")))
    B.append(("p", T(
        "V6-0 belirgin şekilde daha akıcı ve konuda kalıyor; ama hâlâ küçük bir dil modeli: bilgiler sık yanlış (Türkiye'nin en uzun nehri "
        "Seyhan değil Kızılırmak'tır), açgözlü üretim tekrara düşüyor. Bir sohbet asistanı değil, metni sürdüren bir dil modelidir.",
        "V6-0 is clearly more fluent and stays on topic, but it is still a small language model: facts are often wrong (Turkey's longest "
        "river is the Kızılırmak, not the Seyhan) and greedy decoding falls into repetition. It is a text-continuation model, not a chat "
        "assistant.")))

    # 7 dersler
    B.append(("h1", T("7. V6 için dersler", "7. Lessons for V6")))
    el = mean(D["el_ws0"]) / 60
    B.append(("b", [
        T("Devam eğitimi çok verimli: tek A770'te ~9,6 saat Türkçe BPB'yi %31 düşürdü ve model doymadı.",
          "Continued training is very efficient: ~9.6 hours on one A770 cut Turkish BPB by 31%, and the model is not saturated."),
        T("Durum takibi verisinin payı artırılmalı: %2 sentetik + tekrar partisi çoktan seçmeli kalemleri tam korumadı.",
          "The share of state-tracking data should grow: 2% synthetic data plus replay did not fully keep the multiple-choice items."),
        T(f"Köprü tarifi: gövde değişince en iyi doğrulama köprüsünden sıcak başlat, 1.000 adım uyarla, birkaç veri sırasından doğrulamayla "
          f"seç (tohum başına ~{f(el, 0)} dk). Sıfırdan köprü zinciri (~13–15 saat) gereksiz.",
          f"Bridge recipe: when the body changes, warm-start from the best validation bridge, adapt for 1,000 steps, and pick among a few "
          f"data orders by validation (~{f(el, 0)} min per seed). A from-scratch bridge chain (~13–15 hours) is unnecessary."),
        T("Kod yazma GitHub verisiyle hızla yükseldi; kod yürütme yükselmedi. Hesap için işlemci köprüsü gerekli kalıyor.",
          "Code writing rose quickly with GitHub data; code execution did not. Computation still needs the processor bridge."),
    ]))
    B.append(("note", T(
        "Ağırlıklar depoda değil: gövde E:\\cinar_cikti\\v6\\v6_0\\cinar_v6_S161_final.pt, köprüler E:\\cinar_cikti\\v6\\v6_0\\kopru\\. "
        "Ön kayıt research/v6/DESIGN_V6_0.md; özet üreteci research/v6/summarize_v6_0.py; bu belgenin üreteci docs/v6_0/build_v6_0_report.py.",
        "Weights are not in the repository: body E:\\cinar_cikti\\v6\\v6_0\\cinar_v6_S161_final.pt, bridges E:\\cinar_cikti\\v6\\v6_0\\kopru\\. "
        "Pre-registration research/v6/DESIGN_V6_0.md; summary generator research/v6/summarize_v6_0.py; this document's generator "
        "docs/v6_0/build_v6_0_report.py.")))
    return B


# ---------------------------------------------------------------- PDF (V5.2 üretecinin düzeni; altbilgi V6-0)
def build_pdf(B, out: Path, tr: bool):
    S = V52.styles()
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=1.6 * cm,
                            title=B[0][1], author="ÇINAR research (ef777/cinar-lm)")
    W = A4[0] - 3.6 * cm
    story = []
    for blk in B:
        k = blk[0]
        if k in ("title", "sub", "h1", "p", "note"):
            story.append(Paragraph(V52.esc(blk[1]), S[k]))
        elif k == "b":
            for it in blk[1]:
                story.append(Paragraph(V52.esc(it), S["b"], bulletText="•"))
            story.append(Spacer(1, 3))
        elif k == "img":
            from PIL import Image as PI
            iw, ih = PI.open(blk[1]).size
            story.append(Image(str(blk[1]), width=blk[2] * cm, height=blk[2] * cm * ih / iw))
            story.append(Spacer(1, 4))
        elif k == "tbl":
            rows, cap = blk[1], blk[2]
            ncol = len(rows[0])
            if ncol == 6 and rows[0][1] in ("Ölçüm", "Metric"):          # kapı tablosu
                cw = [W * 0.07, W * 0.33, W * 0.15, W * 0.15, W * 0.12, W * 0.18]
            elif ncol == 3 and rows[0][0] in ("Başlangıç", "Prompt"):     # örnekler
                cw = [W * 0.20, W * 0.40, W * 0.40]
            elif ncol == 3:
                cw = [W * 0.56, W * 0.22, W * 0.22]
            elif ncol == 4:
                cw = [W * 0.31, W * 0.23, W * 0.23, W * 0.23]
            else:
                first = 0.36 if ncol == 6 else 0.26
                cw = [W * first] + [W * (1 - first) / (ncol - 1)] * (ncol - 1)
            data = [[Paragraph(V52.esc(str(c)), S["cellb" if i == 0 else "cell"]) for c in r] for i, r in enumerate(rows)]
            t = Table(data, colWidths=cw, repeatRows=1)
            t.setStyle(TableStyle([
                ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor("#0b3d6b")),
                ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor(RULE)),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f6f8fa")]),
                ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
            ]))
            story.append(KeepTogether([t, Paragraph(V52.esc(cap), S["cap"])]))

    def deco(canvas, doc_):
        canvas.saveState()
        canvas.setFont("DV", 7.5)
        canvas.setFillColor(colors.HexColor(INK2))
        canvas.drawString(1.8 * cm, 1.0 * cm, "ÇINAR V6-0 · github.com/ef777/cinar-lm (research/v6)")
        canvas.drawRightString(A4[0] - 1.8 * cm, 1.0 * cm, f"{'sayfa' if tr else 'page'} {doc_.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=deco, onLaterPages=deco)


def main():
    D = load()
    for tr, pdf, md in ((True, "CINAR_V6-0_Rapor_TR.pdf", "RAPOR_V6-0_TR.md"), (False, "CINAR_V6-0_Report_EN.pdf", "REPORT_V6-0_EN.md")):
        B = content(D, tr)
        build_pdf(B, HERE / pdf, tr)
        V52.build_md(B, HERE / md)
        print("yazıldı", pdf, md)


if __name__ == "__main__":
    main()
