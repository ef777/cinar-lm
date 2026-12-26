r"""P8b özeti (ön kayıt: DESIGN_P8b.md §5; Ek 1: DESIGN_P8b_Ek1.md §4, aynı kapılar) — tüm sayılar ham JSON'dan.
Çıktı: results/v5_2/p8_integrated/SUMMARY_P8b{tag}.md. Kullanım: summarize_p8b.py [--tag _st]"""
from __future__ import annotations

import argparse
import json
import os
import sys
import statistics as stt

R = os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "v5_2", "p8_integrated")
REGS = ("iid", "ood", "ood_len", "ood_name")
VARS = ("bridge", "bridge@oracle", "randproc", "noproc_e2e", "v52p_zeroshot", "lm_only")
PROG = ("iid", "len32", "num_arith", "num_held")
OTHER = ("nl_perm", "nl_arith", "nl_bool", "nl_geom", "nl_graph")


def jl(name):
    p = os.path.join(R, name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def mstd(xs):
    if not xs:
        return None, None
    return round(stt.mean(xs), 2), round(stt.pstdev(xs), 2)


def f(ms):
    return "—" if ms[0] is None else f"{ms[0]:.1f} ± {ms[1]:.1f}"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    T = ap.parse_args().tag
    L = [f"# P8b{T} — doğal-dil `nl_vars` işlemciyle (161M LM) — ÖZET (otomatik, ham JSON)", "",
         "TEST, n=512/rejim, gen = LM çıkış başının ürettiği cevap (öğretmen zorlamalı tam eşleşme = açgözlü). "
         "reg = işlemci durumu (işaretli) mod 10. Tohum ortalaması ± std.", ""]
    nl = {s: jl(f"p8b_test_nlvars{T}_s{s}.json") for s in range(3)}
    seeds = [s for s, v in nl.items() if v]
    L += [f"Tohumlar: {seeds}", "", "| varyant | " + " | ".join(REGS) + " |", "|---|" + "---|" * len(REGS)]
    agg = {}
    for v in VARS:
        row = []
        for r in REGS:
            xs = [nl[s]["results"][v][r] for s in seeds if v in nl[s]["results"] and r in nl[s]["results"][v]]
            agg[(v, r)] = mstd(xs)
            row.append(f(agg[(v, r)]))
        L.append(f"| `{v}` | " + " | ".join(row) + " |")
    L += ["", "İşlemci durumu / bölütleme (bridge): " + "; ".join(
        f"{r}: reg {f(mstd([nl[s]['results']['bridge'].get('reg_' + r) for s in seeds if nl[s]['results']['bridge'].get('reg_' + r) is not None]))}"
        f", seg {f(mstd([nl[s]['results']['bridge'].get('seg_' + r) for s in seeds if nl[s]['results']['bridge'].get('seg_' + r) is not None]))}"
        for r in REGS), ""]
    # program unutma
    L += ["## Program testi (V5.2a+ unutma ölçümü, n=256, gen %)", "", "| tohum | hücre | V5.2a+ | P8b | fark |", "|---|---|---|---|---|"]
    diffs = []
    for s in range(3):
        cells_b, cells_p = [], []
        for r in PROG:
            j = jl(f"p8b_test_prog_{r}{T}_s{s}.json")
            if not j:
                continue
            for fmt in ("python", "turkish"):
                k = f"{fmt}_{r}"
                cells_b.append(j["results"]["v52p_bridge"][k])
                cells_p.append(j["results"]["p8b_bridge"][k])
        if len(cells_b) == 2 * len(PROG):
            mb, mp = stt.mean(cells_b), stt.mean(cells_p)
            diffs.append(mp - mb)
            L.append(f"| s{s} | {len(cells_b)} | {mb:.2f} | {mp:.2f} | {mp - mb:+.2f} |")
    # yanlış etkinlik + resmî nl_vars
    L += ["", "## Resmî NL_OOD (regress soruları, n=50/alan): köprü kapalı / açık", "",
          "| tohum | nl_vars | " + " | ".join(OTHER) + " |", "|---|---|" + "---|" * len(OTHER)]
    dg = {s: jl(f"diag_false_act_PNp8b_bridge{T}_s{s}.json") for s in range(3)}
    dseeds = [s for s, v in dg.items() if v]
    for s in dseeds:
        sm = dg[s]["summary"]
        L.append(f"| s{s} | {sm['nl_vars']['acc_off']:.0f} / **{sm['nl_vars']['acc_on']:.0f}** | "
                 + " | ".join(f"{sm[d]['acc_off']:.0f} / {sm[d]['acc_on']:.0f}" for d in OTHER) + " |")
    L += ["", "## Kapılar (DESIGN_P8b §5)", ""]
    full = len(seeds) == 3
    if not full:
        L.append(f"_Eksik tohum ({seeds}); kapılar ön bilgi amaçlıdır._")
    b_ood, b_iid = agg[("bridge", "ood")][0], agg[("bridge", "iid")][0]
    gates = {}
    if b_ood is not None:
        lm, npe, rp = agg[("lm_only", "ood")][0], agg[("noproc_e2e", "ood")][0], agg[("randproc", "ood")][0]
        gates["G8b-1"] = b_ood >= 80 and b_ood >= lm + 30 and b_ood >= npe + 20
        L.append(f"* **G8b-1** bridge ood {b_ood:.2f} (≥80; lm_only {lm:.2f}+30; noproc_e2e {npe:.2f}+20): "
                 f"{'PASS' if gates['G8b-1'] else 'FAIL'}")
        gates["G8b-2"] = rp <= b_ood - 40
        L.append(f"* **G8b-2** randproc ood {rp:.2f} ≤ bridge − 40 ({b_ood - 40:.2f}): {'PASS' if gates['G8b-2'] else 'FAIL'}")
        gates["G8b-3"] = b_iid >= 95
        L.append(f"* **G8b-3** bridge iid {b_iid:.2f} ≥ 95: {'PASS' if gates['G8b-3'] else 'FAIL'}")
    if len(diffs) == 3:
        md = stt.mean(diffs)
        gates["G8b-4"] = md >= -2.0
        L.append(f"* **G8b-4** program unutma (P8b − V5.2a+, 8 hücre, tohum ort.) {md:+.2f} ≥ −2: {'PASS' if gates['G8b-4'] else 'FAIL'}")
    if len(dseeds) == 3:
        off = {d: stt.mean(dg[s]["summary"][d]["acc_off"] for s in dseeds) for d in OTHER}
        on = {d: stt.mean(dg[s]["summary"][d]["acc_on"] for s in dseeds) for d in OTHER}
        dom_ok = all(on[d] >= off[d] - 2 for d in OTHER)
        avg_ok = stt.mean(on.values()) >= stt.mean(off.values()) - 1
        gates["G8b-5"] = dom_ok and avg_ok
        L.append(f"* **G8b-5** yanlış etkinlik (5 alan): " + ", ".join(f"{d} {off[d]:.1f}→{on[d]:.1f}" for d in OTHER)
                 + f" → {'PASS' if gates['G8b-5'] else 'FAIL'}")
        vo = [dg[s]["summary"]["nl_vars"]["acc_on"] for s in dseeds]
        vf = [dg[s]["summary"]["nl_vars"]["acc_off"] for s in dseeds]
        L.append(f"* İkincil — resmî 50 nl_vars OOD: köprü kapalı {stt.mean(vf):.1f} → açık **{stt.mean(vo):.1f}** (tohumlar {vo})")
    if seeds == [0] and b_ood is not None and b_ood < 40:
        L.append(f"* **Karar: FAIL** (ön kayıtlı erken durdurma: tohum 0 test bridge ood {b_ood:.2f} < 40; tohum 1–2 koşulmadı)")
    if full and len(gates) == 5:
        dec = "PASS" if all(gates.values()) else ("PARTIAL" if gates["G8b-1"] else "FAIL")
        L.append(f"* **Karar: {dec}**")
    out = os.path.join(R, f"SUMMARY_P8b{T}.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
