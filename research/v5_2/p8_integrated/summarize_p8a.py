r"""P8a özeti (ön kayıt: DESIGN_P8a.md §4) — tüm sayılar ham JSON'dan. Çıktı: results/v5_2/p8_integrated/SUMMARY_P8a.md"""
from __future__ import annotations

import json
import os
import statistics as stt

R = os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "v5_2", "p8_integrated")
DOMS = ("nl_perm", "nl_vars", "nl_arith", "nl_bool", "nl_geom", "nl_graph")
FMTS = ("python", "turkish")


def jl(name):
    p = os.path.join(R, name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def mean(xs):
    return round(stt.mean(xs), 2) if xs else None


def nl_block(fam: str, lines: list):
    """fam: 'P' veya 'A'. Döner: (alan -> (kapalı, açık, açık+kapı) tohum ortalaması, tohum sayısı)."""
    per = {d: ([], [], []) for d in DOMS}
    seeds = []
    for s in range(3):
        g = jl(f"diag_false_act_{fam}{s}_ev1.json")
        u = jl(f"diag_false_act_{fam}{s}.json")
        if g is None or u is None:
            continue
        seeds.append(s)
        for d in DOMS:
            per[d][0].append(g["summary"][d]["acc_off"])
            per[d][1].append(u["summary"][d]["acc_on"])
            per[d][2].append(g["summary"][d]["acc_on"])
        lines.append(f"| {fam}{s} | " + " | ".join(
            f"{g['summary'][d]['acc_off']:.0f} / {u['summary'][d]['acc_on']:.0f} / **{g['summary'][d]['acc_on']:.0f}** "
            f"(ev {g['summary'][d]['events_mean']:.2f})" for d in DOMS) + " |")
    agg = {d: tuple(mean(x) for x in per[d]) for d in DOMS}
    return agg, seeds


def bridge_block(lines: list):
    out = {}
    for s in range(3):
        g = jl(f"v52p_A_s{s}_test_n64_ev1_cpu.json")
        u = jl(f"v52p_A_s{s}_test_n64_ev0_cpu.json")
        if g is None or u is None:
            continue
        rg, ru = g["results"]["bridge"], u["results"]["bridge"]
        cells = [k for k in ru if not k.startswith(("reg_", "seg_")) and k.split("_", 1)[0] in FMTS]
        mg, mu = stt.mean(rg[c] for c in cells), stt.mean(ru[c] for c in cells)
        out[s] = (round(mu, 2), round(mg, 2), len(cells))
        lines.append(f"| s{s} | {len(cells)} | {mu:.2f} | {mg:.2f} | {mg - mu:+.2f} | "
                     + ", ".join(f"{c} {ru[c]:.1f}→{rg[c]:.1f}" for c in cells if abs(rg[c] - ru[c]) > 0) + " |")
    return out


def main():
    L = ["# P8a — yanlış işlemci etkinliği ve kanıt kapısı (k=1) — ÖZET (otomatik, ham JSON)", "",
         "NL_OOD: regress ile aynı 300 soru (6 alan × 50), CPU fp32. Hücre: köprü kapalı / açık / **açık+kapı** "
         "(ev = istem başına işlemci olayı, kapılı koşu).", "",
         "| model | " + " | ".join(DOMS) + " |", "|---|" + "---|" * len(DOMS)]
    aggP, sP = nl_block("P", L)
    aggA, sA = nl_block("A", L)
    L += ["", "## Tohum ortalaması (kapalı / açık / açık+kapı)", "", "| aile | tohum | " + " | ".join(DOMS) + " | ort. |",
          "|---|---|" + "---|" * (len(DOMS) + 1)]
    verdict = {}
    for fam, agg, ss in (("P (V5.2a+)", aggP, sP), ("A (V5.2a)", aggA, sA)):
        if not ss:
            continue
        av = [mean([agg[d][i] for d in DOMS]) for i in range(3)]
        L.append(f"| {fam} | {ss} | " + " | ".join(f"{agg[d][0]} / {agg[d][1]} / **{agg[d][2]}**" for d in DOMS)
                 + f" | {av[0]} / {av[1]} / **{av[2]}** |")
        dom_ok = all(agg[d][2] >= agg[d][0] - 2 for d in DOMS)
        avg_ok = av[2] >= av[0] - 1
        verdict[fam] = (dom_ok and avg_ok, dom_ok, avg_ok, len(ss))
    L += ["", "## Köprü yeteneği (V5.2a+ TEST alt kümesi, n=64/rejim/biçim, gen %, CPU)", "",
          "| tohum | hücre | kapısız | kapılı | fark | değişen hücreler |", "|---|---|---|---|---|---|"]
    br = bridge_block(L)
    g2 = None
    if br:
        d = stt.mean(v[1] - v[0] for v in br.values())
        g2 = (d >= -1.0, round(d, 2), len(br))
    L += ["", "## Kapılar (ön kayıt §4; birincil: P, 3 tohum)", ""]
    vP = verdict.get("P (V5.2a+)")
    if vP:
        L.append(f"* **G8a-1** (her alan ≥ kapalı−2 ve ort. ≥ kapalı−1): {'PASS' if vP[0] else 'FAIL'} "
                 f"(alan {vP[1]}, ort. {vP[2]}; {vP[3]} tohum)")
    if g2:
        L.append(f"* **G8a-2** (kapılı − kapısız ≥ −1,0): {'PASS' if g2[0] else 'FAIL'} (fark {g2[1]:+.2f}; {g2[2]} tohum)")
    vA = verdict.get("A (V5.2a)")
    if vA:
        L.append(f"* İkincil — V5.2a (A) G8a-1 ölçütü: {'geçer' if vA[0] else 'geçmez'} (alan {vA[1]}, ort. {vA[2]}; {vA[3]} tohum)")
    if vP and g2 and vP[3] == 3 and g2[2] == 3:
        n_ok = int(vP[0]) + int(g2[0])
        L.append(f"* **Karar:** {('PASS' if n_ok == 2 else 'PARTIAL' if n_ok == 1 else 'FAIL')}")
    else:
        L.append("* Karar: eksik tohum — beklemede")
    out = os.path.join(R, "SUMMARY_P8a.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
