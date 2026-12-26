r"""P7c özeti — ham JSON'dan tablolar + ön kayıtlı kapılar (DESIGN_P7c.md §5). Çıktı: results/v5_2/p7_math/SUMMARY_P7c.md"""
import glob
import json
import os
import statistics as st

R = "results/v5_2/p7_math"
SYS = ("pendulum", "kepler", "rigid")
REG = ("iid", "ood_ic", "ood_par")
ARMS = ("geo", "geo_dim", "plain", "hnn", "mlp", "hnn_dim")   # hnn_dim: Ek 1
CTRL = ("plain", "hnn", "mlp")
FLOOR = 1e-6


def load():
    d = {}
    for f in sorted(glob.glob(os.path.join(R, "p7c_*_s?.json"))):
        r = json.load(open(f, encoding="utf-8"))
        if r.get("args", {}).get("tag", ""):
            continue
        d.setdefault((r["system"], r["arm"]), []).append(r)
    return d


def m(runs, reg, H, k):
    v = [r["test"][reg][f"h{H}"].get(k) for r in runs if r["test"][reg].get(f"h{H}", {}).get(k) is not None]
    return (st.mean(v), st.pstdev(v), len(v)) if v else (None, None, 0)


def fmt(x):
    if x is None:
        return "—"
    if x < FLOOR:
        return "≤1e-6"
    return f"{x:.3g}"


def ratio(ctrl, geo):
    if ctrl is None or geo is None or ctrl < FLOOR or geo < FLOOR:
        return "oran yok (taban)"
    return f"{ctrl / geo:.2f}×"


def main():
    d = load()
    L = ["# P7c — Fizik özeti (ham JSON'dan otomatik; `research/v5_2/p7_math/summarize_p7c.py`)", "",
         "> Ön kayıt: `research/v5_2/p7_math/DESIGN_P7c.md`. Tüm sayılar TEST (n=128/rejim, 2.000 adım), tohum ortalaması ± std.", ""]
    for s in SYS:
        L += [f"## {s}", "", "| kol | param | tohum | rejim | err@100 | err@500 | err@2000 | dE@100 | dE@2000 | dM@2000 | blow@2000 | µs/adım |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for a in ARMS:
            runs = d.get((s, a), [])
            if not runs:
                continue
            for reg in REG:
                e1, s1, n = m(runs, reg, 100, "err")
                L.append(f"| `{a}` | {runs[0]['params']:,} | {n} | {reg} | {fmt(e1)} ± {fmt(s1)} | {fmt(m(runs, reg, 500, 'err')[0])} | "
                         f"{fmt(m(runs, reg, 2000, 'err')[0])} | {fmt(m(runs, reg, 100, 'dE')[0])} | {fmt(m(runs, reg, 2000, 'dE')[0])} | "
                         f"{fmt(m(runs, reg, 2000, 'dM')[0])} | {fmt(m(runs, reg, 2000, 'blow')[0]) if m(runs, reg, 2000, 'blow')[0] else '0'} | "
                         f"{st.mean(r['test'][reg]['us_per_step_per_traj'] for r in runs):.1f} |")
        o = d.get((s, "geo"), [])
        if o:
            L.append("")
            L.append("Oracle taban sürüklenmesi dE@2000: " + ", ".join(f"{reg} {fmt(m(o, reg, 2000, 'dE_oracle')[0])}" for reg in REG))
        L.append("")
    full = all(len(d.get((s, a), [])) == 3 for s in SYS for a in ("geo",) + CTRL)
    L += ["## Kapılar (DESIGN_P7c §5)", ""]
    if not full:
        L.append("_Eksik koşular var; kapılar hesaplanmadı._")
    else:
        blow = max(m(d[(s, "geo")], reg, 2000, "blow")[0] for s in SYS for reg in REG)
        g1 = blow == 0
        L.append(f"* G7c-1 kararlılık: `geo` en kötü blow@2000 = {blow:.2f}% → {'PASS' if g1 else 'FAIL'}")
        res = {}
        for gname, reg, H, k in (("G7c-2 korunum (dE@2000, ood_ic)", "ood_ic", 2000, "dE"),
                                 ("G7c-3 tahmin (err@100, ood_ic)", "ood_ic", 100, "err"),
                                 ("G7c-4 parametre OOD (err@100, ood_par)", "ood_par", 100, "err")):
            wins, parts = 0, []
            for s in SYS:
                gv = m(d[(s, "geo")], reg, H, k)[0]
                best = min((m(d[(s, c)], reg, H, k)[0], c) for c in CTRL)
                w = gv < best[0]
                wins += w
                parts.append(f"{s}: geo {fmt(gv)} vs {best[1]} {fmt(best[0])} ({ratio(best[0], gv)}) {'✓' if w else '✗'}")
            res[gname] = wins >= 2
            L.append(f"* {gname}: {wins}/3 → {'PASS' if wins >= 2 else 'FAIL'} — " + "; ".join(parts))
        others = list(res.values())
        dec = "PASS" if g1 and all(others) else ("PARTIAL" if g1 and any(others) else "FAIL")
        L.append(f"* **Karar: {dec}**")
        hd = []
        for s in ("pendulum", "kepler"):
            if len(d.get((s, "geo_dim"), [])) == 3:
                op = m(d[(s, "geo_dim")], "ood_par", 100, "err")[0]
                ii = m(d[(s, "geo_dim")], "iid", 100, "err")[0]
                gg = m(d[(s, "geo")], "ood_par", 100, "err")[0]
                ok = op <= 2 * ii and op < gg
                hd.append((s, ok, f"{s}: ood_par {fmt(op)} vs 2×iid {fmt(2 * ii)}, geo ood_par {fmt(gg)} → {'✓' if ok else '✗'}"))
        if len(hd) == 2:
            L.append(f"* İkincil H-dim: {'PASS' if all(x[1] for x in hd) else 'FAIL'} — " + "; ".join(x[2] for x in hd))
    ek = []
    for s in ("pendulum", "kepler"):
        if len(d.get((s, "hnn_dim"), [])) == 3 and len(d.get((s, "hnn"), [])) == 3:
            he, hh = m(d[(s, "hnn_dim")], "ood_par", 100, "err")[0], m(d[(s, "hnn")], "ood_par", 100, "err")[0]
            de, dh = m(d[(s, "hnn_dim")], "ood_par", 2000, "dE")[0], m(d[(s, "hnn")], "ood_par", 2000, "dE")[0]
            ok = he < hh / 2 and de <= dh
            ek.append((ok, f"{s}: err@100 {fmt(he)} vs hnn/2 {fmt(hh / 2)}, dE@2000 {fmt(de)} vs hnn {fmt(dh)} → {'✓' if ok else '✗'}"))
    if len(ek) == 2:
        L.append(f"* Ek 1 ikincil (`hnn_dim` vs `hnn`, ood_par): {'PASS' if all(x[0] for x in ek) else 'FAIL'} — " + "; ".join(x[1] for x in ek))
    elif d.get(("pendulum", "hnn_dim")) or d.get(("kepler", "hnn_dim")):
        L.append("* Ek 1 ikincil: eksik tohum — beklemede")
    txt = "\n".join(L) + "\n"
    open(os.path.join(R, "SUMMARY_P7c.md"), "w", encoding="utf-8").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
