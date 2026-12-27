r"""V5.2b özet + ön kayıtlı kapılar (DESIGN.md §5), YALNIZ ham JSON'lardan. Çıktı: results/v5_2/v52b/SUMMARY.md"""
import argparse
import glob
import json
import os
import statistics as st
import sys

sys.stdout.reconfigure(encoding="utf-8")  # Windows cp1254 konsolunda '≥' yazılamıyordu (2026-12-27 rc=1)

R = os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "v5_2", "v52b")
REGS = ("iid", "len32", "len64", "len128", "struct", "num_arith", "num_held",
        "long_block", "deep", "deep_long", "ladder", "cascade", "deep_held")
VARS = ("bridge@oracle", "bridge", "randproc", "noproc")


def ms(v, nd=1):
    v = [x for x in v if x is not None]
    if not v:
        return "—"
    m = st.mean(v)
    return f"{m:.{nd}f}" + (f" ± {st.stdev(v):.{nd}f}" if len(v) > 1 else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    ap.add_argument("--split", default="test")
    ap.add_argument("--base_tag", default="", help="I3 kıyası için (iterasyon 2: V5.2b = '')")
    args = ap.parse_args()
    runs = {}
    for f in sorted(glob.glob(os.path.join(R, f"v52b{args.tag}_s[0-9]_{args.split}.json"))):
        d = json.load(open(f, encoding="utf-8"))
        runs[d["seed"]] = d["results"]
    seeds = sorted(runs)
    L = [f"# V5.2b{args.tag} — özet ({args.split}, tohumlar {seeds}; ham JSON'dan otomatik)\n"]
    if not seeds:
        L.append("Sonuç yok.\n")
    for fmt in ("python", "turkish"):
        L.append(f"\n## {fmt} — `gen` (cevap LM'nin kendi `cik` başından), ort ± örneklem std\n")
        L.append("| varyant | " + " | ".join(REGS) + " |")
        L.append("|---|" + "---|" * len(REGS))
        for v in VARS:
            row = [ms([runs[s].get(v, {}).get(f"{fmt}_{r}") for s in seeds]) for r in REGS]
            L.append(f"| {v} | " + " | ".join(row) + " |")
        L.append("| seg(bridge) | " + " | ".join(ms([runs[s]["bridge"].get(f"seg_{fmt}_{r}") for s in seeds]) for r in REGS) + " |")
        L.append("| cnt(bridge) | " + " | ".join(ms([runs[s]["bridge"].get(f"cnt_{fmt}_{r}") for s in seeds]) for r in REGS) + " |")

    def mean(v, fmt, r):
        x = [runs[s].get(v, {}).get(f"{fmt}_{r}") for s in seeds]
        x = [y for y in x if y is not None]
        return st.mean(x) if x else None

    def gate(name, cond_fn):
        try:
            ok, txt = cond_fn()
        except Exception as e:  # eksik veri
            ok, txt = None, f"veri eksik ({e})"
        return name, ("PASS" if ok else ("FAIL" if ok is False else "BEKLİYOR")), txt

    F = ("python", "turkish")
    G = []
    G.append(gate("R1 iid ≥ 97", lambda: (all(mean("bridge", f, "iid") >= 97 for f in F),
                                          ", ".join(f"{f} {mean('bridge', f, 'iid'):.1f}" for f in F))))
    G.append(gate("R2 len128 ≥ 90", lambda: (all(mean("bridge", f, "len128") >= 90 for f in F),
                                             ", ".join(f"{f} {mean('bridge', f, 'len128'):.1f}" for f in F))))
    G.append(gate("R3 deep/ladder/cascade/struct ≥ 90", lambda: (
        all(mean("bridge", f, r) >= 90 for f in F for r in ("deep", "ladder", "cascade", "struct")),
        "; ".join(f"{f}: " + ", ".join(f"{r} {mean('bridge', f, r):.1f}" for r in ("deep", "ladder", "cascade", "struct")) for f in F))))
    G.append(gate("R4 num_arith ≥ 90, num_held ≥ 85, deep_held ≥ 80", lambda: (
        all(mean("bridge", f, "num_arith") >= 90 and mean("bridge", f, "num_held") >= 85 and mean("bridge", f, "deep_held") >= 80 for f in F),
        "; ".join(f"{f}: " + ", ".join(f"{r} {mean('bridge', f, r):.1f}" for r in ("num_arith", "num_held", "deep_held")) for f in F))))
    G.append(gate("R5 ablasyon", lambda: (
        all(mean("bridge", f, "iid") - mean("randproc", f, "iid") >= 50 and
            all(mean("bridge", f, r) - mean("noproc", f, r) >= 40 for r in ("deep", "num_held")) for f in F),
        "; ".join(f"{f}: iid−rand {mean('bridge', f, 'iid') - mean('randproc', f, 'iid'):.1f}, "
                  f"deep−noproc {mean('bridge', f, 'deep') - mean('noproc', f, 'deep'):.1f}, "
                  f"held−noproc {mean('bridge', f, 'num_held') - mean('noproc', f, 'num_held'):.1f}" for f in F))))
    L.append("\n## Kapılar (ön kayıt §5; 3 tohum ortalaması)\n")
    L.append("| kapı | durum | değerler |\n|---|---|---|")
    for n, s, t in G:
        L.append(f"| {n} | {s} | {t} |")
    if args.tag == "_it2":
        # DESIGN_it2.md §4: I1 her tohumda Python derin rejimler ≥ 90; I2 doğrulama yanlış kapanış < %0,5; I3 V5.2b'den en çok 2 puan düşük
        DR = ("deep", "ladder", "cascade", "deep_held")
        G.append(gate("I1 Python derin rejimler her tohumda ≥ 90", lambda: (
            all(runs[s]["bridge"][f"python_{r}"] >= 90 for s in seeds for r in DR),
            "; ".join(f"s{s}: " + ", ".join(f"{r} {runs[s]['bridge'][f'python_{r}']:.1f}" for r in DR) for s in seeds))))
        dg = os.path.join(R, f"diag_count{args.tag}_val_python.json")

        def i2():
            d = json.load(open(dg, encoding="utf-8"))["seeds"]
            fr = {s: {r: 100.0 - d[s][f"{r}/cnt_acc/true=0"]["acc"] for r in ("deep", "cascade")} for s in d}
            return all(v < 0.5 for x in fr.values() for v in x.values()), "; ".join(
                f"s{s}: " + ", ".join(f"{r} {v:.2f}%" for r, v in x.items()) for s, x in fr.items())
        G.append(gate("I2 yanlış kapanış < %0,5 (doğrulama)", i2))
        base = {}
        for f in sorted(glob.glob(os.path.join(R, f"v52b{args.base_tag}_s[0-9]_test.json"))):
            d = json.load(open(f, encoding="utf-8"))
            base[d["seed"]] = d["results"]

        def bmean(fmt, r):
            return st.mean([base[s]["bridge"][f"{fmt}_{r}"] for s in sorted(base)])
        G.append(gate("I3 iid/len128/num_held ≥ V5.2b − 2", lambda: (
            all(mean("bridge", f, r) >= bmean(f, r) - 2 for f in F for r in ("iid", "len128", "num_held")),
            "; ".join(f"{f}: " + ", ".join(f"{r} {mean('bridge', f, r) - bmean(f, r):+.1f}" for r in ("iid", "len128", "num_held")) for f in F))))
        L.append("\n### İterasyon 2 kapıları (DESIGN_it2.md §4)\n")
        L.append("| kapı | durum | değerler |\n|---|---|---|")
        for n, s_, t in G[-3:]:
            L.append(f"| {n} | {s_} | {t} |")
        dn = [(mean("bridge", f, "deep") - mean("noproc", f, "deep")) / max(1e-6, mean("bridge@oracle", f, "deep") - mean("noproc", f, "deep")) for f in F]
        L.append(f"\nNormalize ablasyon (kapı değil, §5): deep (bridge − noproc)/(oracle − noproc): python {dn[0]:.2f}, turkish {dn[1]:.2f}")
    L.append("\nR6 (LM korunur) ve R7 (bellek) ayrı JSON'lardan raporlanır (regress_v52b / bellek profili).")
    if len(seeds) < 3:
        L.append(f"\n**UYARI:** yalnız {len(seeds)} tohum — kapı hükmü kesin değil.")
    stem = "SUMMARY" if (args.tag, args.split) == ("", "test") else f"SUMMARY{args.tag}_{args.split}"
    json.dump({"seeds": seeds, "gates": {n_: {"status": s_, "values": t_} for n_, s_, t_ in G}},
              open(os.path.join(R, stem + ".json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    open(os.path.join(R, stem + ".md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
