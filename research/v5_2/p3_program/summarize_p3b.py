r"""P3b özet: ham JSON'dan (results/v5_2/p3_program/p3b/p3b_train{tag}_s{seed}.json + results/v5_2/v52a/regress_L{tag}_s0.json)
ön kayıtlı kapılar B1–B6 (DESIGN_P3b.md §5). Kapılar 3 tohum ortalaması üzerinden, Python ve Türkçe ayrı ayrı. Çıktı: SUMMARY_P3b{tag}.{md,json}.
Sonuçları değiştirmez; yalnız okur."""
import argparse
import json
import os
import statistics as stt
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
RES = os.path.join(ROOT, "results", "v5_2", "p3_program", "p3b")
REG = os.path.join(ROOT, "results", "v5_2", "v52a")
REGIMES = ("iid", "it16", "it32", "it63", "zero", "nested", "nested_long", "loop_in_if", "seq2", "noloop")
FMTS = ("python", "turkish")
VARS = ("bridge@oracle", "bridge", "noprog", "noproc")


def ms(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    return stt.mean(xs), (stt.stdev(xs) if len(xs) > 1 else 0.0)


def fmt(m, s):
    return "—" if m is None else f"{m:.1f} ± {s:.1f}"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",")]
    runs = {}
    for s in seeds:
        p = os.path.join(RES, f"p3b_train{args.tag}_s{s}.json")
        if os.path.exists(p):
            runs[s] = json.load(open(p, encoding="utf-8"))
    if not runs:
        print("sonuç yok"); return
    T = {s: r.get("test", {}) for s, r in runs.items()}

    def vals(var, key):
        return [T[s].get(var, {}).get(key) for s in runs]

    L = [f"# P3b{args.tag} — özet (test, tohumlar {sorted(runs)}; ham JSON'dan otomatik)\n"]
    for f in FMTS:
        L.append(f"\n## {f} — `gen` (cevap LM'nin kendi çıkışından), ort ± örneklem std\n")
        L.append("| varyant | " + " | ".join(REGIMES) + " |")
        L.append("|---|" + "---|" * len(REGIMES))
        for v in VARS:
            L.append(f"| {v} | " + " | ".join(fmt(*ms(vals(v, f"{f}_{r}"))) for r in REGIMES) + " |")
        L.append("| durma (bridge) | " + " | ".join(fmt(*ms(vals("bridge", f"halt_{f}_{r}"))) for r in REGIMES) + " |")
        L.append("| bölütleme (bridge) | " + " | ".join(fmt(*ms(vals("bridge", f"seg_{f}_{r}"))) for r in REGIMES) + " |")

    def mean(var, f, r):
        return ms(vals(var, f"{f}_{r}"))[0]

    G = {}

    def gate(name, ok, detail):
        G[name] = {"status": "PASS" if ok else "FAIL", "detail": detail}

    def thr(regs, t):
        ok, d = True, []
        for f in FMTS:
            parts = []
            for r in regs:
                m = mean("bridge", f, r)
                ok &= m is not None and m >= t
                parts.append(f"{r} {m:.1f}" if m is not None else f"{r} —")
            d.append(f"{f}: " + ", ".join(parts))
        return ok, "; ".join(d)

    ok1a, d1a = thr(("noloop",), 97.0)
    ok1b, d1b = thr(("iid",), 95.0)
    gate("B1 noloop ≥ 97 ve iid ≥ 95", ok1a and ok1b, d1a + " | " + d1b)
    gate("B2 it16/it32/it63 ≥ 90", *thr(("it16", "it32", "it63"), 90.0))
    gate("B3 zero/nested/nested_long/loop_in_if/seq2 ≥ 90", *thr(("zero", "nested", "nested_long", "loop_in_if", "seq2"), 90.0))
    ok4, d4 = True, []
    for f in FMTS:
        b, a, c = mean("bridge", f, "it32"), mean("noprog", f, "it32"), mean("noproc", f, "it32")
        if None in (b, a, c):
            ok4 = False; d4.append(f"{f}: eksik"); continue
        ok4 &= (b - a >= 50) and (b - c >= 50)
        d4.append(f"{f}: bridge−noprog {b - a:.1f}, bridge−noproc {b - c:.1f}")
    gate("B4 it32 ablasyon ≥ 50", ok4, "; ".join(d4))
    ok5, d5 = True, []
    for f in FMTS:
        worst = None
        for r in REGIMES:
            m = ms(vals("bridge", f"halt_{f}_{r}"))[0]
            ok5 &= m is not None and m >= 99.0
            if m is not None and (worst is None or m < worst[1]):
                worst = (r, m)
        d5.append(f"{f}: en düşük {worst[0]} {worst[1]:.1f}" if worst else f"{f}: eksik")
    gate("B5 durma ≥ 99 (her rejim)", ok5, "; ".join(d5))

    b6 = None
    pr, pb = os.path.join(REG, f"regress_L{args.tag}_s0.json"), os.path.join(REG, "regress_base.json")
    if os.path.exists(pr) and os.path.exists(pb):
        R, B = json.load(open(pr, encoding="utf-8")), json.load(open(pb, encoding="utf-8"))
        v32 = lambda d: stt.mean([x for x in d["v32"].values() if isinstance(x, (int, float))])
        rows = [("BPB kanonik", B["bpb_canon"], R["bpb_canon"], R["bpb_canon"] - B["bpb_canon"] <= 0.005 + 1e-9),
                ("NL_OOD ort.", B["nl_ood"]["avg"], R["nl_ood"]["avg"], R["nl_ood"]["avg"] >= B["nl_ood"]["avg"] - 3 - 1e-9),
                ("V3.2 ort.", v32(B), v32(R), v32(R) >= v32(B) - 3 - 1e-9),
                ("kod IID", B["code_iid"]["avg"], R["code_iid"]["avg"], R["code_iid"]["avg"] >= B["code_iid"]["avg"] - 3 - 1e-9),
                ("kod OOD", B["code_ood"]["avg"], R["code_ood"]["avg"], R["code_ood"]["avg"] >= B["code_ood"]["avg"] - 3)]
        for k in ("k0", "k1", "k2", "k4"):
            rows.append((f"k-eğrisi {k}", B["k_curve"][k]["avg"], R["k_curve"][k]["avg"], R["k_curve"][k]["avg"] >= B["k_curve"][k]["avg"] - 3 - 1e-9))
        b6 = all(r[3] for r in rows)
        G["B6 LM korunur (tohum 0)"] = {"status": "PASS" if b6 else "FAIL",
                                        "detail": "; ".join(f"{n} {a:.5g}→{c:.5g}{'' if ok else ' ✗'}" for n, a, c, ok in rows)}
    else:
        G["B6 LM korunur (tohum 0)"] = {"status": "BEKLİYOR", "detail": "regress_L JSON yok"}

    s = {k: v["status"] for k, v in G.items()}
    if all(s[k] == "PASS" for k in list(s)[:5]):
        verdict = "PASS"
    elif s[list(s)[0]] == "PASS" and s[list(s)[1]] == "PASS" and (s[list(s)[2]] == "PASS" or s[list(s)[3]] == "PASS"):
        verdict = "PARTIAL"
    else:
        verdict = "FAIL"
    L.append(f"\n## Kapılar (DESIGN_P3b.md §5; 3 tohum ortalaması, Py ve TR ayrı)\n")
    L.append("| kapı | durum | değerler |\n|---|---|---|")
    for k, v in G.items():
        L.append(f"| {k} | {v['status']} | {v['detail']} |")
    L.append(f"\n**Hüküm (B1–B5 kuralı): {verdict}**. B6 ayrıca raporlanır.")
    md = "\n".join(L) + "\n"
    print(md)
    open(os.path.join(RES, f"SUMMARY_P3b{args.tag}.md"), "w", encoding="utf-8", newline="\n").write(md)
    json.dump({"seeds": sorted(runs), "gates": G, "verdict": verdict,
               "means": {v: {f"{f}_{r}": ms(vals(v, f"{f}_{r}"))[0] for f in FMTS for r in REGIMES} for v in VARS}},
              open(os.path.join(RES, f"SUMMARY_P3b{args.tag}.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
