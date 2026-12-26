r"""P7b özet: ham JSON -> results/v5_2/p7_math/SUMMARY_P7b.md (+ ön kayıtlı kapılar DESIGN_P7b §5; Ek 1 ikincil)."""
import glob
import json
import os
import statistics as st

R = os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "v5_2", "p7_math")
REGS = ("iid", "ood_sym", "ood_coeff", "ood_tree")
CTRL = ("noproc", "noproc_aux", "v5d_cinar_semantic_proto", "v5d_cinar_ce_only", "v5d_transformer_math")


def ms(v):
    if not v:
        return "—"
    return f"{st.mean(v):.2f} ± {st.pstdev(v):.2f}" if len(v) > 1 else f"{v[0]:.2f}"


def load():
    arms = {}
    for f in sorted(glob.glob(os.path.join(R, "p7b_*_s?.json"))):
        d = json.load(open(f, encoding="utf-8"))
        arms.setdefault(d["name"].rsplit("_s", 1)[0].replace("p7b_", ""), []).append(d)
    for f in sorted(glob.glob(os.path.join(R, "v5d_rerun", "v5d_poly_equiv_*_s?.json"))):
        d = json.load(open(f, encoding="utf-8"))
        arms.setdefault("v5d_" + d["model"], []).append({"seed": d["seed"], "params": d["params"], "elapsed_s": d["elapsed_s"],
                                                        "test": {r: {"acc": d["final_scores"][r]} for r in REGS}})
    return arms


def acc(runs, g):
    return st.mean(r["test"][g]["acc"] for r in runs)


def main():
    arms = load()
    L = ["# P7b SUMMARY (otomatik; TEST = V5-D poly_equiv test kümeleri, n=512/rejim; şans %50)", "",
         "| kol | tohum | param | iid | ood_sym | ood_coeff | ood_tree | zincir iid / coeff / tree | süre (s) |", "|---|---|---|---|---|---|---|---|---|"]
    order = ["alg", "noproc", "noproc_aux", *CTRL[2:], "alg_cov", "noproc_aux_cov"]
    for arm in order + sorted(set(arms) - set(order)):
        runs = arms.get(arm)
        if not runs:
            continue
        ch = "—"
        if "chain" in runs[0]["test"]["iid"]:
            ch = " / ".join(f"{st.mean(r['test'][g]['chain'] for r in runs):.1f}" for g in ("iid", "ood_coeff", "ood_tree"))
        L.append(f"| `{arm}` | {sorted(r['seed'] for r in runs)} | {runs[0]['params']:,} | "
                 + " | ".join(ms([r["test"][g]["acc"] for r in runs]) for g in REGS) + f" | {ch} | {st.mean(r['elapsed_s'] for r in runs):.0f} |")
    if arms.get("alg") and arms["alg"][0].get("test_ceiling_oracle_program"):
        L.append("")
        L.append("Oracle-program tavanı (alg s0): " + ", ".join(f"{g} {arms['alg'][0]['test_ceiling_oracle_program'][g]:.2f}" for g in REGS))
        if arms["alg"][0].get("test_in_train_first1500"):
            L.append(f"Test ∩ eğitim metin çakışması (alg): {[r.get('test_in_train_first1500') for r in arms['alg']]}")
    L += ["", "## Kapılar (DESIGN_P7b §5; 3 tohum ort.)", ""]
    a = arms.get("alg", [])
    if len(a) == 3 and all(len(arms.get(k, [])) == 3 for k in CTRL):
        c, t, i = acc(a, "ood_coeff"), acc(a, "ood_tree"), acc(a, "iid")
        bc = max((acc(arms[k], "ood_coeff"), k) for k in CTRL)
        bt = max((acc(arms[k], "ood_tree"), k) for k in CTRL)
        g1 = c >= 90 and t >= 80
        g2 = c - bc[0] >= 25 and t - bt[0] >= 25
        g3 = i >= 95
        L.append(f"* G7b-1 ood_coeff {c:.2f} (≥ 90) ve ood_tree {t:.2f} (≥ 80) → {'PASS' if g1 else 'FAIL'}")
        L.append(f"* G7b-2 − en iyi kontrol: ood_coeff {c - bc[0]:+.2f} ({bc[1]} {bc[0]:.2f}), ood_tree {t - bt[0]:+.2f} ({bt[1]} {bt[0]:.2f}) (≥ 25) → {'PASS' if g2 else 'FAIL'}")
        L.append(f"* G7b-3 iid {i:.2f} (≥ 95) → {'PASS' if g3 else 'FAIL'}")
        L.append(f"* **Karar: {'PASS' if (g1 and g2 and g3) else ('PARTIAL' if g2 else 'FAIL')}**")
        L.append(f"* (Raporlanır, kapı değil) ood_coeff tek başına: alg {c:.2f} vs en iyi kontrol {bc[0]:.2f} → {c - bc[0]:+.2f}")
    else:
        L.append("_Eksik koşular; kapılar hesaplanmadı._")
    ac = arms.get("alg_cov", [])
    if len(ac) == 3 and len(arms.get("noproc_aux_cov", [])) == 3:
        t, c = acc(ac, "ood_tree"), acc(ac, "ood_coeff")
        bt = max(acc(arms[k], "ood_tree") for k in ("noproc_aux_cov",) + CTRL if len(arms.get(k, [])) == 3)
        L.append(f"* Ek 1 (sonuçlardan SONRA; ikincil): alg_cov ood_tree {t:.2f} (≥ 80), ood_coeff {c:.2f} (≥ 90), − en iyi kontrol ood_tree "
                 f"{t - bt:+.2f} (≥ 25) → {'PASS' if (t >= 80 and c >= 90 and t - bt >= 25) else 'FAIL'}")
    txt = "\n".join(L) + "\n"
    open(os.path.join(R, "SUMMARY_P7b.md"), "w", encoding="utf-8").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
