r"""P7a özet: ham JSON -> results/v5_2/p7_math/SUMMARY.md (+ kapılar, DESIGN §6)."""
import glob
import json
import os
import statistics as st

R = os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "v5_2", "p7_math")
REGS = ("iid", "ood_sym", "ood_coeff", "ood_tree")


def ms(v):
    if not v:
        return "—"
    return f"{st.mean(v):.2f} ± {st.pstdev(v):.2f}" if len(v) > 1 else f"{v[0]:.2f}"


def load():
    arms = {}
    for f in sorted(glob.glob(os.path.join(R, "p7a_*_s?.json"))):
        d = json.load(open(f, encoding="utf-8"))
        arm = d["name"].rsplit("_s", 1)[0].replace("p7a_", "")
        arms.setdefault(arm, []).append(d)
    for f in sorted(glob.glob(os.path.join(R, "v5d_rerun", "v5d_linear_eq_*_s?.json"))):  # P7b (poly) ayrı özet
        d = json.load(open(f, encoding="utf-8"))
        arms.setdefault("v5d_" + d["model"], []).append({"seed": d["seed"], "params": d["params"],
                                                        "test": {r: {"acc": d["final_scores"][r]} for r in REGS},
                                                        "elapsed_s": d["elapsed_s"]})
    return arms


def mean_acc(runs, reg):
    return st.mean(r["test"][reg]["acc"] for r in runs) if runs else None


def main():
    arms = load()
    L = ["# P7a SUMMARY (otomatik; ham JSON'dan, TEST = V5-D test kümeleri, n=512/rejim)", ""]
    L.append("| kol | tohum | param | iid | ood_sym | ood_coeff | ood_tree | zincir iid / coeff / tree | süre (s) |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    order = ["alg", "noproc", "noproc_aux", "v5d_cinar_semantic_proto", "v5d_cinar_ce_only", "v5d_transformer_math",
             "alg_cov", "noproc_cov", "noproc_aux_cov", "alg_it2", "noproc_aux_it2", "alg_cov_it2", "noproc_aux_cov_it2"]
    for arm in order + sorted(set(arms) - set(order)):
        runs = arms.get(arm)
        if not runs:
            continue
        cells = [ms([r["test"][g]["acc"] for r in runs]) for g in REGS]
        ch = "—"
        if "chain" in runs[0]["test"]["iid"]:
            ch = " / ".join(f"{st.mean(r['test'][g]['chain'] for r in runs):.1f}" for g in ("iid", "ood_coeff", "ood_tree"))
        L.append(f"| `{arm}` | {sorted(r['seed'] for r in runs)} | {runs[0]['params']:,} | " + " | ".join(cells)
                 + f" | {ch} | {st.mean(r['elapsed_s'] for r in runs):.0f} |")
    if arms.get("alg"):
        L += ["", "## Tanı (`alg`, 3 tohum ort.)", "", "| rejim | doğruluk | zincir | sembolik-yürütme | durma | >64 yuva | taşma | oracle-program tavanı |",
              "|---|---|---|---|---|---|---|---|"]
        for g in REGS:
            rr = arms["alg"]
            cei = [r["test_ceiling_oracle_program"][g] for r in rr if r.get("test_ceiling_oracle_program")]
            L.append(f"| {g} | " + " | ".join(f"{st.mean(r['test'][g][k] for r in rr):.2f}" for k in ("acc", "chain", "sym", "halt", "too_long", "ovf"))
                     + f" | {st.mean(cei):.2f} |")
        L += ["", "Test ∩ eğitim (ilk 1.500 adım) metin çakışması: "
              + json.dumps({r["seed"]: r["test_in_train_first1500"] for r in arms["alg"]})]
    # kapılar
    L += ["", "## Kapılar (DESIGN §6)", ""]
    a = arms.get("alg", [])
    ctrl = [k for k in ("noproc", "noproc_aux", "v5d_cinar_semantic_proto", "v5d_cinar_ce_only", "v5d_transformer_math") if arms.get(k)]
    if a and len(a) == 3 and all(len(arms[k]) == 3 for k in ctrl) and len(ctrl) == 5:
        c = mean_acc(a, "ood_coeff")
        best = max((mean_acc(arms[k], "ood_coeff"), k) for k in ctrl)
        i = mean_acc(a, "iid")
        g1, g2, g3 = c >= 80, c - best[0] >= 30, i >= 95
        L.append(f"* G7-1 alg ood_coeff {c:.2f} ≥ 80 → {'PASS' if g1 else 'FAIL'}")
        L.append(f"* G7-2 alg − en iyi kontrol ({best[1]} {best[0]:.2f}) = {c - best[0]:+.2f} ≥ 30 → {'PASS' if g2 else 'FAIL'}")
        L.append(f"* G7-3 alg iid {i:.2f} ≥ 95 → {'PASS' if g3 else 'FAIL'}")
        L.append(f"* **Karar: {'PASS' if (g1 and g2 and g3) else ('PARTIAL' if g2 else 'FAIL')}**")
    else:
        L.append("* Eksik koşu: kapılar henüz hesaplanmadı.")
    ac = arms.get("alg_cov", [])
    cc = [k for k in ("noproc_cov", "noproc_aux_cov") if arms.get(k)]
    if len(ac) == 3 and len(cc) == 2 and all(len(arms[k]) == 3 for k in cc):
        t = mean_acc(ac, "ood_tree")
        best = max((mean_acc(arms[k], "ood_tree"), k) for k in cc)
        L.append(f"* İkincil G7-4: alg_cov ood_tree {t:.2f} (≥ 80) ve − en iyi cov kontrol ({best[1]} {best[0]:.2f}) = "
                 f"{t - best[0]:+.2f} (≥ 30) → {'PASS' if (t >= 80 and t - best[0] >= 30) else 'FAIL'}")
    # iterasyon 2 (DESIGN Ek 1): alg_it2 vs {noproc, noproc_aux_it2, V5-D x3}; G7-4: alg_cov_it2 vs {noproc_cov, noproc_aux_cov_it2}
    a2 = arms.get("alg_it2", [])
    c2 = [k for k in ("noproc", "noproc_aux_it2", "v5d_cinar_semantic_proto", "v5d_cinar_ce_only", "v5d_transformer_math") if arms.get(k)]
    if len(a2) == 3 and len(c2) == 5 and all(len(arms[k]) == 3 for k in c2):
        c = mean_acc(a2, "ood_coeff")
        best = max((mean_acc(arms[k], "ood_coeff"), k) for k in c2)
        i = mean_acc(a2, "iid")
        g1, g2, g3 = c >= 80, c - best[0] >= 30, i >= 95
        L += ["", "### İterasyon 2 (DESIGN Ek 1; sonuçlardan sonra tanımlandı)", ""]
        L.append(f"* G7-1 alg_it2 ood_coeff {c:.2f} ≥ 80 → {'PASS' if g1 else 'FAIL'}")
        L.append(f"* G7-2 alg_it2 − en iyi kontrol ({best[1]} {best[0]:.2f}) = {c - best[0]:+.2f} ≥ 30 → {'PASS' if g2 else 'FAIL'}")
        L.append(f"* G7-3 alg_it2 iid {i:.2f} ≥ 95 → {'PASS' if g3 else 'FAIL'}")
        L.append(f"* **Karar (iterasyon 2): {'PASS' if (g1 and g2 and g3) else ('PARTIAL' if g2 else 'FAIL')}**")
    ac2 = arms.get("alg_cov_it2", [])
    cc2 = [k for k in ("noproc_cov", "noproc_aux_cov_it2") if arms.get(k)]
    if len(ac2) == 3 and len(cc2) == 2 and all(len(arms[k]) == 3 for k in cc2):
        t = mean_acc(ac2, "ood_tree")
        best = max((mean_acc(arms[k], "ood_tree"), k) for k in cc2)
        L.append(f"* İkincil G7-4 (iterasyon 2): alg_cov_it2 ood_tree {t:.2f} (≥ 80) ve − en iyi cov kontrol ({best[1]} {best[0]:.2f}) = "
                 f"{t - best[0]:+.2f} (≥ 30) → {'PASS' if (t >= 80 and t - best[0] >= 30) else 'FAIL'}")
    txt = "\n".join(L) + "\n"
    open(os.path.join(R, "SUMMARY.md"), "w", encoding="utf-8").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
