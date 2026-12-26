r"""P2-R özet (DESIGN_reliability.md): seçim (--select_only) ve kapılar R1/R2 + başlatma başına başarı oranı."""
import argparse
import json
import os

R = "results/v5_2/v52a_plus"
OUT = "results/v5_2/p2_core"
SEEDS = (10, 11, 12)


def runs(s):
    out = []
    for r in range(6):
        f = os.path.join(R, f"core_v2_pr_r{r}_s{s}.json")
        if os.path.exists(f):
            j = json.load(open(f, encoding="utf-8"))
            hb = j["history"][[h["step"] for h in j["history"]].index(j["best_step"])]
            out.append({"r": r, "name": f"core_v2_pr_r{r}_s{s}", "criterion_met": bool(j["criterion_met"]),
                        "val_score": sum(hb["val"].values()), "best_exh16": j["best_exh16"],
                        "exh64": j["exh64_generalization"], "elapsed_s": j["elapsed_s"]})
    return out


def main():
    import sys; sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--select_only", action="store_true")
    a = ap.parse_args()
    sel = {}
    for s in SEEDS:
        rr = runs(s)
        ok = [x for x in rr if x["criterion_met"]]
        sel[s] = (ok[0] if ok else max(rr, key=lambda x: x["val_score"])), rr
    if a.select_only:
        open(os.path.join(OUT, "reliability_selected.txt"), "w").write(",".join(sel[s][0]["name"] for s in SEEDS))
        print({s: sel[s][0]["name"] for s in SEEDS})
        return
    test = json.load(open(os.path.join(OUT, "p2_test_reliability.json"), encoding="utf-8"))["cores"]
    prev = ["cf_s0", "cf_s1", "cf_r1_s1", "cf_r2_s1", "cf_s2", "cf_r1_s2"]
    prev_ok = sum(sum(json.load(open(os.path.join(R, f"core_v2_{t}.json"), encoding="utf-8"))["exh64_generalization"].values()) == 0
                  for t in prev)
    allr = [x for s in SEEDS for x in sel[s][1]]
    perfect = sum(sum(x["exh64"].values()) == 0 for x in allr)
    lines = ["# P2-R özet (otomatik, `summarize_reliability.py`)", "",
             "| meta-tohum | başlatma (r: kriter, exh64 hata) | seçilen | R1 exh64 | R2 rand_L128 | R2 p1_deep |", "|---|---|---|---|---|---|"]
    r1 = r2 = 0
    for s in SEEDS:
        c, rr = sel[s]
        t = test[c["name"]]
        e = sum(t["exh64"].values())
        l128, deep = t["snap0"]["rand_L128"], t["snap0"]["p1_deep"]
        r1 += e == 0
        r2 += (l128 >= 95 and deep >= 95)
        hist = "; ".join(f"r{x['r']}: {'✓' if x['criterion_met'] else '✗'}, {sum(x['exh64'].values())}" for x in rr)
        lines.append(f"| {s} | {hist} | `{c['name']}` | {e} | {l128} | {deep} |")
    dec = "PASS" if (r1 == 3 and r2 == 3) else ("PARTIAL" if r1 == 2 else "FAIL")
    sec = sum(x["elapsed_s"] for x in allr)
    lines += ["", f"R1 (exh64 0 hata) {r1}/3 · R2 (rand_L128 ≥95 ve p1_deep ≥95) {r2}/3 → **{dec}**", "",
              f"Başlatma başına kusursuz oran: bu deney {perfect}/{len(allr)}, önceki `cf` {prev_ok}/{len(prev)}, "
              f"toplam {perfect + prev_ok}/{len(allr) + len(prev)}. Toplam CPU eğitim süresi {sec / 3600:.2f} sa "
              f"(ortalama {len(allr) / 3:.2f} başlatma / meta-tohum).",
              "", "Seçim ölçütü (0..15) ↔ 0..63 uyumu: " + ", ".join(
                  f"{x['name'][8:]} {'✓' if x['criterion_met'] else '✗'}/{'✓' if sum(x['exh64'].values()) == 0 else '✗'}" for x in allr)]
    open(os.path.join(OUT, "SUMMARY_reliability.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
