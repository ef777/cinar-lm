r"""P2 H4 özet + ön kayıtlı kapılar (DESIGN §4), yalnız p2_test JSON'dan. Çıktı: results/v5_2/p2_core/SUMMARY.md"""
import json, os, statistics as st
R = os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "v5_2", "p2_core")
d = json.load(open(os.path.join(R, "p2_test_p2h4_and_refs.json"), encoding="utf-8"))
C = d["cores"]
KEYS = ("rand_L128", "rand_L256", "rand_L1024", "p1_iid", "p1_deep", "p1_deep_long", "p1_ladder", "p1_cascade")
L = ["# P2 — özet (TEST; ham JSON'dan otomatik)", "", f"Örneklem: {d['sets']}", ""]
for sn in ("snap0", "snap1"):
    L += [f"## {sn} ({'kapalı' if sn == 'snap0' else 'açık'})", "", "| çekirdek | exh64 GT/EQ hata | " + " | ".join(KEYS) + " | inv L128 / deep |",
          "|---|---|" + "---|" * len(KEYS) + "---|"]
    for k, v in C.items():
        ex = v["exh64"]; inv = v.get("invariance_snap0", {})
        L.append(f"| {k} | {ex['IF_GT_wrong_of_4096']}/{ex['IF_EQ_wrong_of_4096']} | " + " | ".join(f"{v[sn][x]:.1f}" for x in KEYS)
                 + f" | {inv.get('rand_L128', float('nan')):.1f} / {inv.get('p1_deep', float('nan')):.1f} |")
    L.append("")
H = [C[f"core_v2_p2h4_s{s}"] for s in range(3)]
q1 = all(h["exh64"]["IF_GT_wrong_of_4096"] == 0 and h["exh64"]["IF_EQ_wrong_of_4096"] == 0 for h in H)
m = lambda sn, k: st.mean(h[sn][k] for h in H)
sd = lambda sn, k: st.stdev(h[sn][k] for h in H)
q2 = m("snap0", "rand_L128") >= 95 and m("snap0", "rand_L1024") >= 85
q3 = all(m("snap1", k) >= 95 for k in ("p1_deep", "p1_ladder", "p1_cascade"))
L += ["## Kapılar (H4, 3 tohum)", "",
      f"* Q1 her tohum 0 hata: **{'PASS' if q1 else 'FAIL'}** (" + ", ".join(f"s{s} {h['exh64']['IF_GT_wrong_of_4096']}/{h['exh64']['IF_EQ_wrong_of_4096']}" for s, h in enumerate(H)) + ")",
      f"* Q2 snap kapalı L128 {m('snap0','rand_L128'):.2f} ± {sd('snap0','rand_L128'):.2f}, L1024 {m('snap0','rand_L1024'):.2f} ± {sd('snap0','rand_L1024'):.2f}: **{'PASS' if q2 else 'FAIL'}**",
      "* Q3 snap açık " + ", ".join(f"{k} {m('snap1',k):.2f} ± {sd('snap1',k):.2f}" for k in ("p1_deep", "p1_ladder", "p1_cascade")) + f": **{'PASS' if q3 else 'FAIL'}**"]
verdict = "PASS" if (q1 and q2 and q3) else ("PARTIAL" if (q2 or q3) else "FAIL")
L.append(f"* **Karar: {verdict}**")
open(os.path.join(R, "SUMMARY.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
