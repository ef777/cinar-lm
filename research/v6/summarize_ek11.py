r"""V6-0 Ek 11 özeti: ham JSON'lardan kapılar G11-1..G11-6, hüküm, V3 doğrulamasıyla seçim (ön kayıt DESIGN_V6_0.md Ek 11).

Çıktı: results/v6/v6_0/EK11_SUMMARY.{json,md}. Eksik JSON'lar "yok" yazılır (koşu sürerken de çalışır).
"""
from __future__ import annotations

import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RR = os.path.join(ROOT, "results", "v6", "v6_0")
P8 = os.path.join(RR, "p8_integrated")
SEEDS = (6, 7, 8)
TAG = "_ek11"
REG = ("ood", "free_seen_ood", "ci_val_iid", "ci_val_ood", "ci_new_iid", "ci_new_ood", "fr_new_iid", "fr_new_ood")
KEYS = ("bridge", "bridge@oracle", "randproc", "noproc_e2e", "lm_only")


def load(name):
    p = os.path.join(P8, name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 2) if xs else None


def main():
    bases = {s: load(f"ek11_test_base_ek10_s{s}.json") for s in SEEDS}
    btab = {s: j["results"]["base_bridge"] for s, j in bases.items() if j}
    bmean = {r: mean([btab[s].get(r) for s in btab]) for r in REG} if btab else {}
    runs = {s: load(f"ek11_test{TAG}_s{s}.json") for s in SEEDS}
    trains = {s: load(f"p8b_train{TAG}_s{s}.json") for s in SEEDS}
    tab = {s: {k: {r: j["results"][k].get(r) for r in REG} for k in KEYS} for s, j in runs.items() if j}
    done = [s for s in SEEDS if s in tab]
    m = {k: {r: mean([tab[s][k][r] for s in done]) for r in REG} for k in KEYS} if done else {}
    gates = {}
    if len(done) == 3 and len(btab) == 3:
        b = m["bridge"]
        ctrl = max(m["randproc"]["ci_new_ood"], m["noproc_e2e"]["ci_new_ood"])
        gates = {"G11-1 ci_new_iid>=90": b["ci_new_iid"] >= 90.0,
                 "G11-2 ci_new_ood>=70": b["ci_new_ood"] >= 70.0,
                 "G11-3 ci_new_ood-max(ctrl)>=30": round(b["ci_new_ood"] - ctrl, 2) >= 30.0,
                 "G11-4 ood>=95": b["ood"] >= 95.0,
                 "G11-5 free_seen_ood>=95": b["free_seen_ood"] >= 95.0,
                 "G11-6 ci_new_iid-Ek10>=5": round(b["ci_new_iid"] - bmean["ci_new_iid"], 2) >= 5.0}
        keep = gates["G11-4 ood>=95"] and gates["G11-5 free_seen_ood>=95"] and gates["G11-6 ci_new_iid-Ek10>=5"]
        if all(gates.values()):
            verdict = "PASS"
        elif keep and b["ci_new_iid"] >= 80.0:
            verdict = "PARTIAL"
        else:
            verdict = "FAIL"
    else:
        verdict = f"bekliyor ({len(done)}/3 tohum, taban {len(btab)}/3)"
    cand = []
    for s, t in trains.items():
        if t and t.get("history"):
            v = t["history"][-1]["val"]["bridge"]
            cand.append((-(v.get("ci_val_ood") or 0.0), -(v.get("ood") or 0.0), s, v.get("ci_val_ood"), v.get("ood"), t["elapsed_s"]))
    cand.sort()
    sel = cand[0][2] if len(cand) == 3 else None
    out = {"seeds_done": done, "per_seed": tab, "mean": m, "gates": gates, "verdict": verdict,
           "base_ek10_per_seed": btab, "base_ek10_mean": bmean,
           "val_selection": [{"seed": c[2], "val_ci_val_ood": c[3], "val_ood": c[4], "elapsed_s": c[5]} for c in cand],
           "selected": f"p8b_bridge{TAG}_s{sel}" if sel is not None else None,
           "selected_test": tab.get(sel, {}).get("bridge") if sel is not None else None}
    json.dump(out, open(os.path.join(RR, "EK11_SUMMARY.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    hdr = "| | " + " | ".join(REG) + " |"
    sep = "|---" * (len(REG) + 1) + "|"
    L = ["# V6-0 Ek 11 — çekim çeşitliliği (`_ek11`; otomatik özet, ham JSON'dan)", "",
         f"Hüküm: **{verdict}**  ·  tamamlanan tohumlar: {done}", "",
         "Ana ölçüt test aileleri T5–T7 (`ci_new_*`: görülmemiş çekim türleri -ArAk, -DIktAn sonra, geçmiş 3. tekil); "
         "`fr_new_*` Ek 10 testi (ikincil).", ""]
    if btab:
        L += ["## Taban: Ek 10 köprüleri (aynı test soruları)", "", hdr, sep]
        for s in sorted(btab):
            L.append(f"| _ek10_s{s} | " + " | ".join(str(btab[s].get(r)) for r in REG) + " |")
        L.append("| ortalama | " + " | ".join(str(bmean.get(r)) for r in REG) + " |")
        L.append("")
    if done:
        L += ["## `_ek11` (3 tohum ortalaması)", "", hdr, sep]
        for k, v in m.items():
            L.append(f"| {k} | " + " | ".join(str(v[r]) for r in REG) + " |")
        L += ["", "Tohum başına köprü:", "", hdr, sep]
        for s in done:
            L.append(f"| s{s} | " + " | ".join(str(tab[s]["bridge"][r]) for r in REG) + " |")
        L.append("")
    if gates:
        L += ["## Kapılar", ""] + [f"- {k}: {'TUTTU' if v else 'TUTMADI'}" for k, v in gates.items()] + [""]
    if cand:
        L += ["## Doğrulamayla seçim (son adım `ci_val_ood`, V3a/V3c/V3d)", ""]
        L += [f"- s{c[2]}: val ci_val_ood {c[3]}, val ood {c[4]} ({c[5]:.0f} s)" for c in cand]
        if sel is not None:
            L += ["", f"Seçilen: **`p8b_bridge{TAG}_s{sel}`**; testi: {tab.get(sel, {}).get('bridge')}"]
        L.append("")
    open(os.path.join(RR, "EK11_SUMMARY.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
