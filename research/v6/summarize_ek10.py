r"""V6-0 Ek 10 özeti: ham JSON'lardan kapılar G10-1..G10-5, hüküm, V2 doğrulamasıyla seçim (ön kayıt DESIGN_V6_0.md Ek 10).

Çıktı: results/v6/v6_0/EK10_SUMMARY.{json,md}. Eksik JSON'lar "yok" yazılır (koşu sürerken de çalışır).
"""
from __future__ import annotations

import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RR = os.path.join(ROOT, "results", "v6", "v6_0")
P8 = os.path.join(RR, "p8_integrated")
SEEDS = (6, 7, 8)
TAG = "_ek10"
REG = ("ood", "free_seen_ood", "free_new_iid", "free_new_ood", "fr_val_ood", "fr_new_iid", "fr_new_ood")
KEYS = ("bridge", "bridge@oracle", "randproc", "noproc_e2e", "lm_only")


def load(name):
    p = os.path.join(P8, name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 2) if xs else None


def main():
    base = load("ek10_test_base_ek8_s8.json")
    runs = {s: load(f"ek10_test{TAG}_s{s}.json") for s in SEEDS}
    trains = {s: load(f"p8b_train{TAG}_s{s}.json") for s in SEEDS}
    tab = {s: {k: {r: j["results"][k].get(r) for r in REG} for k in KEYS} for s, j in runs.items() if j}
    done = [s for s in SEEDS if s in tab]
    m = {k: {r: mean([tab[s][k][r] for s in done]) for r in REG} for k in KEYS} if done else {}
    gates = {}
    if len(done) == 3:
        b = m["bridge"]
        ctrl = max(m["randproc"]["fr_new_ood"], m["noproc_e2e"]["fr_new_ood"])
        gates = {"G10-1 fr_new_ood>=80": b["fr_new_ood"] >= 80.0,
                 "G10-2 fr_new_ood-max(ctrl)>=30": round(b["fr_new_ood"] - ctrl, 2) >= 30.0,
                 "G10-3 fr_new_iid>=90": b["fr_new_iid"] >= 90.0,
                 "G10-4 ood>=95": b["ood"] >= 95.0,
                 "G10-5 free_seen_ood>=95": b["free_seen_ood"] >= 95.0}
        reg_ok = gates["G10-4 ood>=95"] and gates["G10-5 free_seen_ood>=95"]
        if all(gates.values()):
            verdict = "PASS"
        elif reg_ok and b["fr_new_ood"] >= 50.0 and b["fr_new_iid"] >= 80.0:
            verdict = "PARTIAL"
        else:
            verdict = "FAIL"
    else:
        verdict = f"bekliyor ({len(done)}/3 tohum)"
    cand = []
    for s, t in trains.items():
        if t and t.get("history"):
            v = t["history"][-1]["val"]["bridge"]
            cand.append((-(v.get("fr_val_ood") or 0.0), -(v.get("ood") or 0.0), s, v.get("fr_val_ood"), v.get("ood"), t["elapsed_s"]))
    cand.sort()
    sel = cand[0][2] if len(cand) == 3 else None
    out = {"seeds_done": done, "per_seed": tab, "mean": m, "gates": gates, "verdict": verdict,
           "val_selection": [{"seed": c[2], "val_fr_val_ood": c[3], "val_ood": c[4], "elapsed_s": c[5]} for c in cand],
           "selected": f"p8b_bridge{TAG}_s{sel}" if sel is not None else None,
           "selected_test": tab.get(sel, {}).get("bridge") if sel is not None else None,
           "base_ek8_s8": {k: base["results"][k] for k in ("base_bridge", "base_bridge@oracle", "lm_only")} if base else None}
    json.dump(out, open(os.path.join(RR, "EK10_SUMMARY.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    hdr = "| | " + " | ".join(REG) + " |"
    sep = "|---" * (len(REG) + 1) + "|"
    L = ["# V6-0 Ek 10 — argüman çerçevesi dilbilgisi (`_ek10`; otomatik özet, ham JSON'dan)", "",
         f"Hüküm: **{verdict}**  ·  tamamlanan tohumlar: {done}", "",
         "Ana ölçüt yeni test aileleri T3–T4 (`fr_new_*`, 2–4 değişken); `free_new_*` eski T1–T2 (ikincil).", ""]
    if base:
        L += ["## Taban: Ek 8'in seçilen köprüsü `_ek8_s8` (aynı test soruları)", "", hdr, sep]
        for k in ("base_bridge", "base_bridge@oracle", "lm_only"):
            L.append(f"| {k} | " + " | ".join(str(base["results"][k].get(r)) for r in REG) + " |")
        L.append("")
    if done:
        L += ["## `_ek10` (3 tohum ortalaması)", "", hdr, sep]
        for k, v in m.items():
            L.append(f"| {k} | " + " | ".join(str(v[r]) for r in REG) + " |")
        L += ["", "Tohum başına köprü:", "", hdr, sep]
        for s in done:
            L.append(f"| s{s} | " + " | ".join(str(tab[s]["bridge"][r]) for r in REG) + " |")
        L.append("")
    if gates:
        L += ["## Kapılar", ""] + [f"- {k}: {'TUTTU' if v else 'TUTMADI'}" for k, v in gates.items()] + [""]
    if cand:
        L += ["## Doğrulamayla seçim (son adım `fr_val_ood`, V2 ailesi)", ""]
        L += [f"- s{c[2]}: val fr_val_ood {c[3]}, val ood {c[4]} ({c[5]:.0f} s)" for c in cand]
        if sel is not None:
            L += ["", f"Seçilen: **`p8b_bridge{TAG}_s{sel}`**; testi: {tab.get(sel, {}).get('bridge')}"]
        L.append("")
    open(os.path.join(RR, "EK10_SUMMARY.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
