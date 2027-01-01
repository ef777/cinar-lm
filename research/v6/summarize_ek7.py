r"""V6-0 Ek 7 özeti: ham JSON'lardan kapılar G7-1..G7-5, hüküm, doğrulamayla seçim (ön kayıt research/v6/DESIGN_V6_0.md Ek 7).

Çıktı: results/v6/v6_0/EK7_SUMMARY.{json,md}. Eksik JSON'lar "yok" yazılır (koşu sürerken de çalışır).
"""
from __future__ import annotations

import argparse
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RR = os.path.join(ROOT, "results", "v6", "v6_0")
P8 = os.path.join(RR, "p8_integrated")
SEEDS = (6, 7, 8)
REG = ("ood", "free_seen_ood", "free_val_ood", "free_new_iid", "free_new_ood")


def load(name):
    p = os.path.join(P8, name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 2) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_ek7", help="_ek7 (Ek 7) veya _ek8 (Ek 8: bileşimsel havuz); kapılar aynı eşikler")
    a = ap.parse_args()
    tag, G = a.tag, "G" + a.tag[3:] + "-"
    base = load("ek7_test_base_ws0_s4.json")
    runs = {s: load(f"ek7_test{tag}_s{s}.json") for s in SEEDS}
    trains = {s: load(f"p8b_train{tag}_s{s}.json") for s in SEEDS}
    r0 = load("ek7_test_ek7r0_s6.json") if tag == "_ek7" else None
    tab = {}
    for s, j in runs.items():
        if j:
            R = j["results"]
            tab[s] = {k: {reg: R[k].get(reg) for reg in REG} for k in ("bridge", "bridge@oracle", "randproc", "noproc_e2e", "lm_only")}
    done = [s for s in SEEDS if s in tab]
    m = {k: {reg: mean([tab[s][k][reg] for s in done]) for reg in REG}
         for k in ("bridge", "bridge@oracle", "randproc", "noproc_e2e", "lm_only")} if done else {}
    gates = {}
    if len(done) == 3:
        b = m["bridge"]
        ctrl = max(m["randproc"]["free_new_ood"], m["noproc_e2e"]["free_new_ood"])
        gates = {G + "1 free_new_ood>=80": b["free_new_ood"] >= 80.0,
                 G + "2 free_new_ood-max(ctrl)>=30": round(b["free_new_ood"] - ctrl, 2) >= 30.0,
                 G + "3 free_new_iid>=90": b["free_new_iid"] >= 90.0,
                 G + "4 ood>=95": b["ood"] >= 95.0,
                 G + "5 free_seen_ood>=95": b["free_seen_ood"] >= 95.0}
        if all(gates.values()):
            verdict = "PASS"
        elif gates[G + "4 ood>=95"] and gates[G + "5 free_seen_ood>=95"] and b["free_new_ood"] >= 50.0:
            verdict = "PARTIAL"
        else:
            verdict = "FAIL"
    else:
        verdict = f"bekliyor ({len(done)}/3 tohum)"
    # seçim: son adım doğrulama free_val_ood (eşitlikte doğrulama ood, sonra küçük tohum)
    cand = []
    for s, t in trains.items():
        if t and t.get("history"):
            v = t["history"][-1]["val"]["bridge"]
            cand.append((-(v.get("free_val_ood") or 0.0), -(v.get("ood") or 0.0), s, v.get("free_val_ood"), v.get("ood"), t["elapsed_s"]))
    cand.sort()
    sel = cand[0][2] if len(cand) == 3 else None
    out = {"seeds_done": done, "per_seed": tab, "mean": m, "gates": gates, "verdict": verdict,
           "val_selection": [{"seed": c[2], "val_free_val_ood": c[3], "val_ood": c[4], "elapsed_s": c[5]} for c in cand],
           "selected": f"p8b_bridge{tag}_s{sel}" if sel is not None else None,
           "selected_test": tab.get(sel, {}).get("bridge") if sel is not None else None,
           "base_ws0_s4": {k: base["results"][k] for k in ("base_bridge", "base_bridge@oracle", "lm_only")} if base else None,
           "diag_rule0_s6": {k: r0["results"][k] for k in ("bridge", "bridge@oracle", "randproc", "noproc_e2e")} if r0 else None}
    name = "EK" + tag[3:]
    json.dump(out, open(os.path.join(RR, name + "_SUMMARY.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    L = [f"# V6-0 {name.replace('EK', 'Ek ')} — serbest Türkçe biçimler (`{tag}`; otomatik özet, ham JSON'dan)", "",
         f"Hüküm: **{verdict}**  ·  tamamlanan tohumlar: {done}", ""]
    hdr = "| | " + " | ".join(REG) + " |"
    sep = "|---" * (len(REG) + 1) + "|"
    if base:
        L += ["## Taban: Ek 7 öncesi köprü `_ws0_s4` (aynı test soruları)", "", hdr, sep]
        for k in ("base_bridge", "base_bridge@oracle", "lm_only"):
            L.append(f"| {k} | " + " | ".join(str(base["results"][k].get(r)) for r in REG) + " |")
        L.append("")
    if done:
        L += [f"## `{tag}` (3 tohum ortalaması)", "", hdr, sep]
        for k, v in m.items():
            L.append(f"| {k} | " + " | ".join(str(v[r]) for r in REG) + " |")
        L += ["", "Tohum başına köprü:", "", hdr, sep]
        for s in done:
            L.append(f"| s{s} | " + " | ".join(str(tab[s]["bridge"][r]) for r in REG) + " |")
        L.append("")
    if gates:
        L += ["## Kapılar", ""] + [f"- {k}: {'TUTTU' if v else 'TUTMADI'}" for k, v in gates.items()] + [""]
    if cand:
        L += ["## Doğrulamayla seçim (son adım `free_val_ood`, V1 ailesi, n=128)", ""]
        L += [f"- s{c[2]}: val free_val_ood {c[3]}, val ood {c[4]} ({c[5]:.0f} s)" for c in cand]
        if sel is not None:
            L += ["", f"Seçilen: **`p8b_bridge{tag}_s{sel}`**; testi: {tab.get(sel, {}).get('bridge')}"]
        L.append("")
    if r0:
        L += ["## Teşhis: ad önseli rule 0, tohum 6 (`_ek7r0`; kapı değil)", "", hdr, sep]
        for k in ("bridge", "bridge@oracle", "randproc", "noproc_e2e"):
            L.append(f"| {k} | " + " | ".join(str(r0["results"][k].get(r)) for r in REG) + " |")
        L.append("")
    open(os.path.join(RR, name + "_SUMMARY.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
