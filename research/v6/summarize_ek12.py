r"""V6-0 Ek 12 özeti: ham JSON'lardan kapılar G12-1..G12-6, hüküm, V5 doğrulamasıyla seçim (ön kayıt DESIGN_V6_0.md Ek 12).

Çıktı: results/v6/v6_0/EK12_SUMMARY.{json,md}. Eksik JSON'lar "yok" yazılır (koşu sürerken de çalışır).
"""
from __future__ import annotations

import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RR = os.path.join(ROOT, "results", "v6", "v6_0")
P8 = os.path.join(RR, "p8_integrated")
SEEDS = (6, 7, 8)
TAG = "_ek12"
REG = ("ood", "free_seen_ood", "lx_val_ood", "lx_new_iid", "lx_new_ood", "lx_held_iid", "lx_held_ood",
       "free_new_iid", "free_new_ood", "fr_new_iid", "fr_new_ood", "ci_new_iid", "ci_new_ood")
KEYS = ("bridge", "bridge@oracle", "randproc", "noproc_e2e", "lm_only")
HAND_BASES = ("p8b_bridge_ek8_s8", "p8b_bridge_ek10_s6", "p8b_bridge_ws0_s4")


def load(name):
    p = os.path.join(P8, name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 2) if xs else None


def main():
    bj = load("ek12_test_base_ek8_s8.json")
    base = bj["results"]["base_bridge"] if bj else {}
    runs = {s: load(f"ek12_test{TAG}_s{s}.json") for s in SEEDS}
    trains = {s: load(f"p8b_train{TAG}_s{s}.json") for s in SEEDS}
    tab = {s: {k: {r: j["results"][k].get(r) for r in REG} for k in KEYS} for s, j in runs.items() if j}
    done = [s for s in SEEDS if s in tab]
    m = {k: {r: mean([tab[s][k][r] for s in done]) for r in REG} for k in KEYS} if done else {}
    hj = load("ek12_hand.json")
    hand = {k: (v["bridge"], v["lm_only"]) for k, v in hj["results"].items()} if hj else {}
    h_ek12 = [hand[f"p8b_bridge{TAG}_s{s}"] for s in SEEDS if f"p8b_bridge{TAG}_s{s}" in hand]
    h_b, h_lm = (mean([h[0] for h in h_ek12]), mean([h[1] for h in h_ek12])) if h_ek12 else (None, None)
    gates = {}
    if len(done) == 3 and len(h_ek12) == 3:
        b = m["bridge"]
        ctrl = max(m["randproc"]["lx_new_ood"], m["noproc_e2e"]["lx_new_ood"])
        gates = {"G12-1 lx_new_iid>=90": b["lx_new_iid"] >= 90.0,
                 "G12-2 lx_new_ood>=70": b["lx_new_ood"] >= 70.0,
                 "G12-3 lx_new_ood-max(ctrl)>=30": round(b["lx_new_ood"] - ctrl, 2) >= 30.0,
                 "G12-4 ood>=95": b["ood"] >= 95.0,
                 "G12-5 free_seen_ood>=95": b["free_seen_ood"] >= 95.0,
                 "G12-6 H12>=75 ve H12-lm>=30": h_b >= 75.0 and round(h_b - h_lm, 2) >= 30.0}
        keep = gates["G12-4 ood>=95"] and gates["G12-5 free_seen_ood>=95"]
        if all(gates.values()):
            verdict = "PASS"
        elif keep and b["lx_new_iid"] >= 80.0 and h_b >= 60.0:
            verdict = "PARTIAL"
        else:
            verdict = "FAIL"
    else:
        verdict = f"bekliyor ({len(done)}/3 tohum, H12 {len(h_ek12)}/3)"
    cand = []
    for s, t in trains.items():
        if t and t.get("history"):
            v = t["history"][-1]["val"]["bridge"]
            cand.append((-(v.get("lx_val_ood") or 0.0), -(v.get("ood") or 0.0), s, v.get("lx_val_ood"), v.get("ood"), t["elapsed_s"]))
    cand.sort()
    sel = cand[0][2] if len(cand) == 3 else None
    out = {"seeds_done": done, "per_seed": tab, "mean": m, "gates": gates, "verdict": verdict, "base_ek8_s8": base,
           "hand": hand, "hand_ek12_mean": {"bridge": h_b, "lm_only": h_lm},
           "val_selection": [{"seed": c[2], "val_lx_val_ood": c[3], "val_ood": c[4], "elapsed_s": c[5]} for c in cand],
           "selected": f"p8b_bridge{TAG}_s{sel}" if sel is not None else None,
           "selected_test": tab.get(sel, {}).get("bridge") if sel is not None else None}
    json.dump(out, open(os.path.join(RR, "EK12_SUMMARY.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    hdr = "| | " + " | ".join(REG) + " |"
    sep = "|---" * (len(REG) + 1) + "|"
    L = ["# V6-0 Ek 12 — geniş fiil sözlüğü (`_ek12`; otomatik özet, ham JSON'dan)", "",
         f"Hüküm: **{verdict}**  ·  tamamlanan tohumlar: {done}", "",
         "Ana ölçüt test aileleri T8–T9 (`lx_new_*`: eğitim kökleri, görülmemiş bağlaç / soru / giriş) ve el yazısı H12 (40 soru). "
         "`lx_held_*` (T10) yeni tutulan kökler: kontrol, kapı değil. `free_new_*` / `fr_new_*` / `ci_new_*` (T1–T7): kökleri ve "
         "çekimleri artık eğitimde — yalnız KAPSAMA ölçümü, genelleme değil.", ""]
    if base:
        L += ["## Taban: serbest Türkçe köprüsü `_ek8_s8` (aynı test soruları)", "", hdr, sep,
              "| base_bridge | " + " | ".join(str(base.get(r)) for r in REG) + " |", ""]
    if done:
        L += ["## `_ek12` (3 tohum ortalaması)", "", hdr, sep]
        for k, v in m.items():
            L.append(f"| {k} | " + " | ".join(str(v[r]) for r in REG) + " |")
        L += ["", "Tohum başına köprü:", "", hdr, sep]
        for s in done:
            L.append(f"| s{s} | " + " | ".join(str(tab[s]["bridge"][r]) for r in REG) + " |")
        L.append("")
    if hand:
        L += ["## El yazısı H12 (40 soru; açgözlü üretim, dizge eşitliği)", "", "| köprü | köprü açık | yalnız dil modeli |",
              "|---|---|---|"] + [f"| {k} | {v[0]} | {v[1]} |" for k, v in hand.items()]
        L += ["", f"Ek 12 ortalaması: köprü {h_b}, yalnız dil modeli {h_lm}", ""]
    if gates:
        L += ["## Kapılar", ""] + [f"- {k}: {'TUTTU' if v else 'TUTMADI'}" for k, v in gates.items()] + [""]
    if cand:
        L += ["## Doğrulamayla seçim (son adım `lx_val_ood`, V5)", ""]
        L += [f"- s{c[2]}: val lx_val_ood {c[3]}, val ood {c[4]} ({c[5]:.0f} s)" for c in cand]
        if sel is not None:
            L += ["", f"Seçilen: **`p8b_bridge{TAG}_s{sel}`**; testi: {tab.get(sel, {}).get('bridge')}"]
        L.append("")
    open(os.path.join(RR, "EK12_SUMMARY.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
