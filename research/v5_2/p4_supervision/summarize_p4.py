"""P4 özet: ön kayıtlı kapılar (DESIGN.md §5 G4-1/G4-2 + Ek 1 G4-F0) ve raporlanan ölçüler (G4-3, G4-D, G4-G).

Yalnız ham JSON okur (results/v5_2/p4_supervision/p4_*_s*.json); elle sayı yok. Yöntem seçimleri DOĞRULAMA M'sine göre
(3 tohum ortalaması), kapılar TEST'te (3 tohum ortalaması). Sabit-cevap tabanı test üreteci yeniden örneklenerek hesaplanır.

    python research/v5_2/p4_supervision/summarize_p4.py [--no_const]
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import random
import re
import statistics as stt
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
R = os.path.join(REPO, "results", "v5_2", "p4_supervision")
M_CELLS = [("python", "iid"), ("python", "len32"), ("turkish", "iid"), ("turkish", "len32")]
REGS = ("iid", "len32", "len64", "struct", "num")
FMTS = ("python", "turkish")


def load():
    runs = collections.defaultdict(dict)        # (method, fs) -> {seed: rec}
    for fn in sorted(glob.glob(os.path.join(R, "p4_*_s[0-9].json"))):
        m = re.match(r"p4_([a-z]+)_f(\d{3})_s(\d)\.json$", os.path.basename(fn))
        if not m:
            continue
        rec = json.load(open(fn, encoding="utf-8"))
        runs[(m.group(1), m.group(2))][int(m.group(3))] = rec
    return runs


def cellM(d, key="hard"):
    return stt.mean(d[f"{key}_{f}_{r}"] for f, r in M_CELLS)


def agg(runs, k, split, key="hard"):
    xs = [cellM(rec[split], key) for rec in runs.get(k, {}).values()]
    return (stt.mean(xs), (stt.pstdev(xs) if len(xs) > 1 else 0.0), len(xs)) if xs else (None, None, 0)


def fmt(v):
    return "—" if v is None else f"{v:.2f}"


def const_baseline():
    from research.v5.v5g_bridge.bridge import REGIMES, DigitTokenizer, make_samples, render_sample
    from research.v5_2.p4_supervision.train_p4 import SEED_TEST
    tk = DigitTokenizer()
    out = {}
    for reg in REGS:
        L, Rr, lo, hi, st = REGIMES[reg]
        for f in FMTS:
            rng = random.Random(SEED_TEST + 7919 * list(REGIMES).index(reg) + (0 if f == "python" else 1))
            tg = [render_sample(s, f, tk).target for s in make_samples(rng, 256, L, Rr, lo, hi, st)]
            out[f"{f}_{reg}"] = round(100.0 * collections.Counter(tg).most_common(1)[0][1] / len(tg), 2)
    out["M"] = round(stt.mean(out[f"{f}_{r}"] for f, r in M_CELLS), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no_const", action="store_true")
    a = ap.parse_args()
    runs = load()
    lines, gates = [], {}
    ref = ("lab", "100")
    Mref, _, nref = agg(runs, ref, "test")
    Zref, _, _ = agg(runs, ref, "test", "chain")
    lines.append("# P4 ÖZET (otomatik; `summarize_p4.py`, ham JSON)\n")
    lines.append(f"Referans `lab f=1,0`: M = {fmt(Mref)}, Z = {fmt(Zref)} (n tohum = {nref}).\n")
    # Tablo: tüm koşullar
    lines.append("| yöntem | f | tohum | val M | test M (±σ) | test Z | spurious (M hücreleri) | len64 | struct | num |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    order = sorted(runs, key=lambda k: (-int(k[1]), k[0]))
    for k in order:
        vM, _, n = agg(runs, k, "val")
        tM, tS, _ = agg(runs, k, "test")
        tZ, _, _ = agg(runs, k, "test", "chain")
        sp, _, _ = agg(runs, k, "test", "spurious")
        ex = {r: stt.mean(stt.mean(rec["test"][f"hard_{f}_{r}"] for f in FMTS) for rec in runs[k].values())
              for r in ("len64", "struct", "num")}
        lines.append(f"| {k[0]} | {int(k[1]) / 100:.2f} | {n} | {fmt(vM)} | {fmt(tM)} ± {fmt(tS)} | {fmt(tZ)} | {fmt(sp)} | "
                     f"{ex['len64']:.1f} | {ex['struct']:.1f} | {ex['num']:.1f} |")
    lines.append("")
    # G4-1 / G4-2: f=0,1 yöntem seçimi doğrulamadan
    cands = [(m, agg(runs, (m, "010"), "val")[0]) for m in ("lab", "self", "evst", "final") if agg(runs, (m, "010"), "val")[2] == 3]
    if cands and Mref is not None:
        sel = max(cands, key=lambda x: x[1])[0]
        sM = agg(runs, (sel, "010"), "test")[0]
        sZ = agg(runs, (sel, "010"), "test", "chain")[0]
        g1 = sM >= 0.9 * Mref
        g2 = sZ >= 0.9 * Zref
        gates["G4-1"] = {"status": "PASS" if g1 else "FAIL", "values": {"selected": sel, "M": sM, "thr": 0.9 * Mref}}
        gates["G4-2"] = {"status": "PASS" if g2 else "FAIL", "values": {"selected": sel, "Z": sZ, "thr": 0.9 * Zref}}
        verdict = "PASS" if (g1 and g2) else ("PARTIAL" if g1 else "FAIL")
        gates["P4"] = {"status": verdict, "values": {"cands_valM": dict(cands)}}
        lines.append(f"**Yöntem seçimi (f=0,1, doğrulama M):** {', '.join(f'{m} {v:.2f}' for m, v in cands)} → **{sel}**")
        lines.append(f"* **G4-1** M {sM:.2f} ≥ 0,9×{Mref:.2f} = {0.9 * Mref:.2f} → **{gates['G4-1']['status']}**")
        lines.append(f"* **G4-2** Z {sZ:.2f} ≥ 0,9×{Zref:.2f} = {0.9 * Zref:.2f} → **{gates['G4-2']['status']}**")
        lines.append(f"* **P4 hüküm (§5):** **{verdict}**\n")
    else:
        lines.append("G4-1/G4-2: eksik koşu (f=0,1 yöntemlerinde 3 tohum veya referans yok) → hüküm verilmedi.\n")
    # G4-F0
    c0 = [(m, agg(runs, (m, "000"), "val")[0]) for m in ("evst", "final") if agg(runs, (m, "000"), "val")[2] == 3]
    if c0 and Mref is not None:
        sel0 = max(c0, key=lambda x: x[1])[0]
        M0 = agg(runs, (sel0, "000"), "test")[0]
        Z0 = agg(runs, (sel0, "000"), "test", "chain")[0]
        ok = M0 >= 0.5 * Mref and Z0 >= 0.5 * Zref
        gates["G4-F0"] = {"status": "PASS" if ok else "FAIL", "values": {"selected": sel0, "M": M0, "Z": Z0,
                                                                          "thrM": 0.5 * Mref, "thrZ": 0.5 * Zref}}
        lines.append(f"**G4-F0 (yalnız nihai cevap, f=0; seçim doğrulamadan: {', '.join(f'{m} {v:.2f}' for m, v in c0)} → {sel0}):** "
                     f"M {M0:.2f} ≥ {0.5 * Mref:.2f} ve Z {Z0:.2f} ≥ {0.5 * Zref:.2f} → **{gates['G4-F0']['status']}**\n")
    else:
        lines.append("G4-F0: f=0 koşularında 3 tohum yok → hüküm verilmedi.\n")
    # G4-D eğrisi
    lines.append("**G4-D etiket bağımlılık eğrisi (test, tohum ort.)**\n")
    lines.append("| f | lab M | lab Z | lab spur | evst M | evst Z | evst spur | final M | final Z |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    curve = {}
    for fs in ("100", "050", "010", "002", "000"):
        row = {}
        for m in ("lab", "evst", "final"):
            row[m] = tuple(agg(runs, (m, fs), "test", key)[0] for key in ("hard", "chain", "spurious"))
        curve[fs] = row
        lines.append(f"| {int(fs) / 100:.2f} | " + " | ".join(fmt(row["lab"][i]) for i in range(3)) + " | "
                     + " | ".join(fmt(row["evst"][i]) for i in range(3)) + f" | {fmt(row['final'][0])} | {fmt(row['final'][1])} |")
    lines.append("")
    if Mref is not None:
        fstar = None
        for fs in ("000", "002", "010", "050", "100"):
            ms = [v for v in (curve[fs]["lab"][0], curve[fs]["evst"][0]) if v is not None]
            if ms and max(ms) >= 0.9 * Mref:
                fstar = int(fs) / 100
                break
        lines.append(f"* f* (M ≥ 0,9× referans olan en küçük f; lab ya da evst): **{fstar}**")
        for fs in ("002", "010"):
            ml, me = curve[fs]["lab"][0], curve[fs]["evst"][0]
            if ml is not None and me is not None and Mref - ml > 1e-9:
                lines.append(f"* ρ(f={int(fs) / 100:.2f}) = (M_evst − M_lab) / (M_lab(1,0) − M_lab) = "
                             f"({me:.2f} − {ml:.2f}) / ({Mref:.2f} − {ml:.2f}) = **{(me - ml) / (Mref - ml):.3f}**")
        lines.append("")
    # G4-G gradyan ve doğrulama istatistikleri
    lines.append("**G4-G (raporlanır): eğitim istatistikleri (son kayıt, tohum ort.)**\n")
    lines.append("| koşu | doğrulanma % | sözde-etiket zincir hassasiyeti % | ‖∇cevap‖/‖∇ayrıştırma‖ (eğitim boyunca medyan) | ilk val M (st=500) |")
    lines.append("|---|---:|---:|---:|---:|")
    for k in order:
        vers, precs, ratios, first = [], [], [], []
        for rec in runs[k].values():
            h = rec.get("history") or []
            if h:
                vers.append(h[-1].get("verified_pct_cum", 0.0))
                precs.append(h[-1].get("pseudo_chain_pct_cum", 0.0))
                rs = [x["gn_final"] / x["gn_parse"] for x in h if x.get("gn_parse", 0) > 0 and "gn_final" in x]
                if rs:
                    ratios.append(stt.median(rs))
                e = h[0]
                if all(f"hard_{f}_{r}" in e for f, r in M_CELLS):
                    first.append(cellM(e))
        lines.append(f"| {k[0]} f={int(k[1]) / 100:.2f} | {fmt(stt.mean(vers) if vers else None)} | {fmt(stt.mean(precs) if precs else None)} | "
                     f"{fmt(stt.mean(ratios) if ratios else None)} | {fmt(stt.mean(first) if first else None)} |")
    lines.append("")
    leak = {f"{k[0]}_f{k[1]}": max(sum(rec.get("test_in_train", {}).values()) for rec in runs[k].values()) for k in order}
    lines.append(f"Test∩eğitim program özeti (en kötü tohum, tüm hücreler toplamı): {leak}\n")
    if not a.no_const:
        cb = const_baseline()
        gates["const_baseline"] = {"status": "INFO", "values": cb}
        lines.append(f"Sabit-cevap tabanı (test, en sık cevap oranı): M hücreleri ort. **{cb['M']:.2f}**; " +
                     ", ".join(f"{k} {v:.1f}" for k, v in cb.items() if k != "M") + "\n")
    out = {"runs": {f"{k[0]}_f{k[1]}": sorted(runs[k]) for k in order}, "gates": gates,
           "curve": {fs: {m: v for m, v in row.items()} for fs, row in curve.items()}}
    open(os.path.join(R, "SUMMARY_P4.md"), "w", encoding="utf-8").write("\n".join(lines))
    json.dump(out, open(os.path.join(R, "SUMMARY_P4.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
