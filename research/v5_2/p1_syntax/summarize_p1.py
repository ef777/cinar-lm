r"""P1 pilot özeti: ham JSON -> results/v5_2/p1_syntax/SUMMARY.md (tablolar ve K1–K3 kapıları elle kopyalanmaz)."""
from __future__ import annotations

import glob
import json
import os
import statistics as st

RES = os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "v5_2", "p1_syntax")
REGS = ("iid", "long_block", "deep", "deep_long", "ladder", "cascade")
VARIANTS = ("flat", "flat_cov", "softstack", "counter", "counter_ctx", "counter2", "counter2_ctx")


def load(v):
    rs = []
    for f in sorted(glob.glob(os.path.join(RES, f"p1_{v}_s[0-9].json"))):
        rs.append(json.load(open(f, encoding="utf-8")))
    return rs


def ms(xs):
    if not xs:
        return "—"
    if len(xs) == 1:
        return f"{xs[0]:.1f}"
    return f"{st.mean(xs):.1f} ± {st.stdev(xs):.1f}"


def main():
    lines = ["# P1 pilot — özet (ham JSON'dan otomatik)", "",
             "Test kümesi, n=256/rejim; değerler program başına `seg_exact` (%), ortalama ± örneklem std (tohum sayısı parantezde).", ""]
    lines.append("| Varyant (tohum) | " + " | ".join(REGS) + " | param |")
    lines.append("|---|" + "---|" * (len(REGS) + 1))
    means = {}
    for v in VARIANTS:
        rs = load(v)
        if not rs:
            continue
        row = [f"`{v}` ({len(rs)})"]
        for reg in REGS:
            xs = [r["test"][reg]["seg_exact"] for r in rs]
            means[(v, reg)] = st.mean(xs)
            row.append(ms(xs))
        row.append(str(rs[0].get("params", "")))
        lines.append("| " + " | ".join(row) + " |")
    rule = load("rule")
    if rule:
        lines.append("| `rule` (eğitimsiz, yalnız sayım) | " + " | ".join(f"{rule[0]['test'][r]['seg_exact']:.1f}" for r in REGS) + " | 0 |")
    lines += ["", "## Sayım doğruluğu (gerçek sayım değerine göre, `deep`+`cascade` birleşik değil; `cascade` rejimi)", ""]
    vals = list(range(1, 9))
    lines.append("| Varyant | " + " | ".join(f"n={k}" for k in vals) + " |")
    lines.append("|---|" + "---|" * len(vals))
    for v in VARIANTS:
        rs = load(v)
        if not rs:
            continue
        row = [f"`{v}`"]
        for k in vals:
            xs = [r["test"]["cascade"]["cnt_acc_by_value"].get(str(k), r["test"]["cascade"]["cnt_acc_by_value"].get(k)) for r in rs]
            xs = [x for x in xs if x is not None]
            row.append(ms(xs))
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "## ENDIF olay precision / recall (test, tohum ortalaması)", ""]
    lines.append("| Varyant | " + " | ".join(REGS) + " |")
    lines.append("|---|" + "---|" * len(REGS))
    for v in VARIANTS:
        rs = load(v)
        if not rs:
            continue
        row = [f"`{v}`"]
        for reg in REGS:
            p = st.mean(r["test"][reg]["endif_precision"] for r in rs)
            rc = st.mean(r["test"][reg]["endif_recall"] for r in rs)
            row.append(f"{p:.1f} / {rc:.1f}")
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "## Kapılar (ön kayıt, `counter`, 3 tohum ortalaması)", ""]
    if ("counter", "iid") in means:
        n_c = len(load("counter"))
        k1 = means[("counter", "iid")] >= 95
        k2 = {r: means[("counter", r)] >= 90 for r in ("long_block", "deep", "deep_long", "ladder", "cascade")}
        k3a = means[("counter", "deep")] - means.get(("flat", "deep"), 0)
        k3b = means[("counter", "deep")] - means.get(("flat_cov", "deep"), 0)
        k3 = k3a >= 20 and k3b >= 20
        lines.append(f"* K1 iid ≥ 95: **{'PASS' if k1 else 'FAIL'}** ({means[('counter', 'iid')]:.2f}; tohum={n_c})")
        lines.append("* K2 her yeni rejim ≥ 90: " + ", ".join(f"{r} {means[('counter', r)]:.1f} {'PASS' if ok else 'FAIL'}" for r, ok in k2.items()))
        lines.append(f"* K3 deep: counter−flat = {k3a:+.1f}, counter−flat_cov = {k3b:+.1f} → **{'PASS' if k3 else 'FAIL'}**")
        if k1 and all(k2.values()) and k3:
            verdict = "PASS"
        elif k1 and k3:
            verdict = "PARTIAL"
        else:
            verdict = "FAIL"
        lines.append(f"* **Karar: {verdict}**" + ("" if n_c >= 3 else " (henüz 3 tohum yok — geçici)"))
    # Ek 2 (iterasyon 2): aynı kapılar counter2 / counter2_ctx için (ön kayıtlı ana hüküm `counter` için yukarıda)
    for cv in ("counter2", "counter2_ctx"):
        if (cv, "iid") not in means:
            continue
        n_c = len(load(cv))
        k1 = means[(cv, "iid")] >= 95
        k2 = {r: means[(cv, r)] >= 90 for r in ("long_block", "deep", "deep_long", "ladder", "cascade")}
        k3a = means[(cv, "deep")] - means.get(("flat", "deep"), 0)
        k3b = means[(cv, "deep")] - means.get(("flat_cov", "deep"), 0)
        k3 = k3a >= 20 and k3b >= 20
        verdict = "PASS" if (k1 and all(k2.values()) and k3) else ("PARTIAL" if (k1 and k3) else "FAIL")
        lines.append(f"* Ek 2 `{cv}` (iterasyon 2; tohum={n_c}): K1 {means[(cv, 'iid')]:.1f}, K2 "
                     + ", ".join(f"{r} {means[(cv, r)]:.1f}" for r in k2) + f", K3 {k3a:+.1f}/{k3b:+.1f} → **{verdict}**"
                     + ("" if n_c >= 3 else " (geçici)"))
    leak = [r.get("test_in_train", {}) for v in VARIANTS for r in load(v)]
    if leak:
        tot = {reg: max(x.get(reg, 0) for x in leak) for reg in REGS}
        lines += ["", f"Sızıntı (test programı eğitimde görüldü, en kötü koşu): {tot}"]
        unk = max(r.get("test_unk_tokens", 0) for v in VARIANTS for r in load(v))
        lines.append(f"Test kümesinde kompakt sözlük dışı token (en kötü koşu): {unk}")
    el = {v: [r["elapsed_s"] for r in load(v)] for v in VARIANTS}
    lines += ["", "Süre (s, koşu başına, CPU 2 iş parçacığı): " + ", ".join(f"{v} {ms(x)}" for v, x in el.items() if x)]
    open(os.path.join(RES, "SUMMARY.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
