r"""P6 kapıları (DESIGN.md §5) ham JSON'dan -> results/v5_2/p6_adaptive/SUMMARY.md. Sayılar elle kopyalanmaz."""
import json
import os
import statistics as st

R = os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "v5_2", "p6_adaptive")
REGS = ("iid", "ood_d6_10", "ood_d12_16", "ood_d18_24", "mix_1_16")
K = ("k0", "k1", "k2", "k4", "k8", "k16", "k32", "k64")


def load(v):
    out = {}
    for s in range(3):
        f = os.path.join(R, f"p6_{v}_s{s}.json")
        if os.path.exists(f):
            out[s] = json.load(open(f, encoding="utf-8"))
    return out


def ms(xs):
    return f"{st.mean(xs):.2f}" + (f" ± {st.stdev(xs):.2f}" if len(xs) > 1 else "")


L = ["# P6 SUMMARY (otomatik; ham JSON'dan, TEST n=512/rejim)", ""]
runs = {v: load(v) for v in ("reach", "class")}
for v, rs in runs.items():
    L += [f"## `{v}` (tohumlar {sorted(rs)})", ""]
    if not rs:
        continue
    L += ["| rejim | " + " | ".join(K) + " | uyarlamalı | adım | k̄ sabit (k̄) | k64−uyarl. | yanlış erken dur |", "|---" * 14 + "|"]
    for reg in REGS:
        t = [rs[s]["test"][reg] for s in rs]
        row = [ms([x[k] for x in t]) for k in K]
        kb = ms([x.get("fixed_kbar_acc", float("nan")) for x in t]) + f" ({[x.get('fixed_kbar') for x in t]})"
        L.append(f"| {reg} | " + " | ".join(row) + f" | {ms([x['adaptive'] for x in t])} | {ms([x['adaptive_steps'] for x in t])} | {kb} | "
                 f"{ms([x['overthink_k64_minus_adaptive'] for x in t])} | {ms([x['wrong_early_stop'] for x in t])} |")
    L.append("")
    if v == "reach":
        L += ["### Doğrulayıcı ve hata enjeksiyonu", "", "| rejim | yanlış alarm (temiz) | temiz doğrula-acc | bozma | enj. temiz-acc | enj. devam | enj. doğrula+yeniden | tespit | ek adım |",
              "|---" * 9 + "|"]
        for reg in REGS:
            t = [rs[s]["test"][reg] for s in rs]
            g = lambda k: ms([x[k] for x in t]) if all(k in x for x in t) else "—"  # noqa: E731
            L.append(f"| {reg} | {g('verifier_false_alarm_clean')} | {g('clean_verify_acc')} | {g('corruption_rate')} | {g('inj_clean_acc_on_sel')} | "
                     f"{g('inj_continue_acc')} | {g('inj_verify_acc')} | {g('inj_detect_rate')} | {g('inj_verify_steps')} |")
        L.append("")
rs = runs["reach"]
if rs:
    t = [rs[s]["test"] for s in rs]
    d1 = st.mean(x["mix_1_16"]["adaptive"] - x["mix_1_16"]["fixed_kbar_acc"] for x in t)
    g1 = d1 >= 10.0
    ok2 = True
    det = []
    for reg in ("mix_1_16", "ood_d6_10"):
        a = st.mean(x[reg]["inj_verify_acc"] for x in t)
        c = st.mean(x[reg]["inj_clean_acc_on_sel"] for x in t)
        cr = st.mean(x[reg]["corruption_rate"] for x in t)
        ok2 &= (a >= 0.9 * c) and (cr <= 2.0)
        det.append(f"{reg}: doğrula+yeniden {a:.2f} vs 0,9×temiz {0.9 * c:.2f}, bozma {cr:.2f}")
    fails = {reg: [s for s in rs if rs[s]["test"][reg]["adaptive"] < st.mean(x[reg]["adaptive"] for x in t) - 20] for reg in REGS}
    L += ["## Kapılar", "", f"* G6-1 mix_1_16 uyarlamalı − sabit k̄ = {d1:+.2f} → **{'PASS' if g1 else 'FAIL'}**",
          f"* G6-2 {'; '.join(det)} → **{'PASS' if ok2 else 'FAIL'}**",
          f"* Tohum başarısızlığı (ort − 20 altı): {fails}",
          f"* **Karar: {'PASS' if g1 and ok2 else ('PARTIAL' if g1 or ok2 else 'FAIL')}**" + ("" if len(rs) == 3 else f" — UYARI: {len(rs)} tohum"), ""]
open(os.path.join(R, "SUMMARY.md"), "w", encoding="utf-8").write("\n".join(L))
print("\n".join(L))
