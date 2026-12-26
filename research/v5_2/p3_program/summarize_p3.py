r"""P3a özet + ön kayıtlı kapılar (DESIGN §5), YALNIZ ham JSON'dan. Çıktı: results/v5_2/p3_program/SUMMARY.md"""
import glob
import json
import os
import statistics as st

R = os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "v5_2", "p3_program")
REGS = ("iid", "it16", "it32", "it63", "zero", "nested", "nested_long", "loop_in_if", "seq2", "noloop")
VARS = ("pc", "final_only", "pc_table", "gru", "nopc")


def load(v):
    tag = "_table" if v == "pc_table" else ""
    base = "pc" if v == "pc_table" else v
    out = []
    for s in range(3):
        f = os.path.join(R, f"p3_{base}{tag}_s{s}.json")
        if os.path.exists(f):
            d = json.load(open(f, encoding="utf-8"))
            if d.get("test"):
                out.append(d)
    return out


def ms(x, nd=1):
    if not x:
        return "—"
    return f"{st.mean(x):.{nd}f}" + (f" ± {st.stdev(x):.{nd}f}" if len(x) > 1 else "")


def main():
    L = ["# P3a — özet (TEST, kilitli tohum 8_700_000, n=256/rejim; ham JSON'dan otomatik)", "",
         "| varyant (tohum) | param | " + " | ".join(REGS) + " |", "|---|---|" + "---|" * len(REGS)]
    M = {}
    for v in VARS:
        rs = load(v)
        if not rs:
            continue
        for r in REGS:
            M[(v, r)] = st.mean(d["test"][r] for d in rs)
        L.append(f"| `{v}` ({len(rs)}) | {rs[0]['params_trainable']} | " + " | ".join(ms([d['test'][r] for d in rs]) for r in REGS) + " |")
    L += ["", "Durma (test, `halt_*`, %):", "", "| varyant | " + " | ".join(REGS) + " |", "|---|" + "---|" * len(REGS)]
    for v in VARS:
        rs = load(v)
        if rs and v != "gru":
            L.append(f"| `{v}` | " + " | ".join(ms([d['test'][f'halt_{r}'] for d in rs]) for r in REGS) + " |")
    L += ["", "## Kapılar (ön kayıt §5, `pc`, 3 tohum ortalaması)", ""]
    rs = load("pc")
    if rs:
        n = len(rs)
        nop = M.get(("nopc", "noloop"))
        l1 = M[("pc", "iid")] >= 99 and (nop is None or M[("pc", "noloop")] >= nop - 1)
        l2 = all(M[("pc", r)] >= 95 for r in ("it16", "it32", "it63"))
        l3 = all(M[("pc", r)] >= 95 for r in ("zero", "nested", "nested_long", "loop_in_if", "seq2"))
        hal = min(st.mean(d["test"][f"halt_{r}"] for d in rs) for r in REGS)
        l4 = hal >= 99
        d_nopc = M[("pc", "it32")] - M.get(("nopc", "it32"), 0)
        d_gru = M[("pc", "it32")] - M.get(("gru", "it32"), 0)
        l5 = d_nopc >= 50 and d_gru >= 30 and ("nopc", "it32") in M and ("gru", "it32") in M
        L.append(f"* L1 iid {M[('pc', 'iid')]:.2f} (≥99), noloop {M[('pc', 'noloop')]:.2f} vs tek-geçiş {nop}: **{'PASS' if l1 else 'FAIL'}**")
        L.append("* L2 " + ", ".join(f"{r} {M[('pc', r)]:.2f}" for r in ("it16", "it32", "it63")) + f" (≥95): **{'PASS' if l2 else 'FAIL'}**")
        L.append("* L3 " + ", ".join(f"{r} {M[('pc', r)]:.2f}" for r in ("zero", "nested", "nested_long", "loop_in_if", "seq2"))
                 + f" (≥95): **{'PASS' if l3 else 'FAIL'}**")
        L.append(f"* L4 en düşük rejim durma oranı {hal:.2f} (≥99): **{'PASS' if l4 else 'FAIL'}**")
        L.append(f"* L5 it32: pc−nopc {d_nopc:+.1f} (≥50), pc−gru {d_gru:+.1f} (≥30): **{'PASS' if l5 else 'FAIL'}**")
        verdict = "PASS" if all((l1, l2, l3, l4, l5)) else ("PARTIAL" if (l1 and l2 and l4 and (l3 or l5)) else "FAIL")
        L.append(f"* **Karar: {verdict}**" + ("" if n >= 3 else f" (yalnız {n} tohum — geçici)"))
        leak = [d.get("test_in_train_sampled", {}) for v in VARS for d in load(v)]
        if leak:
            L.append(f"\nSızıntı denetimi (test ∩ örneklenmiş eğitim, en kötü koşu): {max(sum(x.values()) for x in leak)} program")
        sb = rs[0].get("state_bytes")
        if sb:
            L.append(f"Program çekirdeği durum baytları (fp32): {sb} → toplam {sum(sb.values())} B")
    L.append("\nSüre (s): " + ", ".join(f"{v} {ms([d['elapsed_s'] for d in load(v)], 0)}" for v in VARS if load(v)))
    open(os.path.join(R, "SUMMARY.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
