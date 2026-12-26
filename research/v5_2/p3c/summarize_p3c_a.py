r"""P3c-a kapıları (DESIGN.md C1–C3) ham JSON'dan -> results/v5_2/p3c/SUMMARY_a.md. Sayılar elle kopyalanmaz."""
import json
import os
import statistics as st

R = os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "v5_2", "p3c")
P3_REGS = ("iid", "it16", "it32", "it63", "nested", "nested_long", "loop_in_if", "seq2")
L = ["# P3c-a SUMMARY (otomatik; ham JSON'dan)", ""]

rem = [json.load(open(os.path.join(R, f"rem_v3_s{s}.json"), encoding="utf-8")) for s in range(3)]
c1_vals = [r["acc_all"] for r in rem]
c1 = st.mean(c1_vals) >= 99.9
L += ["## C1 — REM otomatı (1.792 çift)", "", f"acc_all: {c1_vals} (ayrık: {[r['acc_heldout'] for r in rem]}) -> "
      f"{'PASS' if c1 else 'FAIL'} (başarısız tohum: {sum(v < 99.9 for v in c1_vals)})", ""]

pcs = {}
for s in range(3):
    f = os.path.join(R, f"pc8_s{s}.json")
    if os.path.exists(f):
        pcs[s] = json.load(open(f, encoding="utf-8"))
L += [f"Tamamlanan W_pc tohumları: {sorted(pcs)}", ""]
if pcs:
    L += ["## C2 — ISA-8 W_pc, P3a kilitli TEST (doğruluk / durma)", "", "| rejim | " + " | ".join(f"s{s}" for s in pcs) + " | ort. |",
          "|---|" + "---|" * (len(pcs) + 1)]
    c2_ok = True
    for r in P3_REGS:
        vals = [pcs[s]["test"][f"p3_{r}"] for s in pcs]
        m = st.mean(v[0] for v in vals)
        c2_ok &= m >= 99.0
        L.append(f"| {r} | " + " | ".join(f"{v[0]} / {v[1]}" for v in vals) + f" | {m:.2f} |")
    L += ["", f"C2 (her rejim ort. ≥ 99): {'PASS' if c2_ok else 'FAIL'}", ""]
    L += ["## C3 — V4 code_exec TEST, oracle paketlerle sinirsel tavan (doğruluk / durma)", "",
          "| küme | " + " | ".join(f"s{s}" for s in pcs) + " | ort. doğr. | ort. durma |", "|---|" + "---|" * (len(pcs) + 2)]
    c3_ok = True
    for o in ("iid", "ood"):
        for f in range(4):
            k = f"v4_{o}_f{f}"
            vals = [pcs[s]["test"][k] for s in pcs]
            ma, mh = st.mean(v[0] for v in vals), st.mean(v[1] for v in vals)
            c3_ok &= (ma >= 95.0) and (mh >= 99.0)
            L.append(f"| {k} | " + " | ".join(f"{v[0]} / {v[1]}" for v in vals) + f" | {ma:.2f} | {mh:.2f} |")
    L += ["", f"C3 (her aile IID ve OOD ≥ 95, durma ≥ 99): {'PASS' if c3_ok else 'FAIL'}", ""]
    leak = {s: pcs[s].get("test_code_in_train_sampled") for s in pcs}
    L += [f"Test ∩ eğitim (örneklenmiş, kod metni): {leak}", ""]
    verdict = "PASS" if (c1 and c2_ok and c3_ok) else ("PARTIAL" if (c1 or c2_ok or c3_ok) else "FAIL")
    L += [f"**Karar (C1–C3): {verdict}**" + ("" if len(pcs) == 3 else f" — UYARI: yalnız {len(pcs)} tohum"), ""]
open(os.path.join(R, "SUMMARY_a.md"), "w", encoding="utf-8").write("\n".join(L))
print("\n".join(L))
