r"""V5.2a+ özet: ham JSON'lardan tablolar + C1, P1–P6 kapıları (DESIGN_v52a_plus.md §3). Çıktı: results/v5_2/v52a_plus/SUMMARY.md"""
import io
import json
import os
import sys

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))]
from research.v5_2.summarize_v52a import avg_fmt, mean, ms, table, v32_mean  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RP = os.path.join(ROOT, "results", "v5_2", "v52a_plus")
RA = os.path.join(ROOT, "results", "v5_2", "v52a")
SEEDS = (0, 1, 2)


def load(d, n):
    p = os.path.join(d, n)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def main():
    P = []
    pr = P.append
    pr("# V5.2a+ — Özet (ham JSON'dan otomatik; `research/v5_2/summarize_v52p.py`)\n")
    pr("> Ön kayıt dışı geliştirme; kendi ön kaydı: `research/v5_2/DESIGN_v52a_plus.md` (+Ek 1). V5.2a sonuçları ayrı.\n")
    # --- Çekirdek v2
    sel = load(RP, "core_select.json") or {}
    pr("## 1. Çekirdek v2 (W_cmp + kontrol yığını yeniden öğrenildi; aritmetik V5-A'dan donmuş)\n")
    pr("| Tohum | başlatma | 0..15 kapsamlı (GT/EQ hata) | **0..63 kapsamlı (genelleme)** | doğrulama oracle-paket (Py/TR) iid · len64 · len128 · struct |")
    pr("|---|---|---|---|---|")
    c1 = []
    for s in SEEDS:
        e = sel.get(f"s{s}")
        if not e:
            pr(f"| {s} | — | — | — | — |")
            c1.append(None)
            continue
        cands = " ".join(f"r{c['restart']}{'✓' if c['criterion_met'] else '✗'}" for c in e["candidates"])
        sc = e["selected"]
        cj = load(RP, f"core_v2{sc['tag']}_s{s}.json")
        vf = cj["val_full"] if cj else {}
        g = lambda r: f"{vf.get('python_' + r, float('nan')):.1f}/{vf.get('turkish_' + r, float('nan')):.1f}"  # noqa: E731
        pr(f"| {s} | {cands} → r{sc['restart']} | {sc['best_exh16']} | {sc['exh64']} | {g('iid')} · {g('len64')} · {g('len128')} · {g('struct')} |")
        c1.append(e["C1_pass"])
    # --- Faz A' test
    tests = [load(RP, f"v52p_A_s{s}_test.json") for s in SEEDS]
    tr = [t["results"] if t else None for t in tests]
    br = [x["bridge"] if x else None for x in tr]
    orc = [x["bridge@oracle"] if x else None for x in tr]
    rp = [x["randproc"] if x else None for x in tr]
    a_tests = [load(RA, f"v52a_A_s{s}_test.json") for s in SEEDS]
    npr = [t["results"]["noproc"] if t else None for t in a_tests]
    abr = [t["results"]["bridge"] if t else None for t in a_tests]
    pr("\n## 2. Test kümesi (n=256/rejim; Py / TR; tohum ort.±std) — `gen` = 161M LM'nin kendi çıkış başından cevap\n")
    pr(table([("V5.2a+ oracle-paket tavanı (çekirdek v2)", orc), ("**V5.2a+ köprü**", br), ("V5.2a+ randproc (aynı ParserP)", rp),
              ("V5.2a köprü (karşılaştırma)", abr), ("V5.2a noproc", npr)]))
    pr("\n`reg` (çekirdekteki sorgu yazmacının doğrudan okunması):\n")
    pr(table([("V5.2a+ köprü", br), ("V5.2a+ oracle", orc), ("V5.2a köprü", abr)], key_prefix="reg_"))
    pr("\n`seg` (olay dizisi etiketle birebir):\n")
    pr(table([("V5.2a+ köprü", br)], key_prefix="seg_"))
    gc = [t["greedy_check"] for t in tests if t and t.get("greedy_check")]
    if gc:
        pr("\nAçgözlü üretim kontrolü (32/biçim): " + " · ".join(
            f"s{i}: Py {g['python']['greedy_acc']}/{g['python']['agreement']} TR {g['turkish']['greedy_acc']}/{g['turkish']['agreement']}"
            for i, g in enumerate(gc)) + " (doğruluk/uyum %)")
    # --- Kapılar
    gates = []
    if all(x is not None for x in c1):
        gates.append(("C1 çekirdek (3 tohum, 0..63 kapsamlı 4096/4096)", all(c1), str(c1)))
    if all(br):
        pi, ti = mean([x["python_iid"] for x in br]), mean([x["turkish_iid"] for x in br])
        gates.append(("P1 IID (Py ve TR ≥ 95)", pi >= 95 and ti >= 95, f"Py {pi:.2f} · TR {ti:.2f}"))
        l32, l64 = avg_fmt(br, "len32"), avg_fmt(br, "len64")
        gates.append(("P2 uzunluk (len32 ≥ 85, len64 ≥ 70)", l32 >= 85 and l64 >= 70, f"len32 {l32:.1f} · len64 {l64:.1f}"))
        d = {r: avg_fmt(br, r) - avg_fmt(orc, r) for r in ("iid", "len32", "len64")}
        gates.append(("P3 tavan verimi (≥ tavan − 3)", all(v >= -3 for v in d.values()), " · ".join(f"{k} {v:+.1f}" for k, v in d.items())))
        na, nh = avg_fmt(br, "num_arith"), avg_fmt(br, "num_held")
        gates.append(("P4 sayılar (num_arith ≥ 80, num_held ≥ 80)", na >= 80 and nh >= 80, f"arith {na:.1f} · held {nh:.1f}"))
        if all(npr):
            dn32, dnna = l32 - avg_fmt(npr, "len32"), na - avg_fmt(npr, "num_arith")
            dri = avg_fmt(br, "iid") - avg_fmt(rp, "iid")
            gates.append(("P5 ablasyon (−noproc len32/num_arith ≥ +30; −randproc IID ≥ +30)", dn32 >= 30 and dnna >= 30 and dri >= 30,
                          f"noproc len32 {dn32:+.1f} · num_arith {dnna:+.1f} · randproc IID {dri:+.1f}"))
    base, regP = load(RA, "regress_base.json"), load(RA, "regress_P_s0.json")
    if base and regP:
        b, r = base, regP
        kd = {k: r["k_curve"][k]["avg"] - b["k_curve"][k]["avg"] for k in ("k0", "k1", "k2", "k4")}
        ok = (r["bpb_canon"] <= b["bpb_canon"] + 0.005 and r["nl_ood"]["avg"] >= b["nl_ood"]["avg"] - 3
              and v32_mean(r) >= v32_mean(b) - 3 and r["code_iid"]["avg"] >= b["code_iid"]["avg"] - 3
              and r["code_ood"]["avg"] >= b["code_ood"]["avg"] - 3 and all(v >= -3 for v in kd.values()))
        gates.append(("P6 LM korunur (tohum 0, köprü AÇIK)", ok,
                      f"BPB {r['bpb_canon']:.4f} (taban {b['bpb_canon']:.4f}) · NL {r['nl_ood']['avg'] - b['nl_ood']['avg']:+.1f} · "
                      f"V3.2 {v32_mean(r) - v32_mean(b):+.1f} · kod IID {r['code_iid']['avg'] - b['code_iid']['avg']:+.1f} · "
                      f"OOD {r['code_ood']['avg'] - b['code_ood']['avg']:+.1f} · k " + " ".join(f"{k}{v:+.1f}" for k, v in kd.items())
                      + f" · kapı TR düzyazı ort. {r.get('gate_activity_tr', {}).get('gate_mean', 'nan')}"))
    pr("\n## 3. Kapılar\n")
    pr("| Kapı | Sonuç | Değer |")
    pr("|---|---|---|")
    for name, ok, val in gates:
        pr(f"| {name} | {'**PASS**' if ok else '**FAIL**'} | {val} |")
    res = {g[0].split()[0]: g[1] for g in gates}
    if all(k in res for k in ("C1", "P1", "P2", "P3", "P4", "P5")):
        v = all(res[k] for k in ("C1", "P1", "P2", "P3", "P4", "P5"))
        pr(f"\n**V5.2a+ yetenek iddiası (C1+P1–P5): `{'PASS' if v else 'FAIL'}`** · P6: {res.get('P6', 'ölçülmedi')}")
    txt = "\n".join(P) + "\n"
    io.open(os.path.join(RP, "SUMMARY.md"), "w", encoding="utf-8").write(txt)
    sys.stdout.reconfigure(encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
