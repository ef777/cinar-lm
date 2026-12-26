r"""V5.2a özet: ham JSON -> tablolar + ön kayıtlı kapılar (A1–A7, B1). Elle sayı yok. Çıktı: results/v5_2/v52a/SUMMARY.md"""
from __future__ import annotations

import glob
import io
import json
import os
import statistics as st
import sys

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(REPO_DIR, "results", "v5_2", "v52a")
REGS = ["iid", "len32", "len64", "len128", "struct", "num_arith", "num_held"]
FMTS = ["python", "turkish"]
SEEDS = [0, 1, 2]


def load(n):
    p = os.path.join(RES, n)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def ms(v, nd: int = 1):
    if not v:
        return "—"
    if len(v) == 1:
        return f"{v[0]:.{nd}f}"
    return f"{st.mean(v):.{nd}f}±{st.stdev(v):.{nd}f}"


def mean(v):
    return st.mean(v) if v else float("nan")


def v32_mean(r):
    return mean(list(r["v32"].values()))


def table(rows_spec, key_prefix=""):
    """rows_spec: [(etiket, [sonuç dict'leri (tohum başına)])]"""
    out = ["| Model | " + " | ".join(REGS) + " |", "|---|" + "---:|" * len(REGS)]
    for lab, rs in rows_spec:
        cells = []
        for r in REGS:
            pair = []
            for f in FMTS:
                v = [x[f"{key_prefix}{f}_{r}"] for x in rs if x and f"{key_prefix}{f}_{r}" in x]
                pair.append(ms(v))
            cells.append(" / ".join(pair))
        out.append(f"| {lab} (n_tohum={len([x for x in rs if x])}) | " + " | ".join(cells) + " |")
    return "\n".join(out)


def avg_fmt(rs, reg):
    """3 tohum ortalaması, ort.(Py,TR)."""
    v = [(x[f"python_{reg}"] + x[f"turkish_{reg}"]) / 2 for x in rs if x]
    return mean(v)


def main():
    P = []
    pr = P.append
    tests = [load(f"v52a_A_s{s}_test.json") for s in SEEDS]
    have = [t for t in tests if t]
    pr("# V5.2a özet (otomatik, ham JSON: `research/v5_2/summarize_v52a.py`)\n")
    pr(f"Test kümeleri n=256/rejim/biçim; hücre = Python / Türkçe, ort.±örneklem std (tohumlar). Birincil ölçüt `gen` (LM başından cevap).\n")
    if have:
        var = lambda k: [t["results"].get(k) for t in tests if t]  # noqa: E731
        pr("## Faz A — test, gen (%)\n")
        pr(table([("oracle-paket tavanı", var("bridge@oracle")), ("**köprü** (161M donmuş)", var("bridge")),
                  ("rastgele işlemci", var("randproc")), ("işlemcisiz", var("noproc"))]))
        pr("\n## Faz A — reg (`[CEVAP]`'ta `p_val` argmax) ve seg (olay tam eşleşme)\n")
        pr(table([("köprü reg", var("bridge")), ("oracle reg", var("bridge@oracle")), ("rastgele işlemci reg", var("randproc"))], "reg_"))
        pr("")
        pr(table([("köprü seg", var("bridge"))], "seg_"))
        pr("\n## Açgözlü üretim kontrolü (32 IID örnek/biçim)\n")
        for s, t in zip(SEEDS, tests):
            if t:
                pr(f"- tohum {s}: {t['greedy_check']}")
    btests = [load(f"v52a_B_replay_s{s}_test.json") for s in SEEDS]
    bno = load("v52a_B_noreplay_s0_test.json")
    if any(btests) or bno:
        pr("\n## Faz B — test, gen (%)\n")
        pr(table([("ortak eğitim + Türkçe tekrar", [t["results"]["bridge"] for t in btests if t]),
                  ("tavan (aynı model, oracle paket)", [t["results"]["bridge@oracle"] for t in btests if t]),
                  ("ortak eğitim, tekrarsız (keşif)", [bno["results"]["bridge"]] if bno else [])]))

    base = load("regress_base.json")
    regA = [load(f"regress_A_s{s}.json") for s in SEEDS]
    regB = [load(f"regress_v52a_B_replay_s{s}.json") for s in SEEDS]
    regBno = load("regress_v52a_B_noreplay_s0.json")
    regBoff = [load(f"regress_v52a_B_replay_s{s}_bridgeoff.json") for s in SEEDS]
    if base:
        pr("\n## LM gerileme paketi (eşleştirilmiş; taban = orijinal 161M)\n")
        pr("| Model | BPB kanonik | BPB genişletilmiş | NL_OOD ort. | k0 / k1 / k2 / k4 | V3.2 ort. (9) | 5N-k4 mc | kod IID ort. | kod OOD ort. (exec) | Türkçe kapı ort. / olay oranı |")
        pr("|---|---:|---:|---:|---|---:|---:|---:|---:|---|")

        def row(lab, rs):
            rs = [r for r in rs if r]
            if not rs:
                return
            g = lambda f: ms([f(r) for r in rs])  # noqa: E731
            kc = " / ".join(ms([r["k_curve"][k]["avg"] for r in rs]) for k in ("k0", "k1", "k2", "k4"))
            ga = rs[0].get("gate_activity_tr") or {}
            gs = f"{ms([r['gate_activity_tr']['gate_mean'] for r in rs if r.get('gate_activity_tr')])} / {ms([r['gate_activity_tr']['event_frac'] for r in rs if r.get('gate_activity_tr')])}" if ga else "—"
            code_i = g(lambda r: r["code_iid"]["avg"]) if "code_iid" in rs[0] else "—"
            code_o = (g(lambda r: r["code_ood"]["avg"]) + f" ({g(lambda r: r['code_ood']['code_exec'])})") if "code_ood" in rs[0] else "—"
            pr(f"| {lab} (n={len(rs)}) | {ms([r['bpb_canon'] for r in rs], 4)} | {ms([r['bpb_ext'] for r in rs], 4)} | "
               f"{g(lambda r: r['nl_ood']['avg'])} | {kc} | {g(v32_mean)} | {g(lambda r: r['v32']['5_nesne_k4_mc'])} | {code_i} | {code_o} | {gs} |")
        row("taban (orijinal 161M)", [base])
        row("Faz A köprü AÇIK", regA)
        row("Faz B tekrar, köprü AÇIK", regB)
        row("Faz B tekrar, köprü KAPALI", regBoff)
        row("Faz B tekrarsız (keşif), köprü AÇIK", [regBno])

    stream = load("v52a_stream_s0.json")
    if stream:
        pr("\n## Akış (tohum 0, B=1, C=256, gerçek Türkçe val)\n")
        pr(f"Ağırlıklar (bf16 LM+parser, fp32 çekirdek/okuma): {stream['weights_mb']} MB\n")
        pr("| L | KAPALI tepe MB | AÇIK tepe MB | AÇIK prefill tok/s | AÇIK decode tok/s | sabit çekirdek B (AÇIK) | toplam durum B (AÇIK) |")
        pr("|---:|---:|---:|---:|---:|---:|---:|")
        for L, e in stream["bridge_on"].items():
            o = stream["bridge_off"][L]
            pr(f"| {L} | {o['peak_vram_mb']} | {e['peak_vram_mb']} | {e['prefill_tok_s']} | {e['decode_tok_s']} | {e['fixed_core_bytes']} | {e['total_state_bytes_at_L']} |")
        pr(f"\nAkış modu doğruluğu (len64, ilk 64 test örneği/biçim): {stream['stream_accuracy_len64']}")

    # ---------------- kapılar ----------------
    pr("\n## Ön kayıtlı kapılar (DESIGN.md §7)\n")
    gates = []
    if len(have) == 3:
        br = [t["results"]["bridge"] for t in have]
        orc = [t["results"]["bridge@oracle"] for t in have]
        rp = [t["results"]["randproc"] for t in have]
        npr = [t["results"]["noproc"] for t in have]
        py_iid, tr_iid = mean([x["python_iid"] for x in br]), mean([x["turkish_iid"] for x in br])
        gates.append(("A1 IID (Py ve TR ≥ 95)", py_iid >= 95 and tr_iid >= 95, f"Py {py_iid:.1f} / TR {tr_iid:.1f}"))
        l32, l64 = avg_fmt(br, "len32"), avg_fmt(br, "len64")
        gates.append(("A2 uzunluk (len32 ≥ 85, len64 ≥ 70)", l32 >= 85 and l64 >= 70, f"len32 {l32:.1f} · len64 {l64:.1f}"))
        d = {r: avg_fmt(br, r) - avg_fmt(orc, r) for r in ("iid", "len32", "len64")}
        gates.append(("A3 tavan verimi (≥ tavan − 3)", all(v >= -3 for v in d.values()), " · ".join(f"{k} {v:+.1f}" for k, v in d.items())))
        na, nh = avg_fmt(br, "num_arith"), avg_fmt(br, "num_held")
        gates.append(("A4 sayılar (num_arith ≥ 80, num_held ≥ 80)", na >= 80 and nh >= 80, f"arith {na:.1f} · held {nh:.1f}"))
        dn32, dnna = l32 - avg_fmt(npr, "len32"), na - avg_fmt(npr, "num_arith")
        dri = avg_fmt(br, "iid") - avg_fmt(rp, "iid")
        gates.append(("A5 ablasyon (−noproc len32/num_arith ≥ +30; −randproc IID ≥ +30)", dn32 >= 30 and dnna >= 30 and dri >= 30,
                      f"noproc len32 {dn32:+.1f} · num_arith {dnna:+.1f} · randproc IID {dri:+.1f}"))
    if base and all(regA):
        b = base
        bpb = mean([r["bpb_canon"] for r in regA])
        nl = mean([r["nl_ood"]["avg"] for r in regA])
        v3 = mean([v32_mean(r) for r in regA])
        ci = mean([r["code_iid"]["avg"] for r in regA]) if "code_iid" in regA[0] else float("nan")
        co = mean([r["code_ood"]["avg"] for r in regA]) if "code_ood" in regA[0] else float("nan")
        kd = {k: mean([r["k_curve"][k]["avg"] for r in regA]) - b["k_curve"][k]["avg"] for k in ("k0", "k1", "k2", "k4")}
        ok = (bpb <= b["bpb_canon"] + 0.005 and nl >= b["nl_ood"]["avg"] - 3 and v3 >= v32_mean(b) - 3
              and ci >= b["code_iid"]["avg"] - 3 and co >= b["code_ood"]["avg"] - 3 and all(v >= -3 for v in kd.values()))
        gates.append(("A6 LM korunur (Faz A, köprü AÇIK)", ok,
                      f"BPB {bpb:.4f} (taban {b['bpb_canon']:.4f}) · NL {nl - b['nl_ood']['avg']:+.1f} · V3.2 {v3 - v32_mean(b):+.1f} · "
                      f"kod IID {ci - b['code_iid']['avg']:+.1f} · OOD {co - b['code_ood']['avg']:+.1f} · k " + " ".join(f"{k}{v:+.1f}" for k, v in kd.items())))
    if stream:
        e = stream["bridge_on"]
        fc = e["65536"]["fixed_core_bytes"]
        p1, p65 = e["1024"]["peak_vram_mb"], e["65536"]["peak_vram_mb"]
        gates.append(("A7 bellek (sabit çekirdek < 512.000 B; tepe VRAM 65K ≤ 1K×1,01)", fc < 512_000 and p65 <= p1 * 1.01,
                      f"sabit çekirdek {fc} B · tepe {p1} → {p65} MB"))
    if base and all(btests) and all(regB):
        bb = [t["results"]["bridge"] for t in btests]
        py_i, tr_i = mean([x["python_iid"] for x in bb]), mean([x["turkish_iid"] for x in bb])
        bpb = mean([r["bpb_canon"] for r in regB])
        nl = mean([r["nl_ood"]["avg"] for r in regB]) - base["nl_ood"]["avg"]
        v3 = mean([v32_mean(r) for r in regB]) - v32_mean(base)
        ci = mean([r["code_iid"]["avg"] for r in regB]) - base["code_iid"]["avg"]
        gates.append(("B1 ortak eğitim + tekrar", py_i >= 95 and tr_i >= 95 and bpb <= 1.635 and nl >= -3 and v3 >= -3 and ci >= -3,
                      f"IID Py {py_i:.1f} / TR {tr_i:.1f} · BPB {bpb:.4f} · NL {nl:+.1f} · V3.2 {v3:+.1f} · kod IID {ci:+.1f}"))
    pr("| Kapı | Sonuç | Değer |\n|---|---|---|")
    for g, ok, val in gates:
        pr(f"| {g} | {'PASS' if ok else 'FAIL'} | {val} |")
    res = {g.split()[0]: ok for g, ok, _ in gates}
    if all(k in res for k in ("A1", "A2", "A3", "A4", "A5", "A6", "A7", "B1")):
        core = all(res[k] for k in ("A1", "A2", "A3", "A4", "A5"))
        verdict = "PASS" if core and all(res[k] for k in ("A6", "A7", "B1")) else ("PARTIAL" if core else "FAIL")
        pr(f"\n**Karar: `{verdict}`** · V5.2a başarılı (A1–A7): **{all(res[k] for k in ('A1','A2','A3','A4','A5','A6','A7'))}**")
    txt = "\n".join(P) + "\n"
    with io.open(os.path.join(RES, "SUMMARY.md"), "w", encoding="utf-8") as f:
        f.write(txt)
    sys.stdout.reconfigure(encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
