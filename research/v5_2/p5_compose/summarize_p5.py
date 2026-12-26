r"""P5 özet + kapılar (DESIGN §5) ham JSON'dan -> results/v5_2/p5_compose/SUMMARY.md. Sayılar elle kopyalanmaz."""
import glob
import json
import os
import statistics as st

R = os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "v5_2", "p5_compose")
REGS = ("iid", "ood_single_long", "ood_comp3", "ood_comp4", "ood_comp8", "ood_comp16", "ood_walk4", "ood_walk8")
HP5 = ("ctrl_dense", "ctrl_sparse")
CTRL = ("transformer", "ffn_moe", "v5b_dense", "v5b_sparse")


def ms(v):
    return f"{st.mean(v):.2f} ± {st.pstdev(v):.2f}" if len(v) > 1 else f"{v[0]:.2f}"


def main():
    rows = {}
    for f in sorted(glob.glob(os.path.join(R, "p5_*_s?.json"))):
        d = json.load(open(f, encoding="utf-8"))
        if d.get("args", {}).get("tag"):
            continue
        rows.setdefault(d["model"], []).append(d)
    ident = json.load(open(os.path.join(R, "ident_p5.json"), encoding="utf-8"))
    L = ["# P5 SUMMARY (otomatik; ham JSON'dan, TEST n=512/rejim)", ""]
    L += ["| model | tohum | param | val C4 | " + " | ".join(REGS) + " |", "|---" * (4 + len(REGS)) + "|"]
    for m in HP5 + ("ctrl_self_dense", "ctrl_none_dense") + CTRL:
        rs = rows.get(m)
        if not rs:
            continue
        L.append(f"| `{m}` | {len(rs)} | {rs[0]['params']:,} | {st.mean(r['val']['ood_comp4'] for r in rs):.2f} | "
                 + " | ".join(ms([r["test"][g] for r in rs]) for g in REGS) + " |")
    L += ["", "Tanımlanabilirlik sınırı (`ident_p5.json`, test dizilerinin eğitimde görülen durumlarla belirlenen yüzdesi; ezber / eşdeğişimli):",
          "", "```", json.dumps(ident.get("summary", ident), ensure_ascii=False)[:1500], "```", ""]
    # nedensel ablasyon, prob, süre, yönlendirici
    L += ["## Nedensel ablasyon (C4 düşüşü, puan; tohum başına)", ""]
    for m in HP5 + ("ctrl_none_dense", "v5b_dense", "v5b_sparse"):
        for r in rows.get(m, []):
            ca = r.get("causal_ablation") or {}
            if ca:
                L.append(f"* `{m}` s{r['seed']}: " + ", ".join(f"{k}: {v['drop_comp4']:+.2f}" for k, v in ca.items()))
    L += ["", "## Doğrusal prob (faktör bilgisi, tohum ort.)", "", "| model | " + " | ".join(
        ("iid_perm", "iid_face", "iid_val", "ood_comp4_perm", "ood_comp4_face", "ood_comp4_val", "ood_walk4_perm", "ood_walk4_face", "ood_walk4_val")) + " |",
          "|---" * 10 + "|"]
    for m, rs in rows.items():
        if rs[0].get("probes"):
            ks = list(rs[0]["probes"].keys())
            L.append(f"| `{m}` | " + " | ".join(f"{st.mean(r['probes'][k] for r in rs):.1f}" for k in ks) + " |")
    L += ["", "## Gerçek süre (test, ms / rejim, tohum ort.) ve uzman çağrısı / token (C4)", ""]
    for m, rs in rows.items():
        L.append(f"* `{m}`: C4 {st.mean(r['test_wall_ms']['ood_comp4'] for r in rs):.1f} ms, iid {st.mean(r['test_wall_ms']['iid'] for r in rs):.1f} ms, "
                 f"çağrı/token C4 {st.mean(r['expert_calls_per_tok']['ood_comp4'] for r in rs) if r.get('expert_calls_per_tok') else '—'}")
    # kapılar
    L += ["", "## Kapılar (DESIGN §5)", ""]
    if all(len(rows.get(m, [])) == 3 for m in HP5 + CTRL + ("ctrl_self_dense",)):
        vm = lambda m: st.mean(r["val"]["ood_comp4"] for r in rows[m])  # noqa: E731
        tm = lambda m: st.mean(r["test"]["ood_comp4"] for r in rows[m])  # noqa: E731
        h = max(HP5, key=lambda m: (vm(m), -HP5.index(m)))
        c = max(CTRL, key=lambda m: (vm(m), -CTRL.index(m)))
        g1 = tm(h) >= 80
        g2 = tm(h) - tm(c) >= 15
        g3 = tm("ctrl_dense") - tm("ctrl_self_dense") >= 10
        drops = [v["drop_comp4"] for r in rows[h] for v in (r.get("causal_ablation") or {}).values()]
        per_exp = {}
        for r in rows[h]:
            for k, v in (r.get("causal_ablation") or {}).items():
                per_exp.setdefault(k, []).append(v["drop_comp4"])
        g4 = bool(per_exp) and all(st.mean(v) >= 10 for v in per_exp.values())
        L.append(f"* Seçim (doğrulama C4): H-P5 kolu `{h}` (val {vm(h):.2f}), en iyi kontrol `{c}` (val {vm(c):.2f})")
        L.append(f"* G5-1 `{h}` test C4 {tm(h):.2f} ≥ 80 → {'PASS' if g1 else 'FAIL'}")
        L.append(f"* G5-2 `{h}` − `{c}` = {tm(h) - tm(c):+.2f} ≥ 15 → {'PASS' if g2 else 'FAIL'}")
        L.append(f"* G5-3 ctrl_dense − ctrl_self_dense = {tm('ctrl_dense') - tm('ctrl_self_dense'):+.2f} ≥ 10 → {'PASS' if g3 else 'FAIL'}")
        L.append(f"* G5-4 uzman ablasyonu C4 düşüşü (tohum ort.) {json.dumps({k: round(st.mean(v), 2) for k, v in per_exp.items()})} her biri ≥ 10 → {'PASS' if g4 else 'FAIL'}")
        L.append(f"* **Karar: {'PASS' if (g1 and g2 and g4) else ('PARTIAL' if g2 else 'FAIL')}**")
    else:
        L.append("* Eksik koşu.")
    txt = "\n".join(L) + "\n"
    open(os.path.join(R, "SUMMARY.md"), "w", encoding="utf-8").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
