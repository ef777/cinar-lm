r"""V6-0 Ek 14 özeti: ham JSON'lardan kapılar G14-1..G14-4, hüküm, mekanizma tahminleri M14-a/M14-b, seçim ve prototip köprüsü
(ön kayıt DESIGN_V6_0.md Ek 14). Ek 13 yalnız karşılaştırma için gösterilir.

Çıktı: results/v6/v6_0/EK14_SUMMARY.{json,md}. Eksik JSON'lar "bekliyor" yazılır (koşu sürerken de çalışır).
Taban: Ek 12'nin üç köprüsü (aynı test soruları, `ek12_test_ek12_s{6,7,8}.json`) ve Ek 12 H12 ortalaması (`ek12_hand.json`).
"""
from __future__ import annotations

import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RR = os.path.join(ROOT, "results", "v6", "v6_0")
P8 = os.path.join(RR, "p8_integrated")
DG = os.path.join(RR, "diag_seen", "p8_integrated")
SEEDS = (6, 7, 8)
TAG, BASE, PREV = "_ek14", "_ek12", "_ek13"
REG = ("ood", "free_seen_ood", "lx_val_ood", "lx_new_iid", "lx_new_ood", "lx_held_iid", "lx_held_ood",
       "free_new_iid", "free_new_ood", "fr_new_iid", "fr_new_ood", "ci_new_iid", "ci_new_ood")
KEYS = ("bridge", "bridge@oracle", "randproc", "noproc_e2e", "lm_only")


def load(path):
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 2) if xs else None


def table(tag):
    runs = {s: load(os.path.join(P8, f"ek12_test{tag}_s{s}.json")) for s in SEEDS}
    tab = {s: {k: {r: j["results"][k].get(r) for r in REG} for k in KEYS} for s, j in runs.items() if j}
    done = [s for s in SEEDS if s in tab]
    m = {k: {r: mean([tab[s][k][r] for s in done]) for r in REG} for k in KEYS} if done else {}
    return tab, done, m


def hand_mean(fname, tag):
    hj = load(os.path.join(P8, fname))
    hand = {k: (v["bridge"], v["lm_only"]) for k, v in hj["results"].items()} if hj else {}
    hs = [hand[f"p8b_bridge{tag}_s{s}"] for s in SEEDS if f"p8b_bridge{tag}_s{s}" in hand]
    return hand, len(hs), (mean([h[0] for h in hs]), mean([h[1] for h in hs])) if hs else (None, None)


def mech(tag):
    """Mekanizma tahmini (doğrulama bölmesi, görülen aileler): F1 artırma bulunma oranı, aile başına."""
    out = {}
    for s in SEEDS:
        j = load(os.path.join(DG, f"ek10_seqdiag_val_p8b_bridge{tag}_s{s}.json"))
        if j:
            r = j["results"]["free_seen_ood"]
            out[s] = {f: {"ADDI_found": r[f].get("ADDI_found"), "COPY_args_ok": r[f].get("COPY_args_ok"),
                          "SET_args_ok": r[f].get("SET_args_ok"), "SET_dst_bad": r[f].get("SET_dst_bad", 0),
                          "SUB_found": r[f].get("SUB_found")} for f in ("F1", "F2", "F3", "F4", "F5")}
    return out


def main():
    tab, done, m = table(TAG)
    btab, bdone, bm = table(BASE)
    hand, nh, (h_b, h_lm) = hand_mean("ek14_hand.json", TAG)
    _pt, pdone, pm = table(PREV)
    _ph, _nph, (ph_b, _ph_lm) = hand_mean("ek13_hand.json", PREV)
    bhand, nbh, (bh_b, _bh_lm) = hand_mean("ek12_hand.json", BASE)
    mk = mech(TAG)
    mk_base = mech(BASE)
    mk_prev = mech(PREV)
    gates, verdict = {}, None
    if len(done) == 3 and nh == 3 and len(bdone) == 3 and nbh == 3:
        b, e = m["bridge"], bm["bridge"]
        gates = {"G14-1 free_seen_ood>=95": b["free_seen_ood"] >= 95.0,
                 "G14-2 lx_new_iid ve lx_new_ood >= Ek12-5": b["lx_new_iid"] >= e["lx_new_iid"] - 5.0
                 and b["lx_new_ood"] >= e["lx_new_ood"] - 5.0,
                 "G14-3 ood>=95": b["ood"] >= 95.0,
                 "G14-4 H12 >= Ek12 H12 - 2,5": h_b >= bh_b - 2.5}
        if all(gates.values()):
            verdict = "PASS"
        elif gates["G14-1 free_seen_ood>=95"] and gates["G14-3 ood>=95"]:
            verdict = "PARTIAL"
        else:
            verdict = "FAIL"
    else:
        verdict = f"bekliyor ({len(done)}/3 tohum, H12 {nh}/3; taban {len(bdone)}/3, taban H12 {nbh}/3)"
    mech_ok = (len(mk) == 3 and all((mk[s]["F1"]["ADDI_found"] or 0.0) >= 90.0 for s in SEEDS)) if mk else None   # M14-a

    def dst(d):
        return mean([d[s]["F1"]["SET_dst_bad"] + d[s]["F4"]["SET_dst_bad"] for s in d]) if d else None
    dst14, dst12 = dst(mk), dst(mk_base)
    mech_b = (len(mk) == 3 and len(mk_base) == 3 and dst14 <= 2.0 * dst12
              and all((mk[s]["F2"]["SUB_found"] or 0.0) >= 95.0 for s in SEEDS)) if mk and mk_base else None   # M14-b
    cand = []
    for s in SEEDS:
        t = load(os.path.join(P8, f"p8b_train{TAG}_s{s}.json"))
        if t and t.get("history"):
            v = t["history"][-1]["val"]["bridge"]
            sc = mean([v.get("lx_val_ood"), v.get("free_seen_ood")])
            cand.append((-(sc or 0.0), -(v.get("ood") or 0.0), s, v.get("lx_val_ood"), v.get("free_seen_ood"), v.get("ood"),
                         t["elapsed_s"]))
    cand.sort()
    sel = cand[0][2] if len(cand) == 3 else None
    # prototip köprüsü: Ek 13 ve Ek 14'ün seçilen köprüleri (aday koşulu sağlananlar), YALNIZ doğrulama bölmesi (eval_ek12 --split val)
    e13 = load(os.path.join(RR, "EK13_SUMMARY.json")) or {}
    s12 = e13.get("selected")
    ok12 = bool(e13.get("gates", {}).get("G13-1 free_seen_ood>=95")) and bool(e13.get("gates", {}).get("G13-3 ood>=95"))   # Ek 13 adaylığı
    ok13 = bool(gates) and gates["G14-1 free_seen_ood>=95"] and gates["G14-3 ood>=95"]   # Ek 14: PASS ya da PARTIAL
    proto = {}
    for name in ([s12] if s12 and ok12 else []) + ([f"p8b_bridge{TAG}_s{sel}"] if sel is not None and ok13 else []):
        tag_seed = name.replace("p8b_bridge", "")
        j = load(os.path.join(P8, f"ek12_val{tag_seed}.json"))
        if j:
            v = j["results"]["bridge"]
            proto[name] = {"lx_val_ood": v.get("lx_val_ood"), "free_seen_ood": v.get("free_seen_ood"),
                           "score": mean([v.get("lx_val_ood"), v.get("free_seen_ood")])}
    n_elig = int(bool(s12 and ok12)) + int(sel is not None and ok13)
    if gates and len(proto) == n_elig:
        proto_pick = max(proto, key=lambda k: proto[k]["score"]) if proto else "p8b_bridge_ek8_s8 (aday yok; değişmez)"
    else:
        proto_pick = None
    out = {"seeds_done": done, "per_seed": tab, "mean": m, "base_ek12_mean": bm, "gates": gates, "verdict": verdict,
           "ek13_mean": pm, "hand": hand, "hand_ek14_mean": {"bridge": h_b, "lm_only": h_lm}, "hand_ek12_mean": bh_b,
           "hand_ek13_mean": ph_b, "mechanism_val": mk, "mechanism_val_ek12": mk_base, "mechanism_val_ek13": mk_prev,
           "M14-a F1_ADDI>=90_all_seeds": mech_ok, "M14-b dst(F1+F4)<=2xEk12 ve F2_SUB>=95": mech_b,
           "dst_bad_F1+F4_mean": {"ek14": dst14, "ek12": dst12, "ek13": dst(mk_prev)},
           "val_selection": [{"seed": c[2], "val_lx_val_ood": c[3], "val_free_seen_ood": c[4], "val_ood": c[5],
                              "elapsed_s": c[6]} for c in cand],
           "selected": f"p8b_bridge{TAG}_s{sel}" if sel is not None else None,
           "selected_test": tab.get(sel, {}).get("bridge") if sel is not None else None,
           "prototype_eligible": {"ek13 (G13-1 ve G13-3)": ok12, "ek14 (G14-1 ve G14-3)": ok13},
           "prototype_val": proto, "prototype_bridge": proto_pick}
    json.dump(out, open(os.path.join(RR, "EK14_SUMMARY.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    hdr = "| | " + " | ".join(REG) + " |"
    sep = "|---" * (len(REG) + 1) + "|"
    L = ["# V6-0 Ek 14 — uyarlanır çapa (`_ek14`; otomatik özet, ham JSON'dan)", "",
         f"Hüküm: **{verdict}**  ·  tamamlanan tohumlar: {done}", "",
         "Veri Ek 12 ile aynı (aynı metinler); tek fark olay konumu: çapa sözcüğünün son tokenı belirsizse (`ambig_tokens.json`) bir token sağa. "
         "Ana ölçüt görülen aileler (`free_seen_ood`, F1–F5) ve Ek 12'ye göre yeni aileler (`lx_new_*`) ile H12.", ""]
    if bm:
        L += ["## Taban: Ek 12 (3 tohum ortalaması, aynı test soruları)", "", hdr, sep,
              "| bridge | " + " | ".join(str(bm["bridge"][r]) for r in REG) + " |", ""]
    if pm:
        L += ["## Karşılaştırma: Ek 13 (3 tohum ortalaması)", "", hdr, sep,
              "| bridge | " + " | ".join(str(pm["bridge"][r]) for r in REG) + " |", ""]
    if done:
        L += ["## `_ek14` (3 tohum ortalaması)", "", hdr, sep]
        for k, v in m.items():
            L.append(f"| {k} | " + " | ".join(str(v[r]) for r in REG) + " |")
        L += ["", "Tohum başına köprü:", "", hdr, sep]
        for s in done:
            L.append(f"| s{s} | " + " | ".join(str(tab[s]["bridge"][r]) for r in REG) + " |")
        L.append("")
    if hand:
        L += ["## El yazısı H12 (40 soru; açgözlü üretim, dizge eşitliği)", "", "| köprü | köprü açık | yalnız dil modeli |",
              "|---|---|---|"] + [f"| {k} | {v[0]} | {v[1]} |" for k, v in hand.items()]
        L += ["", f"Ek 14 ortalaması: köprü {h_b}, yalnız dil modeli {h_lm}; Ek 12 ortalaması: köprü {bh_b}; Ek 13: {ph_b}", ""]
    if gates:
        L += ["## Kapılar", ""] + [f"- {k}: {'TUTTU' if v else 'TUTMADI'}" for k, v in gates.items()] + [""]
    if mk or mk_base:
        L += ["## Mekanizma tahmini (doğrulama bölmesi, görülen aileler; `research/v6/diag_seq.py`)", "",
              "| köprü | F1 artırma bulundu | F3 artırma bulundu | F2 çıkarma bulundu | F1+F4 bildirim hedefi yanlış | F5 kopya doğru |",
              "|---|---|---|---|---|---|"]
        for nm, d in (("Ek 12", mk_base), ("Ek 13", mk_prev), ("Ek 14", mk)):
            for s, r in d.items():
                L.append(f"| {nm} s{s} | {r['F1']['ADDI_found']} | {r['F3']['ADDI_found']} | {r['F2']['SUB_found']} | "
                         f"{r['F1']['SET_dst_bad'] + r['F4']['SET_dst_bad']} | {r['F5']['COPY_args_ok']} |")
        L += ["", f"M14-a (F1 artırma ≥ 90, üç tohumda): {mech_ok}",
              f"M14-b (F1+F4 bildirim hedefi hatası ort. ≤ 2 × Ek 12 = {dst12} → Ek 14 {dst14}; F2 çıkarma ≥ 95 üç tohumda): {mech_b}", ""]
    if cand:
        L += ["## Doğrulamayla seçim (son adım ort.(`lx_val_ood`, `free_seen_ood`), doğrulama bölmesi)", ""]
        L += [f"- s{c[2]}: val lx_val_ood {c[3]}, val free_seen_ood {c[4]}, val ood {c[5]} ({c[6]:.0f} s)" for c in cand]
        if sel is not None:
            L += ["", f"Seçilen: **`p8b_bridge{TAG}_s{sel}`**; testi: {tab.get(sel, {}).get('bridge')}"]
        L.append("")
    if proto or proto_pick:
        L += ["## Prototip köprüsü (yalnız doğrulama bölmesi)", "", f"Aday koşulları: Ek 13 G13-1 ve G13-3 {ok12}; Ek 14 G14-1 ve G14-3 {ok13}", ""] + \
             [f"- {k}: lx_val_ood {v['lx_val_ood']}, free_seen_ood {v['free_seen_ood']}, ort. {v['score']}" for k, v in proto.items()]
        L += ["", f"Seçilen prototip köprüsü: **{proto_pick}**", ""]
    open(os.path.join(RR, "EK14_SUMMARY.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
