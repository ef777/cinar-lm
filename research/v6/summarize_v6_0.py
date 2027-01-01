"""V6-0 özeti: ön kayıtlı G1-G5 (research/v6/DESIGN_V6_0.md) yalnız ham JSON'lardan -> results/v6/v6_0/V6_0_SUMMARY.{json,md}.
Eksik bir sonuç 'koşulmadı' olarak yazılır (hüküm uydurulmaz)."""
import json
import os
import shutil
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RR = os.path.join(REPO, "results", "v6", "v6_0")
W = r"E:\cinar_cikti\v6\v6_0"


def jl(p):
    try:
        return json.load(open(p, encoding="utf-8"))
    except FileNotFoundError:
        return None


def mean(xs):
    return round(sum(xs) / len(xs), 2) if xs else None


def main():
    out = {"on_kayit": "research/v6/DESIGN_V6_0.md"}
    base_ev = [json.loads(line) for line in open(os.path.join(RR, "base_161m_eval.jsonl"), encoding="utf-8")]
    base = next(r["eval"] for r in base_ev if r["patch"] == 0)
    res = jl(os.path.join(W, "v6_result.json"))
    if res is not None:
        shutil.copyfile(os.path.join(W, "v6_result.json"), os.path.join(RR, "v6_0_result.json"))
    new = (res or {}).get("final_eval", {})
    g = {}
    if new:
        b = lambda k: new[k]["bpb"]  # noqa: E731
        g["G1"] = {"v6_val1024": b("v6_val1024"), "taban": base["v6_val1024"]["bpb"], "esik": 1.600,
                   "PASS": b("v6_val1024") <= 1.600}
        g["G2"] = {"temiz_kanonik": b("temiz_kanonik"), "temiz_tam1024": b("temiz_tam1024"),
                   "taban": [base["temiz_kanonik"]["bpb"], base["temiz_tam1024"]["bpb"]],
                   "PASS": b("temiz_kanonik") <= 1.6034 and b("temiz_tam1024") <= 1.5756,
                   "G2+ (hedef, kapı değil) temiz_kanonik <= 1,585": b("temiz_kanonik") <= 1.585}
        out["egitim"] = {k: res.get(k) for k in ("step", "tokens", "elapsed_h", "micro", "accum", "tok_per_step",
                                                  "weights_sha256", "fast_delta", "fast_swa")}
        out["egitim"]["final_v32_egitim_sureci"] = res.get("final_v32")
        out["bpb_yeni"], out["bpb_taban"] = new, base
    r0 = jl(os.path.join(REPO, "results", "v5_2", "v52a", "regress_base.json"))
    r1 = jl(os.path.join(RR, "v52a", "regress_base.json"))
    if r1 is not None:
        kc = lambda r: round(r["k_curve"]["k2"]["avg"] - r["k_curve"]["k0"]["avg"], 2)  # noqa: E731
        v = lambda r, k: r["v32"][k]  # noqa: E731
        g["G3"] = {"nl_ood_avg": [r0["nl_ood"]["avg"], r1["nl_ood"]["avg"], ">= 26,67"],
                   "5_nesne_k4_mc": [v(r0, "5_nesne_k4_mc"), v(r1, "5_nesne_k4_mc"), ">= 70,83"],
                   "5_nesne_k4_parite": [v(r0, "5_nesne_k4_parite"), v(r1, "5_nesne_k4_parite"), ">= 91,67"],
                   "yazmac_mc": [v(r0, "yazmac_mc"), v(r1, "yazmac_mc"), ">= 15,0"],
                   "k2_eksi_k0": [kc(r0), kc(r1), ">= 20"]}
        g["G3"]["PASS"] = (r1["nl_ood"]["avg"] >= 26.67 and v(r1, "5_nesne_k4_mc") >= 70.83
                           and v(r1, "5_nesne_k4_parite") >= 91.67 and v(r1, "yazmac_mc") >= 15.0 and kc(r1) >= 20)
        out["gerileme"] = {"taban_161m": {k: r0[k] for k in ("bpb_canon", "nl_ood", "k_curve", "v32", "code_iid", "code_ood")
                                          if k in r0},
                           "v6_0": {k: r1[k] for k in ("bpb_canon", "nl_ood", "k_curve", "v32", "code_iid", "code_ood")
                                    if k in r1}}
    p9 = jl(os.path.join(RR, "p9_stream", "p9_xpu.json"))
    if p9 is not None:
        off = p9["exact_bridge_off"]
        d = round(off["65536"]["peak_vram_mb"] - off["1024"]["peak_vram_mb"], 1)
        g["G4"] = {"exact_off_peak_mb": {L: off[L]["peak_vram_mb"] for L in off},
                   "exact_on_peak_mb": {L: p9["exact_bridge_on"][L]["peak_vram_mb"] for L in p9["exact_bridge_on"]},
                   "delta_1024_65536_mb": d, "PASS": abs(d) <= 5.0}
    pd = os.path.join(RR, "p8_integrated")
    tabs = {}
    srcs = {"_w0": (pd, "_w0"), "_w300": (pd, "_w300"), "_w1000": (pd, "_w1000"),   # Ek 4: yeni gövde, 1.000 adım
            "_d1": (os.path.join(RR, "d1_eski_govde", "p8_integrated"), "_w300"),   # Ek 3: eski gövde + aynı 300 adım
            "_st2": (os.path.join(REPO, "results", "v5_2", "p8_integrated"), "_st2"),  # V5.2 P8b Ek 2 (eski gövde, ek eğitimsiz)
            "_ws0": (pd, "_ws0")}                                                    # Ek 5: sıcak başlangıç hep s0, veri tohumu 3-5
    for tag, (dd, ft) in srcs.items():
        per = {}
        for s in ((3, 4, 5) if tag == "_ws0" else (0, 1, 2)):
            r = jl(os.path.join(dd, f"p8b_test_nlvars{ft}_s{s}.json"))
            if r is not None:
                per[s] = {k: v.get("ood") for k, v in r["results"].items() if isinstance(v, dict) and "ood" in v and not k.startswith("_")}
        if per:
            keys = sorted({k for v in per.values() for k in v})
            tabs[tag] = {"tohum": per, "ort": {k: mean([per[s][k] for s in per if per[s].get(k) is not None]) for k in keys}}
    out["kopru"] = tabs
    if "_w300" in tabs and len(tabs["_w300"]["tohum"]) == 3:
        m = tabs["_w300"]["ort"]["bridge"]
        g["G5"] = {"bridge_ood_ort": m, "taban_161m": 84.57, "esik": 81.57, "PASS": m >= 81.57}
    if "_d1" in tabs and "_w300" in tabs and len(tabs["_d1"]["tohum"]) == 3 and len(tabs["_w300"]["tohum"]) == 3:
        dif = [round(tabs["_w300"]["tohum"][s]["bridge"] - tabs["_d1"]["tohum"][s]["bridge"], 2) for s in (0, 1, 2)]
        md = round(sum(dif) / 3, 2)
        out["D1"] = {"G5_eksi_D1_tohum": dif, "ort": md, "kural": "ort >= 2 ve 3 tohumda > 0",
                     "yeni_govde_katkisi": md >= 2 and all(x > 0 for x in dif)}
    if "_w1000" in tabs and len(tabs["_w1000"]["tohum"]) == 3:
        m = tabs["_w1000"]["ort"]["bridge"]
        out["Ek4"] = {"w1000_bridge_ort": m, "w1000_oracle_ort": tabs["_w1000"]["ort"].get("bridge@oracle"), "esik_D1_300": 90.62,
                      "fark_uyarlama_suresindendi": m >= 90.62}
    if "_ws0" in tabs and len(tabs["_ws0"]["tohum"]) == 3:                 # Ek 5 (önceden yazılmış kurallar)
        vals = tabs["_ws0"]["tohum"]
        n95 = sum(vals[s]["bridge"] >= 95.0 for s in vals)
        cand = []
        for tg, seeds in (("_w1000", (0, 1, 2)), ("_ws0", (3, 4, 5))):
            for s_ in seeds:
                tr = jl(os.path.join(pd, f"p8b_train{tg}_s{s_}.json"))
                te = jl(os.path.join(pd, f"p8b_test_nlvars{tg}_s{s_}.json"))
                if tr is None or te is None:
                    continue
                v = tr["history"][-1]["val"]["bridge"]
                cand.append({"kopru": f"p8b_bridge{tg}_s{s_}", "val_ood": v["ood"], "val_iid": v["iid"], "tohum": s_,
                             "test_ood": te["results"]["bridge"]["ood"], "test_tavan": te["results"]["bridge@oracle"]["ood"]})
        best = sorted(cand, key=lambda c: (-c["val_ood"], -c["val_iid"], c["tohum"]))[0] if len(cand) == 6 else None
        out["Ek5"] = {"ws0_tohum_3_5": {s_: vals[s_]["bridge"] for s_ in vals}, "ws0_ort": tabs["_ws0"]["ort"]["bridge"],
                      "n_ge_95": n95, "hukum_H": "sıcak başlangıçtan miras" if n95 >= 2 else "eğitim gidişatı şansı",
                      "adaylar": cand, "secilen": best}
    out["kapilar"] = g
    body = [k for k in ("G1", "G2", "G3", "G4") if k in g]
    if len(body) == 4:
        if not g["G1"]["PASS"]:
            hk = "FAIL"
        elif all(g[k]["PASS"] for k in body):
            hk = "PASS"
        else:
            hk = "PARTIAL"
    else:
        hk = f"EKSİK (koşulan: {body})"
    out["hukum_govde"] = hk
    out["hukum_kopru"] = ("PASS" if g["G5"]["PASS"] else "FAIL") if "G5" in g else "koşulmadı"
    json.dump(out, open(os.path.join(RR, "V6_0_SUMMARY.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    L = ["# V6-0 özeti (ham JSON'dan otomatik; ön kayıt research/v6/DESIGN_V6_0.md)", "",
         f"**Gövde hükmü: {hk}** · **Köprü hükmü (G5): {out['hukum_kopru']}**", ""]
    if "egitim" in out:
        e = out["egitim"]
        L += [f"Eğitim: {e['step']} adım, {e['tokens'] / 1e6:.1f}M token, {e['elapsed_h']} sa; ağırlık sha256 `{e['weights_sha256']}`", ""]
    L += ["| Kapı | Ölçüm | 161M | V6-0 | Eşik | Sonuç |", "|---|---|---|---|---|---|"]
    if "G1" in g:
        L.append(f"| G1 | v6_val1024 BPB | {g['G1']['taban']} | {g['G1']['v6_val1024']} | ≤ 1,600 | {'PASS' if g['G1']['PASS'] else 'FAIL'} |")
    if "G2" in g:
        L.append(f"| G2 | temiz_kanonik / temiz_tam1024 | {g['G2']['taban'][0]} / {g['G2']['taban'][1]} | "
                 f"{g['G2']['temiz_kanonik']} / {g['G2']['temiz_tam1024']} | ≤ taban | {'PASS' if g['G2']['PASS'] else 'FAIL'} |")
    if "G3" in g:
        for k in ("nl_ood_avg", "5_nesne_k4_mc", "5_nesne_k4_parite", "yazmac_mc", "k2_eksi_k0"):
            a0, a1, th = g["G3"][k]
            L.append(f"| G3 | {k} | {a0} | {a1} | {th} | |")
        L.append(f"| G3 | (tümü) | | | | {'PASS' if g['G3']['PASS'] else 'FAIL'} |")
    if "G4" in g:
        L.append(f"| G4 | akış tepe VRAM 1.024→65.536 (köprü kapalı) | | {g['G4']['delta_1024_65536_mb']} MB fark | ≤ 5 MB | "
                 f"{'PASS' if g['G4']['PASS'] else 'FAIL'} |")
    if "G5" in g:
        L.append(f"| G5 | P8b nl_vars OOD (köprü, 3 tohum ort.) | 84,57 | {g['G5']['bridge_ood_ort']} | ≥ 81,57 | "
                 f"{'PASS' if g['G5']['PASS'] else 'FAIL'} |")
    if "Ek4" in out:
        e4 = out["Ek4"]
        L += ["", f"**Ek 4:** yeni gövde 1.000 adım köprü ort. {e4['w1000_bridge_ort']} (tavan {e4['w1000_oracle_ort']}) → "
              f"{'fark uyarlama süresindendi (≥ 90,62)' if e4['fark_uyarlama_suresindendi'] else 'fark yeni gövde bedeli (< 90,62)'}."]
    if "Ek5" in out:
        e5 = out["Ek5"]
        L += ["", f"**Ek 5 (H):** sıcak başlangıç hep s0, veri tohumu 3–5: {list(e5['ws0_tohum_3_5'].values())} (ort. {e5['ws0_ort']}); "
              f"≥ 95 olan {e5['n_ge_95']}/3 → **{e5['hukum_H']}**."]
        if e5["secilen"]:
            b = e5["secilen"]
            L += ["", f"**Ek 5 seçim (doğrulama OOD'una göre):** {b['kopru']} (doğrulama OOD {b['val_ood']}) → test OOD **{b['test_ood']}** "
                  f"(tavan {b['test_tavan']}).", "", "| köprü | doğrulama OOD | doğrulama IID | test OOD | tavan |", "|---|---|---|---|---|"]
            L += [f"| {c['kopru']} | {c['val_ood']} | {c['val_iid']} | {c['test_ood']} | {c['test_tavan']} |" for c in e5["adaylar"]]
    if "D1" in out:
        d1 = out["D1"]
        L += ["", f"**D1 (Ek 3, teşhis):** G5 − D1 köprü farkı tohum başına {d1['G5_eksi_D1_tohum']}, ort. {d1['ort']} → "
              f"yeni gövde katkısı {'VAR' if d1['yeni_govde_katkisi'] else 'gösterilemedi'} (kural: {d1['kural']})."]
    for tag, nm in (("_st2", "Referans: V5.2 P8b Ek 2 (eski gövde, ek eğitimsiz)"),
                    ("_w0", "D0 (teşhis): eski köprü yeni gövdede, uyarlamasız"), ("_w300", "G5: yeni gövde + sıcak başlangıç, 300 adım"),
                    ("_d1", "D1 (Ek 3, teşhis): eski gövde + aynı sıcak başlangıç, 300 adım"),
                    ("_w1000", "Ek 4: yeni gövde + sıcak başlangıç, 1.000 adım"),
                    ("_ws0", "Ek 5: yeni gövde, sıcak başlangıç hep s0, veri tohumu 3–5, 1.000 adım")):
        if tag in tabs:
            L += ["", f"**{nm}** — nl_vars OOD, tohum başına ve ortalama:", "", "| değişke | " +
                  " | ".join(f"s{s}" for s in tabs[tag]["tohum"]) + " | ort. |", "|---|" + "---|" * (len(tabs[tag]["tohum"]) + 1)]
            for k, mv in tabs[tag]["ort"].items():
                L.append(f"| {k} | " + " | ".join(str(tabs[tag]["tohum"][s].get(k)) for s in tabs[tag]["tohum"]) + f" | {mv} |")
    open(os.path.join(RR, "V6_0_SUMMARY.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.exit(main())
