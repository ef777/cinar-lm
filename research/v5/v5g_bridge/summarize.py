r"""V5-G özet: results/v5/v5g_bridge/*.json -> markdown tablolar + ön kayıtlı kapılar (DESIGN.md §5).

Tüm sayılar ham JSON'dan okunur (elle kopyalama yok). Kullanım: python research/v5/v5g_bridge/summarize.py
"""
from __future__ import annotations

import glob
import io
import json
import os

RES = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "v5", "v5g_bridge"))
REGS = ["iid", "len32", "len64", "len128", "struct", "num"]


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def row(label, ev, seg=False):
    if not ev:
        return f"| {label} | " + " | ".join(["—"] * len(REGS)) + " |"
    cells = []
    for r in REGS:
        py, tr = ev.get(f"python_{r}"), ev.get(f"turkish_{r}")
        if py is None:
            cells.append("—")
            continue
        c = f"{py:.1f} / {tr:.1f}"
        if seg and f"seg_python_{r}" in ev:
            c += f" <sub>seg {ev[f'seg_python_{r}']:.0f}/{ev[f'seg_turkish_{r}']:.0f}</sub>"
        cells.append(c)
    return f"| {label} | " + " | ".join(cells) + " |"


def mean2(ev, r):
    return (ev[f"python_{r}"] + ev[f"turkish_{r}"]) / 2.0


def gates(br, ctl, lit):
    out = []
    if br:
        g1 = br["python_iid"] >= 95 and br["turkish_iid"] >= 95
        out.append(("G1 köprü (Py ve TR IID ≥ 95)", g1, f"Py {br['python_iid']:.1f} / TR {br['turkish_iid']:.1f}"))
        g2 = mean2(br, "len32") >= 85 and mean2(br, "len64") >= 70
        out.append(("G2 uzunluk (ort. len32 ≥ 85, len64 ≥ 70)", g2, f"len32 {mean2(br, 'len32'):.1f} · len64 {mean2(br, 'len64'):.1f}"))
        g3 = mean2(br, "struct") >= 75
        out.append(("G3 yapı (ort. struct ≥ 75)", g3, f"struct {mean2(br, 'struct'):.1f}"))
        if ctl:
            d32 = mean2(br, "len32") - mean2(ctl, "len32")
            dst = mean2(br, "struct") - mean2(ctl, "struct")
            out.append(("G4 kontrol farkı (len32 ve struct ≥ +30)", d32 >= 30 and dst >= 30, f"len32 {d32:+.1f} · struct {dst:+.1f}"))
    if lit:
        out.append(("G5 sayı (lit, ort. num ≥ 80)", mean2(lit, "num") >= 80, f"num {mean2(lit, 'num'):.1f}"))
    return out


def main():
    hdr = "| Model | " + " | ".join(REGS) + " |\n|---|" + "---:|" * len(REGS)
    orc = load("v5g_oracle_packet.json")
    print("## Ana tablo (n=256, Python / Türkçe, %)\n")
    print(hdr)
    print(row("**oracle_packet tavanı**", orc["final_eval"] if orc else None))
    runs = [
        ("v1 `bridge` (parse+ce+trace)", "v5g_bridge_s0.json"),
        ("v1 `bridge_lit`", "v5g_bridge_lit_s0.json"),
        ("v2 sert kapı baştan", "v5g_bridge_v2_s0.json"),
        ("v3 sert kapı %60'tan", "v5g_bridge_v3_s0.json"),
        ("v3a ev_w=10, kapı yok", "v5g_bridge_v3a_nost_s0.json"),
        ("v4 yalnız-parse ev_w=10", "v5g_bridge_v4_p10_s0.json"),
        ("v4 yalnız-parse ev_w=1", "v5g_bridge_v4_p1_s0.json"),
        ("v4 yalnız-parse + lit", "v5g_bridge_v4_p10_lit_s0.json"),
        ("v4c +çağrı kuralı (yumuşak)", "v5g_bridge_v4c_p10_s0.json"),
        ("v4c +lit (yumuşak)", "v5g_bridge_v4c_p10_lit_s0.json"),
        ("`body_aux` v1 (işlemcisiz)", "v5g_body_aux_s0.json"),
        ("`body_aux` v2 (işlemcisiz)", "v5g_body_aux_v2_s0.json"),
        ("`body_aux` v4c 4000 adım (işlemcisiz, eşit bütçe)", "v5g_body_aux_v4c_s0.json"),
        ("`body_aux` v4c +lit 4000 adım", "v5g_body_aux_v4c_lit_s0.json"),
        ("v4d keşif: +lit +ELSE'siz IF", "v5g_bridge_v4d_noelse_s0.json"),
    ]
    for lab, fn in runs:
        r = load(fn)
        if r:
            print(row(lab, r["final_eval"], seg=True))
    print("\n## Sert paket (modelin argmax kararları, tek-sıcak) — sonradan eklenen çıkarım kipi\n")
    print(hdr)
    print(row("**oracle_packet tavanı**", orc["final_eval"] if orc else None))
    for lab, fn in runs:
        r = load(fn)
        if r and r.get("final_eval_hard"):
            print(row(lab.replace("(yumuşak)", "(sert)"), r["final_eval_hard"], seg=True))
    for fn in sorted(glob.glob(os.path.join(RES, "*_eval_softhard.json"))):
        r = json.load(open(fn, encoding="utf-8"))
        print(row(f"{r['ckpt']} (sert, yeniden değerlendirme)", r.get("hard")))

    # Tohum özetleri (ortalama ± örneklem std)
    import statistics as stt
    seed_mean = {}
    for base in ("v5g_bridge_v4c_p10", "v5g_bridge_v4c_p10_lit"):
        fs = sorted(glob.glob(os.path.join(RES, base + "_s[0-9].json")))
        if len(fs) > 1:
            evs = [json.load(open(f, encoding="utf-8"))["final_eval"] for f in fs]
            print(f"\n## {base}: {len(fs)} tohum, yumuşak (ortalama ± std)\n")
            print(hdr)
            cells, mean_ev = [], {}
            for r in REGS:
                pair = []
                for fmt in ("python", "turkish"):
                    v = [e[f"{fmt}_{r}"] for e in evs]
                    mean_ev[f"{fmt}_{r}"] = stt.mean(v)
                    pair.append(f"{stt.mean(v):.1f}±{stt.stdev(v):.1f}")
                cells.append(" / ".join(pair))
            print(f"| ort. ({len(fs)} tohum) | " + " | ".join(cells) + " |")
            for f, e in zip(fs, evs):
                print(row(os.path.basename(f), e, seg=True))
            seed_mean[base] = mean_ev

    print("\n## Ön kayıtlı kapılar\n")
    ctl_name = next((n for n in ("v5g_body_aux_v4c_s0.json", "v5g_body_aux_v2_s0.json", "v5g_body_aux_s0.json") if load(n)), None)
    ctl = load(ctl_name) if ctl_name else None
    ctl_ev = ctl["final_eval"] if ctl else None
    print(f"_Kontrol (G4): `{ctl_name}` ({ctl['args'].get('steps') if ctl else '?'} adım), tek tohum._\n")
    for title, br_fn, lit_fn, key in [
        ("v1 (ön kayıtlı ilk koşu, yumuşak)", "v5g_bridge_s0.json", "v5g_bridge_lit_s0.json", "final_eval"),
        ("v4c tohum 0 (5. iterasyon, yumuşak)", "v5g_bridge_v4c_p10_s0.json", "v5g_bridge_v4c_p10_lit_s0.json", "final_eval"),
        ("v4c tohum 0 (5. iterasyon, SERT)", "v5g_bridge_v4c_p10_s0.json", "v5g_bridge_v4c_p10_lit_s0.json", "final_eval_hard"),
    ]:
        br, lit = load(br_fn), load(lit_fn)
        if not br:
            continue
        print(f"**{title}**\n")
        print("| Kapı | Sonuç | Değer |\n|---|---|---|")
        for g, ok, val in gates(br.get(key), ctl_ev, lit.get(key) if lit else None):
            print(f"| {g} | {'PASS' if ok else 'FAIL'} | {val} |")
        print()
    if len(seed_mean) == 2:
        print("**v4c 3-tohum ortalaması (yumuşak) — ana sonuç**\n")
        print("| Kapı | Sonuç | Değer |\n|---|---|---|")
        for g, ok, val in gates(seed_mean["v5g_bridge_v4c_p10"], ctl_ev, seed_mean["v5g_bridge_v4c_p10_lit"]):
            print(f"| {g} | {'PASS' if ok else 'FAIL'} | {val} |")
        print()
    v4d = load("v5g_bridge_v4d_noelse_s0.json")
    if v4d:
        print("\n## Keşif v4d (DESIGN Ek A; kapı değil): eğitimde %50 ELSE'siz IF\n")
        print(hdr)
        print(row("v4d +lit +ELSE'siz IF (yumuşak)", v4d["final_eval"], seg=True))


if __name__ == "__main__":
    import contextlib
    import sys
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        main()
    txt = buf.getvalue()
    with open(os.path.join(RES, "SUMMARY.md"), "w", encoding="utf-8") as f:
        f.write("# V5-G özet (otomatik, ham JSON'dan: research/v5/v5g_bridge/summarize.py)\n\n" + txt)
    sys.stdout.reconfigure(encoding="utf-8")
    print(txt)
