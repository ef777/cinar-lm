r"""P9 özet (DESIGN_P9.md §3 kapıları) — yalnız ham JSON'dan: p9_exact_161m, p9_long_cpu, p9_cpu_decode_profile, p9_xpu, p9_long_xpu65k."""
import json
import sys
import os

D = os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "v5_2", "p9_stream")


def J(n):
    f = os.path.join(D, n)
    return json.load(open(f, encoding="utf-8")) if os.path.exists(f) else None


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    L = ["# P9 özet (otomatik, `summarize_p9.py`; ön kayıt `research/v5_2/p9_stream/DESIGN_P9.md`)", ""]
    ex = J("p9_exact_161m.json")
    g1 = None
    if ex:
        L += ["## P9-1 kesinlik (CPU fp32, L=512, konum 256–511, %d dizi)" % ex["n_seq"], "", "| motor | max abs Δlogit | BPB motor | BPB tam |", "|---|---|---|---|"]
        for k, v in ex["engines"].items():
            L.append(f"| {k} | {v['max_abs_dlogit']} | {v['bpb_engine']} | {v['bpb_full']} |")
        g1 = all(v["max_abs_dlogit"] <= 1e-3 and abs(v["bpb_engine"] - v["bpb_full"]) <= 1e-3 for k, v in ex["engines"].items() if k.startswith("exact"))
        sb = ex["state_bytes_exact_B1_fp32"]
        L += ["", "Durum baytı (B=1, fp32): " + ", ".join(f"{k} {v:,}" for k, v in sb.items()), "",
              f"**P9-1:** {'PASS' if g1 else 'FAIL'}", ""]
    lc = J("p9_long_cpu.json")
    if lc:
        L += ["## P9-A uzun bağlam BPB (CPU fp32, C=256 önek + son %d token C=1; betimsel)" % lc["n_dec"], ""]
        for Ls, d in lc["by_L"].items():
            keys = [k for k in d["exact"] if k != "decode_tail_C1"]
            L += [f"L={Ls}:", "", "| motor | " + " | ".join(keys) + " | üretim kuyruğu C=1 |", "|---" * (len(keys) + 2) + "|"]
            for e in ("old", "exact"):
                L.append(f"| {e} | " + " | ".join(str(d[e][k]) for k in keys) + f" | {d[e]['decode_tail_C1']} |")
            L.append("")
    pr = J("p9_cpu_decode_profile.json")
    if pr:
        L += ["## P9-C CPU üretim profili (fp32, B=1, %d iş parçacığı; makinede başka boşta-öncelik işleri vardı)" % pr["threads"], "",
              "| motor | önek tok/s (C=128) | üretim tok/s | ms/token | Python çağrısı/token | linear payı |", "|---|---|---|---|---|---|"]
        for e in ("old", "exact"):
            v = pr[e]
            L.append(f"| {e} | {v['prefill_tok_s_C128']} | {v['decode_tok_s']} | {v['decode_ms_per_tok']} | {v['python_calls_per_tok']} | {v['linear_share_of_profiled_time']} |")
        L.append("")
    xp = J("p9_xpu.json")
    if xp:
        L += [f"## P9-B/C XPU ({xp['device']}, torch {xp['torch']}, sürücü {xp['driver']}; {xp['dtype']}; C={xp['chunk']}; ağırlık {xp['weights_mb']} MB)", "",
              "| yapılandırma | L | tepe VRAM MB | önek tok/s | üretim tok/s |", "|---|---|---|---|---|"]
        peaks = {}
        for key in [k for k in xp if k.endswith(("_bridge_on", "_bridge_off"))]:
            for Ls, v in xp[key].items():
                L.append(f"| {key} | {Ls} | {v['peak_vram_mb']} | {v['prefill_tok_s']} | {v['decode_tok_s']} |")
                peaks.setdefault(key, []).append(v["peak_vram_mb"])
        L.append("")
        g2 = all(max(p) - min(p) <= 5 for k, p in peaks.items() if k.startswith("exact"))
        eb = xp.get("exact_bridge_on", {})
        sb = next(iter(eb.values()))["state_bytes"] if eb else None
        g3 = None
        if sb:
            non_kv = sb["total"] - sb.get("lm_swa_kv", 0) - sb.get("parser_kv", 0)
            g3 = non_kv <= 512_000
            L += ["Köprülü kesin akış durum baytı (bf16 KV, fp32 diğerleri): " + ", ".join(f"{k} {v:,}" for k, v in sb.items()),
                  f"KV dışı toplam: {non_kv:,} B", ""]
        be = xp.get("bridge_equiv_len64", {})
        g4 = all(v["stream_acc"] == v["full_acc"] and v["max_abs_dlogit_answer_rows"] <= 1e-2 for v in be.values()) if be else None
        for f, v in be.items():
            L.append(f"P9-D {f}: akış {v['stream_acc']} / tam {v['full_acc']} (n={v['n']}), cevap satırı max |Δlogit| {v['max_abs_dlogit_answer_rows']}")
        L += ["", f"**P9-2 (sabit bellek):** {'PASS' if g2 else 'FAIL'} · **P9-3 (KV dışı ≤ 500 KB):** {g3} · **P9-4 (köprü eşdeğerliği):** {g4}", ""]
    x65 = J("p9_long_xpu65k.json")
    if x65:
        L += ["## P9-A XPU 65K (bf16, 1 dizi; betimsel)", ""]
        for Ls, d in x65["by_L"].items():
            keys = [k for k in d["exact"] if k != "decode_tail_C1"]
            L += ["| motor | " + " | ".join(keys) + " | üretim kuyruğu |", "|---" * (len(keys) + 2) + "|"]
            for e in ("old", "exact"):
                L.append(f"| {e} | " + " | ".join(str(d[e][k]) for k in keys) + f" | {d[e]['decode_tail_C1']} |")
        L.append("")
    out = os.path.join(D, "SUMMARY_P9.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
