r"""V5.2b Ek 1: çekirdek seçimi YALNIZ doğrulama sonuçlarından (core_long_val + core_on_p1_val JSON'ları)."""
import json, os, sys
R = "results/v5_2"
CANDS = [f"core_v2_p2h4_s{s}" for s in range(3)] + [f"core_v2_v52b_cand_s{s}" for s in range(3)]
lv = {}
for f in ("p2_core/core_long_val.json", "v52b/core_long_val_v52b.json"):
    if os.path.exists(os.path.join(R, f)):
        lv.update(json.load(open(os.path.join(R, f), encoding="utf-8")))
pv = {}
for f in ("p2_core/core_on_p1_val.json", "v52b/core_on_p1_val_v52b.json"):
    if os.path.exists(os.path.join(R, f)):
        pv.update(json.load(open(os.path.join(R, f), encoding="utf-8")))
rows = []
for i, c in enumerate(CANDS):
    L = lv.get(f"{c}|snap0", {})
    P = pv.get(f"{c}|cap12", {})
    vals = [L.get(f"rand_L{n}") for n in (128, 256, 512, 1024)] + [P.get(r) for r in ("iid", "long_block", "deep", "deep_long", "ladder", "cascade")]
    if any(v is None for v in vals):
        print("EKSIK", c, vals); continue
    tr = json.load(open(os.path.join(R, "v52a_plus", c + ".json"), encoding="utf-8"))
    ex = tr.get("exh64_generalization") or {}
    errs = sum(int(v) for v in ex.values()) if isinstance(ex, dict) and ex else 10 ** 9
    rows.append({"core": c, "mean": round(sum(vals) / len(vals), 3), "vals": vals, "exh64_errs": errs, "order": i})
rows.sort(key=lambda r: (-r["mean"], r["exh64_errs"], r["order"]))
out = {"rule": "DESIGN Ek 1", "ranking": rows, "selected": rows[0]["core"] if rows else None}
json.dump(out, open(os.path.join(R, "v52b", "core_select_val.json"), "w", encoding="utf-8"), indent=1)
for r in rows: print(r)
print("SELECTED", out["selected"])
