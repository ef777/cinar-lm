r"""P3c-b §3: ISA-8 W_pc seçimi YALNIZ P3c-a doğrulama sonuçlarından."""
import json, os, statistics as st
R = "results/v5_2/p3c"
rows = []
for s in range(3):
    f = os.path.join(R, f"pc8_s{s}.json")
    if os.path.exists(f):
        v = json.load(open(f, encoding="utf-8"))["val"]
        acc = [x[0] for x in v.values()]
        rows.append({"seed": s, "val_mean": round(st.mean(acc), 3), "val_min": min(acc),
                     "w_pc": rf"E:\cinar_cikti\v5_2\p3c\pc8_s{s}.pt", "rem": rf"E:\cinar_cikti\v5_2\p3c\rem_v3_s{s}.pt"})
rows.sort(key=lambda r: (-r["val_mean"], -r["val_min"], r["seed"]))
out = {"rule": "DESIGN_P3c_b §3", "ranking": rows, "selected": rows[0] if rows else None}
json.dump(out, open(os.path.join(R, "wpc8_select_val.json"), "w", encoding="utf-8"), indent=1)
print(json.dumps(out["selected"]))
