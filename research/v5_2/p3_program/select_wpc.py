r"""P3b §2: W_pc seçimi YALNIZ P3a doğrulama sonuçlarından (val_full ortalaması; eşitlikte tohum sırası)."""
import json, os, statistics as st
R = "results/v5_2/p3_program"
rows = []
for s in range(3):
    f = os.path.join(R, f"p3_pc_s{s}.json")
    if not os.path.exists(f):
        continue
    d = json.load(open(f, encoding="utf-8"))
    v = d["val_full"]
    acc = [v[k] for k in v if not k.startswith("halt_")]
    rows.append({"seed": s, "val_mean": round(st.mean(acc), 3), "val_min": min(acc), "path": rf"E:\cinar_cikti\v5_2\p3\p3_pc_s{s}.pt"})
rows.sort(key=lambda r: (-r["val_mean"], -r["val_min"], r["seed"]))
out = {"rule": "DESIGN_P3b §2", "ranking": rows, "selected": rows[0]["path"] if rows else None}
json.dump(out, open(os.path.join(R, "wpc_select_val.json"), "w", encoding="utf-8"), indent=1)
print(out)
