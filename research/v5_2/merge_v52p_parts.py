r"""Parçalı V5.2a+ test değerlendirmelerini (eval_v52p.py --part) tek JSON'da birleştirir. Sayılar değiştirilmez."""
import glob
import json
import os
import sys

R = os.path.join(os.path.dirname(__file__), "..", "..", "results", "v5_2", "v52a_plus")
seed = int(sys.argv[1])
parts = sorted(glob.glob(os.path.join(R, f"v52p_A_s{seed}_test_part*.json")))
assert parts, "parça yok"
res, gc, el = {}, None, 0.0
for f in parts:
    d = json.load(open(f, encoding="utf-8"))
    if f.endswith("_partgreedy.json"):          # yalnız açgözlü üretim denetimi (n=1 iid sonuçları alınmaz)
        gc = d["greedy_check"]
        continue
    for var, m in d["results"].items():
        res.setdefault(var, {}).update(m)
    el += d["elapsed_s"]
out = {"seed": seed, "tag": "", "split": "test", "n": 256, "results": res, "greedy_check": gc, "elapsed_s": round(el, 1),
       "merged_from": [os.path.basename(f) for f in parts], "note": "XPU tek-süreç değerlendirmesi segfault (rc=139) verdi; rejim başına ayrı süreç"}
json.dump(out, open(os.path.join(R, f"v52p_A_s{seed}_test.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("merged", len(parts), "parts ->", f"v52p_A_s{seed}_test.json")
