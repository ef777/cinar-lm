r"""V5.2a+ çekirdek seçimi (DESIGN_v52a_plus Ek 1): her tohum için r=0,1,2 sırayla; 0..15 kapsamlı 0 hata olan ilk
başlatma, yoksa doğrulama skoru en iyi. Seçilen -> E:\cinar_cikti\v5_2\core_v2_sel_s{s}.pt (kopya), core_select.json."""
import json, os, shutil, sys
R = os.path.join(os.path.dirname(__file__), "..", "..", "results", "v5_2", "v52a_plus")
W = r"E:\cinar_cikti\v5_2"
s = int(sys.argv[1])
cands = []
for r in range(3):
    tag = "_cf" if r == 0 else f"_cf_r{r}"
    f = os.path.join(R, f"core_v2{tag}_s{s}.json")
    if os.path.exists(f):
        j = json.load(open(f, encoding="utf-8"))
        hb = j["history"][[h["step"] for h in j["history"]].index(j["best_step"])]
        val, e16 = hb["val"], j.get("best_exh16", hb.get("exh16"))
        cands.append({"restart": r, "tag": tag, "criterion_met": sum(e16.values()) == 0, "best_exh16": e16,
                      "val_score": sum(val.values()), "exh64": j["exh64_generalization"], "weights": j["weights"]})
ok = [c for c in cands if c["criterion_met"]]
sel = ok[0] if ok else max(cands, key=lambda c: c["val_score"])
shutil.copyfile(sel["weights"], os.path.join(W, f"core_v2_sel_s{s}.pt"))
path = os.path.join(R, "core_select.json")
allj = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
allj[f"s{s}"] = {"selected": sel, "candidates": cands, "C1_pass": bool(ok) and all(v == 0 for v in sel["exh64"].values())}
json.dump(allj, open(path, "w", encoding="utf-8"), indent=1)
print(json.dumps(allj[f"s{s}"], indent=1))
