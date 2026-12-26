import sys, json, math, itertools
sys.path.insert(0, r"C:\Users\efe\cinar-lm")
d = json.load(open("results/v5_2/p2_core/width_cert.json", encoding="utf-8"))
it = d["inv_t"]
res = {}
for eR in [x / 1000 for x in range(5, 40)]:
    ok_all = True
    detail = {}
    for k in ("ADD", "SUB", "ADDI"):
        c = d["certificate"][k]["class_certificate"]
        e_w, e_sel = d["certificate"][k]["eps_write"], d["certificate"][k]["eps_sel"]
        nw = 2 if k != "SUB" else 3     # yanlış sınıf durum sayısı üst sınırı (nc=4; doğru sınıf ≥1) -> güvenli: 3
        nw = 3
        g_b = lambda dl: math.exp(-it * (c["margin_bit"] - dl * c["D2_bit"]))
        g_c = lambda dl: nw * math.exp(-it * (c["margin_class"] - dl * c["D2_class"]))
        f = next((x / 1000 for x in range(1, 50) if g_c(2 * eR + e_sel + x / 1000) <= x / 1000 and g_b(2 * eR + e_sel + x / 1000) + e_w <= eR), None)
        detail[k] = f
        ok_all &= f is not None
    for k in ("IF_GT", "IF_EQ"):
        c = d["certificate"][k]["class_certificate"]
        g = lambda dl: 2 * math.exp(-it * (c["margin_class"] - dl * c["D2_class"]))
        f = next((x / 1000 for x in range(1, 50) if g(2 * eR + x / 1000) <= x / 1000), None)
        detail[k] = f
        ok_all &= f is not None
    if ok_all:
        res = {"eps_R": eR, "per_op_eps_state": detail}
        break
print(res)
d["joint_certificate"] = res
json.dump(d, open("results/v5_2/p2_core/width_cert.json", "w", encoding="utf-8"), indent=1)
