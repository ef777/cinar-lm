r"""P2 keşif (DOĞRULAMA kümesi): çekirdeklerin P1 yuvalanmış programlarında oracle-paket tavanı (derinlik 1..8, uzun bloklar).
Çekirdek yalnız doğru paketlerle sürülür (ayrıştırıcı yok) -> P1 161M entegrasyonu için yürütme tavanı. Yığın kapasitesi parametre."""
import argparse, json, os, sys
import torch
sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")), r"E:\code\turkce_llm\tok"]
from research.v5_2.p1_syntax import p1_data as PD
from research.v5_2.train_core_v52 import direct_packets
from research.v5_2.v52_model import BackEnd, R_MAX, NUM_BITS

ap = argparse.ArgumentParser()
ap.add_argument("--cores", default="v5a,core_v2_sel_s0,core_v2_sel_s1,core_v2_sel_s2,core_v2_v52b_cand_s0,core_v2_v52b_cand_s1,core_v2_v52b_cand_s2")
ap.add_argument("--n", type=int, default=128)
ap.add_argument("--caps", default="8,12")
ap.add_argument("--out", default="results/v5_2/p2_core/core_on_p1_val.json")
a = ap.parse_args()
torch.set_num_threads(2)
out = {}
for name in a.cores.split(","):
    core = BackEnd("bridge").core
    flags = {}
    if name != "v5a":
        ck = torch.load(rf"E:\cinar_cikti\v5_2\{name}.pt", map_location="cpu", weights_only=False)
        core.load_state_dict(ck["state_dict"])
        ar = ck.get("args", {})
        flags = {"product_exec": bool(ar.get("product_exec", 0)), "local_frames": bool(ar.get("local_frames", 0))}
    for k, v in flags.items():
        setattr(core, k, v)
    core.eval()
    for cap in [int(c) for c in a.caps.split(",")]:
        core.cf_stack.stack_cap = cap
        res = {}
        for reg in PD.EVAL_REGIMES:
            ss = PD.eval_set("val", reg, a.n)
            ok = 0
            by_d = {}
            for off in range(0, a.n, 32):
                chunk = ss[off:off + 32]
                P, vc = direct_packets([s.instrs for s in chunk])
                with torch.no_grad():
                    tr, _ = core.run(P, vc)
                for i, s in enumerate(chunk):
                    k = len(s.instrs) - 1
                    bits = tr[i, k].view(R_MAX, NUM_BITS, 2).argmax(-1)[s.query_reg]
                    good = int((bits * (2 ** torch.arange(NUM_BITS))).sum()) == s.target
                    ok += good
                    d = by_d.setdefault(s.depth, [0, 0]); d[0] += good; d[1] += 1
            res[reg] = round(100 * ok / a.n, 2)
            res[reg + "_by_depth"] = {k: round(100 * v[0] / v[1], 1) for k, v in sorted(by_d.items())}
        out[f"{name}|cap{cap}"] = {"flags": flags, **res}
        print(name, cap, {k: v for k, v in res.items() if not k.endswith("depth")}, flush=True)
os.makedirs("results/v5_2/p2_core", exist_ok=True)
json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)
