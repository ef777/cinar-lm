r"""P2 keşif (DOĞRULAMA tohumları): oracle-paket ile uzun programlar (L=128..1024) ve P1 yuvalanmış rejimler; snap (ayrıklaştırma) açık/kapalı.
Rastgele programlar V5.2a üreteciyle (0..15, dallı, derinlik-1), doğrulama tohumu 6_100_000 + 9_973*L (test tohumlarından ayrı)."""
import argparse, json, os, random, sys
import torch
sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")), r"E:\code\turkce_llm\tok"]
from research.v5.v5a_execution.oracle import sample_random_program
from research.v5_2.p1_syntax import p1_data as PD
from research.v5_2.train_core_v52 import direct_packets
from research.v5_2.v52_model import BackEnd, R_MAX, NUM_BITS

ap = argparse.ArgumentParser()
ap.add_argument("--cores", default="core_v2_v52b_cand_s0,core_v2_sel_s0,core_v2_sel_s2")
ap.add_argument("--lens", default="128,256,512,1024")
ap.add_argument("--n", type=int, default=64)
ap.add_argument("--out", default="results/v5_2/p2_core/core_long_val.json")
a = ap.parse_args()
torch.set_num_threads(2)


def acc(core, progs, qs, targets):
    ok = 0
    for off in range(0, len(progs), 32):
        P, vc = direct_packets(progs[off:off + 32])
        with torch.no_grad():
            tr, _ = core.run(P, vc)
        for i in range(len(progs[off:off + 32])):
            k = len(progs[off + i]) - 1
            bits = tr[i, k].view(R_MAX, NUM_BITS, 2).argmax(-1)[qs[off + i]]
            ok += int((bits * (2 ** torch.arange(NUM_BITS))).sum()) == targets[off + i]
    return round(100 * ok / len(progs), 2)


sets = {}
for L in [int(x) for x in a.lens.split(",")]:
    rng = random.Random(6_100_000 + 9_973 * L)
    ss = [sample_random_program(rng, n_regs=4, length=L, val_lo=0, val_hi=15, allow_branch=True, include_mul_mod=False) for _ in range(a.n)]
    sets[f"rand_L{L}"] = ([s.instrs for s in ss], [s.query_reg for s in ss], [s.target for s in ss])
for reg in ("deep", "deep_long", "cascade"):
    ss = PD.eval_set("val", reg, a.n)
    sets[f"p1_{reg}"] = ([s.instrs for s in ss], [s.query_reg for s in ss], [s.target for s in ss])
out = {}
for name in a.cores.split(","):
    core = BackEnd("bridge").core
    ck = torch.load(rf"E:\cinar_cikti\v5_2\{name}.pt", map_location="cpu", weights_only=False)
    core.load_state_dict(ck["state_dict"])
    ar = ck.get("args", {})
    core.product_exec = bool(ar.get("product_exec", 0))
    core.local_frames = bool(ar.get("local_frames", 0))
    core.eval()
    for snap in (False, True):
        core.snap = snap
        r = {k: acc(core, *v) for k, v in sets.items()}
        out[f"{name}|snap{int(snap)}"] = r
        print(name, "snap", snap, r, flush=True)
json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)
