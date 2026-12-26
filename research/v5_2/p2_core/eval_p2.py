r"""P2 TEST değerlendirmesi (ön kayıt research/v5_2/p2_core/DESIGN.md §3–4). Oracle paketler; snap kapalı/açık; değişmezlik testi.

  python research/v5_2/p2_core/eval_p2.py --cores core_v2_p2h4_s0,core_v2_p2h4_s1,core_v2_p2h4_s2 --tag p2h4
"""
import argparse
import json
import os
import random
import sys

import torch

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")), r"E:\code\turkce_llm\tok"]
from research.v5.v5a_execution.oracle import OP2ID, sample_random_program  # noqa: E402
from research.v5_2.p1_syntax import p1_data as PD  # noqa: E402
from research.v5_2.train_core_v52 import direct_packets, exhaustive_cmp  # noqa: E402
from research.v5_2.v52_model import BackEnd, R_MAX, NUM_BITS  # noqa: E402

USES = {  # kullanılan alanlar (çağrı kuralı); diğerleri değişmezlik testinde rastgeleleştirilir
    "SET": {"dst", "imm"}, "COPY": {"dst", "src1"}, "SWAP": {"dst", "src1"}, "ADD": {"dst", "src1", "src2"},
    "SUB": {"dst", "src1", "src2"}, "ADDI": {"dst", "src1", "imm"}, "IF_GT": {"src1", "src2"}, "IF_EQ": {"src1", "src2"},
    "ELSE": set(), "ENDIF": set(),
}
ID2NAME = {v: k for k, v in OP2ID.items()}


def randomize_unused(P, progs, rng):
    P = {k: v.clone() for k, v in P.items()}
    for i, p in enumerate(progs):
        for k, ins in enumerate(p):
            used = USES.get(ID2NAME[ins.op], set())
            for f in ("dst", "src1", "src2"):
                if f not in used:
                    P[f][i, k] = 0
                    P[f][i, k, rng.randrange(4)] = 1
            if "imm" not in used:
                P["imm"][i, k] = 0
                v = rng.randrange(64)
                for j in range(NUM_BITS):
                    P["imm"][i, k, j, (v >> j) & 1] = 1
    return P


def acc(core, progs, qs, targets, rand_rng=None):
    ok = 0
    for off in range(0, len(progs), 32):
        chunk = progs[off:off + 32]
        P, vc = direct_packets(chunk)
        if rand_rng is not None:
            P = randomize_unused(P, chunk, rand_rng)
        with torch.no_grad():
            tr, _ = core.run(P, vc)
        for i in range(len(chunk)):
            k = len(chunk[i]) - 1
            bits = tr[i, k].view(R_MAX, NUM_BITS, 2).argmax(-1)[qs[off + i]]
            ok += int((bits * (2 ** torch.arange(NUM_BITS))).sum()) == targets[off + i]
    return round(100 * ok / len(progs), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cores", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n_rand", type=int, default=128)
    ap.add_argument("--n_p1", type=int, default=256)
    a = ap.parse_args()
    torch.set_num_threads(2)
    sets = {}
    for L in (128, 256, 1024):
        rng = random.Random(6_900_000 + 9_973 * L)
        ss = [sample_random_program(rng, n_regs=4, length=L, val_lo=0, val_hi=15, allow_branch=True, include_mul_mod=False)
              for _ in range(a.n_rand)]
        sets[f"rand_L{L}"] = ([s.instrs for s in ss], [s.query_reg for s in ss], [s.target for s in ss])
    for reg in ("iid", "deep", "deep_long", "ladder", "cascade"):
        ss = PD.eval_set("test", reg, a.n_p1)
        sets[f"p1_{reg}"] = ([s.instrs for s in ss], [s.query_reg for s in ss], [s.target for s in ss])
    out = {"sets": {k: len(v[0]) for k, v in sets.items()}, "cores": {}}
    for name in a.cores.split(","):
        core = BackEnd("bridge").core
        ck = torch.load(rf"E:\cinar_cikti\v5_2\{name}.pt", map_location="cpu", weights_only=False)
        core.load_state_dict(ck["state_dict"])
        ar = ck.get("args", {})
        core.product_exec = bool(ar.get("product_exec", 0))
        core.local_frames = bool(ar.get("local_frames", 0))
        core.eval()
        r = {"flags": {"product_exec": core.product_exec, "local_frames": core.local_frames}, "best_step": ck.get("best_step")}
        core.snap = False
        r["exh64"] = exhaustive_cmp(core, 64)
        for snap in (False, True):
            core.snap = snap
            r[f"snap{int(snap)}"] = {k: acc(core, *v) for k, v in sets.items()}
        core.snap = False
        inv_rng = random.Random(12345)
        r["invariance_snap0"] = {k: acc(core, *sets[k], rand_rng=inv_rng) for k in ("rand_L128", "p1_deep")}
        out["cores"][name] = r
        print(name, json.dumps(r), flush=True)
    os.makedirs("results/v5_2/p2_core", exist_ok=True)
    json.dump(out, open(f"results/v5_2/p2_core/p2_test_{a.tag}.json", "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
