r"""P2-S: çıkarım-zamanı inv_t taraması (oracle paketleri, yalnız çekirdek). Ön kayıt: DESIGN_sharpen.md."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")), r"E:\code\turkce_llm\tok"]
from research.v5.v5g_bridge.bridge import CPU_CORE, DigitTokenizer  # noqa: E402
from research.v5_2 import v52_data as D  # noqa: E402
from research.v5_2.v52_model import BackEnd, oracle_packets52  # noqa: E402
from research.v5_2.p3_program.p3_core import load_core  # noqa: E402

CORES = {"v5a": CPU_CORE, "v2_p2h4": r"E:\cinar_cikti\v5_2\core_v2_p2h4_s0.pt"}
RES = os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "v5_2", "p2_core")


def make_backend(name: str) -> BackEnd:
    be = BackEnd("bridge")                      # V5-A çekirdeği yüklü
    if name != "v5a":
        be.core = load_core(CORES[name])        # bayraklar (product_exec/local_frames) ağırlık argümanlarından
    return be.eval()


@torch.no_grad()
def acc(be: BackEnd, tk, split: str, reg: str, fmt: str, n: int, bs: int = 64) -> float:
    ok = 0
    samples = D.eval_set(split, reg, fmt, n)
    for off in range(0, n, bs):
        b = D.pack52([D.render52(s, fmt, tk) for s in samples[off:off + bs]])
        P = oracle_packets52(b)
        pv, _rows, _st = be.core_values(P, b["valid"])
        B = pv.shape[0]
        got = pv[torch.arange(B), b["cevap"]].argmax(-1)
        ok += int((got == b["target"]).sum())
    return round(100.0 * ok / n, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--inv_t", default="12,16,24,32,48")
    ap.add_argument("--cores", default="v5a,v2_p2h4")
    ap.add_argument("--select_from", default="", help="test için: doğrulama JSON'u (seçilen inv_t buradan)")
    args = ap.parse_args()
    torch.set_num_threads(2)
    tk = DigitTokenizer()
    out = {"split": args.split, "n": args.n, "results": {}}
    sel = json.load(open(args.select_from, encoding="utf-8"))["selected"] if args.select_from else None
    for cn in args.cores.split(","):
        be = make_backend(cn)
        base_t = float(be.core.inv_t)
        grid = [float(x) for x in args.inv_t.split(",")]
        if sel is not None:
            grid = sorted({base_t, float(sel[cn])})
        out["results"][cn] = {}
        for t in grid:
            be.core.inv_t = t
            t0 = time.time()
            row = {f"{fmt}_{reg}": acc(be, tk, args.split, reg, fmt, args.n) for reg in D.REGIMES52 for fmt in D.FMTS}
            row["mean"] = round(sum(row.values()) / len(row), 3)
            out["results"][cn][str(t)] = row
            print(cn, t, f"{time.time() - t0:.0f}s", row, flush=True)
        be.core.inv_t = base_t
    if args.split == "val":
        out["selected"] = {cn: float(max(r.items(), key=lambda kv: (kv[1]["mean"], -float(kv[0])))[0])
                           for cn, r in out["results"].items()}
        print("SELECTED", out["selected"])
    os.makedirs(RES, exist_ok=True)
    json.dump(out, open(os.path.join(RES, f"sharpen_{args.split}.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
