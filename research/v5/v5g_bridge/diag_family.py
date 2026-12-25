r"""V5-G struct rejiminde aile bazında doğruluk + segmentasyon (köprü vs oracle-paket tavanı).
Kullanım: python research/v5/v5g_bridge/diag_family.py <ckpt.pt> [--n 512]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import defaultdict

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from research.v5.v5g_bridge.bridge import (  # noqa: E402
    NOP, REGIMES, BridgeModel, DigitTokenizer, make_samples, oracle_packets, pack, render_sample, to_dev,
)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--n", type=int, default=512)
    a = ap.parse_args()
    dev = torch.device("xpu" if torch.xpu.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    m = BridgeModel().to(dev)
    m.load_state_dict(ck["model"])
    m.eval()
    m.fe_t = 6.0
    tk = DigitTokenizer()
    L, R, lo, hi, st = REGIMES["struct"]
    res = {}
    for fmt in ("python", "turkish"):
        rng = random.Random(31337 + (0 if fmt == "python" else 1))
        agg = defaultdict(lambda: [0, 0, 0, 0])  # n, ok, oracle_ok, seg_ok
        for off in range(0, a.n, 32):
            samps = make_samples(rng, 32, L, R, lo, hi, st)
            b = to_dev(pack([render_sample(s, fmt, tk) for s in samps]), dev)
            out = m(b)
            ok = (out["logits"].argmax(-1) == b["target"]).cpu()
            ook = (m.proc(oracle_packets(b), b["valid"])["logits"].argmax(-1) == b["target"]).cpu()
            lab = ((b["op"] >= 0) & (b["op"] != NOP)).cpu()
            for i, s in enumerate(samps):
                f = s.family
                agg[f][0] += 1
                agg[f][1] += int(ok[i])
                agg[f][2] += int(ook[i])
                agg[f][3] += int(out["ev_rows"][i] == torch.nonzero(lab[i]).flatten().tolist())
        res[fmt] = {f: {"n": v[0], "bridge": round(100 * v[1] / v[0], 1), "oracle": round(100 * v[2] / v[0], 1),
                        "seg": round(100 * v[3] / v[0], 1)} for f, v in sorted(agg.items())}
        print(fmt, json.dumps(res[fmt], ensure_ascii=False), flush=True)
    p = os.path.splitext(a.ckpt)[0] + "_family.json"
    json.dump(res, open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(">>> SAVED", p)


if __name__ == "__main__":
    main()
