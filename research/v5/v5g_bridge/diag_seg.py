r"""V5-G segmentasyon teşhisi: eğitilmiş köprünün kaçırdığı / fazladan seçtiği olaylar (op, token, rejim bazında).

Kullanım:
  python research/v5/v5g_bridge/diag_seg.py E:\cinar_cikti\v5\v5g_bridge\v5g_bridge_v4_p10_s0.pt [--n 128] [--regimes iid,len32,struct]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from research.v5.v5g_bridge.bridge import (  # noqa: E402
    NOP, OP_NAMES, REGIMES, BridgeModel, DigitTokenizer, make_samples, pack, render_sample, to_dev,
)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--regimes", default="iid,len32,struct,num")
    ap.add_argument("--device", default="xpu")
    a = ap.parse_args()
    dev = torch.device(a.device if (a.device != "xpu" or torch.xpu.is_available()) else "cpu")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    ar = ck["args"]
    m = BridgeModel(d=ar.get("d", 192), n=ar.get("n", 4)).to(dev)
    m.load_state_dict(ck["model"])
    m.eval()
    m.fe_t = 6.0
    tk = DigitTokenizer()
    report = {}
    for fmt in ("python", "turkish"):
        for reg in a.regimes.split(","):
            L, R, lo, hi, st = REGIMES[reg]
            rng = random.Random(990_000 + 7919 * list(REGIMES).index(reg) + (0 if fmt == "python" else 1))
            extra, miss, wrong = Counter(), Counter(), Counter()
            n_ev = n_exact = n_ok = 0
            fld_ok = Counter()
            fld_n = Counter()
            q_ok = 0
            bs = 32 if L <= 32 else 8
            for off in range(0, a.n, bs):
                cur = min(bs, a.n - off)
                b = to_dev(pack([render_sample(s, fmt, tk) for s in make_samples(rng, cur, L, R, lo, hi, st)]), dev)
                out = m(b)
                lab = ((b["op"] >= 0) & (b["op"] != NOP)).cpu()
                pop = out["parse"]["op"].argmax(-1).cpu()
                ids = b["ids"].cpu()
                bop = b["op"].cpu()
                n_ok += int((out["logits"].argmax(-1) == b["target"]).sum())
                lg = out["parse"]
                for fld in ("dst", "src1", "src2"):
                    y = b[fld].cpu(); pr = lg[fld].argmax(-1).cpu(); mk = y >= 0
                    fld_ok[fld] += int(((pr == y) & mk).sum()); fld_n[fld] += int(mk.sum())
                yb = b["imm_bits"].cpu(); pb = lg["imm"].argmax(-1).cpu(); mk = (yb[..., 0] >= 0)
                fld_ok["imm"] += int(((pb == yb).all(-1) & mk).sum()); fld_n["imm"] += int(mk.sum())
                q_ok += int((lg["q"].argmax(-1).cpu() == b["query"].cpu()).sum())
                yo = b["op"].cpu(); po = lg["op"].argmax(-1).cpu(); mk = (yo >= 0) & (yo != NOP)
                fld_ok["op"] += int(((po == yo) & mk).sum()); fld_n["op"] += int(mk.sum())
                # en büyük yumuşaklık: olay konumlarında argüman olasılık kütlesinin argmax'ta olmayan kısmı
                for i, rows in enumerate(out["ev_rows"]):
                    L_i = torch.nonzero(lab[i]).flatten().tolist()
                    n_ev += len(L_i)
                    n_exact += int(rows == L_i)
                    for t in set(rows) - set(L_i):
                        extra[(OP_NAMES[int(pop[i, t])], tk.decode([int(ids[i, t])]))] += 1
                    for t in set(L_i) - set(rows):
                        miss[(OP_NAMES[int(bop[i, t])], tk.decode([int(ids[i, t])]))] += 1
                    for t in set(L_i) & set(rows):
                        if int(pop[i, t]) != int(bop[i, t]):
                            wrong[(OP_NAMES[int(bop[i, t])] + "->" + OP_NAMES[int(pop[i, t])])] += 1
            key = f"{fmt}_{reg}"
            report[key] = {
                "acc": round(100 * n_ok / a.n, 2), "seg_exact": round(100 * n_exact / a.n, 2), "events": n_ev,
                "field_acc": {k: round(100 * fld_ok[k] / max(1, fld_n[k]), 2) for k in fld_n},
                "query_acc": round(100 * q_ok / a.n, 2),
                "miss": {f"{o}|{t!r}": c for (o, t), c in miss.most_common(8)},
                "extra": {f"{o}|{t!r}": c for (o, t), c in extra.most_common(8)},
                "wrong_op": dict(wrong.most_common(8)),
            }
            print(key, json.dumps(report[key], ensure_ascii=False), flush=True)
    out_p = os.path.splitext(a.ckpt)[0] + "_diag.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(">>> SAVED", out_p)


if __name__ == "__main__":
    main()
