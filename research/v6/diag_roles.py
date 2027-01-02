r"""V6-0 Ek 9 teşhisi (YALNIZ doğrulama ailesi V1; kapı değil): işlem doğru tanındığında ARTIRMA ve KOPYA olaylarının hedef
yazmacı nereye gidiyor? (doğru / kaynakla aynı / başka yazmaç, ör. azaltmanın geçici yazmacı r6).

  python research/v6/diag_roles.py --tag _ek9 --seed 6 --wordend 1 --device xpu
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys

import torch

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")), os.path.dirname(__file__)]
import diag_ek7 as G  # noqa: E402
from research.v5.v5a_execution.oracle import OP_NAMES  # noqa: E402


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_ek9")
    ap.add_argument("--seed", type=int, default=6)
    ap.add_argument("--wordend", type=int, default=1)
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    FR = G.FR
    tk = G.DigitTokenizer()
    cfg, LM = G.load_lm(dev)
    LM.eval()
    p, _be = G.load_variant_p(f"p8b_bridge{a.tag}_s{a.seed}", cfg["d"], cfg["n"] + 2, dev)
    reg = "free_val_ood"
    rng = random.Random(FR.SEED["val"] + 1000 * FR.REGIMES.index(reg))
    items = []
    while len(items) < a.n:
        fname, *it = FR.sample_free(rng, reg)
        items.append(FR.render_free(tk.tok, FR.FAMILIES[fname], *it))
    conf, examples = collections.Counter(), []
    for off in range(0, len(items), 16):
        chunk = items[off:off + 16]
        b = G.D.to_dev(G.D.pack52(chunk), dev)
        _z, feats = G.lm_features(LM, b["ids"])
        _, lg = p(feats, b["valid"], ids=b["ids"])
        op = lg["op"].float().argmax(-1).cpu()
        dst, s1 = lg["dst"].float().argmax(-1).cpu(), lg["src1"].float().argmax(-1).cpu()
        for i, (r, _a) in enumerate(chunk):
            pos = G.wordend_pos(tk.tok, r) if a.wordend else r.ev_pos
            for t, e in zip(pos, r.events):
                n = OP_NAMES[e.op]
                if n not in ("ADDI", "COPY") or int(op[i, t]) != e.op:
                    continue
                pd = int(dst[i, t])
                k = "dst_ok" if pd == e.dst else ("dst=src1" if pd == e.src1 else f"dst=r{pd}")
                conf[f"{n}:{k}"] += 1
                if pd != e.dst and sum(x["kind"] == f"{n}:{k}" for x in examples) < 2:
                    examples.append(dict(kind=f"{n}:{k}", gold_dst=e.dst, gold_src1=e.src1, pred_dst=pd,
                                         pred_src1=int(s1[i, t]), context=tk.tok.coz(list(r.ids[max(0, t - 14):t + 1]))))
    out = dict(tag=a.tag, seed=a.seed, wordend=a.wordend, split="val", regime=reg, n=a.n, counts=dict(sorted(conf.items())),
               examples=examples)
    path = os.path.join(G.RES_DIR, f"ek9_roles_val{a.tag}_s{a.seed}" + ("_wordend" if a.wordend else "") + ".json")
    json.dump(out, open(path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps(out["counts"], ensure_ascii=False))
    print(">>>", path)


if __name__ == "__main__":
    main()
