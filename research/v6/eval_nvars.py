r"""V6-0 Ek 10-N (ikincil teşhis, kapı değil): değişken sayısına göre doğruluk, YALNIZ eğitim aileleri (F1–F5) ve doğrulama
ailesi V2. Soru: Ek 10'un 2–6 değişkenli eğitimi, eski 4 değişkenli eğitimin kırıldığı 2–3 değişkenli soruları düzeltiyor mu?

Rejimler: seen_nv{2,3,4} (F1–F5 kalıpları, adlar p–s'nin ilk k'sı, 2–5 işlem) ve v2_nv{2,3,4} (V2 kalıpları, aynı).
Tohum tabanı yeni (8_660_000); test aileleri kullanılmaz.

  python research/v6/eval_nvars.py --models _ek8:8,_ek10:6 --device cpu
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import torch

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")), os.path.dirname(__file__)]
import diag_ek7 as G  # noqa: E402
from research.v5_2.p8_integrated import nlvars_data as N  # noqa: E402
from research.v5_2.p8_integrated.train_p8b import eval_nlvars  # noqa: E402
from research.v6 import nlvars_frames as FM  # noqa: E402

FR = G.FR
REGS = [f"{g}_nv{k}" for g in ("seen", "v2") for k in (2, 3, 4)]
SEEDN = 8_660_000


class Data:
    @staticmethod
    def eval_items(tok, split, regime, n):
        assert split == "val" and regime in REGS, (split, regime)
        grp, k = regime.split("_nv")
        fams = FR.TRAIN_FAM if grp == "seen" else FM.VAL10
        table = FR.FAMILIES if grp == "seen" else FM.FAM10
        rng = random.Random(SEEDN + 1000 * REGS.index(regime))
        out, skipped = [], 0
        while len(out) < n:
            vnames, nops = N.OOD_NAMES[: int(k)], rng.randint(2, 5)
            fname = fams[rng.randrange(len(fams))]
            init, ops, q, ans = FR.gen_vars_nowrap(rng, nops, vnames)
            try:
                out.append(FM.render10(tok, table[fname], vnames, init, ops, q, ans))
            except ValueError:
                skipped += 1
        return out, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="_ek8:8,_ek10:6")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    tk = G.DigitTokenizer()
    cfg, LM = G.load_lm(dev)
    LM.eval()
    variants = {}
    for spec in a.models.split(","):
        tag, seed = spec.split(":")
        variants[f"{tag}_s{seed}"] = G.load_variant_p(f"p8b_bridge{tag}_s{seed}", cfg["d"], cfg["n"] + 2, dev)
    variants["lm_only"] = None
    with torch.no_grad():
        res = eval_nlvars(LM, variants, tk.tok, dev, "val", REGS, a.n, oracle_for=(), bs=32, data=Data)
    table = {k: {r: v.get(r) for r in REGS} for k, v in res.items()}
    for k, v in table.items():
        print(k, json.dumps(v, ensure_ascii=False), flush=True)
    path = os.path.join(G.RES_DIR, "ek10n_nvars_val_" + "_".join(s.replace(":", "s") for s in a.models.split(",")) + ".json")
    json.dump({"split": "val", "n": a.n, "regimes": REGS, "results": res}, open(path, "w", encoding="utf-8"), indent=2,
              ensure_ascii=False)
    print(">>>", path)


if __name__ == "__main__":
    main()
