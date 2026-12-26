r"""V5.2a+ TEST değerlendirmesi (n=256/rejim, 7 rejim x 2 biçim): bridge (çekirdek v2), bridge@oracle (tavan),
randproc (aynı ParserP). Çıktı: results/v5_2/v52a_plus/v52p_A{tag}_s{seed}_test.json"""
import argparse
import json
import os
import sys
import time

import torch

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")), r"E:\code\turkce_llm\tok"]
from research.v5.v5g_bridge.bridge import DigitTokenizer  # noqa: E402
from research.v5_2 import v52_data as D  # noqa: E402
from research.v5_2.v52_model import OUT_W  # noqa: E402
from research.v5_2.v52p_model import BackEndP, ParserP  # noqa: E402
from research.v5_2.train_v52a import eval_variants, load_lm  # noqa: E402
from research.v5_2.train_v52p import RES_DIR  # noqa: E402


def load_variant_p(name: str, d_lm: int, n_feats: int, dev):
    ck = torch.load(os.path.join(OUT_W, name + ".pt"), map_location="cpu", weights_only=False)
    a = ck["args"]
    if a.get("symtab"):
        from research.v5_2.p8_integrated.symtab import make_parser_s
        p = make_parser_s(d_lm, n_feats, a)
    else:
        p = ParserP(d_lm=d_lm, n_feats=n_feats, d=a["d_a"], n=a["n_a"])
    be = BackEndP(ck["kind"], d=a["d_a"], d_lm=d_lm, core_seed=ck["seed"], codec=a.get("codec", "decimal"))
    sd = ck["bridge"]
    p.load_state_dict({k[len("parser."):]: v for k, v in sd.items() if k.startswith("parser.")}, strict=True)
    be.load_state_dict({k[len("backend."):]: v for k, v in sd.items() if k.startswith("backend.")}, strict=True)
    return p.to(dev).eval(), be.to(dev).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--split", default="test")
    ap.add_argument("--regimes", default=",".join(D.REGIMES52))
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--part", default="", help="parçalı koşu: çıktı adına _part{part} eklenir (XPU segfault yedeği)")
    ap.add_argument("--greedy", type=int, default=1)
    ap.add_argument("--min_events", type=int, default=0, help="P8a kanıt kapısı (0 = kapalı, ön kayıtlı değerlendirmelerle aynı)")
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--variants", default="bridge,randproc")
    ap.add_argument("--oracle", type=int, default=1)
    args = ap.parse_args()
    dev = torch.device(args.device)
    tk = DigitTokenizer()
    cfg, LM = load_lm(dev)
    LM.eval()
    d_lm, n_feats = cfg["d"], cfg["n"] + 2
    V = {k: load_variant_p(f"v52p_A_{k}{args.tag}_s{args.seed}", d_lm, n_feats, dev) for k in args.variants.split(",")}
    for _p, _be in V.values():
        _be.min_events = args.min_events
    t0 = time.time()
    with torch.no_grad():
        res = eval_variants(LM, V, tk, dev, args.split, args.regimes.split(","), args.n, oracle_for=("bridge",) if args.oracle else ())
        from research.v5_2.eval_v52a import greedy_check
        gc = greedy_check(LM, *V["bridge"], tk, dev, n=32) if (args.split == "test" and args.greedy) else None
    for k, v in res.items():
        print(f"{k:16s} {v}", flush=True)
    print("greedy_check", gc)
    od = args.out_dir or RES_DIR
    os.makedirs(od, exist_ok=True)
    out = {"seed": args.seed, "tag": args.tag, "split": args.split, "n": args.n, "results": res, "greedy_check": gc,
           "min_events": args.min_events, "device": args.device, "elapsed_s": round(time.time() - t0, 1)}
    name = f"v52p_A{args.tag}_s{args.seed}_{args.split}" + (f"_part{args.part}" if args.part else "") \
        + (f"_n{args.n}_ev{args.min_events}_{args.device}" if args.out_dir else "")
    json.dump(out, open(os.path.join(od, name + ".json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(">>> SAVED", name)


if __name__ == "__main__":
    main()
