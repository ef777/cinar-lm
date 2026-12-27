r"""V5.2b TEST değerlendirmesi (ön kayıt DESIGN.md §4–5). Çıktı: results/v5_2/v52b/v52b{tag}_s{seed}_{split}.json
Varyantlar: bridge, bridge@oracle (etiket paketleri + etiket sayımları = tavan), randproc, noproc."""
import argparse
import json
import os
import sys
import time

import torch

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")), r"E:\code\turkce_llm\tok"]
from research.v5.v5g_bridge.bridge import DigitTokenizer  # noqa: E402
from research.v5_2.v52_model import OUT_W  # noqa: E402
from research.v5_2.train_v52a import load_lm  # noqa: E402
from research.v5_2.v52b import v52b_data as BD  # noqa: E402
from research.v5_2.v52b.train_v52b import RES_DIR, eval52b  # noqa: E402
from research.v5_2.v52b.v52b_model import BackEndB, ParserB  # noqa: E402

N_SMALL = {"len128": 128, "deep_long": 128, "long_block": 128}


def load_b(name, d_lm, n_feats, dev):
    ck = torch.load(os.path.join(OUT_W, name + ".pt"), map_location="cpu", weights_only=False)
    a = ck["args"]
    p = ParserB(d_lm=d_lm, n_feats=n_feats, d=a["d_a"], n=a["n_a"])
    be = BackEndB(ck["kind"], d=a["d_a"], d_lm=d_lm, core_seed=ck["seed"], core_flags=ck.get("core_flags"))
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
    ap.add_argument("--regimes", default=",".join(BD.REGIMES52B))
    ap.add_argument("--device", default="xpu")
    args = ap.parse_args()
    dev = torch.device(args.device)
    tk = DigitTokenizer()
    cfg, LM = load_lm(dev, T_max=2048)
    LM.eval()
    d_lm, n_feats = cfg["d"], cfg["n"] + 2
    V = {k: load_b(f"v52b_{k}{args.tag}_s{args.seed}", d_lm, n_feats, dev) for k in ("bridge", "randproc", "noproc")}
    os.makedirs(RES_DIR, exist_ok=True)
    name = f"v52b{args.tag}_s{args.seed}_{args.split}"
    part = os.path.join(RES_DIR, name + ".partial.json")
    # XPU segfault'una karşı: her rejimden sonra kısmi JSON; yeniden çalıştırmada tamamlanan rejimler atlanır.
    res, done, t_prev = {}, [], 0.0
    if os.path.exists(part):
        P0 = json.load(open(part, encoding="utf-8"))
        if P0.get("n") == args.n:
            res, done, t_prev = P0["results"], P0["done"], P0.get("elapsed_s", 0.0)
            print(f"=== kısmi sonuçtan devam: {done} ===", flush=True)
    t0 = time.time() - t_prev
    for reg in args.regimes.split(","):
        if reg in done:
            continue
        n = min(args.n, N_SMALL.get(reg, args.n))
        r = eval52b(LM, V, tk, dev, args.split, [reg], n, oracle_for=("bridge",))
        for k, v in r.items():
            res.setdefault(k, {}).update(v)
            res[k][f"n_{reg}"] = n
        print(reg, {k: {kk: vv for kk, vv in v.items() if not kk.startswith(("reg_", "n_"))} for k, v in r.items()}, flush=True)
        done.append(reg)
        json.dump({"n": args.n, "done": done, "results": res, "elapsed_s": round(time.time() - t0, 1)},
                  open(part, "w", encoding="utf-8"), ensure_ascii=False)
    out = {"seed": args.seed, "tag": args.tag, "split": args.split, "results": res, "elapsed_s": round(time.time() - t0, 1)}
    json.dump(out, open(os.path.join(RES_DIR, name + ".json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    if os.path.exists(part):
        os.remove(part)
    print(">>> SAVED", name, out["elapsed_s"])


if __name__ == "__main__":
    main()
