r"""P9-A uzun bağlam BPB (DESIGN_P9 §2): eski vs kesin akış motoru, Türkçe val, konum kovaları. CPU fp32 veya XPU bf16."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")), r"E:\code\turkce_llm\tok"]
from research.v5_2.p9_stream.exact_stream import exact_stream_forward, init_exact_cache  # noqa: E402
from research.v5_2.train_v52a import load_lm  # noqa: E402
from research.v5_2.v52_model import lm_stream_features  # noqa: E402

BUCKETS = [(0, 256), (256, 512), (512, 1024), (1024, 4096), (4096, 16384), (16384, 65536)]


@torch.no_grad()
def nll_stream(M, x, y, engine, C, n_dec, dev, bf16):
    L = x.shape[1]
    cache = init_exact_cache(M, 1, dtype=torch.bfloat16 if bf16 else torch.float32) if engine == "exact" \
        else M.init_stream_cache(1, dtype=torch.bfloat16 if bf16 else torch.float32)
    pre = L - n_dec
    bounds = [(s, min(s + C, pre)) for s in range(0, pre, C)] + [(t, t + 1) for t in range(pre, L)]
    out = torch.empty(L, dtype=torch.float64)
    for a, b in bounds:
        xc = x[:, a:b].to(dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
            if engine == "exact":
                lg, cache = exact_stream_forward(M, xc, cache, all_logits=True)
            else:
                z, _ = lm_stream_features(M, xc, cache)
                lg = M.cik(M.s(z))
        out[a:b] = F.cross_entropy(lg[0].float(), y[a:b].to(dev), reduction="none").double().cpu()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", default="1024,4096,16384")
    ap.add_argument("--n_seq", type=int, default=2)
    ap.add_argument("--n_dec", type=int, default=64)
    ap.add_argument("--C", type=int, default=256)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tag", default="cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    bf16 = dev.type == "xpu"
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    cfg, M = load_lm(dev)
    M.eval()
    arr = np.memmap(r"E:\cinar_veri\temiz_tr_val.u16", dtype=np.uint16, mode="r")
    bayt = np.load(r"E:\code\dusun\veri\dusun_veri.npz")["bayt"]
    res = {"device": a.device, "C": a.C, "n_dec": a.n_dec, "n_seq": a.n_seq, "torch": torch.__version__, "by_L": {}}
    t0 = time.time()
    for L in [int(v) for v in a.lengths.split(",")]:
        starts = np.random.default_rng(1000 + L).integers(0, len(arr) - L - 2, a.n_seq)
        acc = {e: {f"{b0}_{b1}": [0.0, 0.0] for b0, b1 in BUCKETS if b0 < L} for e in ("old", "exact")}
        dec = {e: [0.0, 0.0] for e in ("old", "exact")}
        for s in starts:
            seq = torch.tensor(arr[s:s + L + 1].astype(np.int64)).view(1, -1)
            x, y = seq[:, :L], seq[0, 1:]
            nb = bayt[y.numpy()].astype(np.float64)
            for e in ("old", "exact"):
                nll = nll_stream(M, x, y, e, a.C, a.n_dec, dev, bf16).numpy()
                for b0, b1 in BUCKETS:
                    if b0 < L:
                        k = f"{b0}_{b1}"
                        acc[e][k][0] += nll[b0:min(b1, L)].sum() / math.log(2)
                        acc[e][k][1] += nb[b0:min(b1, L)].sum()
                dec[e][0] += nll[L - a.n_dec:].sum() / math.log(2)
                dec[e][1] += nb[L - a.n_dec:].sum()
            print(f"  L={L} seq done {time.time() - t0:.0f}s", flush=True)
        res["by_L"][str(L)] = {e: {**{k: round(v[0] / v[1], 4) for k, v in acc[e].items() if v[1] > 0},
                                   "decode_tail_C1": round(dec[e][0] / dec[e][1], 4)} for e in acc}
        print(json.dumps(res["by_L"][str(L)]), flush=True)
    res["elapsed_s"] = round(time.time() - t0, 1)
    od = os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "v5_2", "p9_stream")
    os.makedirs(od, exist_ok=True)
    json.dump(res, open(os.path.join(od, f"p9_long_{a.tag}.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(">>> saved", flush=True)


if __name__ == "__main__":
    main()
