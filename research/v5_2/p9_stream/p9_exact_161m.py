r"""P9-1 (CPU fp32): kesin akış motoru 161M LM'de tam ileri geçişe eşit mi? Türkçe val, L=512 (T_max), C ∈ {1, 64, 256}.
Ayrıca eski (V5-F) motorla aynı ölçüm. Çıktı: results/v5_2/p9_stream/p9_exact_161m.json"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")), r"E:\code\turkce_llm\tok"]
from research.v5_2.p9_stream.exact_stream import exact_stream_forward, init_exact_cache, state_bytes  # noqa: E402
from research.v5_2.train_v52a import load_lm  # noqa: E402
from research.v5_2.v52_model import lm_stream_features  # noqa: E402


def run_engine(M, x, engine, C, pre=None):
    """Tüm konumların logitleri. pre verilirse ilk `pre` token C=256 ile, kalanı C ile."""
    L = x.shape[1]
    cache = init_exact_cache(M, 1) if engine == "exact" else M.init_stream_cache(1, dtype=torch.float32)
    outs = []
    bounds = []
    if pre is not None:
        bounds += [(s, min(s + 256, pre)) for s in range(0, pre, 256)]
        bounds += [(s, min(s + C, L)) for s in range(pre, L, C)]
    else:
        bounds = [(s, min(s + C, L)) for s in range(0, L, C)]
    for a, b in bounds:
        if engine == "exact":
            lg, cache = exact_stream_forward(M, x[:, a:b], cache, all_logits=True)
        else:
            z, _ = lm_stream_features(M, x[:, a:b], cache)
            lg = M.cik(M.s(z))
        outs.append(lg[0].float())
    return torch.cat(outs, 0), cache


def main():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    n_seq = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    L, n_dec = 512, 128
    cfg, M = load_lm(torch.device("cpu"))
    M.eval()
    arr = np.memmap(r"E:\cinar_veri\temiz_tr_val.u16", dtype=np.uint16, mode="r")
    bayt = np.load(r"E:\code\dusun\veri\dusun_veri.npz")["bayt"]
    starts = np.random.default_rng(912).integers(0, len(arr) - L - 2, n_seq)
    keys = [("exact", 256, None), ("exact", 64, None), ("exact", 1, L - n_dec), ("old", 256, None), ("old", 64, None), ("old", 1, L - n_dec)]
    agg = {f"{e}_C{c}": {"maxdiff": 0.0, "bits": 0.0, "bytes": 0.0, "bits_full": 0.0} for e, c, _ in keys}
    t0 = time.time()
    sb = None
    with torch.no_grad():
        for i, s in enumerate(starts):
            seq = torch.tensor(arr[s:s + L + 1].astype(np.int64)).view(1, -1)
            x, y = seq[:, :L], seq[0, 1:]
            nb = float(bayt[y.numpy()].astype(np.float64)[256:].sum())
            full = M(x)[0].float()
            nll_full = F.cross_entropy(full, y, reduction="none")
            for e, c, pre in keys:
                lg, cache = run_engine(M, x, e, c, pre)
                k = f"{e}_C{c}"
                agg[k]["maxdiff"] = max(agg[k]["maxdiff"], float((lg - full).abs().max()))
                nll = F.cross_entropy(lg, y, reduction="none")
                agg[k]["bits"] += float(nll[256:].sum()) / math.log(2)
                agg[k]["bits_full"] += float(nll_full[256:].sum()) / math.log(2)
                agg[k]["bytes"] += nb
                if e == "exact" and sb is None:
                    sb = state_bytes(cache)
            print(f"  seq {i}: {time.time() - t0:.0f}s", flush=True)
    res = {"n_seq": n_seq, "L": L, "positions_scored": "256..511", "state_bytes_exact_B1_fp32": sb,
           "engines": {k: {"max_abs_dlogit": round(v["maxdiff"], 6), "bpb_engine": round(v["bits"] / v["bytes"], 4),
                           "bpb_full": round(v["bits_full"] / v["bytes"], 4)} for k, v in agg.items()},
           "elapsed_s": round(time.time() - t0, 1)}
    od = os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "v5_2", "p9_stream")
    os.makedirs(od, exist_ok=True)
    json.dump(res, open(os.path.join(od, "p9_exact_161m.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
