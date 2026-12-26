r"""P9-C (betimsel, CPU): 161M kesin vs eski motor adım adım üretim (C=1) süresi ve cProfile dökümü (Python döngüsü payı).
Not: makinede başka CPU işleri boşta öncelikle koşarken ölçüldü; mutlak hız iyimser değil, alt sınır niteliğinde."""
from __future__ import annotations

import cProfile
import json
import os
import platform
import pstats
import sys
import time

import torch

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")), r"E:\code\turkce_llm\tok"]
from research.v5_2.p9_stream.exact_stream import exact_stream_forward, init_exact_cache  # noqa: E402
from research.v5_2.train_v52a import load_lm  # noqa: E402

THREADS = int(os.environ.get("OMP_NUM_THREADS", "4"))


@torch.no_grad()
def run(M, engine, x, n=24):
    if engine == "exact":
        c = init_exact_cache(M, 1)
        step = lambda xc, c: exact_stream_forward(M, xc, c)  # noqa: E731
    else:
        c = M.init_stream_cache(1, dtype=torch.float32)
        step = lambda xc, c: M.stream_forward(xc, c)  # noqa: E731
    t = time.perf_counter()
    for s in range(0, 256, 128):
        lg, c = step(x[:, s:s + 128], c)
    pre = 256 / (time.perf_counter() - t)
    for i in range(4):
        lg, c = step(x[:, 256 + i:257 + i], c)
    pr = cProfile.Profile()
    t = time.perf_counter()
    pr.enable()
    for i in range(4, 4 + n):
        lg, c = step(x[:, 256 + i:257 + i], c)
    pr.disable()
    dt = (time.perf_counter() - t) / n
    st = pstats.Stats(pr)
    tot = sum(v[2] for v in st.stats.values())
    ncalls = sum(v[1] for v in st.stats.values())
    top = sorted(((f"{k[0].split(chr(92))[-1]}:{k[1]}({k[2]})", round(v[2] / n * 1000, 2), v[1] // n) for k, v in st.stats.items()),
                 key=lambda r: -r[1])[:10]
    lin = sum(v[2] for k, v in st.stats.items() if k[2] in ("<built-in method torch._C._nn.linear>",)) / max(tot, 1e-9)
    return {"prefill_tok_s_C128": round(pre, 1), "decode_ms_per_tok": round(dt * 1000, 1), "decode_tok_s": round(1 / dt, 2),
            "python_calls_per_tok": ncalls // n, "linear_share_of_profiled_time": round(lin, 3),
            "top_tottime_ms_per_tok": top}


def main():
    torch.set_num_threads(THREADS)
    _, M = load_lm(torch.device("cpu"))
    M.eval()
    x = torch.randint(0, 64000, (1, 300), generator=torch.Generator().manual_seed(0))
    res = {"threads": THREADS, "cpu": platform.processor(), "torch": torch.__version__, "dtype": "fp32", "B": 1}
    for e in ("old", "exact"):
        res[e] = run(M, e, x)
        print(e, {k: v for k, v in res[e].items() if k != "top_tottime_ms_per_tok"}, flush=True)
    od = os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "v5_2", "p9_stream")
    json.dump(res, open(os.path.join(od, "p9_cpu_decode_profile.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
