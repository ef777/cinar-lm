r"""P9-D EK (kapı dışı, sonradan): köprülü kesin akış == tam geçiş, CPU fp32 (bf16 yuvarlamasını ayırmak için). Aynı küme
(test len64, n/biçim), aynı model (V5.2a+ P:0, kanıt kapısı k=1)."""
import json
import os
import sys

import torch

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")), r"E:\code\turkce_llm\tok"]
from research.v5.v5g_bridge.bridge import DigitTokenizer  # noqa: E402
from research.v5_2 import v52_data as D  # noqa: E402
from research.v5_2.p8_integrated.diag_false_activation import load_model  # noqa: E402
from research.v5_2.p9_stream.exact_stream import exact_bridge_stream_forward, init_exact_bridge_cache  # noqa: E402
from research.v5_2.train_v52a import answer_rows, gen_correct  # noqa: E402


@torch.no_grad()
def main(n=int(sys.argv[1]) if len(sys.argv) > 1 else 32, C=256):
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    M = load_model("P:0", torch.device("cpu")).eval()
    M.backend.min_events = 1
    tk = DigitTokenizer()
    out = {"device": "cpu", "dtype": "fp32", "chunk": C, "model": "P:0", "min_events": 1}
    for fmt in D.FMTS:
        ok_s = ok_f = 0
        md = mall = 0.0
        for s in D.eval_set("test", "len64", fmt, n):
            bc = D.pack52([D.render52(s, fmt, tk)])
            rows = answer_rows(bc["y"])
            y_rows = bc["y"].reshape(-1).index_select(0, rows)
            T = bc["ids"].shape[1]
            cache = init_exact_bridge_cache(M, 1)
            lgs = []
            for st in range(0, T, C):
                lg, cache = exact_bridge_stream_forward(M, bc["ids"][:, st:st + C], cache, all_logits=True)
                lgs.append(lg)
            lg_s = torch.cat(lgs, 1).reshape(T, -1)
            lg_f = M(bc["ids"]).reshape(T, -1)
            mall = max(mall, float((lg_s - lg_f).abs().max()))
            lg_s, lg_f = lg_s.index_select(0, rows), lg_f.index_select(0, rows)
            md = max(md, float((lg_s - lg_f).abs().max()))
            ok_s += int(gen_correct(lg_s, y_rows, rows // T, 1)[0])
            ok_f += int(gen_correct(lg_f, y_rows, rows // T, 1)[0])
        out[fmt] = {"n": n, "stream_acc": round(100.0 * ok_s / n, 2), "full_acc": round(100.0 * ok_f / n, 2),
                    "max_abs_dlogit_answer_rows": md, "max_abs_dlogit_all_rows": mall}
        print(fmt, out[fmt], flush=True)
    od = os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "v5_2", "p9_stream")
    json.dump(out, open(os.path.join(od, "p9_bridge_equiv_cpu_fp32.json"), "w", encoding="utf-8"), indent=2)


if __name__ == "__main__":
    main()
