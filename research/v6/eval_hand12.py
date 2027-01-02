r"""V6-0 Ek 12: el yazısı soru kümesi H12 (40 soru, `research/v6/hand12.py`) üzerinde uçtan uca ölçüm.

Puanlama demo ile aynı: serbest açgözlü üretim, kırpılmış dizge eşitliği. Her köprü için iki okuma: yalnız dil modeli
(köprü kapalı) ve dil modeli + öğrenilmiş işlemci (kanıt kapısı k=1). Çıkarımda harici araç yok.
  python research/v6/eval_hand12.py --models p8b_bridge_ek12_s6,p8b_bridge_ek8_s8 --out ek12_hand_s6.json --device xpu
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")), r"E:\code\turkce_llm\tok"]
from research.v5.v5g_bridge.bridge import DigitTokenizer  # noqa: E402
from research.v5_2.p8_integrated.diag_false_activation import load_model  # noqa: E402
from research.v5_2.p8_integrated.train_p8b import RES_DIR  # noqa: E402
from research.v6.demo_v6_0 import ask  # noqa: E402
from research.v6.hand12 import H12, simulate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="virgülle ayrılmış köprü ağırlık adları (ör. p8b_bridge_ek12_s6)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--min_events", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="yalnız duman testi: ilk N soru (0: hepsi)")
    a = ap.parse_args()
    assert all(simulate(d) == ans for _, d, ans in H12)
    dev = torch.device(a.device)
    tk = DigitTokenizer()
    t0 = time.time()
    res = {}
    for name in a.models.split(","):
        M = load_model("PN:" + name, dev).eval()
        M.backend.min_events = a.min_events
        rows = []
        for i, (q, _dsl, ans) in enumerate(H12[:a.limit] if a.limit else H12):
            off, on, *_ = ask(M, tk, q, dev)
            rows.append({"i": i, "gold": ans, "lm_only": off, "bridge": on})
            print(f"[{name} {i + 1}/{len(H12)}] doğru={ans} LM={off!r} köprü={on!r}", flush=True)
        n = len(rows)
        res[name] = {"bridge": round(100 * sum(r["bridge"] == r["gold"] for r in rows) / n, 2),
                     "lm_only": round(100 * sum(r["lm_only"] == r["gold"] for r in rows) / n, 2), "n": n, "rows": rows}
        del M
    el = round(time.time() - t0, 1)
    out = os.path.join(RES_DIR, a.out)
    json.dump({"phase": "V6-0 Ek 12 H12", "models": a.models.split(","), "min_events": a.min_events, "elapsed_s": el,
               "results": res}, open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print({k: (v["bridge"], v["lm_only"]) for k, v in res.items()}, flush=True)
    print(f">>> {out} ({el}s)", flush=True)


if __name__ == "__main__":
    main()
