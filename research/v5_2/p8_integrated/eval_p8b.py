r"""P8b TEST değerlendirmesi (ön kayıt: DESIGN_P8b.md). Kısım başına ayrı süreç (XPU uzun-koşu segfault dersi).

--part nlvars : nl_vars test (iid / ood / ood_len / ood_name, n=512): p8b bridge (+@oracle), randproc, noproc_e2e,
                V5.2a+ başlangıç köprüsü (sıfır-atış), LM tek başına (köprü kapalı).
--part prog --regime R : V5.2a+ program testi (unutma ölçümü): p8b bridge vs V5.2a+ bridge, aynı çağrıda.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")), r"E:\code\turkce_llm\tok"]
from research.v5.v5g_bridge.bridge import DigitTokenizer  # noqa: E402
from research.v5_2.eval_v52p import load_variant_p  # noqa: E402
from research.v5_2.p8_integrated.nlvars_data import REGIMES  # noqa: E402
from research.v5_2.p8_integrated.train_p8b import RES_DIR, eval_nlvars  # noqa: E402
from research.v5_2.train_v52a import eval_variants, load_lm  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--part", default="nlvars", choices=("nlvars", "prog"))
    ap.add_argument("--regime", default="iid")
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--zeroshot", type=int, default=1, help="0 = v52p sıfır-atış değişkesini atla (V6-0 Ek 5: tohum 3–5 için kaydı yok)")
    a = ap.parse_args()
    dev = torch.device(a.device)
    tk = DigitTokenizer()
    cfg, LM = load_lm(dev)
    LM.eval()
    d_lm, n_feats = cfg["d"], cfg["n"] + 2
    t0 = time.time()
    s = a.seed
    if a.part == "nlvars":
        variants = {k: load_variant_p(f"p8b_{k}{a.tag}_s{s}", d_lm, n_feats, dev) for k in ("bridge", "randproc", "noproc_e2e")}
        if a.zeroshot:
            variants["v52p_zeroshot"] = load_variant_p(f"v52p_A_bridge_s{s}", d_lm, n_feats, dev)
        variants["lm_only"] = None
        res = eval_nlvars(LM, variants, tk.tok, dev, "test", REGIMES, a.n, oracle_for=("bridge",))
        out = os.path.join(RES_DIR, f"p8b_test_nlvars{a.tag}_s{s}.json")
    else:
        variants = {"p8b_bridge": load_variant_p(f"p8b_bridge{a.tag}_s{s}", d_lm, n_feats, dev),
                    "v52p_bridge": load_variant_p(f"v52p_A_bridge_s{s}", d_lm, n_feats, dev)}
        res = eval_variants(LM, variants, tk, dev, "test", [a.regime], a.n)
        out = os.path.join(RES_DIR, f"p8b_test_prog_{a.regime}{a.tag}_s{s}.json")
    el = round(time.time() - t0, 1)
    json.dump({"seed": s, "part": a.part, "regime": a.regime, "n": a.n, "elapsed_s": el, "results": res},
              open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps(res, ensure_ascii=False), flush=True)
    print(f">>> {out} ({el}s)", flush=True)


if __name__ == "__main__":
    main()
