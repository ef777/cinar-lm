"""V5 Section 1 Gate: Re-evaluate the 4 saved V4 Small LM checkpoints on the shortcut-fixed nl_graph!

In V4 small-LM training, gen_nl_graph had an accidental 1-edge shortcut (reachable=n-1 vs unreachable=n-2).
This script loads the 4 untouched saved checkpoints from E:\\cinar_cikti\\v4_lm_small\\ and measures their
TRUE accuracy on the fixed equal-edge-count nl_graph (IID & OOD, n=100 each) + all 6 domains!
"""
from __future__ import annotations

import json
import os
import sys
import torch

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [REPO_DIR, r"E:\code\turkce_llm\tok"]

from ekintok import Tokenizer  # noqa: E402
from cinar_sohbet import V_SOHBET  # noqa: E402
from research.v4.v4_lm.modules import CinarV4LM  # noqa: E402
from research.v4.v4_lm.train_small_lm import evaluate_nl_suite  # noqa: E402

CKPT_DIR = r"E:\cinar_cikti\v4_lm_small"
TOK_YOL = r"E:\code\turkce_llm\tok\t4\a8b.ekt"
OUT_PATH = os.path.join(REPO_DIR, "results", "v5", "v4_closure", "small_lm_graph_fix_recheck.json")


def build_variant(variant: str, args_d: dict, dev: torch.device) -> CinarV4LM:
    d, n, h = args_d.get("d", 256), args_d.get("n", 6), args_d.get("h", 4)
    if variant == "transformer":
        return CinarV4LM(V=V_SOHBET, d=d, n=n, h=h, T_max=256, backbone="transformer").to(dev)
    elif variant == "cinar_v32":
        return CinarV4LM(V=V_SOHBET, d=d, n=n, h=h, hg=8, T_max=256, w_pencere=64, hp_katmanlar=[2], hp_m=6,
                         backbone="cinar_v4", use_monoid=False, use_slot=False, use_stack=False, use_think=False).to(dev)
    elif variant == "cinar_v4_monslot":
        return CinarV4LM(V=V_SOHBET, d=d, n=n, h=h, hg=8, T_max=256, w_pencere=64, hp_katmanlar=[2], hp_m=6,
                         backbone="cinar_v4", use_monoid=True, use_slot=True, use_stack=False, use_think=False, v4_gate_bias=-1.0).to(dev)
    else:
        return CinarV4LM(V=V_SOHBET, d=d, n=n, h=h, hg=8, T_max=256, w_pencere=64, hp_katmanlar=[2], hp_m=6,
                         backbone="cinar_v4", use_monoid=True, use_slot=True, use_stack=True, use_think=True,
                         stack_cap=12, k_think=2, v4_gate_bias=-1.0).to(dev)


def main():
    dev = torch.device("xpu" if torch.xpu.is_available() else "cpu")
    tok = Tokenizer(TOK_YOL)
    out = {"device": str(dev), "n_graph": 100, "variants": {}}
    for var in ("transformer", "cinar_v32", "cinar_v4_monslot", "cinar_v4_full"):
        p = os.path.join(CKPT_DIR, f"small_lm_{var}_s0.pt")
        ck = torch.load(p, map_location="cpu", weights_only=False)
        M = build_variant(var, ck.get("args", {}), dev)
        M.load_state_dict(ck["model"], strict=True)
        g_iid = evaluate_nl_suite(M, tok, dev, domains=["nl_graph"], n_per_dom=100, ood=False)
        g_ood = evaluate_nl_suite(M, tok, dev, domains=["nl_graph"], n_per_dom=100, ood=True)
        out["variants"][var] = {"nl_graph_fixed_iid": g_iid["nl_graph"], "nl_graph_fixed_ood": g_ood["nl_graph"]}
        print(f"  {var:18s} | fixed nl_graph IID={g_iid['nl_graph']:5.1f}% | OOD={g_ood['nl_graph']:5.1f}%", flush=True)
        del M
        if dev.type == "xpu":
            torch.xpu.empty_cache()
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f">>> SAVED {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
