r"""V6-0 Ek 11 değerlendirmesi: çekim çeşitliliği köprüsü (ön kayıt research/v6/DESIGN_V6_0.md Ek 11).

Ölçülen (n=512 / rejim):
  ood                          orijinal resmî OOD (gerileme kapısı)
  free_seen_ood                eski eğitim aileleri F1–F5, adlar p–s, 8–12 işlem (gerileme kapısı)
  ci_val_iid / ci_val_ood      doğrulama aileleri V3a/V3c/V3d (seçim; test split'inde bilgi)
  ci_new_iid / ci_new_ood      test aileleri T5/T6/T7 — görülmemiş çekim TÜRLERİ (ANA)
  fr_new_iid / fr_new_ood      Ek 10 test aileleri T3–T4 (İKİNCİL, yalnız Ek 10 ile kıyas; bu kümenin ikinci ölçümü)
  python research/v6/eval_ek11.py --tag _ek11 --seed 6
  python research/v6/eval_ek11.py --base_only --base_tag _ek10 --base_seed 6     # Ek 10 köprüleri aynı sorularda (taban)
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
from research.v5_2.eval_v52p import load_variant_p  # noqa: E402
from research.v5_2.p8_integrated.train_p8b import RES_DIR, eval_nlvars  # noqa: E402
from research.v5_2.train_v52a import load_lm  # noqa: E402
from research.v6 import nlvars_infl as NI  # noqa: E402

FREE_REG = ("free_seen_ood",) + NI.REGIMES11 + ("fr_new_iid", "fr_new_ood")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_ek11")
    ap.add_argument("--seed", type=int, default=6)
    ap.add_argument("--base_only", action="store_true", help="yalnız taban köprü + yalnız dil modeli")
    ap.add_argument("--base_tag", default="_ek10")
    ap.add_argument("--base_seed", type=int, default=6)
    ap.add_argument("--split", default="test", choices=("test", "val"))
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--device", default="xpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    tk = DigitTokenizer()
    cfg, LM = load_lm(dev)
    LM.eval()
    d_lm, n_feats = cfg["d"], cfg["n"] + 2
    t0 = time.time()
    if a.base_only:
        variants = {"base_bridge": load_variant_p(f"p8b_bridge{a.base_tag}_s{a.base_seed}", d_lm, n_feats, dev), "lm_only": None}
        orc = ("base_bridge",)
        out = os.path.join(RES_DIR, f"ek11_{a.split}_base{a.base_tag}_s{a.base_seed}.json")
    else:
        variants = {k: load_variant_p(f"p8b_{k}{a.tag}_s{a.seed}", d_lm, n_feats, dev) for k in ("bridge", "randproc", "noproc_e2e")}
        variants["lm_only"] = None
        orc = ("bridge",)
        out = os.path.join(RES_DIR, f"ek11_{a.split}{a.tag}_s{a.seed}.json")
    res = eval_nlvars(LM, variants, tk.tok, dev, a.split, ("ood",), a.n, oracle_for=orc)
    rf = eval_nlvars(LM, variants, tk.tok, dev, a.split, FREE_REG, a.n, oracle_for=orc, data=NI)
    for k, v in rf.items():
        res.setdefault(k, {}).update(v)
    el = round(time.time() - t0, 1)
    json.dump({"phase": "V6-0 Ek 11", "tag": a.tag, "seed": a.seed, "base_only": a.base_only, "base": f"{a.base_tag}_s{a.base_seed}",
               "split": a.split, "n": a.n, "elapsed_s": el, "results": res},
              open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps(res, ensure_ascii=False), flush=True)
    print(f">>> {out} ({el}s)", flush=True)


if __name__ == "__main__":
    main()
