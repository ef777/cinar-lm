r"""Kaydedilmiş V5-G köprü ağırlığını YUMUŞAK ve SERT (argmax tek-sıcak) paketlerle yeniden değerlendirir.

Sert paketler sonradan eklendi (yumuşak paket sızıntısı teşhisinden sonra; bkz. REPORT.md). Ağırlıklar değişmez.
Kullanım: python research/v5/v5g_bridge/eval_ckpt.py <ckpt.pt> [--n 256] [--modes soft,hard]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from research.v5.v5g_bridge.bridge import BridgeModel, DigitTokenizer, evaluate  # noqa: E402

REGS = ["iid", "len32", "len64", "struct", "num", "len128"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--modes", default="soft,hard")
    ap.add_argument("--out_dir", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "v5", "v5g_bridge")))
    a = ap.parse_args()
    dev = torch.device("xpu" if torch.xpu.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    ar = ck["args"]
    m = BridgeModel(d=ar.get("d", 192), n=ar.get("n", 4), use_cpu=ar.get("model") != "body_aux").to(dev)
    m.load_state_dict(ck["model"])
    m.fe_t = 6.0
    tk = DigitTokenizer()
    rec = {"ckpt": os.path.basename(a.ckpt), "train_args": ar, "n_eval": a.n}
    for mode in a.modes.split(","):
        m.hard = (mode == "hard")
        t0 = time.time()
        rec[mode] = evaluate(m, tk, dev, a.n, REGS, skip=bool(ar.get("skip", 1)))
        rec[mode + "_elapsed_s"] = round(time.time() - t0, 1)
        print(mode, json.dumps(rec[mode]), flush=True)
    name = os.path.splitext(os.path.basename(a.ckpt))[0] + "_eval_softhard.json"
    with open(os.path.join(a.out_dir, name), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2, ensure_ascii=False)
    print(">>> SAVED", name)


if __name__ == "__main__":
    main()
