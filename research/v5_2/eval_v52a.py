r"""V5.2a TEST kümesi değerlendirmesi (eğitim bittikten sonra, bir kez).

  --phaseA_seed s : Faz A'nın üç varyantı (bridge / randproc / noproc) + bridge@oracle (tavan), paylaşılan LM özellikleri.
  --phaseB name   : Faz B tam modeli (ortak eğitilmiş LM + köprü) + bridge@oracle.
Ek: 32 örnek/biçim GERÇEK açgözlü üretim, öğretmen zorlamalı ölçütle uyum.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [REPO_DIR, r"E:\code\turkce_llm\tok"]

from research.v5.v5g_bridge.bridge import DigitTokenizer  # noqa: E402
from research.v5_2 import v52_data as D  # noqa: E402
from research.v5_2.train_v52a import RES_DIR, eval_variants, load_lm  # noqa: E402
from research.v5_2.v52_model import OUT_W, BackEnd, Parser, build_v52, lm_features  # noqa: E402


def load_variant(name: str, d_lm: int, n_feats: int, dev):
    ck = torch.load(os.path.join(OUT_W, name + ".pt"), map_location="cpu", weights_only=False)
    a = ck["args"]
    p = Parser(d_lm=d_lm, n_feats=n_feats, d=a["d_a"], n=a["n_a"])
    be = BackEnd(ck["kind"], d=a["d_a"], d_lm=d_lm, core_seed=ck["seed"])
    sd = ck["bridge"]
    p.load_state_dict({k[len("parser."):]: v for k, v in sd.items() if k.startswith("parser.")}, strict=True)
    be.load_state_dict({k[len("backend."):]: v for k, v in sd.items() if k.startswith("backend.")}, strict=True)
    return p.to(dev).eval(), be.to(dev).eval()


@torch.no_grad()
def greedy_check(LM, p, be, tk, dev, n: int = 32) -> dict:  # noqa: C901
    """Gerçek açgözlü üretim (en çok 4 token, [SON]'da dur) vs öğretmen zorlamalı tam eşleşme."""
    from research.v5_2.train_v52a import answer_logits, answer_rows, gen_correct
    out = {}
    for fmt in D.FMTS:
        agree = ok_g = 0
        for s in D.eval_set("test", "iid", fmt, n):
            r, ans = D.render52(s, fmt, tk)
            ids = list(r.ids)
            gen = []
            for _ in range(4):
                x = torch.tensor([ids], device=dev)
                with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "xpu")):
                    z, feats = lm_features(LM, x)
                    a, lg = p(feats, torch.ones(x.shape, device=dev))
                    inj, _ = be(a, lg, torch.ones(x.shape, device=dev))
                    lo = LM.cik(LM.s(z[:, -1:].float() + inj[:, -1:].float()))
                nxt = int(lo[0, -1].float().argmax())
                if nxt == D.SON_TOK:
                    break
                gen.append(nxt)
                ids.append(nxt)
            g_ok = (tk.decode(gen) == str(s.target)) and len(gen) < 4
            bc = D.pack52([(r, ans)])
            rows = answer_rows(bc["y"])
            b = D.to_dev(bc, dev)
            rows_d = rows.to(dev)
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "xpu")):
                z, feats = lm_features(LM, b["ids"])
                a, lg = p(feats, b["valid"])
                inj, _ = be(a, lg, b["valid"])
                tf = bool(gen_correct(answer_logits(LM, z, inj, rows_d), b["y"].reshape(-1).index_select(0, rows_d),
                                      rows_d // b["ids"].shape[1], 1)[0])
            agree += int(g_ok == tf)
            ok_g += int(g_ok)
        out[fmt] = {"n": n, "greedy_acc": round(100.0 * ok_g / n, 2), "agreement": round(100.0 * agree / n, 2)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phaseA_seed", type=int, default=None)
    ap.add_argument("--phaseB", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--regimes", default=",".join(D.REGIMES52))
    ap.add_argument("--device", default="xpu")
    args = ap.parse_args()
    dev = torch.device(args.device)
    tk = DigitTokenizer()
    regs = args.regimes.split(",")
    t0 = time.time()
    if args.phaseA_seed is not None:
        s = args.phaseA_seed
        cfg, LM = load_lm(dev)
        LM.eval()
        variants = {k: load_variant(f"v52a_A_{k}{args.tag}_s{s}", cfg["d"], cfg["n"] + 2, dev)
                    for k in ("bridge", "randproc", "noproc")}
        res = eval_variants(LM, variants, tk, dev, "test", regs, args.n, oracle_for=("bridge",))
        gc = greedy_check(LM, *variants["bridge"], tk, dev)
        name = f"v52a_A{args.tag}_s{s}_test"
    else:
        from research.v5_2.gpu_turn import wait_turn
        wait_turn("evalB")
        ck = torch.load(os.path.join(OUT_W, args.phaseB + ".pt"), map_location="cpu", weights_only=False)
        M = build_v52("bridge", device="cpu", d_a=ck["args"]["d_a"], n_a=ck["args"]["n_a"])
        M.load_state_dict(ck["model"], strict=True)
        M = M.to(dev).eval()
        res = eval_variants(M, {"bridge": (M.parser, M.backend)}, tk, dev, "test", regs, args.n, oracle_for=("bridge",))
        gc = greedy_check(M, M.parser, M.backend, tk, dev)
        name = args.phaseB + "_test"
    rec = {"name": name, "n": args.n, "regimes": regs, "results": res, "greedy_check": gc,
           "elapsed_s": round(time.time() - t0, 1)}
    os.makedirs(RES_DIR, exist_ok=True)
    with open(os.path.join(RES_DIR, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2, ensure_ascii=False)
    for k, v in res.items():
        print(f"{k:16s} {v}", flush=True)
    print(f"greedy_check {gc}\n>>> SAVED {name} ({rec['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
