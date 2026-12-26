r"""V5.2a TEST kümesi değerlendirmesi (eğitim bittikten sonra, bir kez).

  --phaseA_seed s : Faz A'nın üç varyantı (bridge / randproc / noproc) + bridge@oracle (tavan), paylaşılan LM özellikleri.
  --phaseB name   : Faz B tam modeli (ortak eğitilmiş LM + köprü) + bridge@oracle.
Ek: 32 örnek/biçim GERÇEK açgözlü üretim, öğretmen zorlamalı ölçütle uyum.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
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


def merge_parts(name: str, regs, n: int, res_dir: str = None) -> dict:
    """`{name}_part{r}.json` (r ∈ regs) + `{name}_partgreedy.json` → `{name}.json`. Sayılar değiştirilmez."""
    res_dir = res_dir or RES_DIR
    res, el, used = {}, 0.0, []
    for r in regs:
        f = os.path.join(res_dir, f"{name}_part{r}.json")
        d = json.load(open(f, encoding="utf-8"))
        for var, m in d["results"].items():
            res.setdefault(var, {}).update(m)
        el += d["elapsed_s"]
        used.append(os.path.basename(f))
    fg = os.path.join(res_dir, f"{name}_partgreedy.json")
    dg = json.load(open(fg, encoding="utf-8"))           # yalnız açgözlü denetim (n=1 iid sonucu alınmaz)
    used.append(os.path.basename(fg))
    rec = {"name": name, "n": n, "regimes": list(regs), "results": res, "greedy_check": dg["greedy_check"],
           "elapsed_s": round(el + dg["elapsed_s"], 1), "merged_from": used,
           "note": "XPU tek-süreç değerlendirmesi segfault (rc=139) verdi; rejim başına ayrı süreç, sayılar aynen birleştirildi"}
    with open(os.path.join(res_dir, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2, ensure_ascii=False)
    return rec


def run_split(args, regs) -> int:
    name = args.phaseB + "_test"
    env = dict(os.environ, V52_PRIORITY="1")              # alt süreçler PAUSE beklemez (sıra ana süreçte alındı)
    base = [sys.executable, "-X", "faulthandler", os.path.abspath(__file__), "--phaseB", args.phaseB, "--device", args.device]
    jobs = [(r, ["--regimes", r, "--n", str(args.n), "--part", r, "--greedy", "0"]) for r in regs]
    jobs.append(("greedy", ["--regimes", "iid", "--n", "1", "--part", "greedy", "--greedy", "1"]))
    for part, extra in jobs:
        out = os.path.join(RES_DIR, f"{name}_part{part}.json")
        for k in range(1, 4):
            if os.path.exists(out):
                break
            print(f"[split] {name} part {part} deneme {k}", flush=True)
            rc = subprocess.run(base + extra, env=env).returncode
            print(f"[split] {name} part {part} deneme {k} rc={rc}", flush=True)
        if not os.path.exists(out):
            print(f"[split] {name} part {part} 3 denemede de başarısız", flush=True)
            return 1
    rec = merge_parts(name, regs, args.n)
    for k, v in rec["results"].items():
        print(f"{k:16s} {v}", flush=True)
    print(f"greedy_check {rec['greedy_check']}\n>>> SAVED {name} (birleştirildi, {rec['elapsed_s']}s)", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phaseA_seed", type=int, default=None)
    ap.add_argument("--phaseB", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--regimes", default=",".join(D.REGIMES52))
    ap.add_argument("--device", default="xpu")
    # 12-27 eki (ölçüm DEĞİŞMEZ, yalnız süreç bölünür): Faz B tek-süreç XPU değerlendirmesi segfault (rc=139) verdi →
    # rejim başına ayrı alt süreç (+ en çok 3 deneme) ve ayrı açgözlü denetim süreci; parçalar sayı değiştirilmeden birleştirilir.
    ap.add_argument("--part", default="", help="parçalı koşu: çıktı adına _part{part} eklenir")
    ap.add_argument("--greedy", type=int, default=1)
    ap.add_argument("--split_procs", type=int, default=1, help="Faz B: rejim başına ayrı süreç (0 = eski tek süreç)")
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
        if args.split_procs and not args.part:
            sys.exit(run_split(args, regs))
        ck = torch.load(os.path.join(OUT_W, args.phaseB + ".pt"), map_location="cpu", weights_only=False)
        M = build_v52("bridge", device="cpu", d_a=ck["args"]["d_a"], n_a=ck["args"]["n_a"])
        M.load_state_dict(ck["model"], strict=True)
        M = M.to(dev).eval()
        res = eval_variants(M, {"bridge": (M.parser, M.backend)}, tk, dev, "test", regs, args.n, oracle_for=("bridge",))
        gc = greedy_check(M, M.parser, M.backend, tk, dev) if args.greedy else None
        name = args.phaseB + "_test" + (f"_part{args.part}" if args.part else "")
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
