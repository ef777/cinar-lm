r"""V5.2a+ Faz A' (ÖN KAYIT DIŞI geliştirme; ön kayıt: DESIGN_v52a_plus.md). LM 161M DONMUŞ (sha kontrol).

Başlangıç: V5.2a Faz A köprü ağırlıkları (aynı tohum) — parser gövdesi/başları + kapı/r_out. Yeni: HornerReader,
ondalık r_in, core_v2 (yalnız W_cmp düzeltilmiş). Varyantlar aynı ParserP'yi paylaşır: bridge (core_v2) ve randproc
(rastgele donmuş çekirdek). Parse-only: çekirdek no_grad; okuma/kapı kaybı parser'a akmaz (a.detach()).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")), r"E:\code\turkce_llm\tok"]
from research.v5.v5g_bridge.bridge import DigitTokenizer  # noqa: E402
from research.v5_2 import v52_data as D  # noqa: E402
from research.v5_2.v52_model import LM_CKPT, LM_SHA256, OUT_W, lm_features  # noqa: E402
from research.v5_2.v52p_model import BackEndP, ParserP, parse_loss52p  # noqa: E402
from research.v5_2.train_v52a import (VERI_DIR, answer_logits, answer_rows, eval_variants, gate_loss,  # noqa: E402
                                      load_lm, lr_at, sha256_file)

RES_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "v5_2", "v52a_plus")


def build_variants(d_lm, n_feats, d_a, n_a, seed, core_sd, init_sd=None, codec="decimal"):
    P = ParserP(d_lm=d_lm, n_feats=n_feats, d=d_a, n=n_a)
    if init_sd is not None:
        miss, unexp = P.load_state_dict({k[len("parser."):]: v for k, v in init_sd.items() if k.startswith("parser.")},
                                        strict=False)
        assert all(m.startswith("reader.") for m in miss) and not unexp, (miss, unexp)
    torch.manual_seed(3_000 + seed)
    BEb = BackEndP("bridge", d=d_a, d_lm=d_lm, core_sd=core_sd, codec=codec)
    BEr = BackEndP("randproc", d=d_a, d_lm=d_lm, core_seed=seed, codec=codec)
    if init_sd is not None:
        keep = {k[len("backend."):]: v for k, v in init_sd.items()
                if k.startswith("backend.") and not k.startswith("backend.core.") and not k.startswith("backend.r_in.")}
        for be in (BEb, BEr):
            miss, unexp = be.load_state_dict(keep, strict=False)
            assert not unexp, unexp
    BEr.load_state_dict({k: v for k, v in BEb.state_dict().items() if not k.startswith("core.")}, strict=False)
    return P, BEb, BEr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch_size", type=int, default=48)
    ap.add_argument("--lr_new", type=float, default=1e-3)
    ap.add_argument("--lr_base", type=float, default=2e-4)
    ap.add_argument("--d_a", type=int, default=256)
    ap.add_argument("--n_a", type=int, default=2)
    ap.add_argument("--ev_w", type=float, default=10.0)
    ap.add_argument("--digit_w", type=float, default=1.0)
    ap.add_argument("--lit_frac", type=float, default=0.25)
    ap.add_argument("--neg_w", type=float, default=1.0)
    ap.add_argument("--n_tr_neg", type=int, default=8)
    ap.add_argument("--n_nl_neg", type=int, default=8)
    ap.add_argument("--n_val_log", type=int, default=64)
    ap.add_argument("--log_every", type=int, default=300)
    ap.add_argument("--init_from", default="v52a_A_bridge_s{seed}")
    ap.add_argument("--core_v2", default=r"E:\cinar_cikti\v5_2\core_v2_cmp_s{seed}.pt")
    ap.add_argument("--codec", default="decimal")
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="xpu")
    args = ap.parse_args()
    dev = torch.device(args.device)
    bf16 = dev.type == "xpu"
    tk = DigitTokenizer()
    sha = sha256_file(LM_CKPT)
    assert sha == LM_SHA256, sha
    cfg, LM = load_lm(dev)
    LM.eval()
    for p in LM.parameters():
        p.requires_grad_(False)
    d_lm, n_feats = cfg["d"], cfg["n"] + 2
    init_name = args.init_from.format(seed=args.seed)
    init_sd = torch.load(os.path.join(OUT_W, init_name + ".pt"), map_location="cpu", weights_only=False)["bridge"] \
        if init_name else None
    core_path = args.core_v2.format(seed=args.seed)
    core_sd = torch.load(core_path, map_location="cpu", weights_only=False)["state_dict"] if core_path else None
    P, BEb, BEr = build_variants(d_lm, n_feats, args.d_a, args.n_a, args.seed, core_sd, init_sd, args.codec)
    P, BEb, BEr = P.to(dev), BEb.to(dev), BEr.to(dev)
    new_p = list(P.reader.parameters())
    base_p = [p for n_, p in P.named_parameters() if not n_.startswith("reader.")]
    groups = {"parser": [{"params": base_p, "lr": args.lr_base}, {"params": new_p, "lr": args.lr_new}],
              "be_bridge": [{"params": [p for p in BEb.parameters() if p.requires_grad], "lr": args.lr_new}],
              "be_randproc": [{"params": [p for p in BEr.parameters() if p.requires_grad], "lr": args.lr_new}]}
    opts = {k: torch.optim.AdamW(v, weight_decay=0.01) for k, v in groups.items()}
    base_lr = {k: [g["lr"] for g in o.param_groups] for k, o in opts.items()}
    n_par = {k: sum(p.numel() for g in v for p in g["params"]) for k, v in groups.items()}
    print(f"=== V5.2a+ FAZ A' seed={args.seed} steps={args.steps} init={init_name} core={core_path} codec={args.codec} "
          f"| LM DONMUŞ (sha ok) | eğitilen {n_par} ===", flush=True)
    variants = {"bridge": (P, BEb), "randproc": (P, BEr)}
    eg_arr = np.memmap(os.path.join(VERI_DIR, "temiz_tr_egitim.u16"), dtype=np.uint16, mode="r")
    rng_neg = random.Random(D.SEED_TRAIN + 77 + 9_973 * args.seed + 31)
    t0 = time.time()
    hist = []
    for st in range(1, args.steps + 1):
        for k, o in opts.items():
            for g, b0 in zip(o.param_groups, base_lr[k]):
                g["lr"] = lr_at(st, args.steps, b0)
        # aynı eğitim akışı uzayı (SEED_TRAIN), ama V5.2a'nın 2500 adımından sonraki adımlar: st + 10_000
        fmt, samps, _lit = D.train_programs(args.seed, 10_000 + st, args.batch_size, args.lit_frac)
        bc = D.pack52([D.render52(s, fmt, tk) for s in samps])
        rows = answer_rows(bc["y"])
        b = D.to_dev(bc, dev)
        rows_d = rows.to(dev)
        y_rows = b["y"].reshape(-1).index_select(0, rows_d)
        negs = D.turkish_seqs(rng_neg, eg_arr, args.n_tr_neg, 256) + D.nl_qa_seqs(rng_neg, tk.tok, args.n_nl_neg)
        nb = D.to_dev(D.pack_negatives(negs, lm_targets=False), dev)
        with torch.no_grad(), torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
            z, feats = lm_features(LM, b["ids"])
            _zn, feats_n = lm_features(LM, nb["ids"])
        for o in opts.values():
            o.zero_grad(set_to_none=True)
        logs = {}
        with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
            a, lg = P(feats, b["valid"])
            an, lgn = P(feats_n, nb["valid"])
            l_parse = parse_loss52p(lg, b, args.ev_w, args.digit_w) + args.neg_w * parse_loss52p(lgn, nb, args.ev_w, args.digit_w)
            loss = l_parse
            logs["parse"] = float(l_parse.detach())
            for k, BE in (("bridge", BEb), ("randproc", BEr)):
                inj, aux = BE(a, lg, b["valid"], train_ev=b["train_ev"])
                l_ans = F.cross_entropy(answer_logits(LM, z, inj, rows_d).float(), y_rows)
                l_g = gate_loss(aux["gate_logit"], b["gate_t"]) + gate_loss(BE.gate(an.detach().float()).squeeze(-1), nb["gate_t"])
                loss = loss + l_ans + l_g
                logs[f"ans_{k}"] = float(l_ans.detach())
                logs[f"gate_{k}"] = float(l_g.detach())
        if torch.isfinite(loss):
            loss.backward()
            for k, gs in groups.items():
                nn.utils.clip_grad_norm_([p for g in gs for p in g["params"]], 1.0)
            for o in opts.values():
                o.step()
        else:
            print(f"  [UYARI] st={st} sonlu olmayan kayıp", flush=True)
        if st % args.log_every == 0 or st == 1:
            ev = {}
            if st % args.log_every == 0:
                ev = eval_variants(LM, variants, tk, dev, "val", ["iid", "len32", "num_arith", "num_held"], args.n_val_log)
            sn = round(time.time() - t0, 1)
            print(f"  st={st:5d}/{args.steps} ({sn:7.1f}s) " + " ".join(f"{k}={v:.3f}" for k, v in logs.items()), flush=True)
            for k, v in ev.items():
                print(f"      VAL {k:9s} {v}", flush=True)
            if ev:
                hist.append({"step": st, "sn": sn, "losses": logs, "val": ev})
    el = round(time.time() - t0, 1)
    os.makedirs(RES_DIR, exist_ok=True)
    names = {}
    for k, (p, be) in variants.items():
        sd = {**{"parser." + kk: vv.detach().cpu() for kk, vv in p.state_dict().items()},
              **{"backend." + kk: vv.detach().cpu() for kk, vv in be.state_dict().items()}}
        name = f"v52p_A_{k}{args.tag}_s{args.seed}"
        torch.save({"bridge": sd, "kind": k, "seed": args.seed, "args": vars(args), "init_from": init_name,
                    "core_v2": core_path, "lm_sha256": sha}, os.path.join(OUT_W, name + ".pt"))
        names[k] = name
    json.dump({"phase": "A+", "seed": args.seed, "args": vars(args), "params_trainable": n_par, "elapsed_s": el,
               "history": hist, "ckpts": names, "lm_sha256": sha},
              open(os.path.join(RES_DIR, f"v52p_A_train{args.tag}_s{args.seed}.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    print(f">>> FAZ A' bitti ({el}s): {names}", flush=True)


if __name__ == "__main__":
    main()
