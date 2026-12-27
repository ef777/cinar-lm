r"""P3b eğitimi (ön kayıt research/v5_2/p3_program/DESIGN_P3b.md). LM 161M DONMUŞ; parse-only; çekirdek + W_pc donmuş.

Varyantlar (aynı batch, aynı LM özellikleri):
  bridge — ParserL + BackEndL (program belleği + PC; döngüler yürütülür)
  noprog — AYNI ParserL + BackEndB (token-senkron V5.2b; PC yok, gövde bir kez)
  noproc — ayrı ParserL + çekirdeksiz arka uç (cevap kaybı parser'a akar)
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

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")), r"E:\code\turkce_llm\tok"]
from research.v5.v5g_bridge.bridge import DigitTokenizer  # noqa: E402
from research.v5_2 import v52_data as D  # noqa: E402
from research.v5_2.v52_model import LM_CKPT, LM_SHA256, MODULUS, OUT_W, lm_features, oracle_packets52  # noqa: E402
from research.v5_2.train_v52a import (VERI_DIR, answer_logits, answer_rows, gate_loss, gen_correct, load_lm, lr_at,  # noqa: E402
                                      sha256_file)
from research.v5_2.p3_program import p3b_data as PB  # noqa: E402
from research.v5_2.p3_program.p3b_model import BackEndL, ParserL, parse_loss_p3b  # noqa: E402
from research.v5_2.v52b import v52b_data as BD  # noqa: E402
from research.v5_2.v52b.v52b_model import BackEndB  # noqa: E402

RES_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "v5_2", "p3_program", "p3b")
CORE = r"E:\cinar_cikti\v5_2\core_v2_p2h4_s0.pt"
FLAGS = {"product_exec": True, "local_frames": True}


def oracle_P(b):
    P = oracle_packets52(b)
    P["loop"] = F.one_hot(b["loop"].clamp_min(0), 2).float()
    return P


def build(d_lm, n_feats, d_a, n_a, seed, core_sd, w_pc, init_sd):
    def parser():
        p = ParserL(d_lm=d_lm, n_feats=n_feats, d=d_a, n=n_a)
        if init_sd is not None:
            mi, un = p.load_state_dict({k[len("parser."):]: v for k, v in init_sd.items() if k.startswith("parser.")}, strict=False)
            assert all(m.startswith("loop_head.") for m in mi) and not un, (mi, un)
        return p
    torch.manual_seed(7_000 + seed)
    P, Pn = parser(), parser()
    BEl = BackEndL("bridge", d=d_a, d_lm=d_lm, core_sd=core_sd, core_flags=FLAGS, w_pc=w_pc)
    BEb = BackEndB("bridge", d=d_a, d_lm=d_lm, core_sd=core_sd, core_flags=FLAGS)
    BEn = BackEndB("noproc", d=d_a, d_lm=d_lm)
    if init_sd is not None:
        keep = {k[len("backend."):]: v for k, v in init_sd.items() if k.startswith("backend.") and not k.startswith("backend.core.")}
        for be in (BEl, BEb, BEn):
            mi, un = be.load_state_dict(keep, strict=False)
            assert not un, un
    return P, Pn, BEl, BEb, BEn


@torch.no_grad()
def eval_p3b(LM, variants, tk, dev, split, regimes, n, oracle_for=(), fmts=D.FMTS):
    for p, be in variants.values():
        p.eval(); be.eval()
    res = {k: {} for k in variants}
    for k in oracle_for:
        res[k + "@oracle"] = {}
    for fmt in fmts:
        for reg in regimes:
            items = PB.eval_items(split, reg, fmt, n, tk)
            cnt = {k: [0, 0, 0, 0] for k in res}
            for off in range(0, n, 32):
                b = D.to_dev(PB.pack_p3b(items[off:off + 32]), dev)
                bc_y = b["y"].cpu()
                rows = answer_rows(bc_y).to(dev)
                B = b["ids"].shape[0]
                y_rows = b["y"].reshape(-1).index_select(0, rows)
                row_sample = rows // b["ids"].shape[1]
                with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "xpu")):
                    z, feats = lm_features(LM, b["ids"])
                    for name, (p, be) in variants.items():
                        a, lg = p(feats, b["valid"])
                        modes = [(name, None, None)] + ([(name + "@oracle", oracle_P(b), b["cnt"])] if name in oracle_for else [])
                        for key, oP, oc in modes:
                            inj, aux = be(a, lg, b["valid"], oracle_P=oP, cnt=oc)
                            ok = gen_correct(answer_logits(LM, z, inj, rows), y_rows, row_sample, B)
                            cnt[key][0] += int(ok.sum())
                            if "p_val" in aux:
                                pv = aux["p_val"].gather(1, b["cevap"].view(B, 1, 1).expand(B, 1, MODULUS)).squeeze(1)
                                cnt[key][1] += int((pv.argmax(-1) == b["target"]).sum())
                            st = aux.get("state")
                            if isinstance(st, dict) and "halted" in st:
                                cnt[key][3] += int((st["halted"] > 0.5).sum())
                            if oP is None:
                                v = b["valid"] > 0
                                pred_ev = (lg["op"].argmax(-1) != 0) & v
                                okc = ((lg["cnt"].argmax(-1) == b["cnt"].clamp_min(0)) | ~v).all(-1)
                                oke = ((pred_ev == b["train_ev"]) | ~v).all(-1)
                                lm = b["loop"] >= 0
                                okl = ((lg["loop"].argmax(-1) == b["loop"].clamp_min(0)) | ~lm).all(-1)
                                cnt[key][2] += int((okc & oke & okl).sum())
            for key in res:
                base = key.split("@")[0]
                res[key][f"{fmt}_{reg}"] = round(100.0 * cnt[key][0] / n, 2)
                if variants[base][1].core is not None:
                    res[key][f"reg_{fmt}_{reg}"] = round(100.0 * cnt[key][1] / n, 2)
                if isinstance(variants[base][1], BackEndL):
                    res[key][f"halt_{fmt}_{reg}"] = round(100.0 * cnt[key][3] / n, 2)
                if "@" not in key:
                    res[key][f"seg_{fmt}_{reg}"] = round(100.0 * cnt[key][2] / n, 2)
    for p, be in variants.values():
        p.train(); be.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr_new", type=float, default=1e-3)
    ap.add_argument("--lr_base", type=float, default=2e-4)
    ap.add_argument("--loop_frac", type=float, default=0.5)
    ap.add_argument("--n_tr_neg", type=int, default=8)
    ap.add_argument("--n_nl_neg", type=int, default=8)
    ap.add_argument("--log_every", type=int, default=200)
    ap.add_argument("--n_val_log", type=int, default=32)
    ap.add_argument("--init_from", default="v52b_bridge_s{seed}")
    ap.add_argument("--cnt_gate_w", type=float, default=0.0, help="Ek 2: V5.2b it2 sayım kapısı ara gözetimi (0 = ön kayıt)")
    ap.add_argument("--w_pc", required=True)
    ap.add_argument("--core", default=CORE)
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--eval_test", type=int, default=1)
    ap.add_argument("--eval_only", type=int, default=0, help="1: eğitim yok; kayıtlı ağırlıklardan eksik test parçalarını tamamla")
    ap.add_argument("--n_test", type=int, default=256)
    args = ap.parse_args()
    dev = torch.device(args.device)
    bf16 = dev.type == "xpu"
    tk = DigitTokenizer()
    sha = sha256_file(LM_CKPT)
    assert sha == LM_SHA256, sha
    cfg, LM = load_lm(dev, T_max=2048)
    LM.eval()
    for q in LM.parameters():
        q.requires_grad_(False)
    d_lm, n_feats = cfg["d"], cfg["n"] + 2
    init_name = args.init_from.format(seed=args.seed)
    ick = torch.load(os.path.join(OUT_W, init_name + ".pt"), map_location="cpu", weights_only=False)
    init_sd, ia = ick["bridge"], ick["args"]
    core_sd = torch.load(args.core, map_location="cpu", weights_only=False)["state_dict"]
    w_pc = torch.load(args.w_pc, map_location="cpu", weights_only=False)["W_pc"]
    P, Pn, BEl, BEb, BEn = [m.to(dev) for m in build(d_lm, n_feats, ia["d_a"], ia["n_a"], args.seed, core_sd, w_pc, init_sd)]

    def groups_parser(p):
        new = [q for n_, q in p.named_parameters() if n_.startswith("loop_head.")]
        base = [q for n_, q in p.named_parameters() if not n_.startswith("loop_head.")]
        return [{"params": base, "lr": args.lr_base}, {"params": new, "lr": args.lr_new}]
    groups = {"parser": groups_parser(P), "parser_n": groups_parser(Pn),
              "be_prog": [{"params": [q for q in BEl.parameters() if q.requires_grad], "lr": args.lr_new}],
              "be_noprog": [{"params": [q for q in BEb.parameters() if q.requires_grad], "lr": args.lr_new}],
              "be_noproc": [{"params": [q for q in BEn.parameters() if q.requires_grad], "lr": args.lr_new}]}
    opts = {k: torch.optim.AdamW(v, weight_decay=0.01) for k, v in groups.items()}
    base_lr = {k: [g["lr"] for g in o.param_groups] for k, o in opts.items()}
    n_par = {k: sum(q.numel() for g in v for q in g["params"]) for k, v in groups.items()}
    print(f"=== P3b seed={args.seed} steps={args.steps} init={init_name} w_pc={args.w_pc} | LM DONMUŞ (sha ok) | {n_par} ===", flush=True)
    variants = {"bridge": (P, BEl), "noprog": (P, BEb), "noproc": (Pn, BEn)}
    eg_arr = np.memmap(os.path.join(VERI_DIR, "temiz_tr_egitim.u16"), dtype=np.uint16, mode="r")
    rng_neg = random.Random(D.SEED_TRAIN + 377 + 9_973 * args.seed)
    t0 = time.time()
    hist = []
    for st in range(1, (0 if args.eval_only else args.steps) + 1):
        for k, o in opts.items():
            for g, b0 in zip(o.param_groups, base_lr[k]):
                g["lr"] = lr_at(st, args.steps, b0)
        fmt, items = PB.train_batch_p3b(args.seed, st, args.batch_size, tk, args.loop_frac)
        bc = PB.pack_p3b(items)
        rows = answer_rows(bc["y"])
        b = D.to_dev(bc, dev)
        rows_d = rows.to(dev)
        y_rows = b["y"].reshape(-1).index_select(0, rows_d)
        negs = D.turkish_seqs(rng_neg, eg_arr, args.n_tr_neg, 256) + D.nl_qa_seqs(rng_neg, tk.tok, args.n_nl_neg)
        nb = BD.pack_negatives_b(negs)
        nb["loop"] = torch.full_like(nb["op"], -100)
        nb = D.to_dev(nb, dev)
        with torch.no_grad(), torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
            z, feats = lm_features(LM, b["ids"])
            _zn, feats_n = lm_features(LM, nb["ids"])
        for o in opts.values():
            o.zero_grad(set_to_none=True)
        logs = {}
        with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
            loss = 0.0
            for pname, p in (("parse", P), ("parse_n", Pn)):
                a, lg = p(feats, b["valid"])
                an, lgn = p(feats_n, nb["valid"])
                lp = parse_loss_p3b(lg, b, cnt_gate_w=args.cnt_gate_w) + parse_loss_p3b(lgn, nb, aux_w=0.0, cnt_gate_w=args.cnt_gate_w)
                loss = loss + lp
                logs[pname] = float(lp.detach())
                pairs = (("bridge", BEl), ("noprog", BEb)) if pname == "parse" else (("noproc", BEn),)
                for k, BE in pairs:
                    inj, aux = BE(a, lg, b["valid"], train_ev=b["train_ev"], cnt=b["cnt"])
                    l_ans = F.cross_entropy(answer_logits(LM, z, inj, rows_d).float(), y_rows)
                    an_in = an.detach() if BE.core is not None else an
                    l_g = gate_loss(aux["gate_logit"], b["gate_t"]) + gate_loss(BE.gate(an_in.float()).squeeze(-1), nb["gate_t"])
                    loss = loss + l_ans + l_g
                    logs[f"ans_{k}"] = float(l_ans.detach())
        if torch.isfinite(loss):
            loss.backward()
            for k, gs in groups.items():
                nn.utils.clip_grad_norm_([q for g in gs for q in g["params"]], 1.0)
            for o in opts.values():
                o.step()
        else:
            print(f"  [UYARI] st={st} sonlu olmayan kayıp", flush=True)
        if st % args.log_every == 0 or st == 1:
            ev = {}
            if st % args.log_every == 0:
                ev = eval_p3b(LM, variants, tk, dev, "val", ["iid", "it32", "nested", "noloop"], args.n_val_log)
            sn = round(time.time() - t0, 1)
            print(f"  st={st:5d}/{args.steps} ({sn:7.1f}s) " + " ".join(f"{k}={v:.3f}" for k, v in logs.items()), flush=True)
            for k, v in ev.items():
                print(f"      VAL {k:9s} {v}", flush=True)
            if ev:
                hist.append({"step": st, "sn": sn, "losses": logs, "val": ev})
    el = round(time.time() - t0, 1)
    os.makedirs(RES_DIR, exist_ok=True)
    names = {k: f"p3b_{k}{args.tag}_s{args.seed}" for k in variants}
    res_path = os.path.join(RES_DIR, f"p3b_train{args.tag}_s{args.seed}.json")
    part_path = res_path.replace(".json", ".partial.json")
    if args.eval_only:
        for k, (p, be) in variants.items():
            sd = torch.load(os.path.join(OUT_W, names[k] + ".pt"), map_location="cpu", weights_only=False)["bridge"]
            if k != "noprog":          # noprog, bridge ile aynı ayrıştırıcıyı paylaşır
                p.load_state_dict({kk[len("parser."):]: vv for kk, vv in sd.items() if kk.startswith("parser.")}, strict=True)
            be.load_state_dict({kk[len("backend."):]: vv for kk, vv in sd.items() if kk.startswith("backend.")}, strict=True)
        out = json.load(open(part_path, encoding="utf-8")) if os.path.exists(part_path) else \
            {"phase": "P3b", "seed": args.seed, "args": vars(args), "params_trainable": n_par, "history": None, "ckpts": names,
             "lm_sha256": sha}
        out["eval_resumes"] = out.get("eval_resumes", 0) + 1
        print(f"=== yalniz-degerlendirme (devam #{out['eval_resumes']}) ===", flush=True)
    else:
        for k, (p, be) in variants.items():
            sd = {**{"parser." + kk: vv.detach().cpu() for kk, vv in p.state_dict().items()},
                  **{"backend." + kk: vv.detach().cpu() for kk, vv in be.state_dict().items()}}
            torch.save({"bridge": sd, "kind": k, "seed": args.seed, "args": vars(args), "init_from": init_name, "core": args.core,
                        "w_pc": args.w_pc, "lm_sha256": sha}, os.path.join(OUT_W, names[k] + ".pt"))
        out = {"phase": "P3b", "seed": args.seed, "args": vars(args), "params_trainable": n_par, "elapsed_s": el, "history": hist,
               "ckpts": names, "lm_sha256": sha}
    json.dump(out, open(part_path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    if args.eval_test:
        # Aşama aşama (biçim × rejim) test; her parçadan sonra kısmi JSON (XPU segfault'una karşı; --eval_only devam eder).
        t1 = time.time()
        out.setdefault("test", {})
        out.setdefault("test_parts_done", [])
        for fmt in D.FMTS:
            for reg in PB.REGIMES:
                pk = f"{fmt}_{reg}"
                if pk in out["test_parts_done"]:
                    continue
                r = eval_p3b(LM, variants, tk, dev, "test", [reg], args.n_test, oracle_for=("bridge",), fmts=(fmt,))
                for var, m in r.items():
                    out["test"].setdefault(var, {}).update(m)
                out["test_parts_done"].append(pk)
                print(f"TEST part {pk}: " + json.dumps({v: m.get(pk) for v, m in r.items()}), flush=True)
                json.dump(out, open(part_path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        out["test_elapsed_s"] = round(out.get("test_elapsed_s", 0.0) + time.time() - t1, 1)
        for k, v in out["test"].items():
            print(f"TEST {k:14s} {v}", flush=True)
    json.dump(out, open(res_path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f">>> P3b bitti ({el}s): {names}", flush=True)


if __name__ == "__main__":
    main()
