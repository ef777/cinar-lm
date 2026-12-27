r"""ÇINAR V5.2b eğitimi (ön kayıt research/v5_2/v52b/DESIGN.md). LM 161M DONMUŞ (sha kontrol); parse-only; çekirdek no_grad.

Varyantlar (aynı batch'ler, aynı LM özellikleri):
  bridge   — ParserB + BackEndB (VE-monoidi çekirdek, doğrulamayla seçilmiş ağırlık)
  randproc — AYNI ParserB + rastgele donmuş çekirdek
  noproc   — ayrı ParserB (aynı başlangıç) + çekirdeksiz BackEndB; cevap kaybı parser'a akar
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
from research.v5_2.train_v52a import (VERI_DIR, answer_logits, answer_rows, gate_loss, gen_correct,  # noqa: E402
                                      load_lm, lr_at, sha256_file)
from research.v5_2.v52b import v52b_data as BD  # noqa: E402
from research.v5_2.v52b.v52b_model import BackEndB, ParserB, parse_loss52b  # noqa: E402

RES_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "v5_2", "v52b")
CORE_DEFAULT = r"E:\cinar_cikti\v5_2\core_v2_p2h4_s0.pt"
CORE_FLAGS = {"product_exec": True, "local_frames": True}


def build(d_lm, n_feats, d_a, n_a, seed, core_sd, init_sd):
    def parser():
        p = ParserB(d_lm=d_lm, n_feats=n_feats, d=d_a, n=n_a)
        if init_sd is not None:
            miss, unexp = p.load_state_dict({k[len("parser."):]: v for k, v in init_sd.items() if k.startswith("parser.")},
                                            strict=False)
            assert all(m.startswith(("scan.", "e_proj.")) for m in miss) and not unexp, (miss, unexp)
        return p
    torch.manual_seed(5_000 + seed)
    P, Pn = parser(), parser()
    BEb = BackEndB("bridge", d=d_a, d_lm=d_lm, core_sd=core_sd, core_flags=CORE_FLAGS)
    BEr = BackEndB("randproc", d=d_a, d_lm=d_lm, core_seed=seed, core_flags=CORE_FLAGS)
    BEn = BackEndB("noproc", d=d_a, d_lm=d_lm)
    if init_sd is not None:
        keep = {k[len("backend."):]: v for k, v in init_sd.items() if k.startswith("backend.") and not k.startswith("backend.core.")}
        for be in (BEb, BEr, BEn):
            miss, unexp = be.load_state_dict(keep, strict=False)
            assert not unexp, unexp
    return P, Pn, BEb, BEr, BEn


@torch.no_grad()
def eval52b(LM, variants, tk, dev, split, regimes, n, oracle_for=(), fmts=D.FMTS):
    """variants: ad -> (ParserB, BackEndB). Döner: ad -> {fmt_reg: gen, reg_fmt_reg: reg, seg_fmt_reg, cnt_fmt_reg}."""
    for p, be in variants.values():
        p.eval(); be.eval()
    res = {k: {} for k in variants}
    for k in oracle_for:
        res[k + "@oracle"] = {}
    for fmt in fmts:
        for reg in regimes:
            samples = BD.eval_set52b(split, reg, fmt, n, tk)
            lens = [len(BD.render52b(s, fmt, tk)[0].ids) for s in samples]
            order = sorted(range(n), key=lambda i: lens[i])
            cnt = {k: [0, 0, 0, 0] for k in res}
            off = 0
            while off < n:
                L = lens[order[off]]
                bs = 48 if L <= 300 else (16 if L <= 700 else 6)
                idx = order[off:off + bs]
                off += bs
                items = [BD.render52b(samples[i], fmt, tk) for i in idx]
                bc = BD.pack52b(items)
                rows = answer_rows(bc["y"])
                b = D.to_dev(bc, dev)
                B = b["ids"].shape[0]
                rows_d = rows.to(dev)
                y_rows = b["y"].reshape(-1).index_select(0, rows_d)
                row_sample = rows_d // b["ids"].shape[1]
                with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "xpu")):
                    z, feats = lm_features(LM, b["ids"])
                    for name, (p, be) in variants.items():
                        a, lg = p(feats, b["valid"])
                        modes = [(name, None, None)]
                        if name in oracle_for:
                            modes.append((name + "@oracle", oracle_packets52(b), b["cnt"]))
                        for key, oP, oc in modes:
                            inj, aux = be(a, lg, b["valid"], oracle_P=oP, cnt=oc)
                            ok = gen_correct(answer_logits(LM, z, inj, rows_d), y_rows, row_sample, B)
                            cnt[key][0] += int(ok.sum())
                            if "p_val" in aux:
                                pv = aux["p_val"].gather(1, b["cevap"].view(B, 1, 1).expand(B, 1, MODULUS)).squeeze(1)
                                cnt[key][1] += int((pv.argmax(-1) == b["target"]).sum())
                            if oP is None:
                                v = b["valid"] > 0
                                lab_ev = b["train_ev"]
                                pred_ev = (lg["op"].argmax(-1) != 0) & v
                                pc = lg["cnt"].argmax(-1)
                                for i in range(B):
                                    ok_ev = bool(((pred_ev[i] == lab_ev[i]) | ~v[i]).all())
                                    ok_c = bool(((pc[i] == b["cnt"][i].clamp_min(0)) | ~v[i]).all())
                                    cnt[key][2] += int(ok_ev and ok_c)
                                    cnt[key][3] += int(ok_c)
                if dev.type == "xpu":
                    torch.xpu.empty_cache()      # 15:05: artan uzunluklu batch'lerde parçalanma → commit baskısı
            for key in res:
                res[key][f"{fmt}_{reg}"] = round(100.0 * cnt[key][0] / n, 2)
                base = key.split("@")[0]
                if variants[base][1].core is not None:
                    res[key][f"reg_{fmt}_{reg}"] = round(100.0 * cnt[key][1] / n, 2)
                if "@" not in key:
                    res[key][f"seg_{fmt}_{reg}"] = round(100.0 * cnt[key][2] / n, 2)
                    res[key][f"cnt_{fmt}_{reg}"] = round(100.0 * cnt[key][3] / n, 2)
    for p, be in variants.values():
        p.train(); be.train()
    return res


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
    ap.add_argument("--aux_w", type=float, default=1.0)
    ap.add_argument("--cnt_gate_w", type=float, default=0.0, help="iterasyon 2: sayım kapısı ara gözetimi (g → [cnt>0]); 0 = V5.2b")
    ap.add_argument("--lit_frac", type=float, default=0.25)
    ap.add_argument("--nest_frac", type=float, default=0.35)
    ap.add_argument("--n_tr_neg", type=int, default=8)
    ap.add_argument("--n_nl_neg", type=int, default=8)
    ap.add_argument("--n_val_log", type=int, default=48)
    ap.add_argument("--log_every", type=int, default=300)
    ap.add_argument("--init_from", default="v52p_A_bridge_s{seed}")
    ap.add_argument("--core", default=CORE_DEFAULT)
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="xpu")
    # 2026-12-27 düzeltmesi: eğitim-içi doğrulama (eval52b) XPU'da 3 tohumda da st=300'de segfault (rc=139) verdi ve
    # ağırlık kaydedilmeden süreç öldü. Varsayılan artık: eğitim-içi doğrulama KAPALI; her log adımında ara checkpoint
    # (v52b_{k}{tag}_st{st}_s{seed}) + devam durumu kaydedilir; doğrulama eğrisi ayrı süreçte eval_v52b.py --split val ile.
    # Doğrulama seçim için kullanılmıyordu (yalnız izleme); eğitim verisi/adımlar/hiperparametreler aynı.
    ap.add_argument("--val_inproc", type=int, default=0, help="1: eski davranış (eğitim-içi doğrulama)")
    ap.add_argument("--resume", type=int, default=0, help="1: varsa devam durumundan sürdür")
    args = ap.parse_args()
    dev = torch.device(args.device)
    bf16 = dev.type == "xpu"
    tk = DigitTokenizer()
    sha = sha256_file(LM_CKPT)
    assert sha == LM_SHA256, sha
    cfg, LM = load_lm(dev, T_max=2048)
    LM.eval()
    for p in LM.parameters():
        p.requires_grad_(False)
    d_lm, n_feats = cfg["d"], cfg["n"] + 2
    init_name = args.init_from.format(seed=args.seed)
    init_sd = torch.load(os.path.join(OUT_W, init_name + ".pt"), map_location="cpu", weights_only=False)["bridge"] if init_name else None
    core_sd = torch.load(args.core, map_location="cpu", weights_only=False)["state_dict"]
    P, Pn, BEb, BEr, BEn = [m.to(dev) for m in build(d_lm, n_feats, args.d_a, args.n_a, args.seed, core_sd, init_sd)]

    def split_params(p):
        new = [q for n_, q in p.named_parameters() if n_.startswith(("scan.", "e_proj."))]
        base = [q for n_, q in p.named_parameters() if not n_.startswith(("scan.", "e_proj."))]
        return [{"params": base, "lr": args.lr_base}, {"params": new, "lr": args.lr_new}]
    groups = {"parser": split_params(P), "parser_n": split_params(Pn),
              "be_bridge": [{"params": [q for q in BEb.parameters() if q.requires_grad], "lr": args.lr_new}],
              "be_randproc": [{"params": [q for q in BEr.parameters() if q.requires_grad], "lr": args.lr_new}],
              "be_noproc": [{"params": [q for q in BEn.parameters() if q.requires_grad], "lr": args.lr_new}]}
    opts = {k: torch.optim.AdamW(v, weight_decay=0.01) for k, v in groups.items()}
    base_lr = {k: [g["lr"] for g in o.param_groups] for k, o in opts.items()}
    n_par = {k: sum(q.numel() for g in v for q in g["params"]) for k, v in groups.items()}
    print(f"=== V5.2b seed={args.seed} steps={args.steps} init={init_name} core={args.core} | LM DONMUŞ (sha ok) | {n_par} ===", flush=True)
    variants = {"bridge": (P, BEb), "randproc": (P, BEr), "noproc": (Pn, BEn)}
    eg_arr = np.memmap(os.path.join(VERI_DIR, "temiz_tr_egitim.u16"), dtype=np.uint16, mode="r")
    rng_neg = random.Random(D.SEED_TRAIN + 177 + 9_973 * args.seed)
    modules = {"P": P, "Pn": Pn, "BEb": BEb, "BEr": BEr, "BEn": BEn}
    resume_path = os.path.join(OUT_W, f"v52b_resume{args.tag}_s{args.seed}.pt")

    def save_variants(suffix):
        out = {}
        for k, (p, be) in variants.items():
            sd = {**{"parser." + kk: vv.detach().cpu() for kk, vv in p.state_dict().items()},
                  **{"backend." + kk: vv.detach().cpu() for kk, vv in be.state_dict().items()}}
            name = f"v52b_{k}{args.tag}{suffix}_s{args.seed}"
            torch.save({"bridge": sd, "kind": k, "seed": args.seed, "args": vars(args), "init_from": init_name, "core": args.core,
                        "core_flags": CORE_FLAGS, "lm_sha256": sha}, os.path.join(OUT_W, name + ".pt"))
            out[k] = name
        return out

    def save_resume(st_done, hist, t_used):
        st_ = {"st": st_done, "hist": hist, "t_used": t_used, "rng_neg": rng_neg.getstate(),
               "torch_rng": torch.get_rng_state(),
               "xpu_rng": torch.xpu.get_rng_state() if dev.type == "xpu" else None,
               "modules": {k: {kk: vv.detach().cpu() for kk, vv in m.state_dict().items()} for k, m in modules.items()},
               "opts": {k: o.state_dict() for k, o in opts.items()}}
        torch.save(st_, resume_path + ".tmp")
        os.replace(resume_path + ".tmp", resume_path)

    st0, hist, t_prev = 0, [], 0.0
    if args.resume and os.path.exists(resume_path):
        R = torch.load(resume_path, map_location="cpu", weights_only=False)
        for k, m in modules.items():
            m.load_state_dict(R["modules"][k], strict=True)
        for k, o in opts.items():
            o.load_state_dict(R["opts"][k])
        rng_neg.setstate(R["rng_neg"])
        torch.set_rng_state(R["torch_rng"])
        if R["xpu_rng"] is not None and dev.type == "xpu":
            torch.xpu.set_rng_state(R["xpu_rng"])
        st0, hist, t_prev = R["st"], R["hist"], R["t_used"]
        hist.append({"resumed_at": st0})
        print(f"=== DEVAM: st={st0} durumundan (önceki süre {t_prev:.0f}s) ===", flush=True)
    t0 = time.time() - t_prev
    for st in range(st0 + 1, args.steps + 1):
        for k, o in opts.items():
            for g, b0 in zip(o.param_groups, base_lr[k]):
                g["lr"] = lr_at(st, args.steps, b0)
        fmt, samps = BD.train_programs52b(args.seed, st, args.batch_size, tk, args.lit_frac, args.nest_frac)
        bc = BD.pack52b([BD.render52b(s, fmt, tk) for s in samps])
        rows = answer_rows(bc["y"])
        b = D.to_dev(bc, dev)
        rows_d = rows.to(dev)
        y_rows = b["y"].reshape(-1).index_select(0, rows_d)
        negs = D.turkish_seqs(rng_neg, eg_arr, args.n_tr_neg, 256) + D.nl_qa_seqs(rng_neg, tk.tok, args.n_nl_neg)
        nb = D.to_dev(BD.pack_negatives_b(negs), dev)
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
                lp = (parse_loss52b(lg, b, args.ev_w, args.digit_w, args.aux_w, args.cnt_gate_w)
                      + parse_loss52b(lgn, nb, args.ev_w, args.digit_w, 0.0, args.cnt_gate_w))
                loss = loss + lp
                logs[pname] = float(lp.detach())
                pairs = (("bridge", BEb), ("randproc", BEr)) if pname == "parse" else (("noproc", BEn),)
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
            if st % args.log_every == 0 and args.val_inproc:
                ev = eval52b(LM, variants, tk, dev, "val", ["iid", "num_held", "deep", "cascade"], args.n_val_log)
            sn = round(time.time() - t0, 1)
            print(f"  st={st:5d}/{args.steps} ({sn:7.1f}s) " + " ".join(f"{k}={v:.3f}" for k, v in logs.items()), flush=True)
            for k, v in ev.items():
                print(f"      VAL {k:9s} {v}", flush=True)
            if st % args.log_every == 0:
                hist.append({"step": st, "sn": sn, "losses": logs, **({"val": ev} if ev else {})})
                if st < args.steps:
                    ck = save_variants(f"_st{st}")
                    save_resume(st, hist, time.time() - t0)
                    print(f"      ara checkpoint: {ck['bridge']} (+randproc/noproc) ve devam durumu kaydedildi", flush=True)
    el = round(time.time() - t0, 1)
    os.makedirs(RES_DIR, exist_ok=True)
    names = save_variants("")
    json.dump({"phase": "V5.2b", "seed": args.seed, "args": vars(args), "params_trainable": n_par, "elapsed_s": el,
               "history": hist, "ckpts": names, "lm_sha256": sha,
               "val_note": None if args.val_inproc else
               "eğitim-içi doğrulama kapalı (XPU segfault); eğri ayrı süreçte: v52b{tag}_st{st}_s{seed}_val.json"},
              open(os.path.join(RES_DIR, f"v52b_train{args.tag}_s{args.seed}.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    if os.path.exists(resume_path):
        os.remove(resume_path)
    print(f">>> V5.2b bitti ({el}s): {names}", flush=True)


if __name__ == "__main__":
    main()
