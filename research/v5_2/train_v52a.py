r"""ÇINAR V5.2a eğitimi (Intel Arc A770 XPU).

Faz A (--phase A): 161M LM DONMUŞ. Tek LM ileri geçişi üç varyanta paylaştırılır (aynı batch'ler = eşit bütçe):
  * bridge   : Parser_P (yalnız parse kaybı) + eğitilmiş V5-A çekirdeği + okuma/kapı (yalnız cevap+kapı kaybı, girdisi detach)
  * randproc : AYNI Parser_P + rastgele başlatılmış donmuş çekirdek + kendi okuma/kapısı
  * noproc   : ayrı Parser_N (parse yardımcı kaybı + cevap kaybı) + okuma/kapı, çekirdek yok
Faz B (--phase B): Faz A köprü ağırlıklarından başla, LM'yi düşük LR ile aç (kontrollü ortak eğitim) + Türkçe tekrar
  (--replay 1: Türkçe LM CE; --replay 0: yalnız negatif, LM kaybı yok — unutma kontrolü).
Tüm ara değerlendirmeler DOĞRULAMA kümelerindedir (test kümeleri yalnız eval_v52a.py'de, eğitim bittikten sonra).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [REPO_DIR, r"E:\code\turkce_llm\tok"]

from ekintok import Tokenizer  # noqa: E402
from research.v5.v5g_bridge.bridge import MODULUS, NOP, NUM_BITS, NUM_OPS, R_MAX, TOK_YOL, DigitTokenizer  # noqa: E402
from research.v5_2 import v52_data as D  # noqa: E402
from research.v5_2.v52_model import (  # noqa: E402
    LM_CKPT, LM_SHA256, OUT_W, BackEnd, CinarV52LM, Parser, build_v52, lm_features, load_lm_cfg_and_weights,
)
from research.v5_2.v52_model import RES_ROOT as _V52_RES_ROOT  # noqa: E402

VERI_DIR = r"E:\cinar_veri"
RES_DIR = os.path.join(_V52_RES_ROOT, "v52a")


def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def ce_safe(logits: torch.Tensor, y: torch.Tensor, weight=None) -> torch.Tensor:
    n = logits.shape[-1]
    lf, yf = logits.reshape(-1, n).float(), y.reshape(-1)
    m = (yf != -100).float()
    if m.sum() == 0:
        return lf.sum() * 0.0
    yc = yf.clamp_min(0)
    l = F.cross_entropy(lf, yc, reduction="none")
    if weight is not None:
        w = weight.index_select(0, yc) * m      # XPU: gelişmiş indeksleme yerine index_select
        return (l * w).sum() / w.sum().clamp_min(1e-6)
    return (l * m).sum() / m.sum()


def parse_loss52(lg: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor], ev_w: float = 10.0) -> torch.Tensor:
    w_op = torch.full((NUM_OPS,), float(ev_w), device=lg["op"].device)
    w_op[NOP] = 1.0
    return (ce_safe(lg["op"], b["op"], weight=w_op) + ce_safe(lg["dst"], b["dst"]) + ce_safe(lg["src1"], b["src1"])
            + ce_safe(lg["src2"], b["src2"]) + ce_safe(lg["imm"], b["imm_bits"]) + ce_safe(lg["q"], b["q_pos"]))


def gate_loss(g_logit: torch.Tensor, gate_t: torch.Tensor) -> torch.Tensor:
    pos = (gate_t == 1).float()
    neg = (gate_t == 0).float()
    bce = F.binary_cross_entropy_with_logits(g_logit.float(), gate_t.clamp_min(0), reduction="none")
    return (bce * pos).sum() / pos.sum().clamp_min(1.0) + (bce * neg).sum() / neg.sum().clamp_min(1.0)


def answer_rows(y_cpu: torch.Tensor) -> torch.Tensor:
    """Cevap token'ı tahmin edilen düzleştirilmiş konumlar (CPU'da; XPU'da boolean indeksleme yok)."""
    return torch.nonzero(y_cpu.reshape(-1) != -100, as_tuple=False).flatten()


def answer_logits(LM, z: torch.Tensor, inj: torch.Tensor, rows_dev: torch.Tensor) -> torch.Tensor:
    h = (z.float() + inj.float()).reshape(-1, z.shape[-1]).index_select(0, rows_dev)
    return LM.cik(LM.s(h))


def gen_correct(lg_rows: torch.Tensor, y_rows: torch.Tensor, row_sample: torch.Tensor, B: int) -> torch.Tensor:
    """Öğretmen zorlamalı tam eşleşme == açgözlü üretim tam eşleşmesi (cevap + [SON]). (B,) bool."""
    ok_tok = (lg_rows.argmax(-1) == y_rows).cpu()
    bad = torch.zeros(B, dtype=torch.long)
    for r, o in zip(row_sample.cpu().tolist(), ok_tok.tolist()):
        bad[r] += int(not o)
    return bad == 0


# ---------------------------------------------------------------------------
# Doğrulama (yalnız VAL kümeleri) — paylaşılan LM özellikleriyle çok varyant
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_variants(LM, variants: Dict[str, tuple], tk, dev, split: str, regimes: List[str], n: int,
                  oracle_for: tuple = ()) -> Dict[str, Dict[str, float]]:
    """variants: ad -> (Parser, BackEnd). Döner: ad -> {fmt_reg: gen%, reg_fmt_reg, seg_fmt_reg}."""
    from research.v5_2.v52_model import oracle_packets52
    for p, be in variants.values():
        p.eval(); be.eval()
    res: Dict[str, Dict[str, float]] = {k: {} for k in variants}
    for k in oracle_for:
        res[k + "@oracle"] = {}
    for fmt in D.FMTS:
        for reg in regimes:
            L = D.REGIMES52[reg][0]
            bs = 64 if L <= 32 else (24 if L <= 64 else 8)
            samples = D.eval_set(split, reg, fmt, n)
            cnt = {k: [0, 0, 0] for k in res}
            for off in range(0, n, bs):
                items = [D.render52(s, fmt, tk) for s in samples[off:off + bs]]
                bc = D.pack52(items)
                rows = answer_rows(bc["y"])
                b = D.to_dev(bc, dev)
                B = b["ids"].shape[0]
                rows_d = rows.to(dev)
                y_rows = b["y"].reshape(-1).index_select(0, rows_d)
                row_sample = rows_d // b["ids"].shape[1]
                with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "xpu")):
                    z, feats = lm_features(LM, b["ids"])
                    for name, (p, be) in variants.items():
                        a, lg = p(feats, b["valid"], ids=b["ids"]) if hasattr(p, "symtab") else p(feats, b["valid"])
                        modes = [(name, None)] + ([(name + "@oracle", oracle_packets52(b))] if name in oracle_for else [])
                        for key, oP in modes:
                            inj, aux = be(a, lg, b["valid"], oracle_P=oP)
                            ok = gen_correct(answer_logits(LM, z, inj, rows_d), y_rows, row_sample, B)
                            cnt[key][0] += int(ok.sum())
                            if "p_val" in aux:
                                pv = aux["p_val"].gather(1, b["cevap"].view(B, 1, 1).expand(B, 1, MODULUS)).squeeze(1)
                                cnt[key][1] += int((pv.argmax(-1) == b["target"]).sum())
                                if oP is None:
                                    lab = b["train_ev"].cpu()
                                    for i, r in enumerate(aux["ev_rows"]):
                                        cnt[key][2] += int(r == torch.nonzero(lab[i], as_tuple=False).flatten().tolist())
            for key in res:
                res[key][f"{fmt}_{reg}"] = round(100.0 * cnt[key][0] / n, 2)
                if variants.get(key.split("@")[0], (None, None))[1] is not None and variants[key.split("@")[0]][1].core is not None:
                    res[key][f"reg_{fmt}_{reg}"] = round(100.0 * cnt[key][1] / n, 2)
                    if "@" not in key:
                        res[key][f"seg_{fmt}_{reg}"] = round(100.0 * cnt[key][2] / n, 2)
    for p, be in variants.values():
        p.train(); be.train()
    return res


def lr_at(st: int, steps: int, base: float, warm: int = 100) -> float:
    return base * min(1.0, st / warm) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * st / steps)))


def load_lm(dev, T_max: int = 2048):
    from research.v5.v5f_lm.cinar_v5_lm import CinarV5LM
    cfg, sd = load_lm_cfg_and_weights()
    c = dict(cfg)
    c["T_max"] = T_max
    LM = CinarV5LM(**c)
    LM.load_state_dict(sd, strict=True)
    return cfg, LM.to(dev)


# ---------------------------------------------------------------------------
# Faz A
# ---------------------------------------------------------------------------

def phase_a(args) -> Dict:
    dev = torch.device(args.device)
    bf16 = dev.type == "xpu"
    tk = DigitTokenizer()
    tok = tk.tok
    sha = sha256_file(LM_CKPT)
    assert sha == LM_SHA256, f"LM ağırlığı değişmiş! {sha}"
    cfg, LM = load_lm(dev)
    LM.eval()
    for p in LM.parameters():
        p.requires_grad_(False)
    eg_arr = np.memmap(os.path.join(VERI_DIR, "temiz_tr_egitim.u16"), dtype=np.uint16, mode="r")
    d_lm, n_feats = cfg["d"], cfg["n"] + 2

    def mk_parser(s):
        torch.manual_seed(s)
        return Parser(d_lm=d_lm, n_feats=n_feats, d=args.d_a, n=args.n_a).to(dev)

    P_shared = mk_parser(1_000 + args.seed)
    P_noproc = mk_parser(1_000 + args.seed)          # aynı başlangıç
    torch.manual_seed(2_000 + args.seed)
    BE = {"bridge": BackEnd("bridge", d=args.d_a, d_lm=d_lm).to(dev),
          "randproc": BackEnd("randproc", d=args.d_a, d_lm=d_lm, core_seed=args.seed).to(dev),
          "noproc": BackEnd("noproc", d=args.d_a, d_lm=d_lm).to(dev)}
    for k in ("randproc", "noproc"):
        BE[k].load_state_dict({kk: vv for kk, vv in BE["bridge"].state_dict().items() if not kk.startswith("core.")}, strict=False)
    groups = {"parser_shared": list(P_shared.parameters()),
              "be_bridge": [p for p in BE["bridge"].parameters() if p.requires_grad],
              "be_randproc": [p for p in BE["randproc"].parameters() if p.requires_grad],
              "noproc": list(P_noproc.parameters()) + [p for p in BE["noproc"].parameters() if p.requires_grad]}
    opts = {k: torch.optim.AdamW(v, lr=args.lr, weight_decay=0.01) for k, v in groups.items()}
    n_par = {k: sum(p.numel() for p in v) for k, v in groups.items()}
    print(f"=== V5.2a FAZ A seed={args.seed} steps={args.steps} B={args.batch_size} | LM 161M DONMUŞ (sha ok) | "
          f"eğitilen: {n_par} ===", flush=True)
    variants = {"bridge": (P_shared, BE["bridge"]), "randproc": (P_shared, BE["randproc"]), "noproc": (P_noproc, BE["noproc"])}

    rng_neg = random.Random(D.SEED_TRAIN + 77 + 9_973 * args.seed)
    t0 = time.time()
    hist = []
    for st in range(1, args.steps + 1):
        lr = lr_at(st, args.steps, args.lr)
        for o in opts.values():
            for g in o.param_groups:
                g["lr"] = lr
        fmt, samps, _lit = D.train_programs(args.seed, st, args.batch_size, args.lit_frac)
        bc = D.pack52([D.render52(s, fmt, tk) for s in samps])
        rows = answer_rows(bc["y"])
        b = D.to_dev(bc, dev)
        B, T = b["ids"].shape
        rows_d = rows.to(dev)
        y_rows = b["y"].reshape(-1).index_select(0, rows_d)
        negs = D.turkish_seqs(rng_neg, eg_arr, args.n_tr_neg, 256) + D.nl_qa_seqs(rng_neg, tok, args.n_nl_neg)
        nb = D.to_dev(D.pack_negatives(negs, lm_targets=False), dev)
        with torch.no_grad(), torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
            z, feats = lm_features(LM, b["ids"])
            _zn, feats_n = lm_features(LM, nb["ids"])
        logs = {}
        for o in opts.values():
            o.zero_grad(set_to_none=True)
        with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
            # paylaşılan parser: YALNIZ parse kaybı (pozitif + negatif)
            a, lg = P_shared(feats, b["valid"])
            an, lgn = P_shared(feats_n, nb["valid"])
            l_parse = parse_loss52(lg, b, args.ev_w) + args.neg_w * parse_loss52(lgn, nb, args.ev_w)
            loss = l_parse
            logs["parse"] = float(l_parse.detach())
            for k in ("bridge", "randproc"):
                inj, aux = BE[k](a, lg, b["valid"], train_ev=b["train_ev"])
                l_ans = F.cross_entropy(answer_logits(LM, z, inj, rows_d).float(), y_rows)
                l_g = gate_loss(aux["gate_logit"], b["gate_t"]) + gate_loss(BE[k].gate(an.detach().float()).squeeze(-1), nb["gate_t"])
                loss = loss + l_ans + l_g
                logs[f"ans_{k}"] = float(l_ans.detach())
                logs[f"gate_{k}"] = float(l_g.detach())
            # işlemcisiz kontrol: kendi parser'ı, parse yardımcı kaybı + cevap kaybı (V5-G body_aux reçetesi)
            aN, lgN = P_noproc(feats, b["valid"])
            anN, lgnN = P_noproc(feats_n, nb["valid"])
            injN, auxN = BE["noproc"](aN, lgN, b["valid"])
            l_ansN = F.cross_entropy(answer_logits(LM, z, injN, rows_d).float(), y_rows)
            l_pN = parse_loss52(lgN, b, args.ev_w) + args.neg_w * parse_loss52(lgnN, nb, args.ev_w)
            l_gN = gate_loss(auxN["gate_logit"], b["gate_t"]) + gate_loss(BE["noproc"].gate(anN.float()).squeeze(-1), nb["gate_t"])
            loss = loss + l_ansN + l_pN + l_gN
            logs["ans_noproc"] = float(l_ansN.detach())
        if torch.isfinite(loss):
            loss.backward()
            for k, ps in groups.items():   # varyant başına ayrı kırpma (bir varyantın gradyanı diğerini ezmesin)
                nn.utils.clip_grad_norm_(ps, 1.0)
            for o in opts.values():
                o.step()
        else:
            print(f"  [UYARI] st={st} sonlu olmayan kayıp, adım atlandı", flush=True)
        if st % args.log_every == 0 or st == 1:
            ev = {}
            if st % args.log_every == 0:
                ev = eval_variants(LM, variants, tk, dev, "val", ["iid", "len32", "struct", "num_arith"], args.n_val_log)
            sn = round(time.time() - t0, 1)
            print(f"  st={st:5d}/{args.steps} ({sn:7.1f}s) " + " ".join(f"{k}={v:.3f}" for k, v in logs.items()), flush=True)
            for k, v in ev.items():
                print(f"      VAL {k:9s} {v}", flush=True)
            if ev:
                hist.append({"step": st, "sn": sn, "losses": logs, "val": ev})

    el = round(time.time() - t0, 1)
    os.makedirs(OUT_W, exist_ok=True)
    os.makedirs(RES_DIR, exist_ok=True)
    names = {}
    for k, (p, be) in variants.items():
        sd = {**{"parser." + kk: vv.detach().cpu() for kk, vv in p.state_dict().items()},
              **{"backend." + kk: vv.detach().cpu() for kk, vv in be.state_dict().items()}}
        name = f"v52a_A_{k}{args.tag}_s{args.seed}"
        torch.save({"bridge": sd, "kind": k, "seed": args.seed, "args": vars(args), "lm_ckpt": LM_CKPT, "lm_sha256": sha},
                   os.path.join(OUT_W, name + ".pt"))
        names[k] = name
    rec = {"phase": "A", "seed": args.seed, "args": vars(args), "params_trainable": n_par, "elapsed_s": el,
           "history": hist, "ckpts": names, "lm_sha256": sha}
    with open(os.path.join(RES_DIR, f"v52a_A_train{args.tag}_s{args.seed}.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2, ensure_ascii=False)
    print(f">>> FAZ A bitti ({el}s): {names}", flush=True)
    return rec


# ---------------------------------------------------------------------------
# Faz B: kontrollü ortak eğitim + Türkçe tekrar
# ---------------------------------------------------------------------------

@torch.no_grad()
def bpb_slice(M, arr, pb, dev, offset: int, n_batch: int, B: int = 8, T: int = 256) -> float:
    was = M.training
    M.eval()
    nt, nb = 0.0, 0
    for i in range(n_batch):
        s0 = offset + i * B * T
        xs = [arr[s0 + j * T:s0 + (j + 1) * T + 1].astype(np.int64) for j in range(B)]
        xb = torch.tensor(np.stack(xs), dtype=torch.long, device=dev)
        with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "xpu")):
            lg = M(xb[:, :-1])
        nt += float(F.cross_entropy(lg.float().flatten(0, 1), xb[:, 1:].flatten(), reduction="sum"))
        nb += int(pb[np.clip(xb[:, 1:].cpu().numpy(), 0, len(pb) - 1)].sum())
    M.train(was)
    return round((nt / max(1, nb)) / math.log(2.0), 4)


MONITOR_OFFSET = 600_000   # Faz B izleme dilimi (test BPB dilimi 0..196.608 ile ÇAKIŞMAZ)


def phase_b(args) -> Dict:
    dev = torch.device(args.device)
    bf16 = dev.type == "xpu"
    tk = DigitTokenizer()
    tok = tk.tok
    assert sha256_file(LM_CKPT) == LM_SHA256
    ck = torch.load(args.init_from, map_location="cpu", weights_only=False)
    assert ck["kind"] == "bridge"
    torch.manual_seed(3_000 + args.seed)
    M = build_v52("bridge", device=dev, bridge_sd=ck["bridge"], d_a=args.d_a, n_a=args.n_a)
    M.train()
    eg_arr = np.memmap(os.path.join(VERI_DIR, "temiz_tr_egitim.u16"), dtype=np.uint16, mode="r")
    val_arr = np.memmap(os.path.join(VERI_DIR, "temiz_tr_val.u16"), dtype=np.uint16, mode="r")
    with np.load(r"E:\code\dusun\veri\dusun_veri.npz") as zz:
        pb = zz["bayt"].astype(np.int64)
    lm_p = [p for n, p in M.named_parameters() if not n.startswith(("parser.", "backend.")) and p.requires_grad]
    br_p = [p for n, p in M.named_parameters() if n.startswith(("parser.", "backend.")) and p.requires_grad]
    opt = torch.optim.AdamW([{"params": lm_p, "lr": args.lr_lm, "lr0": args.lr_lm},
                             {"params": br_p, "lr": args.lr_b, "lr0": args.lr_b}], betas=(0.9, 0.95), weight_decay=0.01)
    bpb_mon0 = bpb_slice(M, val_arr, pb, dev, MONITOR_OFFSET, args.mon_batches)
    print(f"=== V5.2a FAZ B seed={args.seed} replay={args.replay} steps={args.steps} lr_lm={args.lr_lm} | "
          f"init={os.path.basename(args.init_from)} | izleme BPB0={bpb_mon0} ===", flush=True)
    rng_neg = random.Random(D.SEED_TRAIN + 88 + 9_973 * args.seed)
    rng_k = random.Random(D.SEED_TRAIN + 99 + args.seed)
    t0 = time.time()
    hist = []
    for st in range(1, args.steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(st, args.steps, g["lr0"], warm=50)
        fmt, samps, _ = D.train_programs(10_000 + args.seed, st, args.batch_size, args.lit_frac)
        bc = D.pack52([D.render52(s, fmt, tk) for s in samps])
        rows = answer_rows(bc["y"])
        b = D.to_dev(bc, dev)
        rows_d = rows.to(dev)
        y_rows = b["y"].reshape(-1).index_select(0, rows_d)
        tr = D.to_dev(D.pack_negatives(D.turkish_seqs(rng_neg, eg_arr, args.n_tr_neg, 256), lm_targets=True), dev)
        nl = D.to_dev(D.pack_negatives(D.nl_qa_seqs(rng_neg, tok, args.n_nl_neg), lm_targets=False), dev)
        opt.zero_grad(set_to_none=True)
        logs = {}
        with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
            z, feats = lm_features(M, b["ids"])
            a, lg = M.parser(feats, b["valid"])
            inj, aux = M.backend(a, lg, b["valid"], train_ev=b["train_ev"])
            l_parse = parse_loss52(lg, b, args.ev_w)
            l_ans = F.cross_entropy(answer_logits(M, z, inj, rows_d).float(), y_rows)
            l_gate = gate_loss(aux["gate_logit"], b["gate_t"])
            loss = l_parse + l_ans + l_gate
            # Türkçe düzyazı: köprü AÇIK tam model; tekrar açıksa LM CE
            k_tr = rng_k.choice([1, 2, 3, 4])
            zt, ft = lm_features(M, tr["ids"], k_think=k_tr)
            at, lgt = M.parser(ft, tr["valid"])
            l_neg = args.neg_w * parse_loss52(lgt, tr, args.ev_w) + gate_loss(M.backend.gate(at.detach().float()).squeeze(-1), tr["gate_t"])
            if args.replay:
                injt, _ = M.backend(at, lgt, tr["valid"])
                lg_t = M.cik(M.s(zt + injt.to(zt.dtype)))
                l_lm = F.cross_entropy(lg_t.float().flatten(0, 1), tr["y"].flatten(), ignore_index=-100)
                loss = loss + args.lm_w * l_lm
                logs["lm"] = float(l_lm)
            zn, fn = lm_features(M, nl["ids"])
            an, lgn = M.parser(fn, nl["valid"])
            l_neg = l_neg + args.neg_w * parse_loss52(lgn, nl, args.ev_w) + gate_loss(M.backend.gate(an.detach().float()).squeeze(-1), nl["gate_t"])
            loss = loss + l_neg
            logs.update({"parse": float(l_parse), "ans": float(l_ans), "gate": float(l_gate), "neg": float(l_neg)})
        if torch.isfinite(loss):
            loss.backward()
            nn.utils.clip_grad_norm_(lm_p, 1.0)
            nn.utils.clip_grad_norm_(br_p, 1.0)
            opt.step()
        if st % args.log_every == 0 or st == 1:
            ev = {}
            if st % args.log_every == 0:
                bpb_m = bpb_slice(M, val_arr, pb, dev, MONITOR_OFFSET, args.mon_batches)
                M.eval()
                ev = eval_variants(M, {"bridge": (M.parser, M.backend)}, tk, dev, "val", ["iid", "len32", "num_arith"], args.n_val_log)
                ev["bpb_monitor"] = bpb_m
                M.train()
            sn = round(time.time() - t0, 1)
            print(f"  st={st:5d}/{args.steps} ({sn:7.1f}s) " + " ".join(f"{k}={v:.3f}" for k, v in logs.items()) + (f" | VAL {ev}" if ev else ""), flush=True)
            if ev:
                hist.append({"step": st, "sn": sn, "losses": logs, "val": ev})
                if args.abort_delta > 0 and st == 200 and ev["bpb_monitor"] > bpb_mon0 + args.abort_delta:
                    # DESIGN §6: önceden ilan edilmiş tek geri dönüş -> kuyruk lr_lm=3e-6 ile yeniden başlatır
                    rec = {"phase": "B", "seed": args.seed, "replay": args.replay, "args": vars(args), "aborted": True,
                           "bpb_monitor0": bpb_mon0, "history": hist}
                    os.makedirs(RES_DIR, exist_ok=True)
                    with open(os.path.join(RES_DIR, f"v52a_B_ABORTED_lr{args.lr_lm:g}_s{args.seed}_train.json"), "w", encoding="utf-8") as f:
                        json.dump(rec, f, indent=2, ensure_ascii=False)
                    print(f">>> FAZ B DURDURULDU: izleme BPB {ev['bpb_monitor']} > {bpb_mon0} + {args.abort_delta}", flush=True)
                    sys.exit(3)
    el = round(time.time() - t0, 1)
    os.makedirs(OUT_W, exist_ok=True)
    os.makedirs(RES_DIR, exist_ok=True)
    name = f"v52a_B_{'replay' if args.replay else 'noreplay'}{args.tag}_s{args.seed}"
    torch.save({"model": {k: v.detach().cpu() for k, v in M.state_dict().items()}, "kind": "bridge", "seed": args.seed,
                "args": vars(args), "lm_cfg": M.lm_cfg, "init_from": args.init_from}, os.path.join(OUT_W, name + ".pt"))
    rec = {"phase": "B", "seed": args.seed, "replay": args.replay, "args": vars(args), "elapsed_s": el,
           "bpb_monitor0": bpb_mon0, "history": hist, "ckpt": name}
    with open(os.path.join(RES_DIR, name + "_train.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2, ensure_ascii=False)
    print(f">>> FAZ B bitti ({el}s): {name}", flush=True)
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["A", "B"], default="A")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch_size", type=int, default=48)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d_a", type=int, default=256)
    ap.add_argument("--n_a", type=int, default=2)
    ap.add_argument("--ev_w", type=float, default=10.0)
    ap.add_argument("--lit_frac", type=float, default=0.25)
    ap.add_argument("--neg_w", type=float, default=1.0)
    ap.add_argument("--n_tr_neg", type=int, default=8)
    ap.add_argument("--n_nl_neg", type=int, default=8)
    ap.add_argument("--n_val_log", type=int, default=64)
    ap.add_argument("--log_every", type=int, default=250)
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="xpu")
    # Faz B
    ap.add_argument("--init_from", default="")
    ap.add_argument("--replay", type=int, default=1)
    ap.add_argument("--lr_lm", type=float, default=1e-5)
    ap.add_argument("--lr_b", type=float, default=2e-4)
    ap.add_argument("--lm_w", type=float, default=1.0)
    ap.add_argument("--mon_batches", type=int, default=8)
    ap.add_argument("--abort_delta", type=float, default=0.0)
    args = ap.parse_args()
    if args.phase == "A":
        phase_a(args)
    else:
        from research.v5_2.gpu_turn import wait_turn
        wait_turn("phaseB")
        phase_b(args)
