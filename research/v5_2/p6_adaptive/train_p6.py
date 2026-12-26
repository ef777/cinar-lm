r"""P6: tam en kısa yol mesafesi — uyarlamalı yineleme, eşit-bütçe kontrolü, hata enjeksiyonu + öğrenilen doğrulama/yeniden hesap.
Ön kayıt: DESIGN.md. Çıktı: results/v5_2/p6_adaptive/p6_{variant}_s{seed}.json, ağırlık E:\cinar_cikti\v5_2\p6\."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from research.v5_2.p6_adaptive import tasks6 as T6  # noqa: E402
from research.v5_2.p6_adaptive.model6 import ReachReasoner, swap_inject  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "v5_2", "p6_adaptive")
OUT = r"E:\cinar_cikti\v5_2\p6"
K_LIST = (0, 1, 2, 4, 8, 16, 32, 64)
T_CAP = 64
INJ_FRAC = 0.3


def finish_time(b):
    nd = b["node_dist"].clone()
    nd[nd >= T6.UNREACH] = -1
    return nd.max(1).values                                     # bileşendeki en büyük sonlu mesafe


def dst_of(x, b):
    return x.gather(1, b["query_idx"].view(-1, 1)).squeeze(1)


def rollout(model, b, T, mode="adaptive", inj_t=None, gen=None, train=False):
    """Döner: cevap (B,), adım (B,), son h, önceki h, yörünge istatistikleri (B,2), [eğitimde] erişim logitleri listesi."""
    x0, h = model.init(b)
    mask = b["node_mask"]
    B = mask.shape[0]
    dev = mask.device
    nn_ = mask.float().sum(1)
    logits = [model.reach_logit(h)] if train else None
    rb = (torch.sigmoid(model.reach_logit(h)) > 0.5) & mask
    first = torch.where(dst_of(rb, b), torch.zeros(B, dtype=torch.long, device=dev), torch.full((B,), -1, dtype=torch.long, device=dev))
    halted = torch.zeros(B, dtype=torch.bool, device=dev)
    halt_t = torch.full((B,), T, dtype=torch.long, device=dev)
    stable = torch.zeros(B, dtype=torch.long, device=dev)
    down = torch.zeros(B, device=dev)
    flips = torch.zeros(B, device=dev)
    prev_h = h
    cls_prev = None
    for t in range(1, T + 1):
        h_new = model.step(h, x0, b)
        if inj_t is not None:
            hit = (inj_t == t)
            if bool(hit.any()):
                hj = swap_inject(h_new.detach() if not train else h_new, mask, INJ_FRAC, gen)
                h_new = torch.where(hit.view(B, 1, 1), hj, h_new)
        if not train:
            h_new = torch.where(halted.view(B, 1, 1), h, h_new)
        prev_h, h = h, h_new
        lg = model.reach_logit(h)
        if train:
            logits.append(lg)
        if model.readout == "reach":
            r2 = (torch.sigmoid(lg) > 0.5) & mask
            live = ~halted
            down = down + live.float() * ((rb & ~r2).float().sum(1) / nn_)
            flips = flips + live.float() * (dst_of(r2, b) != dst_of(rb, b)).float()
            first = torch.where(live & (first < 0) & dst_of(r2, b), torch.full_like(first, t), first)
            same = (r2 == rb).all(1)
            rb = r2
        else:
            cl = model.class_logits(h, b).argmax(-1)
            same = torch.zeros(B, dtype=torch.bool, device=dev) if cls_prev is None else (cl == cls_prev)
            cls_prev = cl
        stable = torch.where(same & ~halted, stable + 1, torch.where(halted, stable, torch.zeros_like(stable)))
        if mode == "adaptive":
            newly = ~halted & (stable >= 2)
            halt_t = torch.where(newly, torch.full_like(halt_t, t), halt_t)
            halted = halted | newly
            if bool(halted.all()) and not train:
                break
    if model.readout == "reach":
        ans = torch.where(first >= 0, first, torch.full_like(first, T6.UNREACH))
    else:
        cl = model.class_logits(h, b).argmax(-1)
        ans = torch.where(cl == 17, torch.full_like(cl, T6.UNREACH), cl)
    steps = halt_t if mode == "adaptive" else torch.full((B,), T, dtype=torch.long, device=dev)
    return ans, steps, h, prev_h, torch.stack([down, flips], -1), logits


def train(model, args, log):
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    rng = random.Random(9_000 + args.seed)
    gen = torch.Generator().manual_seed(9_100 + args.seed)
    t0 = time.time()
    for st in range(1, args.steps + 1):
        lr = args.lr * (min(1.0, st / 100) * 0.5 * (1 + math.cos(math.pi * st / args.steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        b = T6.train_batch(args.seed, st, args.B)
        B = b["target"].shape[0]
        k = rng.randint(1, 12)
        inj_t = None
        is_inj = torch.zeros(B, dtype=torch.bool)
        if model.readout == "reach" and args.p_inj > 0 and k >= 2:
            is_inj = torch.rand(B, generator=gen) < args.p_inj
            inj_t = torch.where(is_inj, torch.full((B,), rng.randint(1, k - 1)), torch.full((B,), -1))
        ans, _s, h, ph, traj, logits = rollout(model, b, k, mode="fixed", inj_t=inj_t, gen=gen, train=True)
        mask = b["node_mask"].float()
        loss = 0.0
        if model.readout == "reach":
            for t, lg in enumerate(logits):
                lab = (b["node_dist"] <= t).float()
                loss = loss + (F.binary_cross_entropy_with_logits(lg, lab, reduction="none") * mask).sum() / mask.sum()
            loss = loss / len(logits)
            fin = finish_time(b) <= k - 1
            if bool(fin.any()):
                correct = (ans.detach() == b["target"]).float()
                v = model.verify_logit(h.detach(), b, ph.detach(), traj.detach())
                if args.ver_bal:
                    c_ = correct[fin]
                    n_pos, n_neg = float(c_.sum()), float((1 - c_).sum())
                    w_ = torch.where(c_ > 0.5, torch.ones_like(c_), torch.full_like(c_, min(20.0, n_pos / max(1.0, n_neg))))
                    l_v = F.binary_cross_entropy_with_logits(v[fin], c_, weight=w_)
                else:
                    l_v = F.binary_cross_entropy_with_logits(v[fin], correct[fin])
                loss = loss + l_v
        else:
            ft = torch.where(b["target"] < T6.UNREACH, b["target"], finish_time(b))
            ok = ft <= k
            if bool(ok.any()):
                lab = torch.where(b["target"] < T6.UNREACH, b["target"].clamp_max(16), torch.full_like(b["target"], 17))
                loss = F.cross_entropy(model.class_logits(h, b)[ok], lab[ok])
            else:
                continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if st % 250 == 0 or st == 1:
            log(f"  st={st:5d} loss={float(loss):.4f} k={k} ({time.time() - t0:.0f}s)")


@torch.no_grad()
def evaluate(model, split, n, kbar=None):
    model.eval()
    out = {}
    for reg in T6.EVAL_REGIMES:
        b = T6.eval_batch(split, reg, n)
        tgt = b["target"]
        r = {}
        for k in K_LIST:
            a, *_ = rollout(model, b, k, mode="fixed")
            r[f"k{k}"] = round(100.0 * float((a == tgt).float().mean()), 2)
        a, steps, h, ph, traj, _ = rollout(model, b, T_CAP, mode="adaptive")
        okc = (a == tgt)
        r["adaptive"] = round(100.0 * float(okc.float().mean()), 2)
        r["adaptive_steps"] = round(float(steps.float().mean()), 2)
        reach_ok = tgt < T6.UNREACH
        r["wrong_early_stop"] = round(100.0 * float(((a == T6.UNREACH) & reach_ok).float().mean()), 2)
        r["overthink_k64_minus_adaptive"] = round(r["k64"] - r["adaptive"], 2)
        if kbar is not None and reg in kbar:
            kb = int(kbar[reg])
            a2, *_ = rollout(model, b, kb, mode="fixed")
            r["fixed_kbar"] = kb
            r["fixed_kbar_acc"] = round(100.0 * float((a2 == tgt).float().mean()), 2)
        if model.readout == "reach":
            # öğrenilen doğrulayıcı, temiz yörüngede: yanlış alarm ve doğrulama+yeniden hesap sonrası bozma
            v = torch.sigmoid(model.verify_logit(h, b, ph, traj)) < 0.5
            r["verifier_false_alarm_clean"] = round(100.0 * float(v.float().mean()), 2)
            a_re, s_re, *_ = rollout(model, b, T_CAP, mode="adaptive")
            a_v = torch.where(v, a_re, a)
            r["clean_verify_acc"] = round(100.0 * float((a_v == tgt).float().mean()), 2)
            r["corruption_rate"] = round(100.0 * float((okc & (a_v != tgt)).float().sum() / okc.float().sum().clamp_min(1)), 2)
            # geçici hata enjeksiyonu (ulaşılabilir, mesafe >= 2): t_inj = mesafe // 2
            sel = reach_ok & (tgt >= 2)
            if bool(sel.any()):
                inj_t = torch.where(sel, (tgt // 2).clamp_min(1), torch.full_like(tgt, -1))
                g = torch.Generator().manual_seed(12_345 + list(T6.REGIMES).index(reg))
                ai, si, hi, phi, tri, _ = rollout(model, b, T_CAP, mode="adaptive", inj_t=inj_t, gen=g)
                vi = torch.sigmoid(model.verify_logit(hi, b, phi, tri)) < 0.5
                a_fix = torch.where(vi, a_re, ai)                 # geçici hata: yeniden hesap temiz koşar
                ns = float(sel.float().sum())
                r["inj_n"] = int(ns)
                r["inj_clean_acc_on_sel"] = round(100.0 * float((okc & sel).float().sum()) / ns, 2)
                r["inj_continue_acc"] = round(100.0 * float(((ai == tgt) & sel).float().sum()) / ns, 2)
                r["inj_verify_acc"] = round(100.0 * float(((a_fix == tgt) & sel).float().sum()) / ns, 2)
                r["inj_detect_rate"] = round(100.0 * float((vi & sel).float().sum()) / ns, 2)
                r["inj_verify_steps"] = round(float((si + torch.where(vi, s_re, torch.zeros_like(s_re)))[sel].float().mean()), 2)
        out[reg] = r
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="reach", choices=("reach", "class"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--B", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--p_inj", type=float, default=0.25)
    ap.add_argument("--ver_bal", type=int, default=0, help="Ek 2 (iterasyon 3): doğrulayıcı kaybında yığın içi sınıf dengeleme")
    ap.add_argument("--n_val", type=int, default=512)
    ap.add_argument("--n_test", type=int, default=512)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    os.makedirs(RES, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    name = f"p6_{args.variant}{args.tag}_s{args.seed}"
    logf = open(os.path.join(RES, "logs", name + ".log"), "w", encoding="utf-8")

    def log(m):
        print(m, flush=True)
        logf.write(m + "\n")
        logf.flush()

    model = ReachReasoner(d=args.d, readout=args.variant)
    n_par = sum(p.numel() for p in model.parameters())
    log(f"=== P6 {name} params={n_par} ===")
    t0 = time.time()
    train(model, args, log)
    torch.save({"state_dict": model.state_dict(), "args": vars(args)}, os.path.join(OUT, name + ".pt"))
    el = round(time.time() - t0, 1)
    val = evaluate(model, "val", args.n_val)
    kbar = {reg: max(1, int(round(v["adaptive_steps"]))) for reg, v in val.items()}     # eşit ortalama bütçe: YALNIZ doğrulamadan
    log("VAL " + json.dumps(val))
    test = evaluate(model, "test", args.n_test, kbar=kbar)
    log("TEST " + json.dumps(test))
    out = {"phase": "P6", "variant": args.variant, "seed": args.seed, "args": vars(args), "params": n_par, "train_s": el,
           "kbar_from_val": kbar, "val": val, "test": test}
    json.dump(out, open(os.path.join(RES, name + ".json"), "w", encoding="utf-8"), indent=1)
    log(f">>> bitti {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
