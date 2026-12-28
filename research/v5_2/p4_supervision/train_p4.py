r"""V5.2 P4 — gözetim bağımlılığını azaltma (V5-G ölçeği: 14M SWA gövde + DONMUŞ V5-A çekirdeği).

Eğitim akışının yalnız `label_frac` kadarı token-düzeyi ayrıştırma etiketi (op/yazmaç/sabit/sorgu) taşır; geri kalanı yalnız
(ham metin, nihai cevap). Etiketsiz kısım için yöntemler:
  lab    — yok sayılır (yalnız etiketli)
  self   — modelin kendi argmax ayrıştırması sözde etiket (doğrulamasız öz-eğitim / öğretmen = kendisi)
  evst   — yürütmeyle doğrulanmış öz-eğitim: argmax (+ örneklenmiş) ayrıştırma DONMUŞ çekirdekte koşulur; yalnız nihai cevabı
           doğru çıkan ayrıştırma sözde etiket olur (cevap etiketi yalnız eğitimde)
  final  — etiketsiz programlarda nihai cevap CE'si yumuşak çekirdek ÜZERİNDEN geri yayılır (uçtan uca; label_frac=0 = noalign)
Çıkarım tüm yöntemlerde aynı: ham metin -> gövde -> paket -> donmuş çekirdek; olay seçimi modelin kendi kararı, oracle YOK.
Ön kayıt: research/v5_2/p4_supervision/DESIGN.md
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from research.v5.v5g_bridge.bridge import (  # noqa: E402
    CPU_CORE, NOP, NUM_BITS, NUM_OPS, R_MAX, REGIMES, BridgeModel, DigitTokenizer, _CTRL_DST0, _CTRL_SRC0, _USES_DST,
    _USES_IMM, _USES_S1, _USES_S2, make_samples, pack, render_sample, to_dev,
)

RES = os.path.join(REPO, "results", "v5_2", "p4_supervision")
OUT_W = r"E:\cinar_cikti\v5_2\p4"
SEED_TRAIN, SEED_VAL, SEED_TEST = 81_000_000, 82_000_000, 83_000_000
EVAL_REGS = ("iid", "len32", "len64", "struct", "num")


def _mask_table(ops, conv=True):
    t = torch.zeros(NUM_OPS, dtype=torch.bool)
    for o in ops:
        t[o] = True
    return t


USE_D = _mask_table(_USES_DST | _CTRL_DST0)
USE_S1 = _mask_table(_USES_S1 | _CTRL_SRC0)
USE_S2 = _mask_table(_USES_S2 | _CTRL_SRC0)
USE_I = _mask_table(_USES_IMM)


def safe_ce(logits, target, weight=None):
    """-100 hedefleri dışlanmış (ağırlıklı) ortalama CE. XPU düzeltmesi (2026-12-28 23:40): boolean indeksleme (`logits[m]`)
    A770'te AssertHandler/rc=139 verdiği için float maske; F.cross_entropy(logits[m], target[m], weight) ile matematiksel
    olarak birebir aynı (pay Σ w[t]·nll, payda Σ w[t]; boş küme → 0). Eşdeğerlik testi: tests/test_p4.py."""
    m = target != -100
    t = torch.where(m, target, torch.zeros_like(target))
    per = F.cross_entropy(logits, t, reduction="none")
    wt = m.to(per.dtype)
    if weight is not None:
        wt = wt * weight.index_select(0, t.reshape(-1)).view_as(t).to(per.dtype)
    return (per * wt).sum() / wt.sum().clamp_min(1e-12)


def parse_loss_rows(lg, lab, rows: torch.Tensor, ev_w: float) -> torch.Tensor:
    """Yalnız `rows` (B,) bool satırlarında ayrıştırma kaybı; boş küme güvenli."""
    if not bool(rows.any()):
        return lg["op"].sum() * 0.0
    w_op = torch.full((NUM_OPS,), float(ev_w), device=lg["op"].device)
    w_op[NOP] = 1.0
    # XPU düzeltmesi (23:40): satır seçimi boolean indeksleme yerine seçilmeyen satırların etiketini -100 yaparak (eşdeğer).
    def sel(t):
        return torch.where(rows.view(-1, *([1] * (t.dim() - 1))), t, torch.full_like(t, -100))
    l = safe_ce(lg["op"].reshape(-1, NUM_OPS), sel(lab["op"]).reshape(-1), w_op)
    for k_lg, k_lab in (("dst", "dst"), ("src1", "src1"), ("src2", "src2")):
        l = l + safe_ce(lg[k_lg].reshape(-1, R_MAX), sel(lab[k_lab]).reshape(-1))
    l = l + safe_ce(lg["imm"].reshape(-1, 2), sel(lab["imm_bits"]).reshape(-1))
    l = l + safe_ce(lg["q"], sel(lab["query"]))
    return l


def labels_from_choice(ch: Dict[str, torch.Tensor], valid: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Seçilmiş ayrık ayrıştırmadan (indeksler) eğitim etiketleri; alan maskeleri gerçek etiketlerle aynı kural (conv=1)."""
    op = ch["op"]
    dev = op.device
    v = valid > 0
    out = {"op": torch.where(v, op, torch.full_like(op, -100))}
    for k, tbl in (("dst", USE_D), ("src1", USE_S1), ("src2", USE_S2)):
        use = tbl.to(dev).index_select(0, op.reshape(-1)).view_as(op) & v  # XPU: fancy indexing yerine index_select
        out[k] = torch.where(use, ch[k], torch.full_like(ch[k], -100))
    use_i = (USE_I.to(dev).index_select(0, op.reshape(-1)).view_as(op) & v).unsqueeze(-1).expand_as(ch["imm"])
    out["imm_bits"] = torch.where(use_i, ch["imm"], torch.full_like(ch["imm"], -100))
    out["query"] = ch["q"]
    return out


def choice_argmax(lg):
    return {k: v.argmax(-1) for k, v in lg.items()}


def choice_sample(lg, gen):
    out = {}
    for k, v in lg.items():
        p = F.softmax(v.float(), -1)
        flat = p.reshape(-1, p.shape[-1])
        out[k] = torch.multinomial(flat.cpu(), 1, generator=gen).view(p.shape[:-1]).to(v.device)
    return out


def onehot_packets(ch):
    return {"op": F.one_hot(ch["op"], NUM_OPS).float(), "dst": F.one_hot(ch["dst"], R_MAX).float(),
            "src1": F.one_hot(ch["src1"], R_MAX).float(), "src2": F.one_hot(ch["src2"], R_MAX).float(),
            "imm": F.one_hot(ch["imm"], 2).float(), "q": F.one_hot(ch["q"], R_MAX).float()}


@torch.no_grad()
def run_choice(model: BridgeModel, ch, valid):
    """Ayrık ayrıştırmayı donmuş çekirdekte koş: olaylar = op != NOP (modelin seçimi), cevap = argmax."""
    P = onehot_packets(ch)
    sel = ((ch["op"] != NOP) & (valid > 0)).cpu()
    rows = [torch.nonzero(r, as_tuple=False).flatten().tolist() for r in sel]
    B = len(rows)
    K = max(1, max(len(r) for r in rows))
    idx = torch.zeros(B, K, dtype=torch.long)
    vc = torch.zeros(B, K)
    for i, r in enumerate(rows):
        if r:
            idx[i, : len(r)] = torch.tensor(r)
            vc[i, : len(r)] = 1.0
    dev = valid.device
    idx, vc = idx.to(dev), vc.to(dev)
    Pc = {}
    for k, v in P.items():
        if k == "q":
            Pc[k] = v
        elif v.dim() == 3:
            Pc[k] = v.gather(1, idx.view(B, K, 1).expand(B, K, v.shape[-1]))
        else:
            Pc[k] = v.gather(1, idx.view(B, K, 1, 1).expand(B, K, v.shape[2], v.shape[3]))
    return model.proc(Pc, vc)["logits"].argmax(-1)


@torch.no_grad()
def run_choices_batched(model: BridgeModel, chs, valid):
    """Ek 3 (hız): birden çok ayrık seçimi donmuş çekirdekte TEK çağrıda koşar (satırlar bağımsız) → (n, B) cevap.
    Her biri için ayrı run_choice ile aynı sonuç (tests/test_p4.py)."""
    n = len(chs)
    cat = {k: torch.cat([c[k] for c in chs], 0) for k in chs[0]}
    return run_choice(model, cat, valid.repeat(n, *([1] * (valid.dim() - 1)))).view(n, -1)


def evst_verify(model: BridgeModel, ch, lg0, b, unl, gen, n_samp: int):
    """evst doğrulaması (Ek 3: toplu). argmax önce, sonra örnekler sırayla; bir satır ilk doğrulayan adayı alır.
    Ön kayıtlı sıralı döngüyle aynı kural; fark yalnız örneklerin hep (n_samp−1 kez) çekilmesi (RNG akışı)."""
    chs = [ch] + [choice_sample(lg0, gen) for _ in range(n_samp - 1)]
    good = run_choices_batched(model, chs, b["valid"]) == b["target"].view(1, -1)
    verified = good[0] & unl
    out = dict(ch)
    by_sample = 0
    for j in range(1, len(chs)):
        oks = good[j] & unl & ~verified
        for k in out:
            m = oks.view(-1, *([1] * (out[k].dim() - 1)))
            out[k] = torch.where(m, chs[j][k], out[k])
        by_sample += int(oks.sum())
        verified = verified | oks
    return out, verified, by_sample


def chain_exact(ch, b) -> torch.Tensor:
    """Doğru işlem zinciri: tüm geçerli token'larda op == etiket; kullanılan alanlar (conv=1) == etiket; sorgu == etiket."""
    v = b["valid"] > 0
    ok = ((ch["op"] == b["op"]) | ~v).all(1)
    for k in ("dst", "src1", "src2"):
        m = b[k] != -100
        ok &= ((ch[k] == b[k]) | ~m).all(1)
    m = b["imm_bits"] != -100
    ok &= ((ch["imm"] == b["imm_bits"]) | ~m).flatten(1).all(1)
    ok &= ch["q"] == b["query"]
    return ok


@torch.no_grad()
def evaluate(model: BridgeModel, tk, dev, split_seed: int, n: int, regs=EVAL_REGS) -> Dict[str, float]:
    model.eval()
    res = {}
    for fmt in ("python", "turkish"):
        for reg in regs:
            L, R, lo, hi, st = REGIMES[reg]
            rng = random.Random(split_seed + 7919 * list(REGIMES).index(reg) + (0 if fmt == "python" else 1))
            bs = 64 if L <= 32 else (24 if L <= 64 else 8)
            ok_soft = ok_hard = chain = spur = 0
            for off in range(0, n, bs):
                cur = min(bs, n - off)
                b = to_dev(pack([render_sample(s, fmt, tk) for s in make_samples(rng, cur, L, R, lo, hi, st)]), dev)
                out = model(b, skip=True)
                ok_soft += int((out["logits"].argmax(-1) == b["target"]).sum())
                ch = choice_argmax(out["parse"])
                ah = run_choice(model, ch, b["valid"])
                good = ah == b["target"]
                ce = chain_exact(ch, b)
                ok_hard += int(good.sum())
                chain += int(ce.sum())
                spur += int((good & ~ce).sum())
            res[f"{fmt}_{reg}"] = round(100.0 * ok_soft / n, 2)
            res[f"hard_{fmt}_{reg}"] = round(100.0 * ok_hard / n, 2)
            res[f"chain_{fmt}_{reg}"] = round(100.0 * chain / n, 2)
            res[f"spurious_{fmt}_{reg}"] = round(100.0 * spur / n, 2)
    model.train()
    return res


def grad_norm(loss, params):
    gs = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return float(torch.sqrt(sum((g.float() ** 2).sum() for g in gs if g is not None) + 1e-30))


def train(args) -> Dict:
    dev = torch.device("xpu" if args.device == "xpu" and torch.xpu.is_available() else "cpu")
    torch.manual_seed(args.seed)
    tk = DigitTokenizer()
    model = BridgeModel(d=args.d, n=args.n, use_cpu=True).to(dev)
    nk = model.proc.load_core(args.cpu_core)
    model.proc.st_gate = False
    for p in model.proc.parameters():
        p.requires_grad_(False)
    n_par = sum(p.numel() for p in model.parameters())
    name = f"p4_{args.method}_f{int(round(100 * args.label_frac)):03d}{args.tag}_s{args.seed}"
    os.makedirs(os.path.join(RES, "logs"), exist_ok=True)
    os.makedirs(OUT_W, exist_ok=True)
    print(f"=== P4 {name} dev={dev} params={n_par:,} core_tensors={nk} ===", flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    head_params = list(model.heads.parameters())
    gen = torch.Generator().manual_seed(4_000 + args.seed)
    t0 = time.time()
    hist = []
    stats = {"unlab": 0, "verified": 0, "verified_by_sample": 0, "pseudo_chain_exact": 0, "pseudo_n": 0}
    fmts = ["python", "turkish"]
    seen = set()
    B = args.batch_size
    n_lab = int(round(B * args.label_frac))
    for st in range(1, args.steps + 1):
        model.fe_t = 1.0 + 5.0 * min(1.0, st / max(1.0, args.steps * 0.7))
        lr = args.lr * min(1.0, st / 100) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * st / args.steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        rng = random.Random(SEED_TRAIN + args.seed * 1_000_003 + st)
        fmt = fmts[st % 2]
        L = rng.randint(4, 16)
        n_lit = int(round(B * args.lit_frac))
        samps = make_samples(rng, B - n_lit, L, 4, 0, 15, False) + make_samples(rng, n_lit, L, 4, 0, 63, False)
        seen.update(s_.prog_hash for s_ in samps)
        lit = [0.0] * (B - n_lit) + [1.0] * n_lit
        b = to_dev(pack([render_sample(s, fmt, tk) for s in samps], lit, conv=True), dev)
        perm = torch.randperm(B, generator=gen)
        lab_rows = torch.zeros(B, dtype=torch.bool)
        lab_rows[perm[:n_lab]] = True
        lab_rows = lab_rows.to(dev)
        unl = ~lab_rows
        # Etiketsiz satırlarda gerçek ayrıştırma etiketleri modele/olay seçimine HİÇ ulaşmaz
        bl = dict(b)
        for k in ("op", "dst", "src1", "src2"):
            bl[k] = torch.where(lab_rows.view(-1, 1), b[k], torch.full_like(b[k], -100))
        bl["imm_bits"] = torch.where(lab_rows.view(-1, 1, 1), b["imm_bits"], torch.full_like(b["imm_bits"], -100))
        bl["query"] = torch.where(lab_rows, b["query"], torch.full_like(b["query"], -100))

        pseudo_rows = torch.zeros(B, dtype=torch.bool, device=dev)
        pseudo = None
        if args.method in ("self", "evst") and bool(unl.any()):
            model.eval()
            with torch.no_grad():
                lg0 = model.heads(model.body(b["ids"], b["valid"]))
                ch = choice_argmax(lg0)
                if args.method == "self":
                    pseudo_rows = unl.clone()
                else:
                    # Ek 3 (2026-12-29 ~00:25): argmax + örnekler tek toplu çekirdek çağrısında (aynı doğrulama kuralı)
                    ch, verified, nbs = evst_verify(model, ch, lg0, b, unl, gen, args.n_samp)
                    stats["verified_by_sample"] += nbs
                    pseudo_rows = verified
                pseudo = labels_from_choice(ch, b["valid"])
                pr = pseudo_rows.cpu()
                stats["unlab"] += int(unl.sum())
                stats["verified"] += int(pseudo_rows.sum())
                ce_true = chain_exact(ch, b).cpu()
                stats["pseudo_n"] += int(pr.sum())
                stats["pseudo_chain_exact"] += int((ce_true & pr).sum())
            model.train()

        if args.method == "final":
            out = model(bl, skip=True)
            lg = out["parse"]
            keep = unl.float()
            ce = (F.cross_entropy(out["logits"], b["target"], reduction="none") * keep).sum() / keep.sum().clamp_min(1.0)
        else:
            lg = model.heads(model.body(b["ids"], b["valid"]))
            ce = torch.zeros((), device=dev)
        lp = parse_loss_rows(lg, bl, lab_rows, args.ev_w)
        loss = lp + args.final_w * ce
        if pseudo is not None:
            lps = parse_loss_rows(lg, pseudo, pseudo_rows, args.ev_w)
            loss = loss + args.pseudo_w * lps
        else:
            lps = torch.zeros((), device=dev)
        gn = {}
        if args.method == "final" and st % args.log_every == 0:
            gn = {"gn_parse": grad_norm(lp, head_params) if bool(lab_rows.any()) else 0.0,
                  "gn_final": grad_norm(ce, head_params)}
        opt.zero_grad(set_to_none=True)
        if torch.isfinite(loss) and loss.requires_grad:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if st % args.log_every == 0 or st == 1:
            ev = evaluate(model, tk, dev, SEED_VAL, 64, ("iid", "len32", "struct")) if st % args.log_every == 0 else {}
            ver = round(100.0 * stats["verified"] / max(1, stats["unlab"]), 2)
            pprec = round(100.0 * stats["pseudo_chain_exact"] / max(1, stats["pseudo_n"]), 2)
            sn = round(time.time() - t0, 1)
            print(f"  st={st:5d}/{args.steps} ({sn:7.1f}s) parse={float(lp):.3f} pseudo={float(lps):.3f} ce={float(ce):.3f} "
                  f"verified%={ver} pseudo_chain%={pprec} {gn} | {ev}", flush=True)
            if ev:
                hist.append({"step": st, "sn": sn, "verified_pct_cum": ver, "pseudo_chain_pct_cum": pprec, **gn, **ev})
    el = round(time.time() - t0, 1)
    torch.save({"model": model.state_dict(), "args": vars(args)}, os.path.join(OUT_W, name + ".pt"))
    val = evaluate(model, tk, dev, SEED_VAL, args.n_val)
    test = evaluate(model, tk, dev, SEED_TEST, args.n_test)
    leak = {}
    for reg in EVAL_REGS:
        L_, R_, lo_, hi_, st_ = REGIMES[reg]
        for fmt in ("python", "turkish"):
            rng_ = random.Random(SEED_TEST + 7919 * list(REGIMES).index(reg) + (0 if fmt == "python" else 1))
            leak[f"{fmt}_{reg}"] = sum(s_.prog_hash in seen for s_ in make_samples(rng_, args.n_test, L_, R_, lo_, hi_, st_))
    rec = {"phase": "P4", "test_in_train": leak, "n_train_programs_unique": len(seen), "name": name, "method": args.method, "label_frac": args.label_frac, "seed": args.seed,
           "args": vars(args), "params": n_par, "train_s": el, "stats": stats, "history": hist, "val": val, "test": test,
           "elapsed_s": round(time.time() - t0, 1)}
    with open(os.path.join(RES, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1, ensure_ascii=False)
    print(f">>> TEST {test}", flush=True)
    print(f">>> SAVED {name} {rec['elapsed_s']}s", flush=True)
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="evst", choices=("lab", "self", "evst", "final"))
    ap.add_argument("--label_frac", type=float, default=0.1)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch_size", type=int, default=48)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--ev_w", type=float, default=10.0)
    ap.add_argument("--lit_frac", type=float, default=0.25)
    ap.add_argument("--n_samp", type=int, default=4, help="evst: argmax + (n_samp-1) örneklenmiş aday")
    ap.add_argument("--pseudo_w", type=float, default=1.0)
    ap.add_argument("--final_w", type=float, default=1.0)
    ap.add_argument("--n_val", type=int, default=128)
    ap.add_argument("--n_test", type=int, default=256)
    ap.add_argument("--log_every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--cpu_core", default=CPU_CORE)
    ap.add_argument("--device", default="xpu")
    train(ap.parse_args())
