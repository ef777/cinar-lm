r"""P5 eğitim/değerlendirme (CPU). Ön kayıt: research/v5_2/p5_compose/DESIGN.md.
Çıktı: results/v5_2/p5_compose/p5_{model}_s{seed}.json; ağırlık E:\cinar_cikti\v5_2\p5\."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from research.v5.v5b_routing.models import CinarRoutedAlgebraicModel, FFNMoEControl, V5BTransformerControl  # noqa: E402
from research.v5_2.p5_compose import tasks5 as T5  # noqa: E402
from research.v5_2.p5_compose.model5 import CinarControlledAlgebra  # noqa: E402

RES = os.path.join(REPO, "results", "v5_2", "p5_compose")
OUT_W = r"E:\cinar_cikti\v5_2\p5"
ROUTED = {"v5b_dense": 4, "v5b_sparse": 4, "ffn_moe": 4, "ctrl_dense": 3, "ctrl_sparse": 3, "ctrl_self_dense": 3,
          "ctrl_none_dense": 3}


def build(name: str) -> nn.Module:
    if name == "transformer":
        return V5BTransformerControl(d=64, layers=3)
    if name == "ffn_moe":
        return FFNMoEControl(d=64, d_state=48)
    if name == "v5b_dense":
        return CinarRoutedAlgebraicModel(d=64, mode="dense_soft")
    if name == "v5b_sparse":
        return CinarRoutedAlgebraicModel(d=64, mode="sparse_topk")
    if name == "ctrl_dense":
        return CinarControlledAlgebra(mode="dense_soft", ctrl="others")
    if name == "ctrl_sparse":
        return CinarControlledAlgebra(mode="sparse_topk", ctrl="others")
    if name == "ctrl_self_dense":
        return CinarControlledAlgebra(mode="dense_soft", ctrl="self")
    if name == "ctrl_none_dense":
        return CinarControlledAlgebra(mode="dense_soft", ctrl="none")
    raise ValueError(name)


@torch.no_grad()
def evaluate(model, name, split, n, ablate=None, regimes=T5.ALL_REGIMES):
    model.eval()
    sc, ms, calls = {}, {}, {}
    n_e = ROUTED.get(name, 0)
    conf = [[0] * max(1, n_e) for _ in range(4)]
    for reg in regimes:
        b = T5.eval_batch(split, reg, n)
        ok, c_sum, nb = 0, 0.0, 0
        t0 = time.perf_counter()
        for off in range(0, n, 128):
            bb = {k: v[off:off + 128] for k, v in b.items()}
            out = model(bb, ablate_expert=ablate, return_routes=(reg == "ood_comp4" and n_e > 0 and ablate is None))
            ok += int((out["logits"].argmax(-1) == bb["targets"]).sum())
            c_sum += float(out.get("expert_calls_per_tok", 1.0))
            nb += 1
            if "route_ids" in out:
                tf, ri = bb["true_tok_fam"], out["route_ids"]
                for f in range(4):
                    for e in range(n_e):
                        conf[f][e] += int(((tf == f) & (ri == e)).sum())
        sc[reg] = round(100.0 * ok / n, 2)
        ms[reg] = round(1000.0 * (time.perf_counter() - t0), 1)
        calls[reg] = round(c_sum / nb, 3)
    model.train()
    return sc, ms, calls, conf


def probes(model, seed):
    """Ortak temsilin bilgi kaybı: son durumdan (sorgu öncesi) her faktörün gerçek durumu doğrusal prob ile; prob eğitimi
    `train` dağılımı durumlarında, değerlendirme test C4/walk4'te."""
    if not isinstance(model, CinarControlledAlgebra):
        return {}
    model.eval()

    def feats(b):
        with torch.no_grad():
            return model(b, return_state=True)["state"]
    b_tr = T5.sample_batch("train", 4096, 77_000 + seed)
    X = feats(b_tr)
    ys = T5.factor_states(b_tr["tokens"], b_tr["lens"])
    res = {}
    for reg in ("iid", "ood_comp4", "ood_walk4"):
        bt = T5.eval_batch("test", reg, 512)
        Xt = feats(bt)
        yt = T5.factor_states(bt["tokens"], bt["lens"])
        for nm, y, yv, k in (("perm", ys[0], yt[0], 24), ("face", ys[1], yt[1], 6), ("val", ys[2], yt[2], 16)):
            torch.manual_seed(0)
            lin = nn.Linear(32, k)
            opt = torch.optim.Adam(lin.parameters(), lr=1e-2)
            for _ in range(400):
                opt.zero_grad()
                F.cross_entropy(lin(X), y).backward()
                opt.step()
            with torch.no_grad():
                res[f"{reg}_{nm}"] = round(100.0 * float((lin(Xt).argmax(-1) == yv).float().mean()), 2)
    model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["transformer", "ffn_moe", "v5b_dense", "v5b_sparse", "ctrl_dense",
                                                         "ctrl_sparse", "ctrl_self_dense", "ctrl_none_dense"])
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--gate_l1", type=float, default=0.05)
    ap.add_argument("--n_val", type=int, default=256)
    ap.add_argument("--n_test", type=int, default=512)
    ap.add_argument("--log_every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    os.makedirs(os.path.join(RES, "logs"), exist_ok=True)
    os.makedirs(OUT_W, exist_ok=True)
    name = f"p5_{a.model}{a.tag}_s{a.seed}"
    model = build(a.model)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"=== P5 {name} params={n_par:,} state={model.state_bytes()}B ===", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps, eta_min=a.lr * 0.05)
    t0 = time.time()
    hist = []
    for st in range(1, a.steps + 1):
        opt.zero_grad(set_to_none=True)
        b = T5.sample_batch("train", a.batch_size, 61_000_000 + a.seed * 100_000 + st)
        out = model(b)
        ce = F.cross_entropy(out["logits"], b["targets"])
        loss = ce + out["aux_loss"] + (a.gate_l1 * out["gate_mean"] if "gate_mean" in out else 0.0)
        if torch.isfinite(loss):
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if st % a.log_every == 0:
            sc, _, _, _ = evaluate(model, a.model, "val", 128, regimes=("iid", "ood_comp3", "ood_comp4", "ood_walk4"))
            gm = float(out.get("gate_mean", torch.zeros(())))
            print(f"  st={st:5d} ({time.time() - t0:6.0f}s) ce={ce.item():.3f} gate={gm:.3f} | VAL {sc}", flush=True)
            hist.append({"step": st, "ce": round(ce.item(), 4), "gate_mean": round(gm, 4), "val128": sc})
    train_s = round(time.time() - t0, 1)
    torch.save({"model": model.state_dict(), "args": vars(a)}, os.path.join(OUT_W, name + ".pt"))
    val, _, _, _ = evaluate(model, a.model, "val", a.n_val)
    test, ms, calls, conf = evaluate(model, a.model, "test", a.n_test)
    abl = {}
    n_e = ROUTED.get(a.model, 0)
    for e in range(n_e):
        sc_e, _, _, _ = evaluate(model, a.model, "test", a.n_test, ablate=e, regimes=("ood_comp4", "ood_walk4", "ood_single_long"))
        abl[f"ablate_{e}"] = {**sc_e, "drop_comp4": round(test["ood_comp4"] - sc_e["ood_comp4"], 2)}
    pr = probes(model, a.seed)
    usage = [sum(conf[f][e] for f in range(4)) for e in range(n_e)] if n_e else []
    rec = {"phase": "P5", "model": a.model, "seed": a.seed, "args": vars(a), "params": n_par, "state_bytes": model.state_bytes(),
           "train_s": train_s, "history": hist, "val": val, "test": test, "test_wall_ms": ms, "expert_calls_per_tok": calls,
           "router_confusion_comp4": conf, "expert_usage_comp4": usage, "causal_ablation": abl, "probes": pr,
           "elapsed_s": round(time.time() - t0, 1)}
    json.dump(rec, open(os.path.join(RES, name + ".json"), "w", encoding="utf-8"), indent=1)
    print(f">>> TEST {test}\n>>> ABL {abl}\n>>> PROBES {pr}\n>>> SAVED {name} {rec['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
