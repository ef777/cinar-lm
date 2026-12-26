r"""ÇINAR V5.2 P1 pilot eğitimi + değerlendirmesi (ön kayıt: research/v5_2/p1_syntax/DESIGN.md).

  python research/v5_2/p1_syntax/train_p1.py --variant counter --seed 0
  python research/v5_2/p1_syntax/train_p1.py --variant rule          # eğitimsiz referans
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import torch

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")), r"E:\code\turkce_llm\tok"]
from research.v5.v5g_bridge.bridge import DigitTokenizer  # noqa: E402
from research.v5_2.p1_syntax import p1_data as PD  # noqa: E402
from research.v5_2.p1_syntax.p1_models import P1Model, RulePrior  # noqa: E402

RES_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "v5_2", "p1_syntax")
CK_DIR = r"E:\cinar_cikti\v5_2\p1"


def metrics_from(preds_op, preds_cnt, b):
    """preds_*: (B,T) long; b: pack çıktısı. Program başına ve olay düzeyinde sayımlar döndürür."""
    v = b["valid"] > 0
    out = defaultdict(float)
    B = b["ids"].shape[0]
    for i in range(B):
        m = v[i]
        ok_op = bool((preds_op[i][m] == b["op"][i][m]).all())
        ok_cnt = bool((preds_cnt[i][m] == b["cnt"][i][m]).all())
        out["n"] += 1
        out["seg_exact"] += float(ok_op and ok_cnt)
        out["seg_op"] += float(ok_op)
        out["seg_cnt"] += float(ok_cnt)
        pc, lc = preds_cnt[i][m], b["cnt"][i][m]
        out["endif_tp"] += float(torch.minimum(pc, lc).sum())
        out["endif_pred"] += float(pc.sum())
        out["endif_true"] += float(lc.sum())
        po, lo = preds_op[i][m], b["op"][i][m]
        out["op_tp"] += float(((po == lo) & (lo != 0)).sum())
        out["op_pred"] += float((po != 0).sum())
        out["op_true"] += float((lo != 0).sum())
        for val in lc[lc > 0].unique().tolist():
            sel = lc == val
            out[f"cnt_ok_{val}"] += float((pc[sel] == val).sum())
            out[f"cnt_n_{val}"] += float(sel.sum())
    return out


def finalize(acc):
    n = acc["n"]
    r = {k: round(100 * acc[k] / n, 2) for k in ("seg_exact", "seg_op", "seg_cnt")}
    r["endif_precision"] = round(100 * acc["endif_tp"] / max(1, acc["endif_pred"]), 2)
    r["endif_recall"] = round(100 * acc["endif_tp"] / max(1, acc["endif_true"]), 2)
    r["op_precision"] = round(100 * acc["op_tp"] / max(1, acc["op_pred"]), 2)
    r["op_recall"] = round(100 * acc["op_tp"] / max(1, acc["op_true"]), 2)
    r["cnt_acc_by_value"] = {int(k.split("_")[-1]): round(100 * acc[k] / acc["cnt_n_" + k.split("_")[-1]], 2)
                             for k in sorted(acc) if k.startswith("cnt_ok_")}
    r["n"] = int(n)
    return r


@torch.no_grad()
def evaluate(model, tk, split, n, rule=None, bs=16):
    res = {}
    for reg in PD.EVAL_REGIMES:
        samples = PD.eval_set(split, reg, n)
        rs = sorted([PD.render(s, tk) for s in samples], key=lambda r: len(r["ids"]))
        acc = defaultdict(float)
        for off in range(0, n, bs):
            b = PD.pack(rs[off:off + bs])
            if rule is not None:
                pc = torch.tensor([rule.counts(r["ids"]) + [0] * (b["ids"].shape[1] - len(r["ids"])) for r in rs[off:off + bs]])
                po = b["op"].clone()          # kural yalnız sayım üretir; op doğru kabul edilir (raporda belirtilir)
            else:
                op_lp, cnt_lp = model(b["ids"], b["valid"])
                po, pc = op_lp.argmax(-1), cnt_lp.argmax(-1)
            for k, v in metrics_from(po, pc, b).items():
                acc[k] += v
        res[reg] = finalize(acc)
        res[reg]["mean_tokens"] = round(sum(len(r["ids"]) for r in rs) / n, 1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["flat", "flat_cov", "softstack", "counter", "counter_ctx", "counter2", "counter2_ctx", "rule"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--B", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--ev_w", type=float, default=10.0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--n_val", type=int, default=128)
    ap.add_argument("--n_test", type=int, default=256)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--tag", default="")
    ap.add_argument("--aux_w", type=float, default=0.0, help="Ek 2: sayaç (c,p) ara gözetim ağırlığı")
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--n_layers", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    skip = os.path.join(RES_DIR, f"SKIP_{a.variant}{a.tag}_s{a.seed}")
    if os.path.exists(skip):          # DESIGN Ek 1: kaynak kısıtı nedeniyle koşulmayan (kapı dışı) koşular
        print("SKIP (DESIGN Ek 1):", open(skip, encoding="utf-8").read().strip(), flush=True)
        return
    os.makedirs(RES_DIR, exist_ok=True)
    os.makedirs(CK_DIR, exist_ok=True)
    tk = DigitTokenizer()
    name = f"p1_{a.variant}{a.tag}_s{a.seed}"
    out = {"variant": a.variant, "seed": a.seed, "args": vars(a), "data_version": PD.VERSION}
    t0 = time.time()
    if a.variant == "rule":
        rule = RulePrior(tk)
        out["val"] = evaluate(None, tk, "val", a.n_val, rule=rule)
        out["test"] = evaluate(None, tk, "test", a.n_test, rule=rule)
        out["note"] = "Kural yalnız sayım üretir; op etiketleri doğru kabul edildi (seg_exact = seg_cnt)."
    else:
        torch.manual_seed(1000 + a.seed)
        vocab = PD.vocab_ids(tk)
        model = P1Model(a.variant, vocab, d=a.d, n=a.n_layers)
        out["vocab_size"] = len(vocab)
        unk = 0
        for reg in PD.EVAL_REGIMES:
            for smp in PD.eval_set("test", reg, a.n_test):
                unk += sum(int(t) not in set(vocab) for t in PD.render(smp, tk)["ids"])
        out["test_unk_tokens"] = unk
        out["params"] = sum(p.numel() for p in model.parameters())
        out["params_embedding"] = model.body.gom.weight.numel()
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * 0.5 * (1 + __import__("math").cos(__import__("math").pi * min(1.0, s / a.steps))))
        regime = "train_cov" if a.variant == "flat_cov" else "train"
        seen = set()
        hist = []
        for st in range(a.steps):
            samples = PD.train_batch(a.seed, st, a.B, regime)
            seen.update(s.hash for s in samples)
            b = PD.pack([PD.render(s, tk) for s in samples])
            aux = {} if a.aux_w > 0 else None
            op_lp, cnt_lp = model(b["ids"], b["valid"], aux)
            v = b["valid"]
            w_op = v * (1.0 + (a.ev_w - 1.0) * (b["op"] != 0).float())
            w_cnt = v * (1.0 + (a.ev_w - 1.0) * (b["cnt"] != 0).float())
            l_op = -(op_lp.gather(-1, b["op"].unsqueeze(-1)).squeeze(-1) * w_op).sum() / w_op.sum()
            l_cnt = -(cnt_lp.gather(-1, b["cnt"].unsqueeze(-1)).squeeze(-1) * w_cnt).sum() / w_cnt.sum()
            loss = l_op + l_cnt
            if aux:      # Ek 2: sayaç ara gözetimi (yalnız eğitim)
                l_aux = -((aux["c"].clamp_min(1e-6).log().gather(-1, b["c_lab"].unsqueeze(-1)).squeeze(-1)
                           + aux["p"].clamp_min(1e-6).log().gather(-1, b["p_lab"].unsqueeze(-1)).squeeze(-1)) * v).sum() / v.sum()
                loss = loss + a.aux_w * l_aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if st % 50 == 0 or st == a.steps - 1:
                print(f"st={st} loss_op={l_op.item():.4f} loss_cnt={l_cnt.item():.4f} T={b['ids'].shape[1]} {time.time()-t0:.0f}s", flush=True)
            if (st + 1) % a.eval_every == 0 and st + 1 < a.steps:
                model.eval()
                r = evaluate(model, tk, "val", 64)
                model.train()
                hist.append({"step": st + 1, "val64": {k: v["seg_exact"] for k, v in r.items()}})
                print("VAL", hist[-1], flush=True)
        model.eval()
        out["history"] = hist
        out["val"] = evaluate(model, tk, "val", a.n_val)
        out["test"] = evaluate(model, tk, "test", a.n_test)
        leak = {}
        for reg in PD.EVAL_REGIMES:
            hs = [s.hash for s in PD.eval_set("test", reg, a.n_test)]
            leak[reg] = sum(h in seen for h in hs)
        out["test_in_train"] = leak
        out["n_train_programs"] = len(seen)
        torch.save({"state_dict": model.state_dict(), "args": vars(a)}, os.path.join(CK_DIR, name + ".pt"))
    out["elapsed_s"] = round(time.time() - t0, 1)
    print("TEST", json.dumps({k: v["seg_exact"] for k, v in out["test"].items()}), flush=True)
    with open(os.path.join(RES_DIR, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("SAVED", name, out["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
