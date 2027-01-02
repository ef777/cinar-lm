r"""V6-0 Ek 10-S (teşhis, kapı değil): gövde öznitelikleri görülmemiş işlem fiillerinin türünü doğrusal olarak taşıyor mu?

Her öznitelik katmanı için (gömme, 12 blok, düşünme çıkışı) işlem fiilinin SON tokenındaki vektörden işlem türünü tahmin eden
sınıf-dengeli doğrusal sonda. Eğitim: Ek 10 eğitim çerçeveleri (yalnız eğitim fiilleri). Değerlendirme: ayrı eğitim-dağılımı
örnekleri + YALNIZ doğrulama aileleri V1 (free_val_ood) ve V2 (fr_val_iid). Test aileleri kullanılmaz.

  python research/v6/probe_verbs.py --device cpu
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys

import torch
import torch.nn.functional as F

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")), os.path.dirname(__file__)]
import diag_ek7 as G  # noqa: E402
from research.v5.v5a_execution.oracle import OP_NAMES  # noqa: E402
from research.v6 import nlvars_frames as FM  # noqa: E402

FR = G.FR
CLS = ["SET", "ADD", "SUB", "COPY", "SWAP"]


def op_labels(r, pos):
    """(konum, sınıf) — bildirimler hariç; azaltma, fiile çapalı geçici SET olayından (SUB olayı bir sonraki tokenda)."""
    nd = len(getattr(r, "decl_pos", []))
    out = []
    for i, (t, e) in enumerate(zip(pos, r.events)):
        n = OP_NAMES[e.op]
        if i < nd or n == "SUB":
            continue
        if n == "SET" and e.dst == FR.R_TMP:
            out.append((t, "SUB"))
        elif n == "ADDI":
            out.append((t, "ADD"))
        elif n in ("SET", "COPY", "SWAP"):
            out.append((t, n))
    return out


def val_items(tok, regime, n):
    out = []
    if regime in FM.REGIMES10:
        rng = random.Random(FM.SEED10["val"] + 1000 * FM.REGIMES10.index(regime))
        while len(out) < n:
            fname, *it = FM.sample10(rng, regime)
            try:
                out.append(FM.render10(tok, FM.FAM10[fname], *it)[0])
            except ValueError:
                pass
    else:
        rng = random.Random(FR.SEED["val"] + 1000 * FR.REGIMES.index(regime))
        while len(out) < n:
            fname, *it = FR.sample_free(rng, regime)
            try:
                out.append(FR.render_free(tok, FR.FAMILIES[fname], *it)[0])
            except ValueError:
                pass
    return [(r, G.wordend_pos(tok, r)) for r in out]


@torch.no_grad()
def collect(LM, items, dev, bs=16):
    X, y = [], []
    for off in range(0, len(items), bs):
        chunk = items[off:off + bs]
        b = G.D.to_dev(G.D.pack52([(r, [0]) for r, _ in chunk]), dev)
        _z, feats = G.lm_features(LM, b["ids"])
        fs = torch.stack([f.float() for f in feats], 0).cpu()   # (14, B, T, d)
        for i, (r, pos) in enumerate(chunk):
            for t, c in op_labels(r, pos):
                X.append(fs[:, i, t])
                y.append(CLS.index(c))
    return torch.stack(X, 1), torch.tensor(y)   # (14, N, d), (N,)


def fit_probe(X, y, wd=1e-3, steps=300):
    mu, sd = X.mean(0, keepdim=True), X.std(0, keepdim=True) + 1e-5
    Xn = (X - mu) / sd
    cnt = torch.bincount(y, minlength=len(CLS)).float()
    w_cls = (cnt.sum() / (len(CLS) * cnt.clamp_min(1)))
    W = torch.zeros(X.shape[1], len(CLS), requires_grad=True)
    bvec = torch.zeros(len(CLS), requires_grad=True)
    opt = torch.optim.LBFGS([W, bvec], lr=0.5, max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(Xn @ W + bvec, y, weight=w_cls) + wd * (W ** 2).sum()
        loss.backward()
        return loss

    with torch.enable_grad():
        opt.step(closure)
    return lambda Z: ((Z - mu) / sd) @ W.detach() + bvec.detach()


def per_class(pred, y):
    out = {}
    for k, c in enumerate(CLS):
        m = y == k
        if int(m.sum()):
            out[c] = round(100.0 * float((pred[m] == k).float().mean()), 1)
    out["all"] = round(100.0 * float((pred == y).float().mean()), 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n_train", type=int, default=768)
    ap.add_argument("--n_val", type=int, default=128)
    a = ap.parse_args()
    dev = torch.device(a.device)
    torch.manual_seed(0)
    tk = G.DigitTokenizer()
    cfg, LM = G.load_lm(dev)
    LM.eval()
    tr_items = [(r, r.ev_pos) for r, _ in FM.train_items(tk.tok, seed=0, st=10_000, B=a.n_train, name_rule=1, wordend=True)]
    ho_items = [(r, r.ev_pos) for r, _ in FM.train_items(tk.tok, seed=0, st=20_000, B=a.n_val, name_rule=1, wordend=True)]
    Xtr, ytr = collect(LM, tr_items, dev)
    Xho, yho = collect(LM, ho_items, dev)
    ev = {"train_dist": (Xho, yho)}
    for reg in ("free_val_ood", "fr_val_iid"):
        ev[reg] = collect(LM, val_items(tk.tok, reg, a.n_val), dev)
    print("olay sayıları:", {"train": len(ytr), **{k: len(v[1]) for k, v in ev.items()}},
          "eğitim sınıfları:", dict(collections.Counter(CLS[i] for i in ytr.tolist())), flush=True)
    res = {}
    for L in range(Xtr.shape[0]):
        f = fit_probe(Xtr[L], ytr)
        row = {k: per_class(f(X[L]).argmax(-1), y) for k, (X, y) in ev.items()}
        addsub = [row[r][c] for r in ("free_val_ood", "fr_val_iid") for c in ("ADD", "SUB") if c in row[r]]
        row["val_addsub_mean"] = round(sum(addsub) / max(len(addsub), 1), 1)
        res[f"L{L}"] = row
        print(f"L{L}", json.dumps(row, ensure_ascii=False), flush=True)
    best = max(res, key=lambda k: res[k]["val_addsub_mean"])
    v = res[best]["val_addsub_mean"]
    verdict = ("bilgi gövdede var, ayrıştırıcı kullanmıyor" if v >= 70 else
               "gövde bu fiillerin anlamını doğrusal olarak taşımıyor" if v < 40 else "kısmen")
    out = {"split": "val", "lm_sha256": os.environ.get("CINAR_LM_SHA256"), "n_events": {"train": len(ytr)},
           "layers": res, "best_layer": best, "best_val_addsub_mean": v, "verdict_rule": verdict}
    path = os.path.join(G.RES_DIR, "ek10s_probe_verbs_val.json")
    json.dump(out, open(path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("EN İYİ", best, v, "→", verdict)
    print(">>>", path)


if __name__ == "__main__":
    main()
