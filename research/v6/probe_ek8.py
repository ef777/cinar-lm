r"""V6-0 Ek 8 ön-teşhisi (kapı DEĞİL; YALNIZ doğrulama kümesi V1, test aileleri T1/T2 kullanılmaz): donmuş V6-0 gövdesinin
öznitelikleri görülmemiş Türkçe fiillerin işlem türünü doğrusal olarak taşıyor mu?

Olay konumlarında (tanım / atama / kopya / takas / artırma / azaltma-fiili) ve rastgele olay-dışı konumlarda (NOP) gövde
katman özniteliklerine doğrusal sınıflayıcı (lojistik, CPU) eğitilir:
  kaynak A = Ek 7 eğitim aileleri (nlvars_free F1–F5), kaynak B = Ek 8 bileşimsel havuz (nlvars_pool);
  değerlendirme = V1 doğrulama ailesi (free_val_ood), sınıf başına doğruluk.
A ≈ B ≈ düşük: bilgi gövdede doğrusal olarak yok. B >> A: çeşitlilik doğrusal okumayı genelleştiriyor (Ek 8 için olumlu işaret).

  python research/v6/probe_ek8.py --n_train 768 --n_val 256 --layers 0,6,12,13
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import torch
import torch.nn.functional as Fn

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")), r"E:\code\turkce_llm\tok"]
from research.v5.v5a_execution.oracle import OP2ID  # noqa: E402
from research.v5.v5g_bridge.bridge import DigitTokenizer  # noqa: E402
from research.v5_2 import v52_data as D  # noqa: E402
from research.v5_2.p8_integrated.train_p8b import RES_DIR  # noqa: E402
from research.v5_2.train_v52a import load_lm  # noqa: E402
from research.v5_2.v52_model import lm_features  # noqa: E402
from research.v6 import nlvars_free as FR, nlvars_pool as PL  # noqa: E402

CLASSES = ["NOP", "decl", "set", "copy", "swap", "add", "sub"]


AT = {"mode": "anchor", "tok": None}


def word_end(r, p):
    """p'deki çapa tokenının içinde bulunduğu sözcüğün SON tokenı (sonraki token harf ya da kesmeyle başlıyorsa devam)."""
    if AT["mode"] != "wordend":
        return p
    tok = AT["tok"]
    q = p
    while q + 1 < len(r.ids) - 1:
        s = tok.coz([r.ids[q + 1]])
        if s and (s[0].isalpha() or s[0] == "'"):
            q += 1
        else:
            break
    return q


def labels(r, rng):
    """(konum, sınıf) listesi: olay çapaları + 2 rastgele olay-dışı konum. SUB olayı (fiilden sonraki token) atlanır.
    --at wordend: her çapa, sözcüğünün son tokenına taşınır (nedensel gövde sözcüğün tamamını görmüş olur)."""
    decl = set(getattr(r, "decl_pos", []))
    out = []
    for p, e in zip(r.ev_pos, r.events):
        if e.op == OP2ID["SET"]:
            c = "decl" if p in decl else ("sub" if e.dst == FR.R_TMP else "set")
        elif e.op == OP2ID["COPY"]:
            c = "copy"
        elif e.op == OP2ID["SWAP"]:
            c = "swap"
        elif e.op == OP2ID["ADDI"]:
            c = "add"
        else:
            continue
        out.append((word_end(r, p), CLASSES.index(c)))
    used = set(r.ev_pos) | {word_end(r, p) for p in r.ev_pos}
    free = [t for t in range(1, len(r.ids) - 1) if t not in used]
    for t in rng.sample(free, min(2, len(free))):
        out.append((t, 0))
    return out


@torch.no_grad()
def collect(LM, items, layers, rng):
    X = {l: [] for l in layers}
    Y = []
    for off in range(0, len(items), 16):
        chunk = items[off:off + 16]
        b = D.pack52(chunk)
        _, feats = lm_features(LM, b["ids"])
        for i, (r, _a) in enumerate(chunk):
            for p, c in labels(r, rng):
                for l in layers:
                    X[l].append(feats[l][i, p].float())
                Y.append(c)
    return {l: torch.stack(v) for l, v in X.items()}, torch.tensor(Y)


def fit_eval(Xtr, Ytr, Xva, Yva, steps=400):
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-4
    Xtr, Xva = (Xtr - mu) / sd, (Xva - mu) / sd
    torch.manual_seed(0)
    W = torch.zeros(Xtr.shape[1], len(CLASSES), requires_grad=True)
    bvec = torch.zeros(len(CLASSES), requires_grad=True)
    opt = torch.optim.Adam([W, bvec], lr=1e-2, weight_decay=1e-3)
    for _ in range(steps):
        opt.zero_grad()
        Fn.cross_entropy(Xtr @ W + bvec, Ytr).backward()
        opt.step()
    pred = (Xva @ W + bvec).argmax(-1)
    tr_acc = float(((Xtr @ W + bvec).argmax(-1) == Ytr).float().mean() * 100)
    per, conf = {}, {}
    for k, name in enumerate(CLASSES):
        m = Yva == k
        if int(m.sum()):
            per[name] = round(float((pred[m] == k).float().mean() * 100), 1)
            conf[name] = {CLASSES[j]: int((pred[m] == j).sum()) for j in range(len(CLASSES)) if int((pred[m] == j).sum())}
    return {"train_acc": round(tr_acc, 1), "val_acc": round(float((pred == Yva).float().mean() * 100), 1), "val_per_class": per,
            "val_confusion": conf}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=768)
    ap.add_argument("--n_val", type=int, default=256)
    ap.add_argument("--layers", default="0,6,12,13")
    ap.add_argument("--at", default="anchor", choices=["anchor", "wordend"])
    a = ap.parse_args()
    torch.set_num_threads(4)
    dev = torch.device("cpu")
    tk = DigitTokenizer()
    cfg, LM = load_lm(dev)
    LM.eval()
    layers = [int(x) for x in a.layers.split(",")]
    AT["mode"], AT["tok"] = a.at, tk.tok
    rng = random.Random(0)
    src = {"A_ek7_aileler": [], "B_ek8_havuz": []}
    st = 1
    while len(src["A_ek7_aileler"]) < a.n_train:
        src["A_ek7_aileler"] += FR.train_items(tk.tok, 0, st, 16, name_rule=1)
        src["B_ek8_havuz"] += PL.train_items(tk.tok, 0, st, 16, name_rule=1)
        st += 1
    val, _ = FR.eval_items(tk.tok, "val", "free_val_ood", a.n_val)
    Xv, Yv = collect(LM, val, layers, random.Random(1))
    out = {"at": a.at, "n_train": a.n_train, "n_val": a.n_val, "layers": layers, "classes": CLASSES,
           "val_class_counts": {c: int((Yv == k).sum()) for k, c in enumerate(CLASSES)}, "results": {}}
    for name, items in src.items():
        Xt, Yt = collect(LM, items[:a.n_train], layers, random.Random(2))
        out["results"][name] = {}
        for l in layers:
            res = fit_eval(Xt[l], Yt, Xv[l], Yv)
            out["results"][name][f"L{l}"] = res
            print(name, f"L{l}", json.dumps({k: v for k, v in res.items() if k != "val_confusion"}, ensure_ascii=False),
                  "| add->", res["val_confusion"].get("add"), "| copy->", res["val_confusion"].get("copy"), flush=True)
    path = os.path.join(RES_DIR, "ek8_probe_val.json" if a.at == "anchor" else f"ek8_probe_val_{a.at}.json")
    json.dump(out, open(path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(">>>", path, "val sınıf sayıları", out["val_class_counts"])


if __name__ == "__main__":
    main()
