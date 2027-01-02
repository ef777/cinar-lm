r"""V6-0 Ek 10-S2 (teşhis, kapı değil): kökü-dışarıda-bırak doğrusal sonda.

Yalnız fiilin ayırt ettiği ortak çerçevelerde en küçük çiftler (ADD / SUB / SET). Her eğitim kökü için sonda kalan köklerle eğitilir,
dışarıdaki kökte ölçülür; ayrıca bütün eğitim kökleriyle eğitilip V1/V2 kökleri yalnız V1/V2 çerçeveleriyle ölçülür. Test aileleri
(T1–T4) kullanılmaz.

  python research/v6/probe_loro.py --device cpu
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import torch

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")), os.path.dirname(__file__)]
import diag_ek7 as G  # noqa: E402
import probe_verbs as PV  # noqa: E402
from research.v5_2.p8_integrated import nlvars_data as N  # noqa: E402
from research.v6 import nlvars_pool as PL  # noqa: E402

FR = G.FR
CLS = ["SET", "ADD", "SUB"]
F_TR, F_GEN, F_INTR = "{x.acc} {k} ^{V}", "{x.gen} değerini {k} ^{V}", "{x} {k} ^{V}"
# kök -> (sınıf, [(çerçeve, biçim), ...]); biçimler nlvars_frames eğitim sözlüğünden
TRAIN_STEMS = {
    "art": ("ADD", [(f, v) for f in (F_TR, F_GEN) for v in ("artır", "artıralım", "artırın")] + [(F_INTR, v) for v in ("artsın", "artırılsın")]),
    "yüksel": ("ADD", [(f, v) for f in (F_TR, F_GEN) for v in ("yükselt", "yükseltelim")] + [(F_INTR, v) for v in ("yükselsin", "yükseltilsin")]),
    "çoğal": ("ADD", [(f, v) for f in (F_TR, F_GEN) for v in ("çoğalt", "çoğaltalım")] + [(F_INTR, "çoğalsın")]),
    "azal": ("SUB", [(f, v) for f in (F_TR, F_GEN) for v in ("azalt", "azaltın")] + [(F_INTR, v) for v in ("azalsın", "azaltılsın")]),
    "düş": ("SUB", [(f, v) for f in (F_TR, F_GEN) for v in ("düşür", "düşürelim")] + [(F_INTR, v) for v in ("düşsün", "düşürülsün")]),
    "eksil": ("SUB", [(f, v) for f in (F_TR, F_GEN) for v in ("eksilt", "eksiltelim")] + [(F_INTR, "eksilsin")]),
    "yap": ("SET", [(f, v) for f in (F_TR, F_GEN) for v in ("yap", "yapalım")]),
    "ayarla": ("SET", [(f, v) for f in (F_TR, F_GEN) for v in ("olarak ayarla", "olarak ayarlayalım")]),
    "güncelle": ("SET", [(f, "olarak güncelle") for f in (F_TR, F_GEN)]),
    "ol": ("SET", [(F_INTR, "olsun")]),
}
# V1/V2 kökleri, YALNIZ V1/V2'deki çerçevelerle (nlvars_free V1, nlvars_frames V2)
VAL_STEMS = {
    "büyüt (V1)": ("ADD", [(F_TR, "büyüt")]),
    "küçült (V1)": ("SUB", [(F_TR, "küçült")]),
    "fazlalaştır (V2)": ("ADD", [(F_TR, "fazlalaştır")]),
    "indir (V2)": ("SUB", [(F_TR, "indir")]),
    "belirle (V2)": ("SET", [("{x.acc} {k} olarak ^belirleyelim", None), ("{x.gen} değerini {k} olarak ^belirle", None)]),
}


def sentences(tok, rng, stems, per=30):
    names = [n for n in N.POOL if n == "x" or n in FR._LV]
    out = []
    for stem, (cls, forms) in stems.items():
        for frame, verb in forms:
            pat = frame if verb is None else frame.replace("{V}", verb)
            made = 0
            while made < per:
                vs = rng.sample(names, 3)
                t = FR._Txt()
                for v in vs[1:]:
                    t.put("{x} {k} olsun, ", x=v, k=rng.randint(0, 9))
                t.put(pat, x=vs[0], k=rng.randint(1, 9))
                t.s += "."
                try:
                    ids, owner = N.char_to_tok(tok, t.s)
                except ValueError:
                    continue
                c = PL.word_end_char(t.s, t.anchor[-1])
                pos = 1 + owner[c]
                pre = 1 + owner[t.anchor[-1] - 2]      # fiilden önceki token (sayı) — bağlam denetimi
                out.append(dict(ids=[FR.SORU_TOK] + ids, pos=pos, pre=pre, cls=CLS.index(cls), stem=stem))
                made += 1
    return out


@torch.no_grad()
def feats_for(LM, items, dev, bs=32):
    X, Xp = [], []
    for off in range(0, len(items), bs):
        ch = items[off:off + bs]
        T = max(len(it["ids"]) for it in ch)
        ids = torch.zeros(len(ch), T, dtype=torch.long)
        for i, it in enumerate(ch):
            ids[i, : len(it["ids"])] = torch.tensor(it["ids"])
        _z, fs = G.lm_features(LM, ids.to(dev))
        fs = [f.float().cpu() for f in fs]
        nf = [f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + 1e-6) for f in fs]
        mix = sum(nf) / len(nf)
        stack = torch.stack(fs + [mix], 0)                 # (15, B, T, d)
        for i, it in enumerate(ch):
            X.append(stack[:, i, it["pos"]])
            Xp.append(stack[:, i, it["pre"]])
    return torch.stack(X, 1), torch.stack(Xp, 1)


def acc(f, X, y):
    return round(100.0 * float((f(X).argmax(-1) == y).float().mean()), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--per", type=int, default=30)
    ap.add_argument("--out", default="ek10s2_probe_loro.json")
    a = ap.parse_args()
    dev = torch.device(a.device)
    torch.manual_seed(0)
    rng = random.Random(8_655_555)
    tk = G.DigitTokenizer()
    _cfg, LM = G.load_lm(dev)
    LM.eval()
    tr = sentences(tk.tok, rng, TRAIN_STEMS, a.per)
    va = sentences(tk.tok, rng, VAL_STEMS, a.per)
    X, Xp = feats_for(LM, tr, dev)
    V, _Vp = feats_for(LM, va, dev)
    y = torch.tensor([it["cls"] for it in tr])
    yv = torch.tensor([it["cls"] for it in va])
    st = [it["stem"] for it in tr]
    sv = [it["stem"] for it in va]
    PV.CLS[:] = CLS                                       # fit_probe sınıf sayısını CLS'den alır
    names = [f"L{i}" for i in range(X.shape[0] - 1)] + ["mix"]
    res = {}
    for L, nm in enumerate(names):
        row = {"loro": {}, "val": {}}
        for stem in TRAIN_STEMS:
            m = torch.tensor([s != stem for s in st])
            f = PV.fit_probe(X[L][m], y[m])
            row["loro"][stem] = acc(f, X[L][~m], y[~m])
        f_all = PV.fit_probe(X[L], y)
        for stem in VAL_STEMS:
            m = torch.tensor([s == stem for s in sv])
            row["val"][stem] = acc(f_all, V[L][m], yv[m])
        addsub = [row["loro"][s] for s, (c, _) in TRAIN_STEMS.items() if c in ("ADD", "SUB")]
        row["loro_addsub_mean"] = round(sum(addsub) / len(addsub), 1)
        row["loro_set_mean"] = round(sum(row["loro"][s] for s, (c, _) in TRAIN_STEMS.items() if c == "SET") / 4, 1)
        row["val_mean"] = round(sum(row["val"].values()) / len(row["val"]), 1)
        res[nm] = row
        print(nm, json.dumps(row, ensure_ascii=False), flush=True)
    best = max([n for n in names if n != "mix"], key=lambda n: res[n]["loro_addsub_mean"])
    Lb = names.index(best)
    ctrl = {}
    for stem in TRAIN_STEMS:
        m = torch.tensor([s != stem for s in st])
        f = PV.fit_probe(Xp[Lb][m], y[m])
        ctrl[stem] = acc(f, Xp[Lb][~m], y[~m])
    ctrl_addsub = round(sum(ctrl[s] for s, (c, _) in TRAIN_STEMS.items() if c in ("ADD", "SUB")) / 6, 1)
    b, mx = res[best]["loro_addsub_mean"], res["mix"]["loro_addsub_mean"]
    verdict = ("bilgi gövdede ve karışımda var; darboğaz ayrıştırıcının kendisi" if b >= 70 and mx >= 70 else
               "düz karışım bilgiyi seyreltiyor" if b >= 70 and mx < 50 else
               "gövde fiil sınıfını doğrusal olarak genellemiyor" if b < 40 else "kısmen")
    out = {"split": "train-lexicon LORO + V1/V2", "lm_sha256": os.environ.get("CINAR_LM_SHA256"),
           "n": {"train": len(tr), "val": len(va)}, "layers": res, "best_layer": best,
           "control_pre_verb_token": {"layer": best, "loro": ctrl, "loro_addsub_mean": ctrl_addsub},
           "verdict_rule": verdict}
    path = os.path.join(G.RES_DIR, a.out)
    json.dump(out, open(path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("EN İYİ", best, b, "mix", mx, "denetim(önceki token)", ctrl_addsub, "→", verdict)
    print(">>>", path)


if __name__ == "__main__":
    main()
