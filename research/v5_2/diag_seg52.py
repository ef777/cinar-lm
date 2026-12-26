r"""V5.2a/V5.2a+ teşhis (yalnız DOĞRULAMA kümesi): struct ailelerinde olay segmentasyonu hataları (kaçan / fazladan / yanlış op),
Python girinti bağlamına göre (ENDIF sayısı aynı token dizisinde kaç kat azalma). Arg: --ckpt v52a_A_bridge_s0"""
import argparse, json, os, sys
from collections import Counter, defaultdict
import torch
sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")), r"E:\code\turkce_llm\tok"]
from research.v5.v5g_bridge.bridge import DigitTokenizer, OP_NAMES
from research.v5_2 import v52_data as D
from research.v5_2.train_v52a import RES_DIR, load_lm
from research.v5_2.eval_v52a import load_variant
from research.v5_2.v52_model import lm_features, NOP

ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", default="v52a_A_bridge_s0"); ap.add_argument("--n", type=int, default=64)
ap.add_argument("--fmt", default="python"); ap.add_argument("--device", default="cpu"); a = ap.parse_args()
dev = torch.device(a.device); tk = DigitTokenizer()
cfg, LM = load_lm(dev); LM.eval()
p, be = load_variant(a.ckpt, cfg["d"], cfg["n"] + 2, dev)
fam_ok = defaultdict(lambda: [0, 0]); miss = Counter(); extra = Counter(); wrong = Counter()
samples = D.eval_set("val", "struct", a.fmt, a.n)
with torch.no_grad():
    for off in range(0, a.n, 16):
        ss = samples[off:off + 16]
        b = D.pack52([D.render52(s, a.fmt, tk) for s in ss])
        z, feats = lm_features(LM, b["ids"].to(dev))
        _a, lg = p(feats, b["valid"].to(dev))
        pred = lg["op"].argmax(-1).cpu()
        for i, s in enumerate(ss):
            lab = b["op"][i]; ok = True
            ids = b["ids"][i].tolist()
            for t in range(len(ids)):
                if b["valid"][i, t] == 0: continue
                l, pr = int(lab[t]), int(pred[i, t])
                if l == pr or (l < 0 and pr == NOP): continue
                ok = False
                ctx = repr(tk.tok.coz(ids[max(1, t - 2):t + 1])) if all(48 <= x or x < 64000 for x in ids[max(1, t - 2):t + 1]) else ""
                if l > 0 and pr == NOP: miss[(s.family, OP_NAMES[l])] += 1
                elif l in (NOP, -100) and pr != NOP: extra[(s.family, OP_NAMES[pr])] += 1
                else: wrong[(s.family, OP_NAMES[l], OP_NAMES[pr])] += 1
            fam_ok[s.family][0] += int(ok); fam_ok[s.family][1] += 1
out = {"ckpt": a.ckpt, "fmt": a.fmt, "seg_by_family": {k: f"{100*x/y:.1f}% (n={y})" for k, (x, y) in fam_ok.items()},
       "missed": {str(k): v for k, v in miss.most_common(10)}, "extra": {str(k): v for k, v in extra.most_common(10)},
       "wrong_op": {str(k): v for k, v in wrong.most_common(10)}}
print(json.dumps(out, indent=1, ensure_ascii=False))
json.dump(out, open(os.path.join(RES_DIR, f"diag_seg_struct_{a.ckpt}_{a.fmt}.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
