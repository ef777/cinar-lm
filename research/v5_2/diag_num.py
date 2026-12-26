r"""V5.2a teşhis (yalnız DOĞRULAMA kümesi): parser'ın sabit (imm) okuma doğruluğu — komut türü (SET/ADDI) ve değer aralığına göre."""
import argparse, json, os, sys
from collections import defaultdict
import torch
sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")), r"E:\code\turkce_llm\tok"]
from research.v5.v5g_bridge.bridge import DigitTokenizer, OP_NAMES, NUM_BITS
from research.v5_2 import v52_data as D
from research.v5_2.train_v52a import RES_DIR, load_lm
from research.v5_2.eval_v52a import load_variant
from research.v5_2.v52_model import lm_features

ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", default="v52a_A_bridge_pilot_s100")
ap.add_argument("--n", type=int, default=32); ap.add_argument("--device", default="cpu")
ap.add_argument("--regimes", default="iid,num_arith,num_held"); a = ap.parse_args()
dev = torch.device(a.device); tk = DigitTokenizer()
cfg, LM = load_lm(dev); LM.eval()
p, be = load_variant(a.ckpt, cfg["d"], cfg["n"] + 2, dev)
out = {}
with torch.no_grad():
    for reg in a.regimes.split(","):
        for fmt in D.FMTS:
            st = defaultdict(lambda: [0, 0])
            items = [D.render52(s, fmt, tk) for s in D.eval_set("val", reg, fmt, a.n)]
            for off in range(0, a.n, 16):
                b = D.pack52(items[off:off + 16])
                z, feats = lm_features(LM, b["ids"].to(dev))
                _a, lg = p(feats, b["valid"].to(dev))
                imm_pred = lg["imm"].argmax(-1).cpu()          # (B,T,6)
                val_pred = (imm_pred * (2 ** torch.arange(NUM_BITS))).sum(-1)
                for i in range(b["ids"].shape[0]):
                    for t in range(b["ids"].shape[1]):
                        o = int(b["op"][i, t])
                        if o < 0 or OP_NAMES[o] not in ("SET", "ADDI"):
                            continue
                        v = int(b["imm"][i, t])
                        key = f"{OP_NAMES[o]}_{'le15' if v <= 15 else 'gt15'}"
                        st[key][0] += int(int(val_pred[i, t]) == v)
                        st[key][1] += 1
                        if v > 15 and int(val_pred[i, t]) != v and st[key][1] - st[key][0] <= 3:
                            st[f"örnek_hata_{key}"] = st.get(f"örnek_hata_{key}", []) + [(v, int(val_pred[i, t]))]
            out[f"{fmt}_{reg}"] = {k: (round(100 * v[0] / v[1], 1), v[1]) if isinstance(v[0], int) and len(v) == 2 and not k.startswith("örnek") else v for k, v in st.items()}
            print(f"{fmt}_{reg}", out[f"{fmt}_{reg}"], flush=True)
os.makedirs(RES_DIR, exist_ok=True)
json.dump(out, open(os.path.join(RES_DIR, f"diag_num_{a.ckpt}.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
