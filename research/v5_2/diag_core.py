r"""V5.2a+ teşhis (yalnız DOĞRULAMA kümesi, LM yok): donmuş V5-A çekirdeğinin oracle paketlerle tavanı;
snap=0 (orijinal yumuşak durum) vs snap=1 (her olaydan sonra simpleks köşe yansıtması). Hata türü dökümü."""
import argparse, json, os, sys, time
from collections import Counter
import torch
sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")), r"E:\code\turkce_llm\tok"]
from research.v5.v5g_bridge.bridge import DigitTokenizer, OP_NAMES, NUM_BITS
from research.v5_2 import v52_data as D
from research.v5_2.v52_model import BackEnd, oracle_packets52
from research.v5_2.train_v52a import RES_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=128); ap.add_argument("--split", default="val")
ap.add_argument("--regimes", default="iid,len32,len64,len128,struct,num_arith,num_held")
ap.add_argument("--core_path", default=None); ap.add_argument("--tag", default="")
a = ap.parse_args()
tk = DigitTokenizer(); dev = torch.device("cpu")
kw = {"core_path": a.core_path} if a.core_path else {}
be = BackEnd("bridge", **kw).eval()
out = {}
for snap in (0, 1):
    be.core.snap = bool(snap)
    for reg in a.regimes.split(","):
        for fmt in D.FMTS:
            t0 = time.time(); ok = 0; n = 0; fails = Counter()
            samples = D.eval_set(a.split, reg, fmt, a.n)
            items = [D.render52(s, fmt, tk) for s in samples]
            for off in range(0, len(items), 64):
                b = D.pack52(items[off:off + 64])
                P = oracle_packets52(b)
                p_val, rows, _ = be.core_values(P, b["valid"].float(), None, None)
                ci = b["cevap"].view(-1, 1, 1).expand(-1, 1, 64)
                pred = p_val.gather(1, ci).squeeze(1).argmax(-1)
                hit = (pred == b["target"])
                ok += int(hit.sum()); n += len(hit)
                for i in torch.nonzero(~hit).flatten().tolist():
                    ops = sorted({OP_NAMES[int(o)] for o in b["op"][i] if int(o) > 0})
                    fails["+".join(o for o in ops if o in ("IF_GT", "IF_EQ", "ELSE", "SWAP", "COPY", "SUB"))] += 1
            key = f"snap{snap}_{fmt}_{reg}"
            out[key] = {"acc": round(100 * ok / n, 2), "n": n, "fail_ops": dict(fails.most_common(6)), "sn": round(time.time() - t0, 1)}
            print(key, out[key], flush=True)
os.makedirs(RES_DIR, exist_ok=True)
json.dump(out, open(os.path.join(RES_DIR, f"diag_core_{a.split}{a.tag}.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
