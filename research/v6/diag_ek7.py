r"""V6-0 Ek 7 teşhisi (YALNIZ doğrulama kümesi; kapı değil): ayrıştırıcı serbest biçimde nerede yanılıyor?

Her ifade ailesi için: olay geri çağırma / kesinlik (işlem türü başına), gerçek olay konumunda dst / src1 / sabit doğruluğu,
tanım (sembol tablosu yazma) tespiti, sorgu yazmacı (q) doğruluğu. CPU'da da koşar (GPU'da eğitim sürerken).

  python research/v6/diag_ek7.py --tag _ek7 --seed 6 --device cpu --regimes free_seen_ood,free_val_ood --n 128
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys

import torch

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")), r"E:\code\turkce_llm\tok"]
from research.v5.v5a_execution.oracle import OP_NAMES  # noqa: E402
from research.v5.v5g_bridge.bridge import DigitTokenizer  # noqa: E402
from research.v5_2 import v52_data as D  # noqa: E402
from research.v5_2.eval_v52p import load_variant_p  # noqa: E402
from research.v5_2.p8_integrated.train_p8b import RES_DIR  # noqa: E402
from research.v5_2.train_v52a import load_lm  # noqa: E402
from research.v5_2.v52_model import NOP, lm_features  # noqa: E402
from research.v6 import nlvars_free as FR  # noqa: E402


def wordend_pos(tok, r):
    """Altın olay konumları, sözcük sonu çapasıyla (Ek 9): her çapa sözcüğünün son tokenına; SUB, kendinden önceki SET'in
    (geçici yazmaç) yeni konumunun bir sonrasına."""
    out = []
    for j, (p, e) in enumerate(zip(r.ev_pos, r.events)):
        if j and OP_NAMES[e.op] == "SUB" and p == r.ev_pos[j - 1] + 1:
            out.append(out[-1] + 1)
            continue
        q = p
        while q + 1 < len(r.ids) - 1:
            s = tok.coz([r.ids[q + 1]])
            if s and (s[0].isalpha() or s[0] == "'"):
                q += 1
            else:
                break
        out.append(q)
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_ek7")
    ap.add_argument("--seed", type=int, default=6)
    ap.add_argument("--regimes", default="free_seen_ood,free_val_ood")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--wordend", type=int, default=0,
                    help="Ek 9 (1): altın olay konumlarını sözcüğün son tokenına taşı (eğitimdeki çapa kuralıyla aynı ölçüm)")
    a = ap.parse_args()
    dev = torch.device(a.device)
    tk = DigitTokenizer()
    cfg, LM = load_lm(dev)
    LM.eval()
    p, be = load_variant_p(f"p8b_bridge{a.tag}_s{a.seed}", cfg["d"], cfg["n"] + 2, dev)
    out = {}
    for reg in a.regimes.split(","):
        rng = random.Random(FR.SEED["val"] + 1000 * FR.REGIMES.index(reg))
        fams = collections.defaultdict(list)
        while sum(len(v) for v in fams.values()) < a.n:
            fname, *it = FR.sample_free(rng, reg)
            fams[fname].append(FR.render_free(tk.tok, FR.FAMILIES[fname], *it))
        res = {}
        for fname, items in sorted(fams.items()):
            st = collections.defaultdict(lambda: [0, 0])
            for off in range(0, len(items), 32):
                chunk = items[off:off + 32]
                bc = D.pack52(chunk)
                b = D.to_dev(bc, dev)
                z, feats = lm_features(LM, b["ids"])
                _, lg = p(feats, b["valid"], ids=b["ids"])
                op = lg["op"].float().argmax(-1).cpu()
                dst, s1 = lg["dst"].float().argmax(-1).cpu(), lg["src1"].float().argmax(-1).cpu()
                imm = lg["imm_L"].float().argmax(-1).cpu()
                q = lg["q"].float().argmax(-1).cpu()
                dec = torch.sigmoid(lg["decl"].float()).cpu() > 0.5
                for i, (r, _ans) in enumerate(chunk):
                    gold = dict(zip(wordend_pos(tk.tok, r) if a.wordend else r.ev_pos, r.events))
                    pred = {t for t in range(len(r.ids)) if int(op[i, t]) != NOP}
                    for t, e in gold.items():
                        name = OP_NAMES[e.op]
                        st[f"recall_{name}"][1] += 1
                        hit = int(op[i, t]) == e.op
                        st[f"recall_{name}"][0] += int(hit)
                        if hit:
                            if name in ("SET", "COPY", "SWAP", "ADDI", "SUB"):
                                st[f"dst_{name}"][0] += int(int(dst[i, t]) == e.dst)
                                st[f"dst_{name}"][1] += 1
                            if name in ("COPY", "SWAP", "ADDI", "SUB"):
                                st[f"src1_{name}"][0] += int(int(s1[i, t]) == e.src1)
                                st[f"src1_{name}"][1] += 1
                            if name in ("SET", "ADDI"):
                                st[f"imm_{name}"][0] += int(int(imm[i, t]) == e.imm)
                                st[f"imm_{name}"][1] += 1
                    st["precision"][0] += len(pred & set(gold))
                    st["precision"][1] += len(pred)
                    st["all_events_exact"][0] += int(pred == set(gold) and all(int(op[i, t]) == e.op for t, e in gold.items()))
                    st["all_events_exact"][1] += 1
                    dp = set(getattr(r, "decl_pos", []))
                    pd_ = {t for t in range(len(r.ids)) if bool(dec[i, t])}
                    st["decl_exact"][0] += int(pd_ == dp)
                    st["decl_exact"][1] += 1
                    c = len(r.ids) - 1
                    st["q_reg"][0] += int(int(q[i, c]) == r.query_reg)
                    st["q_reg"][1] += 1
            res[fname] = {k: round(100.0 * v[0] / max(v[1], 1), 1) for k, v in sorted(st.items())}
            res[fname]["_n"] = len(items)
        out[reg] = res
        for fname, r in res.items():
            print(reg, fname, json.dumps(r, ensure_ascii=False), flush=True)
    path = os.path.join(RES_DIR, f"ek7_diag_val{a.tag}_s{a.seed}" + ("_wordend" if a.wordend else "") + ".json")
    json.dump({"tag": a.tag, "seed": a.seed, "split": "val", "n": a.n, "results": out},
              open(path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(">>>", path)


if __name__ == "__main__":
    main()
