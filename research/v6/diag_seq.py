r"""V6-0 Ek 10 teşhisi (YALNIZ doğrulama aileleri; kapı değil, seçim değil): konumdan bağımsız olay dizisi hizalaması.

diag_ek7 olayları altın KONUMDA arar; çapa konumu değişince (ör. "x'in değeri 9" kalıbı sayıya, "yeni değeri 9 olsun"
kalıbı fiile çapalı) olay doğru olsa da "tanınmadı" sayılır. İşlemci için yalnız olayların SIRASI önemlidir. Bu betik
tahmin edilen olay dizisini (op≠NOP konumları, soldan sağa) altın diziyle difflib ile hizalar ve işlem başına
eşleşen / argümanı yanlış / eksik / fazla sayılarını verir.

  python research/v6/diag_seq.py --tag _ek10 --seed 6 --regimes free_val_ood,fr_val_iid,fr_val_ood --device cpu
"""
from __future__ import annotations

import argparse
import collections
import difflib
import json
import os
import random
import sys

import torch

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")), os.path.dirname(__file__)]
import diag_ek7 as G  # noqa: E402
from research.v5.v5a_execution.oracle import OP_NAMES  # noqa: E402
from research.v6 import nlvars_frames as FM  # noqa: E402

FR = G.FR


def items_for(tok, regime: str, n: int):
    """eval_items ile AYNI tohum ve sıra (doğrulama bölmesi), aile adlarıyla."""
    out = []
    if regime in FM.REGIMES10:
        assert regime.split("_")[1] == "val", "yalnız doğrulama aileleri"
        rng = random.Random(FM.SEED10["val"] + 1000 * FM.REGIMES10.index(regime))
        while len(out) < n:
            fname, *it = FM.sample10(rng, regime)
            try:
                out.append((fname, FM.render10(tok, FM.FAM10[fname], *it)))
            except ValueError:
                pass
    else:
        assert "val" in regime or "seen" in regime, "yalnız doğrulama / görülmüş aileler"
        rng = random.Random(FR.SEED["val"] + 1000 * FR.REGIMES.index(regime))
        while len(out) < n:
            fname, *it = FR.sample_free(rng, regime)
            try:
                out.append((fname, FR.render_free(tok, FR.FAMILIES[fname], *it)))
            except ValueError:
                pass
    return out


def ev_key(op, dst, s1, imm):
    name = OP_NAMES[op]
    if name == "SET":
        return (name, dst, None, imm)
    if name in ("COPY", "SWAP"):
        return (name, dst, s1, None)
    if name == "ADDI":
        return (name, dst, s1, imm)
    return (name, dst, s1, None)   # SUB (src2 = geçici yazmaç)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_ek10")
    ap.add_argument("--seed", type=int, default=6)
    ap.add_argument("--regimes", default="free_val_ood,fr_val_iid,fr_val_ood")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--weights", default=None, help="varsayılan p8b_bridge{tag}_s{seed}")
    a = ap.parse_args()
    dev = torch.device(a.device)
    tk = G.DigitTokenizer()
    cfg, LM = G.load_lm(dev)
    LM.eval()
    name = a.weights or f"p8b_bridge{a.tag}_s{a.seed}"
    p, _be = G.load_variant_p(name, cfg["d"], cfg["n"] + 2, dev)
    out = {}
    for reg in a.regimes.split(","):
        fam_items = collections.defaultdict(list)
        for fname, (r, _ans) in items_for(tk.tok, reg, a.n):
            fam_items[fname].append(r)
        res = {}
        for fname, items in sorted(fam_items.items()):
            st = collections.Counter()
            sub = collections.Counter()
            ex = []
            for off in range(0, len(items), 16):
                chunk = items[off:off + 16]
                b = G.D.to_dev(G.D.pack52([(r, [0]) for r in chunk]), dev)
                _z, feats = G.lm_features(LM, b["ids"])
                _, lg = p(feats, b["valid"], ids=b["ids"])
                opP = torch.softmax(lg["op"].float(), -1).cpu()
                op = opP.argmax(-1)
                dst, s1 = lg["dst"].float().argmax(-1).cpu(), lg["src1"].float().argmax(-1).cpu()
                imm = lg["imm_L"].float().argmax(-1).cpu()
                q = lg["q"].float().argmax(-1).cpu()
                for i, r in enumerate(chunk):
                    T = len(r.ids)
                    pred_pos = [t for t in range(T) if float(opP[i, t, G.NOP]) < 0.5]
                    pred = [ev_key(int(op[i, t]), int(dst[i, t]), int(s1[i, t]), int(imm[i, t])) for t in pred_pos]
                    gold = [ev_key(e.op, e.dst, e.src1, e.imm) for e in r.events]
                    st["items"] += 1
                    st["seq_exact"] += int(pred == gold)
                    st["q_ok"] += int(int(q[i, T - 1]) == r.query_reg)
                    sm = difflib.SequenceMatcher(a=[g[0] for g in gold], b=[x[0] for x in pred], autojunk=False)
                    for tag_, i1, i2, j1, j2 in sm.get_opcodes():
                        if tag_ == "equal":
                            for gi, pj in zip(range(i1, i2), range(j1, j2)):
                                g, x = gold[gi], pred[pj]
                                st[f"{g[0]}:aligned"] += 1
                                ok_d, ok_s = x[1] == g[1], (g[2] is None or x[2] == g[2])
                                ok_i = g[3] is None or g[3] < 0 or x[3] == g[3]
                                st[f"{g[0]}:args_ok"] += int(ok_d and ok_s and ok_i)
                                st[f"{g[0]}:dst_bad"] += int(not ok_d)
                                st[f"{g[0]}:src_bad"] += int(not ok_s)
                                st[f"{g[0]}:imm_bad"] += int(not ok_i)
                        else:
                            for gi in range(i1, i2):
                                st[f"{gold[gi][0]}:missing"] += 1
                            for pj in range(j1, j2):
                                st[f"{pred[pj][0]}:extra"] += 1
                            if tag_ == "replace":
                                for gi, pj in zip(range(i1, i2), range(j1, j2)):
                                    sub[f"{gold[gi][0]}->{pred[pj][0]}"] += 1
                    for g in gold:
                        st[f"{g[0]}:gold"] += 1
                    if pred != gold and len(ex) < 3:
                        ex.append(dict(text=r.text, gold=gold, pred=pred))
            row = {"_n": st["items"], "seq_exact": round(100 * st["seq_exact"] / st["items"], 1),
                   "q_ok": round(100 * st["q_ok"] / st["items"], 1)}
            for opn in ("SET", "COPY", "SWAP", "ADDI", "SUB"):
                gcount = st[f"{opn}:gold"]
                if gcount:
                    row[f"{opn}_found"] = round(100 * st[f"{opn}:aligned"] / gcount, 1)
                    row[f"{opn}_args_ok"] = round(100 * st[f"{opn}:args_ok"] / gcount, 1)
                    row[f"{opn}_dst_bad"] = st[f"{opn}:dst_bad"]
                if st[f"{opn}:extra"]:
                    row[f"{opn}_extra"] = st[f"{opn}:extra"]
            row["subst"] = dict(sub.most_common(6))
            row["examples"] = ex
            res[fname] = row
            short = {k: v for k, v in row.items() if k != "examples"}
            print(reg, fname, json.dumps(short, ensure_ascii=False), flush=True)
        out[reg] = res
    path = os.path.join(G.RES_DIR, f"ek10_seqdiag_val_{name}.json")
    json.dump({"weights": name, "split": "val", "n": a.n, "results": out}, open(path, "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    print(">>>", path)


if __name__ == "__main__":
    main()
