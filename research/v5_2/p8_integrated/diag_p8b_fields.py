r"""P8b teşhis (doğrulama kümesi; karar/seçim için DEĞİL): ayrıştırıcının olay token'larında alan doğruluğu (op, dst, src1, src2,
imm, sorgu yazmacı q) + tanımdan uzaklığa göre (≤64 / >64 token) kırılım + oracle-paket cevap doğruluğu (okuma katmanı tavanı).

  python research/v5_2/p8_integrated/diag_p8b_fields.py --ckpt p8b_bridge_s0 --n 128
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")), r"E:\code\turkce_llm\tok"]
from research.v5.v5g_bridge.bridge import DigitTokenizer  # noqa: E402
from research.v5_2 import v52_data as D  # noqa: E402
from research.v5_2.p8_integrated import nlvars_data as N  # noqa: E402
from research.v5_2.p8_integrated.diag_false_activation import load_model  # noqa: E402
from research.v5_2.train_v52a import answer_logits, answer_rows, gen_correct  # noqa: E402
from research.v5_2.v52_model import MODULUS, lm_features, oracle_packets52  # noqa: E402
from research.v5.v5g_bridge.bridge import NOP  # noqa: E402
from research.v5.v5a_execution.oracle import OP_NAMES  # noqa: E402

FIELDS = ("op", "dst", "src1", "src2")


@torch.no_grad()
def run(M, tk, reg, n, bs=32):
    items, _ = N.eval_items(tk, "val", reg, n)
    acc = {f: [0, 0] for f in FIELDS + ("imm", "q")}
    far = {f: [0, 0] for f in FIELDS}
    gen = {"model": 0, "oracle": 0}
    ordb = {}            # olay sırası kovası -> alan -> [doğru, toplam] (eğitim: ≤ 9 olay/program)
    seg = {"missed": 0, "extra": 0, "n_true": 0, "items_exact": 0, "missed_ord_ge9": 0, "extra_after_q": 0}
    by_op = {}           # betimsel (12-26 eki): gerçek op türüne göre [kaçan, toplam] + birkaç kaçan örnek
    ex = []
    for off in range(0, n, bs):
        chunk = items[off:off + bs]
        bc = D.pack52(chunk)
        rows = answer_rows(bc["y"])
        B = bc["ids"].shape[0]
        y_rows = bc["y"].reshape(-1).index_select(0, rows)
        z, feats = lm_features(M, bc["ids"])
        a, lg = M.parser(feats, bc["valid"], ids=bc["ids"]) if hasattr(M.parser, "symtab") else M.parser(feats, bc["valid"])
        for name, oP in (("model", None), ("oracle", oracle_packets52(bc))):
            inj, aux = M.backend(a, lg, bc["valid"], oracle_P=oP)
            gen[name] += int(gen_correct(answer_logits(M, z, inj, rows), y_rows, rows // bc["ids"].shape[1], B).sum())
        pnop = torch.softmax(lg["op"].float(), -1)[..., NOP].cpu()
        validc = bc["valid"].cpu()
        for i, (r, _) in enumerate(chunk):
            first = r.ev_pos[0]
            pred = set(torch.nonzero((pnop[i] < 0.5) & (validc[i] > 0), as_tuple=False).flatten().tolist())
            true = set(r.ev_pos)
            seg["n_true"] += len(true); seg["missed"] += len(true - pred); seg["extra"] += len(pred - true)
            seg["items_exact"] += int(pred == true)
            seg["missed_ord_ge9"] += sum(1 for j, p in enumerate(r.ev_pos) if j >= 9 and p not in pred)
            seg["extra_after_q"] += sum(1 for p in pred - true if p > max(true))
            for j, p in enumerate(r.ev_pos):
                on = OP_NAMES[int(bc["op"][i, p])] if int(bc["op"][i, p]) >= 0 else "?"
                b_ = by_op.setdefault(on, [0, 0]); b_[1] += 1
                if p not in pred:
                    b_[0] += 1
                    if len(ex) < 12:
                        ids = bc["ids"][i].tolist()
                        ex.append({"op": on, "ord": j, "tok": tk.coz([ids[p]]), "ctx": tk.coz(ids[max(0, p - 12):p + 3]),
                                   "p_nop": round(float(pnop[i, p]), 3)})
            for j, (p, e) in enumerate(zip(r.ev_pos, r.events)):
                isfar = (p - first) > 64
                ob = ordb.setdefault("ord<9" if j < 9 else "ord>=9", {f: [0, 0] for f in FIELDS})
                for f in FIELDS:
                    lab = int(bc[f][i, p])
                    if lab < 0:
                        continue
                    ok = int(lg[f][i, p].argmax()) == lab
                    acc[f][0] += ok; acc[f][1] += 1
                    ob[f][0] += ok; ob[f][1] += 1
                    if isfar:
                        far[f][0] += ok; far[f][1] += 1
                if int(bc["imm_bits"][i, p, 0]) >= 0:
                    acc["imm"][0] += int(lg["imm_L"][i, p].argmax()) == int(bc["imm"][i, p]) % MODULUS
                    acc["imm"][1] += 1
            c = int(bc["cevap"][i])
            acc["q"][0] += int(lg["q"][i, c].argmax()) == int(bc["query"][i]); acc["q"][1] += 1
    pct = lambda v: round(100.0 * v[0] / max(1, v[1]), 2)  # noqa: E731
    return {"n": n, "gen_model": round(100.0 * gen["model"] / n, 2), "gen_oracle_packets": round(100.0 * gen["oracle"] / n, 2),
            "field_acc": {f: pct(v) for f, v in acc.items()}, "field_acc_far_gt64": {f: pct(v) for f, v in far.items()},
            "n_far_events": far["op"][1], "field_acc_by_event_ordinal": {k: {f: pct(v) for f, v in d.items()} for k, d in ordb.items()},
            "n_by_ordinal": {k: d["op"][1] for k, d in ordb.items()}, "seg": seg,
            "missed_by_op": {k: v for k, v in sorted(by_op.items())}, "missed_examples": ex}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="p8b_bridge_s0")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--regimes", default="iid,ood,ood_len,ood_name")
    ap.add_argument("--out_suffix", default="", help="ayrı çıktı dosyası (eski sonucu ezmemek için)")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    M = load_model("PN:" + a.ckpt, torch.device("cpu")).eval()
    M.backend.min_events = 1
    tk = DigitTokenizer().tok
    out = {"ckpt": a.ckpt, "split": "val"}
    for reg in a.regimes.split(","):
        out[reg] = run(M, tk, reg, a.n)
        print(reg, json.dumps(out[reg]), flush=True)
    json.dump(out, open(os.path.join("results", "v5_2", "p8_integrated", f"diag_fields_{a.ckpt}{a.out_suffix}.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
