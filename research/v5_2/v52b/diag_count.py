r"""V5.2b teşhis (DOĞRULAMA kümesi; test kullanılmaz): Python derin bloklarda çoklu kapanış sayımı neden tohuma bağlı çöküyor?

IndentScan bileşenleri ayrı ayrı ölçülür (bridge varyantı, tohum başına):
  * c (satır girintisi sayacı) ve p (önceki satır sayacı) argmax doğruluğu, etiket değerine göre (0, 1, 2, ≥3),
  * girinti artışı olan token'larda (c_lab[t] = c_lab[t−1] + 1) "+1" eyleminin seçilme oranı, yeni derinliğe göre,
  * sayım başı doğruluğu, gerçek sayıma göre (0, 1, 2, ≥3) ve "argmax p − argmax c = gerçek sayım" oranı,
  * yanlış kapanış oranı (gerçek sayım 0, tahmin > 0): token türü (girinti birimi / girintiden sonraki ilk token / diğer) × p−c.
Çıktı: results/v5_2/v52b/diag_count_val.json. Sonuç hükmünü değiştirmez; yalnız teşhis ve iterasyon-2 tasarımı içindir."""
import argparse
import json
import os
import sys
from collections import defaultdict

import torch

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")), r"E:\code\turkce_llm\tok"]
from research.v5.v5g_bridge.bridge import DigitTokenizer  # noqa: E402
from research.v5_2 import v52_data as D  # noqa: E402
from research.v5_2.train_v52a import load_lm  # noqa: E402
from research.v5_2.v52_model import lm_features  # noqa: E402
from research.v5_2.v52b import v52b_data as BD  # noqa: E402
from research.v5_2.v52b.eval_v52b import load_b  # noqa: E402
from research.v5_2.v52b.train_v52b import RES_DIR  # noqa: E402


def bucket(v: int) -> str:
    return str(v) if v < 3 else "3+"


@torch.no_grad()
def diag_seed(LM, tk, dev, seed, regimes, n, fmt, tag="", source="v52b"):
    p, _ = load_b(f"v52b_bridge{tag}_s{seed}", LM_CFG["d"], LM_CFG["n"] + 2, dev)
    cap = {}
    h = p.scan.register_forward_hook(lambda m, inp, out: cap.__setitem__("f", inp[0].detach()))
    acc = defaultdict(lambda: [0, 0])
    for reg in regimes:
        if source == "p3b":   # P3b doğrulama rejimleri (döngülü programlar), V5.2b başlangıç ağırlığıyla: devralma kontrolü
            from research.v5_2.p3_program import p3b_data as PB
            all_items = PB.eval_items("val", reg, fmt, n, tk)
        else:
            samples = BD.eval_set52b("val", reg, fmt, n, tk)
        for i in range(0, n, 8):
            if source == "p3b":
                b = D.to_dev(PB.pack_p3b(all_items[i:i + 8]), dev)
            else:
                items = [BD.render52b(s, fmt, tk) for s in samples[i:i + 8]]
                b = D.to_dev(BD.pack52b(items), dev)
            _, feats = lm_features(LM, b["ids"])
            _, lg = p(feats, b["valid"])
            f = cap["f"]
            act = torch.softmax(p.scan.act(f).float(), -1).argmax(-1)
            gate = torch.sigmoid(p.scan.gate(f).float()).squeeze(-1)
            shift = torch.softmax(p.scan.shift(f).float(), -1).argmax(-1)
            c_hat, p_hat = lg["_c"].argmax(-1), lg["_p"].argmax(-1)
            n_hat = lg["cnt"].argmax(-1)
            c_lab, p_lab, cnt, ids = b["c_lab"], b["p_lab"], b["cnt"], b["ids"]
            v = b["valid"] > 0
            act, gate, shift, c_hat, p_hat, n_hat = (x.cpu() for x in (act, gate, shift, c_hat, p_hat, n_hat))
            c_lab, p_lab, cnt, ids, v = (x.cpu() for x in (c_lab, p_lab, cnt, ids, v))   # XPU: token döngüsünde senkron yok
            B, T = c_lab.shape
            for bi in range(B):
                for t in range(T):
                    if not v[bi, t]:
                        continue
                    cl, pl, k = int(c_lab[bi, t]), int(p_lab[bi, t]), int(cnt[bi, t])
                    if cl >= 0:
                        a = acc[f"{reg}/c_acc/lab={bucket(cl)}"]
                        a[0] += int(c_hat[bi, t] == cl); a[1] += 1
                    if pl >= 0:
                        a = acc[f"{reg}/p_acc/lab={bucket(pl)}"]
                        a[0] += int(p_hat[bi, t] == pl); a[1] += 1
                    if t > 0 and cl >= 1 and int(c_lab[bi, t - 1]) == cl - 1:
                        a = acc[f"{reg}/inc_act_plus1/new_depth={bucket(cl)}"]
                        a[0] += int(act[bi, t] == 2); a[1] += 1
                    if k >= 0:
                        a = acc[f"{reg}/cnt_acc/true={bucket(k)}"]
                        a[0] += int(n_hat[bi, t] == k); a[1] += 1
                        if k >= 1:
                            a = acc[f"{reg}/p_minus_c_eq_true/true={bucket(k)}"]
                            a[0] += int(int(p_hat[bi, t]) - int(c_hat[bi, t]) == k); a[1] += 1
                            # it2 ek teşhisi: gerçek kapanışlarda (p−c) − sayım farkına göre doğruluk, kapı ve kaydırma seçimi
                            rel = (pl - cl) - k
                            rk = str(rel) if rel in (-1, 0, 1, 2) else ("<-1" if rel < -1 else ">2")
                            a = acc[f"{reg}/true_close/rel={rk}/cnt_acc"]
                            a[0] += int(n_hat[bi, t] == k); a[1] += 1
                            a = acc[f"{reg}/true_close/rel={rk}/gate_open"]
                            a[0] += int(gate[bi, t] >= 0.5); a[1] += 1
                            for si, sv in enumerate(p.scan.shifts):
                                a = acc[f"{reg}/true_close/rel={rk}/shift={sv}"]
                                a[0] += int(shift[bi, t] == si); a[1] += 1
                        if k == 0:
                            # yanlış kapanış (gerçek 0, tahmin > 0): token türü ve p−c farkına göre oran
                            tid, prv = int(ids[bi, t]), (int(ids[bi, t - 1]) if t > 0 else -1)
                            kind = "UNIT" if tid == BD.UNIT_ID else ("first_after_UNIT" if prv == BD.UNIT_ID else "other")
                            dlt = pl - cl
                            dkey = "<=0" if dlt <= 0 else ("1-2" if dlt <= 2 else "3+")
                            a = acc[f"{reg}/false_close/kind={kind}/p-c={dkey}"]
                            a[0] += int(n_hat[bi, t] > 0); a[1] += 1
                            if kind == "UNIT" and dlt == 1:
                                # eğitimde de görülen durum: sıfırı kapı mı (g<0,5) yoksa kaydırma mı (−1/−2) üretiyor?
                                a = acc[f"{reg}/UNIT_p-c=1/gate_closed"]
                                a[0] += int(gate[bi, t] < 0.5); a[1] += 1
                                for si, sv in enumerate(p.scan.shifts):
                                    a = acc[f"{reg}/UNIT_p-c=1/shift={sv}"]
                                    a[0] += int(shift[bi, t] == si); a[1] += 1
    h.remove()
    return {k: {"acc": round(100.0 * a[0] / max(1, a[1]), 2), "n": a[1]} for k, a in sorted(acc.items())}


def main():
    global LM_CFG
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--regimes", default="deep,cascade")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--fmt", default="python")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tag", default="")
    ap.add_argument("--source", default="v52b", choices=("v52b", "p3b"))
    ap.add_argument("--suffix", default="", help="çıktı dosya adı eki (ek teşhis; önceki dosyalar korunur)")
    args = ap.parse_args()
    dev = torch.device(args.device)
    tk = DigitTokenizer()
    LM_CFG, LM = load_lm(dev, T_max=2048)
    LM.eval()
    out = {"split": "val", "fmt": args.fmt, "n": args.n, "regimes": args.regimes, "tag": args.tag, "source": args.source, "seeds": {}}
    for s in [int(x) for x in args.seeds.split(",")]:
        out["seeds"][s] = diag_seed(LM, tk, dev, s, args.regimes.split(","), args.n, args.fmt, args.tag, args.source)
        print(f"seed {s}:", json.dumps(out["seeds"][s], ensure_ascii=False), flush=True)
    os.makedirs(RES_DIR, exist_ok=True)
    with open(os.path.join(RES_DIR, f"diag_count{args.tag}{'' if args.source == 'v52b' else '_' + args.source}_val_{args.fmt}{args.suffix}.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
