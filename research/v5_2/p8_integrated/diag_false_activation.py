r"""P8 tanı: köprü AÇIK iken doğal dil (NL_OOD) sorularında yanlış işlemci etkinliği.

regress_v52a ile AYNI sorular (evaluate_nl_suite: rng 770999, NL_DOMAINS sırası, alan başına 50, ood=True). Her soru için köprü açık/kapalı
açgözlü cevap + istem üzerinde kapı (sigmoid gate_logit) ve olay (p_NOP < 0,5) istatistikleri; cevap konumunda (CEVAP_TOK) kapı ve
‖inj‖/‖z‖. Çıktı: results/v5_2/p8_integrated/diag_false_act_<model>.json (soru düzeyi + özet).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import torch

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path[:0] = [REPO_DIR, r"E:\code\turkce_llm\tok"]

from ekintok import Tokenizer  # noqa: E402
from cinar_sohbet import CEVAP_TOK, SORU_TOK  # noqa: E402
from research.v4.v4_lm.nl_tasks import sample_nl_example  # noqa: E402
from research.v4.v4_lm.train_small_lm import NL_DOMAINS, greedy_answer  # noqa: E402
from research.v5.v5g_bridge.bridge import NOP, TOK_YOL  # noqa: E402
from research.v5_2.v52_model import OUT_W, build_v52, lm_features  # noqa: E402


def load_model(spec: str, dev):
    if spec.startswith("P:") or spec.startswith("PN:"):
        from research.v5_2.v52p_model import BackEndP, ParserP
        name = f"v52p_A_bridge_s{int(spec[2:])}" if spec.startswith("P:") else spec[3:]   # PN:<ad> (ör. P8b köprüsü)
        ck = torch.load(os.path.join(OUT_W, name + ".pt"), map_location="cpu", weights_only=False)
        ca = ck["args"]
        M = build_v52("bridge", device="cpu", d_a=ca["d_a"], n_a=ca["n_a"])
        if ca.get("symtab"):
            from research.v5_2.p8_integrated.symtab import make_parser_s
            M.parser = make_parser_s(M.lm_cfg["d"], M.lm_cfg["n"] + 2, ca)
        else:
            M.parser = ParserP(d_lm=M.lm_cfg["d"], n_feats=M.lm_cfg["n"] + 2, d=ca["d_a"], n=ca["n_a"])
        M.backend = BackEndP("bridge", d=ca["d_a"], d_lm=M.lm_cfg["d"], codec=ca.get("codec", "decimal"))
        mi, un = M.load_state_dict(ck["bridge"], strict=False)
        assert not un and not any(k.startswith(("parser.", "backend.")) for k in mi), (un, mi[:5])
        return M.to(dev)
    if spec.startswith("A:"):
        s = int(spec[2:])
        ck = torch.load(os.path.join(OUT_W, f"v52a_A_bridge_s{s}.pt"), map_location="cpu", weights_only=False)
        return build_v52("bridge", device=dev, bridge_sd=ck["bridge"], d_a=ck["args"]["d_a"], n_a=ck["args"]["n_a"])
    ck = torch.load(os.path.join(OUT_W, spec[2:] + ".pt"), map_location="cpu", weights_only=False)
    M = build_v52("bridge", device="cpu", d_a=ck["args"]["d_a"], n_a=ck["args"]["n_a"])
    M.load_state_dict(ck["model"], strict=True)
    return M.to(dev)


@torch.no_grad()
def activity(M, tok, prompt, dev):
    ids = [SORU_TOK] + list(tok.kodla(prompt.strip())) + [CEVAP_TOK]
    x = torch.tensor([ids], dtype=torch.long, device=dev)
    z, feats = lm_features(M, x)
    valid = torch.ones(x.shape, device=dev)
    a, plg = M.parser(feats, valid, ids=x) if hasattr(M.parser, "symtab") else M.parser(feats, valid)
    inj, aux = M.backend(a, plg, valid)
    g = torch.sigmoid(aux["gate_logit"].float())[0]
    p_nop = torch.softmax(plg["op"].float() * 6.0, dim=-1)[0, :, NOP]
    r = (inj[0, -1].float().norm() / z[0, -1].float().norm().clamp_min(1e-6)).item()
    return {"T": len(ids), "gate_mean": float(g.mean()), "gate_max": float(g.max()), "gate_open": int((g > 0.5).sum()),
            "gate_last": float(g[-1]), "events": int((p_nop < 0.5).sum()), "inj_ratio_last": r}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="P:0")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--domains", default=",".join(NL_DOMAINS))
    ap.add_argument("--min_events", type=int, default=0, help="P8a kanıt kapısı")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    dev = torch.device(a.device)
    tok = Tokenizer(TOK_YOL)
    M = load_model(a.model, dev)
    M.eval()
    M.backend.min_events = a.min_events
    rng = random.Random(770000 + 999)
    want = set(a.domains.split(","))
    items, t0 = [], time.time()
    for dom in NL_DOMAINS:
        for i in range(50):
            ex = sample_nl_example(rng, dom, ood=True)      # RNG sırası regress ile aynı kalsın diye her alan örneklenir
            if dom not in want or i >= a.n:
                continue
            rec = {"dom": dom, "i": i, "answer": ex.answer}
            for on in (True, False):
                M.bridge_on = on
                pred = greedy_answer(M, tok, ex.prompt, dev, max_new=10)
                pc = pred.split()[0].strip(".,;:") if pred.split() else ""
                rec["pred_on" if on else "pred_off"] = pred
                rec["ok_on" if on else "ok_off"] = int(pred == ex.answer or pc == ex.answer)
            M.bridge_on = True
            rec.update(activity(M, tok, ex.prompt, dev))
            items.append(rec)
        print(f"{dom} done ({time.time() - t0:.0f}s)", flush=True)
    summ = {}
    for dom in NL_DOMAINS:
        it = [r for r in items if r["dom"] == dom]
        if not it:
            continue
        n = len(it)
        summ[dom] = {"n": n, "acc_on": 100 * sum(r["ok_on"] for r in it) / n, "acc_off": 100 * sum(r["ok_off"] for r in it) / n,
                     "on_wrong_off_right": sum(r["ok_off"] and not r["ok_on"] for r in it),
                     "on_right_off_wrong": sum(r["ok_on"] and not r["ok_off"] for r in it),
                     "same_pred": sum(r["pred_on"] == r["pred_off"] for r in it),
                     "gate_mean": sum(r["gate_mean"] for r in it) / n, "gate_last": sum(r["gate_last"] for r in it) / n,
                     "frac_gate_open_any": sum(r["gate_open"] > 0 for r in it) / n, "events_mean": sum(r["events"] for r in it) / n,
                     "inj_ratio_last": sum(r["inj_ratio_last"] for r in it) / n}
    out = {"model": a.model, "device": a.device, "min_events": a.min_events, "elapsed_s": round(time.time() - t0, 1), "summary": summ, "items": items}
    od = os.path.join(REPO_DIR, "results", "v5_2", "p8_integrated")
    os.makedirs(od, exist_ok=True)
    fn = os.path.join(od, f"diag_false_act_{a.model.replace(':', '')}" + (f"_ev{a.min_events}" if a.min_events else "") + ".json")
    with open(fn, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(summ, ensure_ascii=False, indent=1), flush=True)
    print("SAVED", fn)


if __name__ == "__main__":
    main()
