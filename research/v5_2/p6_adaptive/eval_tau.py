r"""P6 Ek 1 (iterasyon 2): yeniden hesap eşiği τ yalnız doğrulamadan; test bir kez. Yeniden eğitim yok.
Çıktı: results/v5_2/p6_adaptive/p6_tau_s{seed}.json"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from research.v5_2.p6_adaptive import tasks6 as T6  # noqa: E402
from research.v5_2.p6_adaptive.model6 import ReachReasoner  # noqa: E402
from research.v5_2.p6_adaptive.train_p6 import OUT, RES, T_CAP, rollout  # noqa: E402

TAUS = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99)


@torch.no_grad()
def collect(m, split, n):
    out = {}
    for reg in T6.EVAL_REGIMES:
        b = T6.eval_batch(split, reg, n)
        tgt = b["target"]
        a, s, h, ph, tr, _ = rollout(m, b, T_CAP, mode="adaptive")
        pv = torch.sigmoid(m.verify_logit(h, b, ph, tr))
        a_re, s_re, *_ = rollout(m, b, T_CAP, mode="adaptive")
        sel = (tgt < T6.UNREACH) & (tgt >= 2)
        inj_t = torch.where(sel, (tgt // 2).clamp_min(1), torch.full_like(tgt, -1))
        g = torch.Generator().manual_seed(12_345 + list(T6.REGIMES).index(reg))
        ai, si, hi, phi, tri, _ = rollout(m, b, T_CAP, mode="adaptive", inj_t=inj_t, gen=g)
        pvi = torch.sigmoid(m.verify_logit(hi, b, phi, tri))
        out[reg] = dict(tgt=tgt, a=a, s=s, pv=pv, a_re=a_re, s_re=s_re, sel=sel, ai=ai, si=si, pvi=pvi)
    return out


def score(d, tau):
    r = {}
    for reg, x in d.items():
        sel, tgt = x["sel"], x["tgt"]
        ok = x["a"] == tgt
        fa = x["pv"] < tau
        a_v = torch.where(fa, x["a_re"], x["a"])
        det = x["pvi"] < tau
        a_fix = torch.where(det, x["a_re"], x["ai"])
        ns = float(sel.sum())
        r[reg] = {"false_alarm_clean": round(100.0 * float(fa.float().mean()), 2),
                  "clean_verify_acc": round(100.0 * float((a_v == tgt).float().mean()), 2),
                  "corruption_rate": round(100.0 * float((ok & (a_v != tgt)).sum()) / max(1.0, float(ok.sum())), 2),
                  "clean_extra_steps": round(float(torch.where(fa, x["s_re"], torch.zeros_like(x["s_re"])).float().mean()), 2),
                  "inj_clean_acc_on_sel": round(100.0 * float((ok & sel).sum()) / ns, 2),
                  "inj_continue_acc": round(100.0 * float(((x["ai"] == tgt) & sel).sum()) / ns, 2),
                  "inj_verify_acc": round(100.0 * float(((a_fix == tgt) & sel).sum()) / ns, 2),
                  "inj_detect_rate": round(100.0 * float((det & sel).sum()) / ns, 2),
                  "inj_verify_steps": round(float((x["si"] + torch.where(det, x["s_re"], torch.zeros_like(x["s_re"])))[sel].float().mean()), 2)}
    return r


def main():
    torch.set_num_threads(2)
    tag = sys.argv[1] if len(sys.argv) > 1 else ""
    for seed in (0, 1, 2):
        ck = torch.load(os.path.join(OUT, f"p6_reach{tag}_s{seed}.pt"), weights_only=False)
        m = ReachReasoner(d=ck["args"]["d"], readout="reach")
        m.load_state_dict(ck["state_dict"])
        m.eval()
        dv = collect(m, "val", 512)
        sweep = {}
        best = None
        for tau in TAUS:
            sc = score(dv, tau)
            fa = sum(v["false_alarm_clean"] for v in sc.values()) / len(sc)
            iv = sum(v["inj_verify_acc"] for v in sc.values()) / len(sc)
            sweep[str(tau)] = {"mean_false_alarm": round(fa, 2), "mean_inj_verify": round(iv, 2)}
            if fa <= 5.0 and (best is None or iv > best[1]):
                best = (tau, iv)
        tau = best[0] if best else 0.5
        test = score(collect(m, "test", 512), tau)
        rec = {"seed": seed, "tau_selected_on_val": tau, "val_sweep": sweep, "test": test}
        json.dump(rec, open(os.path.join(RES, f"p6_tau{tag}_s{seed}.json"), "w", encoding="utf-8"), indent=1)
        print(seed, "tau", tau, {r: (v["inj_verify_acc"], v["inj_detect_rate"], v["false_alarm_clean"], v["corruption_rate"]) for r, v in test.items()}, flush=True)


if __name__ == "__main__":
    main()
