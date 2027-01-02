r"""V6-0 Ek 13 teşhisi (kapı değil; yalnız EĞİTİM üreteçleri): olay tokenı bir değişken adının tokenına mı düşüyor?

Ek 12 (sözcük sonu çapası), Ek 13 (sözcük sonrası çapası) ve Ek 14 (uyarlanır çapa) eğitim üreteçlerinde, her işlem türü için olay konumunun bir ad
(bildirim ya da ad geçişi) tokenıyla çakışma oranı. Tohum 6, adım 0–29, 32 soru/adım.
  python research/v6/diag_nextname.py   → results/v6/v6_0/diag_seen/event_on_name.json
"""
import collections
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [ROOT, os.path.dirname(__file__)]
import diag_ek7 as G  # noqa: E402
from research.v5_2.p8_integrated import nlvars_data as N  # noqa: E402
from research.v6 import nlvars_adapt as LA, nlvars_lex as LX, nlvars_post as LP  # noqa: E402

OUT = os.path.join(ROOT, "results", "v6", "v6_0", "diag_seen", "event_on_name.json")


def main():
    tok = G.DigitTokenizer().tok
    opn = {v: k for k, v in N.OP2ID.items()}
    res = {}
    for name, gen in (("ek12_wordend", lambda st: LX.train_items(tok, 6, st, 32, wordend=True)),
                      ("ek13_post", lambda st: LP.train_items(tok, 6, st, 32)),
                      ("ek14_adapt", lambda st: LA.train_items(tok, 6, st, 32))):
        c = collections.defaultdict(collections.Counter)
        for st in range(30):
            for r, _a in gen(st):
                names = set(int(p) for p in r.name_pos) | set(int(p) for p in r.decl_pos)
                for p, e in zip(r.ev_pos, r.events):
                    op = opn.get(int(e.op), str(e.op))
                    c[op]["n"] += 1
                    c[op]["at_name"] += int(int(p) in names)
        res[name] = {op: {"n": v["n"], "on_name_pct": round(100 * v["at_name"] / v["n"], 1)} for op, v in c.items()}
        print(name, json.dumps(res[name], ensure_ascii=False), flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({"note": "yalnız eğitim üreteçleri (tohum 6, adım 0–29, 32 soru/adım)", "results": res},
              open(OUT, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(">>>", OUT)


if __name__ == "__main__":
    main()
