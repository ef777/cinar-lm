r"""V6-0 Ek 13 teşhisi (kapı değil; yalnız EĞİTİM üreteçleri): sözcük sonu çapasında kök tokenı belirsizliği.

Ayrıştırıcı nedensel (sağ bağlam yok). Olay sözcüğün SON tokenına konunca, tek başına tam bir sözcük olan ve ardından ek tokenı da
gelebilen kök tokenlarında (" artır" | "ıp") o tokende olay olup olmadığı ancak sonraki tokende belli olur. Bu betik her eğitim
üretecinde (Ek 8 havuzu, Ek 10 çerçeveleri, Ek 11 çekimleri, Ek 12 sözlüğü; hepsi sözcük sonu çapasıyla) kök tokenlarının yüzde
kaçının sözcük sonu olduğunu ve o tokende olay etiketi bulunma oranını sayar.
  python research/v6/diag_wordend.py   → results/v6/v6_0/diag_seen/wordend_ambiguity.json
"""
from __future__ import annotations

import collections
import json
import os
import sys

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")), os.path.dirname(__file__)]
import diag_ek7 as G  # noqa: E402
from research.v6 import nlvars_frames as FM, nlvars_infl as NI, nlvars_lex as LX, nlvars_pool as NP  # noqa: E402

ROOTS = (" artır", " ekle", " yaz", " azalt", " kopyala", " değiştir", " yap", " ver", " ata", " çıkar", " eksilt")
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "results", "v6", "v6_0", "diag_seen", "wordend_ambiguity.json")


def main():
    tok = G.DigitTokenizer().tok

    def dec(i):
        try:
            return tok.decode([i]) if hasattr(tok, "decode") else tok.coz([i])
        except Exception:
            return " #"
    gens = {"ek8_pool_wordend": lambda st: NP.train_items(tok, 6, st, 32, wordend=True),
            "ek10_frames": lambda st: FM.train_items(tok, 6, st, 32, wordend=True),
            "ek11_infl": lambda st: NI.train_items(tok, 6, st, 32, wordend=True),
            "ek12_lex": lambda st: LX.train_items(tok, 6, st, 32, wordend=True)}
    res = {}
    for gname, g in gens.items():
        cnt = collections.defaultdict(collections.Counter)
        for st in range(40):
            for r, _t in g(st):
                toks = [dec(i) for i in r.ids]
                evp = set(int(p) for p in r.ev_pos)
                for i, s in enumerate(toks):
                    if s in ROOTS:
                        nxt = toks[i + 1] if i + 1 < len(toks) else " "
                        cnt[s]["final" if nxt[:1] in " ,.;:!?" else "suffix"] += 1
                        cnt[s]["ev_here"] += int(i in evp)
        res[gname] = {s.strip(): {"n": c["final"] + c["suffix"], "word_final_pct": round(100 * c["final"] / (c["final"] + c["suffix"]), 1),
                                  "event_here_pct": round(100 * c["ev_here"] / (c["final"] + c["suffix"]), 1)}
                      for s, c in cnt.items() if c["final"] + c["suffix"]}
        print(gname, json.dumps(res[gname], ensure_ascii=False), flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({"note": "yalnız eğitim üreteçleri (tohum 6, adım 0–39, 32 soru/adım); sözcük sonu çapası", "results": res},
              open(OUT, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(">>>", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
