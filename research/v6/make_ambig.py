r"""V6-0 Ek 14: belirsiz kök tokenları listesi (yalnız EĞİTİM üreteci; kapı değil).

Ek 12 sözlük üretecinde (`nlvars_lex.train_items`, tohum 6/7/8, adım 0–199, 32 soru/adım) her çapa sözcüğünün tokenları sayılır.
Bir token hem bir çapa sözcüğünün SON tokenı hem de bir çapa sözcüğünün son OLMAYAN tokenı olarak geçiyorsa "belirsiz" sayılır:
nedensel ayrıştırıcı o tokende sözcüğün bitip bitmediğini göremez. Rakamlar 0..9 tek tokendır ve ayrı sayılır (hiç iç token değil).
  python research/v6/make_ambig.py   → research/v6/ambig_tokens.json (Ek 14 verisi bu dosyayı okur; koşudan ÖNCE sabitlenir)
"""
import collections
import json
import os
import random
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [ROOT, os.path.dirname(__file__)]
import diag_ek7 as G  # noqa: E402
from research.v5_2.p8_integrated import nlvars_data as N  # noqa: E402
from research.v6 import nlvars_frames as FM, nlvars_free as FR, nlvars_lex as LX, nlvars_pool as PL  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "ambig_tokens.json")
SEEDS, STEPS, B = (6, 7, 8), 200, 32


def word_span(text, c):
    """Çapa karakterinin sözcüğü: [baş, son] karakter (son = `nlvars_pool.word_end_char`)."""
    e = PL.word_end_char(text, c)
    b = c
    if text[c].isdigit():
        while b - 1 >= 0 and text[b - 1].isdigit():
            b -= 1
    else:
        while b - 1 >= 0 and (text[b - 1].isalpha() or text[b - 1] == "'"):
            b -= 1
    return b, e


def main():
    tok = G.DigitTokenizer().tok
    final, inner = collections.Counter(), collections.Counter()
    n_items = 0
    for seed in SEEDS:
        for st in range(STEPS):
            rng = random.Random(LX.SEED12["val"] - 555_555 + 100_003 * seed + st)   # Ek 12 / Ek 13 ile aynı akış
            got = 0
            while got < B:
                vnames, n = rng.sample(N.POOL, rng.choice(FM.TRAIN_NVARS)), rng.randint(2, 5)
                init, ops, q, ans = FR.gen_vars_nowrap(rng, n, vnames)
                text, evs, _d, _q, _names = LX.build_lex(rng, vnames, init, ops, q)
                ids, owner = N.char_to_tok(tok, text)
                for where, _e in evs:
                    if isinstance(where, tuple):
                        continue
                    b, e = word_span(text, where)
                    toks = sorted(set(owner[c] for c in range(b, e + 1)))
                    final[int(ids[toks[-1]])] += 1
                    for k in toks[:-1]:
                        inner[int(ids[k])] += 1
                got += 1
                n_items += 1

    def dec(i):
        return tok.coz([i])
    amb = sorted(i for i in final if i in inner)
    rows = [{"id": i, "tok": dec(i), "final": final[i], "inner": inner[i],
             "final_pct": round(100 * final[i] / (final[i] + inner[i]), 1)} for i in amb]
    rows.sort(key=lambda r: -(r["final"] + r["inner"]))
    for r in rows:
        print(r, flush=True)
    json.dump({"note": f"Ek 12 sözlük üreteci, tohum {SEEDS}, adım 0–{STEPS - 1}, {B} soru/adım ({n_items} soru); "
                       "belirsiz = hem çapa sözcüğünün son tokenı hem iç tokenı", "ids": amb, "rows": rows,
               "n_final_types": len(final), "n_inner_types": len(inner)},
              open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(">>>", OUT, len(amb), "belirsiz token")


if __name__ == "__main__":
    main()
