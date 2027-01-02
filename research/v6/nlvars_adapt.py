r"""V6-0 Ek 14: uyarlanır çapa (Ek 12 verisinin aynısı; olay yalnız BELİRSİZ kök tokenlarında bir token sağa).

Ek 13 (`nlvars_post.py`, §5.14): olayı her sözcükte bir token sağa kaydırmak yalın " artır"/" ekle" okumasını düzeltti
(görülen ailelerde F1 artırma 0 → 83–86), ama yeni hata getirdi. Kaymış olay sık sık sonraki sözcüğün başına, çoğu kez bir
değişken adına düşüyor (eğitim verisinde çıkarmanın ikinci olayı %74,8, bildirimler %9,9; `diag_nextname.py`). Bu yüzden
bildirim hedefi ve çıkarma bozuldu.

Ek 14 kaymayı yalnız gerektiği yerde yapar. Çapa sözcüğünün son tokenı `ambig_tokens.json` listesindeyse olay bir token sağa
gider; liste yalnız eğitim üretecinden, koşudan ÖNCE çıkarıldı (`make_ambig.py`). Listedekiler hem sözcük sonu hem iç token olarak
geçen tokenlardır (" artır" | "ıp"). Değilse olay Ek 12'deki gibi sözcük sonu tokenında kalır. Çıkarma (SET r6 = −k, ardından SUB)
yine bir sonraki tokene gider. Metinler, rastgele akış ve değerlendirme kümeleri Ek 12 / Ek 13 ile aynıdır.
"""
from __future__ import annotations

import json
import os
import random
from typing import List

from research.v5_2.p8_integrated import nlvars_data as N
from research.v6 import nlvars_frames as FM
from research.v6 import nlvars_free as FR
from research.v6 import nlvars_lex as LX
from research.v6 import nlvars_pool as PL

eval_items = LX.eval_items
REGIMES12 = LX.REGIMES12
with open(os.path.join(os.path.dirname(__file__), "ambig_tokens.json"), encoding="utf-8") as _f:
    AMBIG = frozenset(json.load(_f)["ids"])


def finish_adapt(tok, text, evs, decl_chars, qreg, name_chars, ans):
    """`nlvars_frames._finish` ile aynı; olay = sözcük sonu tokenı, o token belirsizse (+1)."""
    from research.v5.v5g_bridge.bridge import Rendered
    ids, owner = N.char_to_tok(tok, text)
    pos: List[int] = []
    for where, _e in evs:
        if isinstance(where, tuple):
            pos.append(pos[where[1]] + 1)
        else:
            k = owner[PL.word_end_char(text, where)]
            pos.append(1 + k + (1 if int(ids[k]) in AMBIG else 0))
    if len(set(pos)) != len(pos) or pos != sorted(pos) or pos[-1] > len(ids):
        raise ValueError("olay token çakışması")
    r = Rendered(text=text, ids=[FR.SORU_TOK] + ids + [FR.CEVAP_TOK], ev_pos=pos, events=[e for _, e in evs],
                 target=ans, query_reg=qreg, n_regs=max(4, len(decl_chars)))
    r.decl_pos = [1 + owner[c] for c in decl_chars]
    r.name_pos = [1 + owner[c] for c in name_chars]
    return r, [int(i) for i in tok.kodla(str(ans))] + [FR.SON_TOK]


def train_items(tok, seed: int, st: int, B: int, name_rule=None):
    """Eğitim (Ek 14): `nlvars_lex.train_items` ile AYNI rastgele akış ve metinler; uyarlanır çapa."""
    rng = random.Random(LX.SEED12["val"] - 555_555 + 100_003 * seed + st)
    out: List = []
    while len(out) < B:
        vnames, n = rng.sample(N.POOL, rng.choice(FM.TRAIN_NVARS)), rng.randint(2, 5)
        init, ops, q, ans = FR.gen_vars_nowrap(rng, n, vnames)
        try:
            r = finish_adapt(tok, *LX.build_lex(rng, vnames, init, ops, q), ans)
        except ValueError:
            continue
        if name_rule is None or FR.names_ok(r[0], name_rule):
            out.append(r)
    return out
