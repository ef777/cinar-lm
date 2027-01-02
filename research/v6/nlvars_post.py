r"""V6-0 Ek 13: sözcük SONRASI çapası (Ek 12 verisinin aynısı; yalnız olay konumu bir token sağa).

Teşhis (`research/v6/diag_wordend.py`, yalnız eğitim üreteçleri ve görülen ailelerin DOĞRULAMA bölmesi): ayrıştırıcı nedensel
(akış halka tamponu; sağ bağlam yok). Ek 9'dan beri olay, çapa sözcüğünün SON tokenına konuyor. Kök tokenı tek başına tam bir
sözcük olup ardından ek tokenı da gelebiliyorsa (" artır" | "ıp", " yaz" | "alım", " ekle" | "n" ...), o tokende "sözcük bitti mi"
sorusunun cevabı ancak SONRAKİ tokende görülür. Ek 11/12 verisinde bu kökler çoğunlukla ekli geçiyor (Ek 12'de " artır" %0 sözcük
sonu), ayrıştırıcı çoğunluk etiketini öğreniyor ve yalın biçimi ("r'yi 2 artır;") atlıyor: görülen ailelerde F1 artırma
Ek 8 %100 → Ek 9 83 → Ek 10 67 → Ek 11 0–11 → Ek 12 %0.

Bu modül Ek 12 üretecinin (`nlvars_lex.build_lex`) AYNI rastgele akışını kullanır (aynı tohum / adım → aynı metin); tek fark
olay konumu: çapa sözcüğünün son tokenından SONRAKİ token (nedensel ayrıştırıcı sözcüğün bittiğini görmüş olur). Çıkarma
(SET r6 = −k, ardından SUB) yine bir sonraki tokene gider. Sayı okuyucu (HornerReader) mandallı olduğu için sayı bir token
sonra da okunabilir (zaten fiil çapalı olaylarda birkaç token sonra okunuyor).

Değerlendirme kümeleri Ek 12 ile aynıdır (`nlvars_lex.eval_items`): köprü olay konumunu kendisi seçer, cevap doğruluğu çapa
kuralından bağımsızdır.
"""
from __future__ import annotations

import random
from typing import List

from research.v5_2.p8_integrated import nlvars_data as N
from research.v6 import nlvars_frames as FM
from research.v6 import nlvars_free as FR
from research.v6 import nlvars_lex as LX
from research.v6 import nlvars_pool as PL

eval_items = LX.eval_items
REGIMES12 = LX.REGIMES12


def finish_post(tok, text, evs, decl_chars, qreg, name_chars, ans):
    """`nlvars_frames._finish` ile aynı; olay konumu = çapa sözcüğünün son tokenı + 1."""
    from research.v5.v5g_bridge.bridge import Rendered
    ids, owner = N.char_to_tok(tok, text)
    pos: List[int] = []
    for where, _e in evs:
        if isinstance(where, tuple):
            pos.append(pos[where[1]] + 1)
        else:
            pos.append(1 + owner[PL.word_end_char(text, where)] + 1)
    if len(set(pos)) != len(pos) or pos != sorted(pos) or pos[-1] > len(ids):
        raise ValueError("olay token çakışması")
    r = Rendered(text=text, ids=[FR.SORU_TOK] + ids + [FR.CEVAP_TOK], ev_pos=pos, events=[e for _, e in evs],
                 target=ans, query_reg=qreg, n_regs=max(4, len(decl_chars)))
    r.decl_pos = [1 + owner[c] for c in decl_chars]
    r.name_pos = [1 + owner[c] for c in name_chars]
    return r, [int(i) for i in tok.kodla(str(ans))] + [FR.SON_TOK]


def train_items(tok, seed: int, st: int, B: int, name_rule=None):
    """Eğitim (Ek 13): `nlvars_lex.train_items` ile AYNI rastgele akış ve metinler; olaylar sözcük sonrası tokende."""
    rng = random.Random(LX.SEED12["val"] - 555_555 + 100_003 * seed + st)
    out: List = []
    while len(out) < B:
        vnames, n = rng.sample(N.POOL, rng.choice(FM.TRAIN_NVARS)), rng.randint(2, 5)
        init, ops, q, ans = FR.gen_vars_nowrap(rng, n, vnames)
        try:
            r = finish_post(tok, *LX.build_lex(rng, vnames, init, ops, q), ans)
        except ValueError:
            continue
        if name_rule is None or FR.names_ok(r[0], name_rule):
            out.append(r)
    return out
