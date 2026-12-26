r"""P3c-b metin katmanı: V4 code_exec istemi -> token'lar (DigitTokenizer + V5.2b girinti birimleri) + karakter->token eşlemesi.

Kural (modelin tokenizer'ının parçası, deterministik): her satırın baştaki boşlukları 4'lük birimlere (UNIT_ID) bölünür; satırın geri
kalanı (+ '\n') tanımlayıcı sınırlarında parçalanır ([A-Za-z_][A-Za-z0-9_]* ayrı, boşluksuz parça) ve her parça DigitTokenizer ile
kodlanır (rakamlar ayrı). Böylece aynı ad her yerde aynı token dizisidir (`q`, `, q`, ` q` -> 'q'). Başka ön işlem yok.
"""
from __future__ import annotations

import re
from typing import List, Tuple

from research.v5_2.v52b.v52b_data import UNIT_ID

V4_HEAD = "Aşağıdaki Python kodunun çıktısı nedir? Sadece çıktı değerini yaz.\n"


_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _segments(text: str, split_ident: bool):
    if not split_ident:
        return [(0, text)] if text else []
    out, k = [], 0
    for m in _IDENT.finditer(text):
        if m.start() > k:
            out.append((k, text[k:m.start()]))
        out.append((m.start(), m.group()))
        k = m.end()
    if k < len(text):
        out.append((k, text[k:]))
    return out


def tokenize_code(code: str, tk, head: str = V4_HEAD, split_ident: bool = True) -> Tuple[List[int], List[int], List[int]]:
    """Döner: ids (baş dahil), tok_start, tok_end (kod içi karakter ofsetleri; baş token'ları için -1)."""
    ids, st, en = [], [], []
    h = tk.encode(head)[0]
    ids += h
    st += [-1] * len(h)
    en += [-1] * len(h)
    off = 0
    lines = code.split("\n")
    for li, ln in enumerate(lines):
        n_sp = len(ln) - len(ln.lstrip(" "))
        units = n_sp // 4
        for u in range(units):
            ids.append(UNIT_ID)
            st.append(off + 4 * u)
            en.append(off + 4 * u + 4)
        rest = ln[4 * units:] + ("\n" if li < len(lines) - 1 else "")
        base = off + 4 * units
        for seg_st, seg in _segments(rest, split_ident):
            r_ids, r_st, r_en = tk.encode(seg)
            ids += r_ids
            st += [base + seg_st + a for a in r_st]
            en += [base + seg_st + b for b in r_en]
        off += len(ln) + 1
    return ids, st, en


def char_to_tok(st: List[int], en: List[int], c: int) -> int:
    for t, (a, b) in enumerate(zip(st, en)):
        if a <= c < b:
            return t
    raise ValueError(c)
