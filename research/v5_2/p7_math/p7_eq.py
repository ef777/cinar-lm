r"""P7a — V5-D `linear_eq` görevi (değiştirilmeden) + eğitim-zamanı derleyici (denklem metni -> ISA-8 programı).

Derleyici YALNIZ eğitim etiketi ve bağımsız doğrulama içindir; çıkarımda kullanılmaz. Test = V5-D'nin kendi test kümeleri
(aynı tohumlar, aynı 128'lik parçalar; `math_pilot.V5D_REGIMES`), n=512/rejim.

Yazmaçlar: r0 = A (x katsayısı, SOL − SAĞ), r1 = B (sabit, SAĞ − SOL), r2 = m (dağıtma iç sabiti), r3 = k sayacı, r4 = ÇIKTI (sınıf),
r5 = 0 (hiç yazılmaz). Cevap sınıfı (V5-D): 0..32 = çözüm+16, 33 = ÇÖZÜM YOK, 34 = SONSUZ.

Komutlar terimin bittiği yerden SONRAKİ karakterde (ayraç: '+', '-', '=', '|') üretilir (nedensel ayrıştırıcı bir sayının bittiğini
ancak ayraçta bilir). Dağıtma k*(v±m): '(' -> A += ±k, SET r3,k ; ')' -> SET r2,±m ; ayraç -> döngü (B -= ±k·m, k kez topla).
Sabit ÇÖZÜM KUYRUĞU (21 komut; YAPISAL ÖNSEL, her programa aynen eklenir): A=0 ise B=0 -> 34, değilse 33; A<0 ise (A,B) := (−A,−B);
çıkış = 16 + bölüm, bölüm tekrarlı çıkarma döngüsüyle.
"""
from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple

from research.v5.v5d_math import math_pilot as MP
from research.v5_2.p3c import isa8 as I
from research.v5_2.p3c.isa8 import Ins, OP

END = "|"                     # girdi sonu işareti (V5-D sözlüğünde var; linear_eq metinlerinde kullanılmıyor)
CHARS = MP.CHARS
CHAR2ID = MP.CHAR2ID
VOCAB = MP.VOCAB_SIZE
E_SLOTS = 4
RA, RB, RM, RK, ROUT, RZ = 0, 1, 2, 3, 4, 5
IMM_RP, IMM_RN, IMM_C = 0, 1, 2   # okunan sayı / negatifi / sabit tablo
REGIMES = ("iid", "ood_sym", "ood_coeff", "ood_tree")
TEST_SEEDS = {r: s for r, _, s in MP.V5D_REGIMES}
VAL_SEEDS = {"iid": 7_740_000, "ood_sym": 7_750_000, "ood_coeff": 7_760_000, "ood_tree": 7_770_000}
TRAIN_BASE = 77_000_000


def _I(op, **kw) -> Ins:
    return Ins(OP[op], **kw)


def solve_tail() -> List[Ins]:
    t = [
        _I("IF_EQ", src1=RA, src2=RZ),
        _I("IF_EQ", src1=RB, src2=RZ),
        _I("SET", dst=ROUT, imm=34),
        _I("ELSE"),
        _I("SET", dst=ROUT, imm=33),
        _I("ENDIF"),
        _I("ELSE"),
        _I("IF_GT", src1=RZ, src2=RA),
        _I("SUB", dst=RA, src1=RZ, src2=RA),
        _I("SUB", dst=RB, src1=RZ, src2=RB),
        _I("ENDIF"),
        _I("SET", dst=ROUT, imm=16),
        _I("IF_GT", src1=RB, src2=RZ, loop=1),
        _I("SUB", dst=RB, src1=RB, src2=RA),
        _I("ADDI", dst=ROUT, src1=ROUT, imm=1),
        _I("ENDIF"),
        _I("IF_GT", src1=RZ, src2=RB, loop=1),
        _I("ADD", dst=RB, src1=RB, src2=RA),
        _I("ADDI", dst=ROUT, src1=ROUT, imm=255),
        _I("ENDIF"),
        _I("ENDIF"),
    ]
    return t


TAIL = solve_tail()


# ---------------------------------------------------------------------------
# Veri: V5-D üreticisi (değiştirilmeden) + kapsam varyantı (ikincil kol)
# ---------------------------------------------------------------------------

def gen_v5d(regime: str, rng: random.Random) -> Tuple[str, int]:
    s, _p, _n, lb = MP._gen_linear_eq_pair(regime, rng)
    return s, lb


def gen_cov(rng: random.Random) -> Tuple[str, int]:
    """İKİNCİL kol: V5-D 'train' ile aynı aralıklar, ama taraf başına 2..3 terim (3'te %35 dağıtma). V5-D eğitimi hiç parantez
    içermez; bu kol 'ood_tree' sözdizimi EĞİTİMDE görülünce 4–5 terime genellemeyi ölçer (ana kapılar bu kola bakmaz)."""
    var = rng.choice(MP.TRAIN_SYMS)
    n_terms = rng.choice([2, 3])
    use_dist = rng.random() < 0.35
    r = rng.random()
    if r < 0.10:
        a_same = rng.choice([-4, -3, -2, 2, 3, 4])
        b1 = rng.randint(-5, 5)
        b2 = b1 + rng.choice([-5, -3, -2, -1, 1, 2, 3, 5])
        la, lb_, ra, rb = a_same, b1, a_same, b2
    elif r < 0.20:
        a_same = rng.choice([-4, -3, -2, 2, 3, 4])
        b1 = rng.randint(-5, 5)
        la, lb_, ra, rb = a_same, b1, a_same, b1
    else:
        A = rng.choice([-5, -4, -3, -2, -1, 1, 2, 3, 4, 5])
        sol = rng.randint(-6, 6)
        ra = rng.randint(-4, 4)
        la = ra + A
        lb_ = rng.randint(-6, 6)
        rb = A * sol + lb_
    lbl = MP.solve_linear_oracle(la, lb_, ra, rb)
    s = f"{MP._build_linear_side(la, lb_, var, n_terms, rng, use_dist)}={MP._build_linear_side(ra, rb, var, n_terms, rng, use_dist)}"
    return s, lbl


def eval_set(split: str, regime: str, n: int = 512) -> List[Tuple[str, int]]:
    """V5-D değerlendirmesiyle birebir: 128'lik parçalar, parça tohumu = taban + done."""
    base = TEST_SEEDS[regime] if split == "test" else VAL_SEEDS[regime]
    out = []
    done = 0
    while done < n:
        cur = min(128, n - done)
        rng = random.Random(base + done)
        for _ in range(cur):
            out.append(gen_v5d(regime, rng))
        done += cur
    return out


def train_batch(seed: int, step: int, B: int, data: str = "v5d") -> List[Tuple[str, int]]:
    rng = random.Random(TRAIN_BASE + seed * 100_000 + step + (50_000_000 if data == "cov" else 0))
    return [gen_v5d("train", rng) if data == "v5d" else gen_cov(rng) for _ in range(B)]


# ---------------------------------------------------------------------------
# Derleyici (eğitim etiketi)
# ---------------------------------------------------------------------------

def _terms(side: str, off: int):
    """Taraf metnini terimlere böler: (tür, işaret, sayı|None, m, başlangıç, '(' konumu, ')' konumu, bitiş)."""
    i = 0
    out = []
    n = len(side)
    while i < n:
        start = i
        sg = 1
        if side[i] in "+-":
            sg = -1 if side[i] == "-" else 1
            i += 1
        j = i
        while j < n and side[j].isdigit():
            j += 1
        num = int(side[i:j]) if j > i else None
        if j < n and side[j] == "*":
            if side[j + 1] == "(":
                p = j + 3                      # j+1 '(' , j+2 değişken
                msg = -1 if side[p] == "-" else 1
                q = p + 1
                while side[q].isdigit():
                    q += 1
                m = msg * int(side[p + 1:q])
                assert side[q] == ")", side
                out.append(("dist", sg, num, m, off + start, off + j + 1, off + q, off + q + 1))
                i = q + 1
            else:
                out.append(("coef", sg, num, None, off + start, -1, -1, off + j + 2))
                i = j + 2
        elif num is not None:
            out.append(("const", sg, num, None, off + start, -1, -1, off + j))
            i = j
        else:
            out.append(("coef", sg, None, None, off + start, -1, -1, off + i + 1))
            i += 1
    return out


def _imm_src(v: int, mag: Optional[int]) -> Tuple[int, int]:
    """Etiket: okunan sayı (mag) varsa ±mag ile ifade et; yoksa sabit tablo."""
    if mag is not None and v == mag:
        return IMM_RP, 0
    if mag is not None and v == -mag:
        return IMM_RN, 0
    return IMM_C, v % I.MOD


def compile_eq(s: str, signed: bool = False):
    """s (END'siz) -> (girdi metni = s + END, ayrıştırılan komutlar [anchor + imm kaynağı ile], tam program).
    signed=True: iterasyon 2 (Ek 1) — işaretli okuyucuya göre etiketler + işaretten bağımsız 8 komutluk dağıtma."""
    if signed:
        return _compile_signed(s)
    lhs, rhs = s.split("=")
    text = s + END
    body = []   # (Ins, imm_src, imm_const)
    for side, off, sgn in ((lhs, 0, 1), (rhs, len(lhs) + 1, -1)):
        for kind, sg, num, m, _st, lp, rp, end in _terms(side, off):
            if kind == "coef":
                c = num if num is not None else 1
                v = sgn * sg * c
                src, cst = _imm_src(v, num)
                body.append((Ins(OP["ADDI"], dst=RA, src1=RA, imm=v % I.MOD, anchor=end), src, cst))
            elif kind == "const":
                v = -sgn * sg * num
                src, cst = _imm_src(v, num)
                body.append((Ins(OP["ADDI"], dst=RB, src1=RB, imm=v % I.MOD, anchor=end), src, cst))
            else:
                k = num
                v = sgn * sg * k
                src, cst = _imm_src(v, k)
                body.append((Ins(OP["ADDI"], dst=RA, src1=RA, imm=v % I.MOD, anchor=lp), src, cst))
                body.append((Ins(OP["SET"], dst=RK, imm=k % I.MOD, anchor=lp), IMM_RP, 0))
                src, cst = _imm_src(m, abs(m))
                body.append((Ins(OP["SET"], dst=RM, imm=m % I.MOD, anchor=rp), src, cst))
                add = (-sgn * sg) == 1
                body.append((Ins(OP["IF_GT"], src1=RK, src2=RZ, loop=1, anchor=end), IMM_C, 0))
                body.append((Ins(OP["ADD" if add else "SUB"], dst=RB, src1=RB, src2=RM, anchor=end), IMM_C, 0))
                body.append((Ins(OP["ADDI"], dst=RK, src1=RK, imm=255, anchor=end), IMM_C, 255))
                body.append((Ins(OP["ENDIF"], anchor=end), IMM_C, 0))
    body.sort(key=lambda x: x[0].anchor)   # kararlı: aynı karakterdeki komutların sırası korunur
    prog = [b[0] for b in body] + [Ins(t.op, t.dst, t.src1, t.src2, t.imm, t.loop, -1) for t in TAIL]
    return text, body, prog


def _compile_signed(s: str):
    lhs, rhs = s.split("=")
    text = s + END
    body = []
    for side, off, sgn in ((lhs, 0, 1), (rhs, len(lhs) + 1, -1)):
        pa = IMM_RP if sgn == 1 else IMM_RN          # A'ya: sol +okunan, sağ −okunan
        pb = IMM_RN if sgn == 1 else IMM_RP          # B'ye: sol −okunan, sağ +okunan
        for kind, sg, num, m, _st, lp, rp, end in _terms(side, off):
            if kind == "coef":
                if num is not None:
                    v = sgn * sg * num
                    body.append((Ins(OP["ADDI"], dst=RA, src1=RA, imm=v % I.MOD, anchor=end), pa, 0))
                else:
                    v = sgn * sg
                    body.append((Ins(OP["ADDI"], dst=RA, src1=RA, imm=v % I.MOD, anchor=end), IMM_C, v % I.MOD))
            elif kind == "const":
                v = -sgn * sg * num
                body.append((Ins(OP["ADDI"], dst=RB, src1=RB, imm=v % I.MOD, anchor=end), pb, 0))
            else:
                ks = sg * num
                body.append((Ins(OP["ADDI"], dst=RA, src1=RA, imm=(sgn * ks) % I.MOD, anchor=lp), pa, 0))
                body.append((Ins(OP["SET"], dst=RK, imm=ks % I.MOD, anchor=lp), IMM_RP, 0))
                body.append((Ins(OP["SET"], dst=RM, imm=(-sgn * m) % I.MOD, anchor=rp), pb, 0))
                for ins, src, cst in (
                        (Ins(OP["IF_GT"], src1=RK, src2=RZ, loop=1, anchor=end), IMM_C, 0),
                        (Ins(OP["ADD"], dst=RB, src1=RB, src2=RM, anchor=end), IMM_C, 0),
                        (Ins(OP["ADDI"], dst=RK, src1=RK, imm=255, anchor=end), IMM_C, 255),
                        (Ins(OP["ENDIF"], anchor=end), IMM_C, 0),
                        (Ins(OP["IF_GT"], src1=RZ, src2=RK, loop=1, anchor=end), IMM_C, 0),
                        (Ins(OP["SUB"], dst=RB, src1=RB, src2=RM, anchor=end), IMM_C, 0),
                        (Ins(OP["ADDI"], dst=RK, src1=RK, imm=1, anchor=end), IMM_C, 1),
                        (Ins(OP["ENDIF"], anchor=end), IMM_C, 0)):
                    body.append((ins, src, cst))
    body.sort(key=lambda x: x[0].anchor)
    prog = [b[0] for b in body] + [Ins(t.op, t.dst, t.src1, t.src2, t.imm, t.loop, -1) for t in TAIL]
    return text, body, prog


def reader_labels_signed(text: str):
    """İşaretli Horner (iterasyon 2): eylem 0 tut, 1 '+'/'=' (s=+1, v=0), 2 '−' (s=−1, v=0), 3 ilk rakam v=s·d, 4 sürdür v=10v+s·d."""
    act, dig, val = [], [], []
    v, sg = 0, 1
    prev_digit = False
    for ch in text:
        d = 0
        if ch.isdigit():
            d = int(ch)
            if prev_digit:
                act.append(4)
                v = (10 * v + sg * d) % I.MOD
            else:
                act.append(3)
                v = (sg * d) % I.MOD
            prev_digit = True
        else:
            prev_digit = False
            if ch in "+=":
                act.append(1)
                v, sg = 0, 1
            elif ch == "-":
                act.append(2)
                v, sg = 0, -1
            else:
                act.append(0)
        dig.append(d)
        val.append(I.s8(v))
    return act, dig, val


def shift_prev(val):
    """İşaretli okuyucuda ayraç karakteri durumu sıfırlar; komut, ayraçtan ÖNCEKİ okunan değeri kullanır (nedensel)."""
    return [0] + list(val[:-1])


def horner_signed(acts, digs):
    v, sg = 0, 1
    out = []
    for a, d in zip(acts, digs):
        if a == 1:
            v, sg = 0, 1
        elif a == 2:
            v, sg = 0, -1
        elif a == 3:
            v = (sg * d) % I.MOD
        elif a == 4:
            v = (10 * v + sg * d) % I.MOD
        out.append(I.s8(v))
    return out


def gen_literacy(rng: random.Random) -> str:
    """Sayı okuryazarlığı (Ek 1): 1–4 işaretli sayı (0..127), aritmetik/cevap YOK; yalnız okuyucu etiketi."""
    parts = []
    for i in range(rng.randint(1, 4)):
        sgn = rng.choice(["+", "-"]) if (i > 0 or rng.random() < 0.5) else ""
        parts.append(f"{sgn}{rng.randint(0, 127)}")
    return "".join(parts) + END


def reader_labels(text: str):
    """Horner okuyucu etiketleri: eylem (0 tut, 1 sıfırla+rakam, 2 sürdür: 10v+rakam mod 256), rakam, ve okunan değer."""
    act, dig, val = [], [], []
    v = 0
    prev_digit = False
    for ch in text:
        if ch.isdigit():
            d = int(ch)
            if prev_digit:
                act.append(2)
                v = (10 * v + d) % I.MOD
            else:
                act.append(1)
                v = d
            dig.append(d)
            prev_digit = True
        else:
            act.append(0)
            dig.append(0)
            prev_digit = False
        val.append(v)
    return act, dig, val


def slot_labels(text: str, body, E: int = E_SLOTS):
    """Karakter başına E yuva etiketi (çağrı kuralı: kullanılmayan alan 0)."""
    T = len(text)
    E_SL = E
    lab = {k: [[0] * E_SL for _ in range(T)] for k in ("op", "dst", "src1", "src2", "loop", "isrc", "iconst")}
    fill = [0] * T
    for ins, src, cst in body:
        t = ins.anchor
        e = fill[t]
        assert e < E_SL, (text, t)
        fill[t] += 1
        o = ins.op
        lab["op"][t][e] = o
        lab["dst"][t][e] = ins.dst if o in I.USES_DST else 0
        lab["src1"][t][e] = ins.src1 if o in I.USES_S1 else 0
        lab["src2"][t][e] = ins.src2 if o in I.USES_S2 else 0
        lab["loop"][t][e] = int(ins.loop)
        lab["isrc"][t][e] = src if o in I.USES_IMM else IMM_C
        lab["iconst"][t][e] = cst if (o in I.USES_IMM and src == IMM_C) else 0
    return lab


def decode_program(text: str, slots: Dict[str, List[List[int]]], reader_val: List[int]) -> List[Ins]:
    """Ayrıştırıcı çıktısı (karakter x yuva, tamsayı) -> program (+ sabit kuyruk). Çıkarım yolu: derleyici YOK."""
    prog = []
    E = len(slots["op"][0]) if slots["op"] else E_SLOTS
    for t in range(len(text)):
        for e in range(E):
            o = slots["op"][t][e]
            if o == 0:
                continue
            src = slots["isrc"][t][e]
            if src == IMM_RP:
                im = reader_val[t] % I.MOD
            elif src == IMM_RN:
                im = (-reader_val[t]) % I.MOD
            else:
                im = slots["iconst"][t][e] % I.MOD
            prog.append(Ins(o, slots["dst"][t][e], slots["src1"][t][e], slots["src2"][t][e], im, slots["loop"][t][e], t))
    return prog + [Ins(t.op, t.dst, t.src1, t.src2, t.imm, t.loop, -1) for t in TAIL]


def overflow(s: str) -> bool:
    """8-bit aralık dışı: |B| (son değer) > 127 ise ikiye-tümleyen sarar; tavanı belirler."""
    lhs, rhs = s.split("=")
    A = Bv = 0
    for side, off, sgn in ((lhs, 0, 1), (rhs, len(lhs) + 1, -1)):
        for kind, sg, num, m, *_ in _terms(side, off):
            if kind == "coef":
                A += sgn * sg * (num if num is not None else 1)
            elif kind == "const":
                Bv += -sgn * sg * num
            else:
                A += sgn * sg * num
                Bv += -sgn * sg * num * m
    return not (-128 <= Bv <= 127)
