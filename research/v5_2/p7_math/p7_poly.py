r"""P7b — V5-D `poly_equiv` (değiştirilmeden): 'E1|E2' eşdeğer mi? Eğitim-zamanı derleyici: (E1 − E2) katsayıları -> ISA-8.

Derleyici YALNIZ eğitim etiketi / doğrulama içindir. Test = V5-D poly_equiv test kümeleri (aynı tohumlar, 128'lik parçalar).
Yazmaçlar: r0 = c2, r1 = c1, r2 = c0 (E1 − E2), r3 = k, r4 = m, r5 = 0, r6 = ÇIKTI (1 eşdeğer, 0 değil).
Girdi sonu işareti '=' (poly metinlerinde kullanılmıyor; '|' zaten E1/E2 ayracı). İşaretli Horner okuyucu (P7a iterasyon 2) — '|' ve
'=' işareti sıfırlar (+). `c*v^2` komutu '^' karakterinde üretilir (üs rakamı '2' okunur ama kullanılmaz).
Sabit kuyruk (YAPISAL ÖNSEL, 8 komut): çıktı = [c2 = 0 ∧ c1 = 0 ∧ c0 = 0].
"""
from __future__ import annotations

import random
from typing import List, Tuple

from research.v5.v5d_math import math_pilot as MP
from research.v5_2.p3c import isa8 as I
from research.v5_2.p3c.isa8 import Ins, OP
from research.v5_2.p7_math import p7_eq as Q

END = "="
REGIMES = Q.REGIMES
TEST_SEEDS = {r: s for r, _, s in MP.V5D_REGIMES}
VAL_SEEDS = {"iid": 7_840_000, "ood_sym": 7_850_000, "ood_coeff": 7_860_000, "ood_tree": 7_870_000}
TRAIN_BASE = 78_000_000
R2, R1, R0, RK, RM, RZ, ROUT = 0, 1, 2, 3, 4, 5, 6
N_CLS = 2
IMM_RP, IMM_RN, IMM_C = Q.IMM_RP, Q.IMM_RN, Q.IMM_C
E_SLOTS = 8
CHAR2ID = Q.CHAR2ID
VOCAB = Q.VOCAB
slot_labels = Q.slot_labels
decode_program_raw = Q.decode_program
shift_prev = Q.shift_prev
horner_signed = Q.horner_signed
gen_literacy = Q.gen_literacy


def _I(op, **kw) -> Ins:
    return Ins(OP[op], **kw)


TAIL = [
    _I("SET", dst=ROUT, imm=0),
    _I("IF_EQ", src1=R2, src2=RZ),
    _I("IF_EQ", src1=R1, src2=RZ),
    _I("IF_EQ", src1=R0, src2=RZ),
    _I("SET", dst=ROUT, imm=1),
    _I("ENDIF"),
    _I("ENDIF"),
    _I("ENDIF"),
]


def gen(regime: str, rng: random.Random) -> Tuple[str, int]:
    s, _e1, _e2, lb = MP._gen_poly_equiv_item(regime, rng)
    return s, lb


def eval_set(split: str, regime: str, n: int = 512):
    base = TEST_SEEDS[regime] if split == "test" else VAL_SEEDS[regime]
    out, done = [], 0
    while done < n:
        cur = min(128, n - done)
        rng = random.Random(base + done)
        for _ in range(cur):
            out.append(gen(regime, rng))
        done += cur
    return out


def gen_cov(rng: random.Random) -> Tuple[str, int]:
    """Kapsam kolu (DESIGN_P7b Ek 1): V5-D 'train' katsayı aralıkları, taraf başına 2..3 terim, dağıtma HER İKİ tarafta %50.
    4–5 terim (ood_tree uzunluğu) eğitimde YOK."""
    var = rng.choice(MP.TRAIN_SYMS)
    c2, c1, c0 = rng.randint(-4, 4), rng.randint(-5, 5), rng.randint(-5, 5)
    e1 = MP._build_quad_expr(c2, c1, c0, var, rng.choice([2, 3]), rng, use_dist=rng.random() < 0.5)
    lb = rng.randint(0, 1)
    if lb == 0:
        which, delta = rng.choice([0, 1, 2]), rng.choice([-2, -1, 1, 2])
        c2, c1, c0 = c2 + (delta if which == 2 else 0), c1 + (delta if which == 1 else 0), c0 + (delta if which == 0 else 0)
    e2 = MP._build_quad_expr(c2, c1, c0, var, rng.choice([2, 3]), rng, use_dist=rng.random() < 0.5)
    return f"{e1}|{e2}", lb


def train_batch(seed: int, step: int, B: int, data: str = "v5d"):
    rng = random.Random(TRAIN_BASE + seed * 100_000 + step + (50_000_000 if data == "cov" else 0))
    return [gen("train", rng) if data == "v5d" else gen_cov(rng) for _ in range(B)]


def _terms(e: str, off: int):
    """(tür, işaret, sayı|None, m, '^' konumu, '(' konumu, ')' konumu, bitiş). tür: sq, lin, const, dist."""
    out, i, n = [], 0, len(e)
    while i < n:
        sg = 1
        if e[i] in "+-":
            sg = -1 if e[i] == "-" else 1
            i += 1
        j = i
        while j < n and e[j].isdigit():
            j += 1
        num = int(e[i:j]) if j > i else None
        if j < n and e[j] == "*":
            if e[j + 1] == "(":
                p = j + 3
                msg = -1 if e[p] == "-" else 1
                q = p + 1
                while e[q].isdigit():
                    q += 1
                m = msg * int(e[p + 1:q])
                out.append(("dist", sg, num, m, -1, off + j + 1, off + q, off + q + 1))
                i = q + 1
                continue
            v = j + 1
        elif num is not None:
            out.append(("const", sg, num, None, -1, -1, -1, off + j))
            i = j
            continue
        else:
            v = i
        if v + 1 < n and e[v + 1] == "^":
            out.append(("sq", sg, num, None, off + v + 1, -1, -1, off + v + 3))
            i = v + 3
        else:
            out.append(("lin", sg, num, None, -1, -1, -1, off + v + 1))
            i = v + 1
    return out


def compile_eq(s: str, signed: bool = True):
    assert signed, "P7b yalnız işaretli okuyucu"
    e1, e2 = s.split("|")
    text = s + END
    body = []
    for e, off, sgn in ((e1, 0, 1), (e2, len(e1) + 1, -1)):
        pr = IMM_RP if sgn == 1 else IMM_RN
        for kind, sg, num, m, car, lp, rp, end in _terms(e, off):
            if kind in ("sq", "lin", "const"):
                reg = {"sq": R2, "lin": R1, "const": R0}[kind]
                anc = car if kind == "sq" else end
                if num is not None:
                    v = sgn * sg * num
                    body.append((Ins(OP["ADDI"], dst=reg, src1=reg, imm=v % I.MOD, anchor=anc), pr, 0))
                else:
                    v = sgn * sg
                    body.append((Ins(OP["ADDI"], dst=reg, src1=reg, imm=v % I.MOD, anchor=anc), IMM_C, v % I.MOD))
            else:
                ks = sg * num
                body.append((Ins(OP["ADDI"], dst=R1, src1=R1, imm=(sgn * ks) % I.MOD, anchor=lp), pr, 0))
                body.append((Ins(OP["SET"], dst=RK, imm=ks % I.MOD, anchor=lp), IMM_RP, 0))
                body.append((Ins(OP["SET"], dst=RM, imm=(sgn * m) % I.MOD, anchor=rp), pr, 0))
                for ins, src, cst in (
                        (Ins(OP["IF_GT"], src1=RK, src2=RZ, loop=1, anchor=end), IMM_C, 0),
                        (Ins(OP["ADD"], dst=R0, src1=R0, src2=RM, anchor=end), IMM_C, 0),
                        (Ins(OP["ADDI"], dst=RK, src1=RK, imm=255, anchor=end), IMM_C, 255),
                        (Ins(OP["ENDIF"], anchor=end), IMM_C, 0),
                        (Ins(OP["IF_GT"], src1=RZ, src2=RK, loop=1, anchor=end), IMM_C, 0),
                        (Ins(OP["SUB"], dst=R0, src1=R0, src2=RM, anchor=end), IMM_C, 0),
                        (Ins(OP["ADDI"], dst=RK, src1=RK, imm=1, anchor=end), IMM_C, 1),
                        (Ins(OP["ENDIF"], anchor=end), IMM_C, 0)):
                    body.append((ins, src, cst))
    body.sort(key=lambda x: x[0].anchor)
    prog = [b[0] for b in body] + [Ins(t.op, t.dst, t.src1, t.src2, t.imm, t.loop, -1) for t in TAIL]
    return text, body, prog


def decode_program(text, slots, reader_val) -> List[Ins]:
    prog = decode_program_raw(text, slots, reader_val)
    return prog[:len(prog) - len(Q.TAIL)] + [Ins(t.op, t.dst, t.src1, t.src2, t.imm, t.loop, -1) for t in TAIL]


def reader_labels_signed(text: str):
    """P7a işaretli okuyucusu; ek olarak '|' (E1/E2 ayracı) işareti + yapar."""
    return Q.reader_labels_signed(text.replace("|", "+"))


def reader_labels(text: str):
    raise NotImplementedError("P7b yalnız işaretli okuyucu")


def overflow(s: str) -> bool:
    return False
