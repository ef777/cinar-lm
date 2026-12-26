r"""ÇINAR V5.2 P1 veri üreteci (sürüm p1-v1): yuvalanmış IF/ELSE programları, bileşimsel girinti birimleri, çoklu-ENDIF sayım etiketi.

Etiketler YALNIZ eğitim/değerlendirme içindir. Çıkarımda model yalnız token id'lerini görür.
  * Girinti: her 4 boşluk = ekintok '    ' token'ı (id 260). Satırın geri kalanı DigitTokenizer (rakamlar ayrı).
  * op etiketi: satırın '\n' içeren son token'ında (SET/COPY/SWAP/ADD/SUB/ADDI/IF_GT/IF_EQ/ELSE).
  * cnt etiketi: satırın ilk girinti-olmayan token'ında, o satırdan önce kapanan blok (ENDIF) sayısı (print satırı dahil).
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch

from research.v5.v5a_execution.oracle import OP2ID, Instr, execute_oracle
from research.v5.v5g_bridge.bridge import PROMPT, DigitTokenizer, _stmt_py

VERSION = "p1-v1"
UNIT_ID = 260          # ekintok '    '
PAD_ID = 64022
NOP = 0
N_CNT = 16
SIMPLE_OPS = ("SET", "COPY", "SWAP", "ADD", "SUB", "ADDI")
IF_OPS = ("IF_GT", "IF_EQ")

SEED_TRAIN = 8_100_000
SEED_VAL = 8_200_000
SEED_TEST = 8_300_000

# ad: (derinlik aralığı, blok uzunluğu aralığı, aile)
REGIMES: Dict[str, Tuple[Tuple[int, int], Tuple[int, int], str]] = {
    "train": ((1, 2), (1, 4), "spine"),
    "iid": ((1, 2), (1, 4), "spine"),
    "long_block": ((1, 2), (5, 32), "spine"),
    "deep": ((3, 8), (1, 4), "spine"),
    "deep_long": ((3, 8), (5, 12), "spine"),
    "ladder": ((3, 6), (1, 3), "ladder"),
    "cascade": ((3, 8), (1, 4), "cascade"),
    "train_cov": ((1, 3), (1, 8), "spine"),
}
EVAL_REGIMES = ("iid", "long_block", "deep", "deep_long", "ladder", "cascade")


@dataclass
class P1Sample:
    instrs: List[Instr]
    n_regs: int
    query_reg: int
    target: int
    depth: int
    family: str
    hash: str


def _simple(rng: random.Random, n_regs: int) -> Instr:
    op = rng.choice(SIMPLE_OPS)
    d, a, b = rng.randrange(n_regs), rng.randrange(n_regs), rng.randrange(n_regs)
    if op == "SWAP":
        while a == d:
            a = rng.randrange(n_regs)
    return Instr(OP2ID[op], dst=d, src1=a, src2=b, imm=rng.randint(0, 15))


def _if_hdr(rng: random.Random, n_regs: int) -> Instr:
    op = "IF_GT" if rng.random() < 0.65 else "IF_EQ"
    a = rng.randrange(n_regs)
    b = rng.randrange(n_regs)
    while b == a:
        b = rng.randrange(n_regs)
    return Instr(OP2ID[op], src1=a, src2=b)


def _block(rng, depth_left: int, blen: Tuple[int, int], spine: bool, n_regs: int, min_len: int = 1,
           last: bool = False) -> List[Instr]:
    b = max(min_len, rng.randint(*blen))
    spine_pos = ((b - 1) if last else rng.randrange(b)) if (spine and depth_left > 0) else -1
    out: List[Instr] = []
    for i in range(b):
        if i == spine_pos:
            out += _if(rng, depth_left, blen, True, n_regs, last)
        elif depth_left > 0 and rng.random() < 0.15:
            out += _if(rng, 1, (1, min(4, blen[1])), False, n_regs)      # sığ kardeş IF
        else:
            out.append(_simple(rng, n_regs))
    return out


def _if(rng, depth_left: int, blen, spine: bool, n_regs: int, last: bool = False) -> List[Instr]:
    """depth_left >= 1: bu IF bir seviye sayar; omurga hedef derinliğe kadar iner."""
    out = [_if_hdr(rng, n_regs)]
    has_else = rng.random() < 0.5
    spine_in_else = spine and has_else and rng.random() < 0.3
    out += _block(rng, depth_left - 1, blen, spine and not spine_in_else, n_regs, last=last)
    if has_else:
        out.append(Instr(OP2ID["ELSE"]))
        out += _block(rng, depth_left - 1, blen, spine_in_else, n_regs, last=last)
    out.append(Instr(OP2ID["ENDIF"]))
    return out


def _ladder(rng, depth_left: int, blen, n_regs: int) -> List[Instr]:
    """else-if merdiveni: her IF bir öncekinin ELSE bloğunun ilk satırı."""
    out = [_if_hdr(rng, n_regs)]
    out += [_simple(rng, n_regs) for _ in range(rng.randint(*blen))]
    out.append(Instr(OP2ID["ELSE"]))
    if depth_left > 1:
        out += _ladder(rng, depth_left - 1, blen, n_regs)
        out += [_simple(rng, n_regs) for _ in range(rng.randint(0, 1))]
    else:
        out += [_simple(rng, n_regs) for _ in range(rng.randint(*blen))]
    out.append(Instr(OP2ID["ENDIF"]))
    return out


def max_depth(instrs: List[Instr]) -> int:
    d = m = 0
    for ins in instrs:
        if ins.op in (OP2ID["IF_GT"], OP2ID["IF_EQ"]):
            d += 1
            m = max(m, d)
        elif ins.op == OP2ID["ENDIF"]:
            d -= 1
    return m


def sample_program(rng: random.Random, regime: str, n_regs: int = 4) -> P1Sample:
    (dlo, dhi), blen, fam = REGIMES[regime]
    D = rng.randint(dlo, dhi)
    pre = [_simple(rng, n_regs) for _ in range(rng.randint(1, 2))]
    if fam == "ladder":
        body = pre + _ladder(rng, D, blen, n_regs)
    elif fam == "cascade":     # omurga her blokta SON satır: tüm bloklar print satırında birlikte kapanır (sayım = D)
        body = pre + _block(rng, D, blen, True, n_regs, min_len=1, last=True)
    else:
        body = pre + _block(rng, D, blen, True, n_regs, min_len=2)
    if fam != "cascade":
        body += [_simple(rng, n_regs) for _ in range(rng.randint(0, 1))]
    trace, _ = execute_oracle(body, n_regs)
    q = rng.randrange(n_regs)
    key = repr([(i.op, i.dst, i.src1, i.src2, i.imm) for i in body]) + f"|{q}"
    h = hashlib.sha1(key.encode()).hexdigest()[:16]
    assert max_depth(body) == D, (max_depth(body), D)
    return P1Sample(body, n_regs, q, trace[-1][q], D, fam, h)


def render(s: P1Sample, tk: DigitTokenizer) -> Dict[str, List[int]]:
    """-> ids, op, cnt (token başına), text. Satır satır kodlanır (girinti birimleri + satır metni)."""
    ids: List[int] = []
    op: List[int] = []
    cnt: List[int] = []
    text = PROMPT["python"]
    h_ids, _, _ = tk.encode(text)
    ids += h_ids
    op += [NOP] * len(h_ids)
    cnt += [0] * len(h_ids)
    indent, pending = 0, 0

    def emit(units: int, line: str, line_op: int, n_end: int, last: bool = False):
        nonlocal text
        ids.extend([UNIT_ID] * units)
        op.extend([NOP] * units)
        cnt.extend([0] * units)
        body = line if last else line + "\n"
        l_ids, _, _ = tk.encode(body)
        for j, t in enumerate(l_ids):
            ids.append(t)
            op.append(line_op if (j == len(l_ids) - 1 and not last) else NOP)
            cnt.append(n_end if j == 0 else 0)
        text += "    " * units + body

    for ins in s.instrs:
        if ins.op == OP2ID["ENDIF"]:
            indent -= 1
            pending += 1
            continue
        if ins.op == OP2ID["ELSE"]:
            indent -= 1
            emit(indent, "else:", ins.op, pending)
            indent += 1
        else:
            emit(indent, _stmt_py(ins), ins.op, pending)
            if ins.op in (OP2ID["IF_GT"], OP2ID["IF_EQ"]):
                indent += 1
        pending = 0
    assert indent == 0
    emit(0, f"print(r{s.query_reg})", NOP, pending, last=True)
    assert max(cnt) < N_CNT
    # Ek 2 (v2) ara gözetim etiketleri (YALNIZ eğitim): c = satır başından beri girinti birimi sayısı, p = önceki satırın girintisi
    c_lab, p_lab = [], []
    c = p_ = 0
    nl_end = [t for t in range(len(ids)) if op[t] != NOP] + [len(h_ids) - 1]
    nl_set = set(nl_end)
    for t, i in enumerate(ids):
        if t in nl_set:
            p_, c = c, 0
        elif i == UNIT_ID:
            c += 1
        c_lab.append(min(c, N_CNT - 1))
        p_lab.append(min(p_, N_CNT - 1))
    return {"ids": ids, "op": op, "cnt": cnt, "text": text, "c_lab": c_lab, "p_lab": p_lab}


def labels_to_ops(op: List[int], cnt: List[int]) -> List[int]:
    """Etiket dizisinden işlem dizisini geri kur (sayım -> o kadar ENDIF). Test/teşhis için."""
    out: List[int] = []
    for o, c in zip(op, cnt):
        out += [OP2ID["ENDIF"]] * c
        if o != NOP:
            out.append(o)
    return out


def pack(rs: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
    T = max(len(r["ids"]) for r in rs)
    B = len(rs)
    ids = torch.full((B, T), PAD_ID, dtype=torch.long)
    op = torch.zeros(B, T, dtype=torch.long)
    cnt = torch.zeros(B, T, dtype=torch.long)
    valid = torch.zeros(B, T)
    c_lab = torch.zeros(B, T, dtype=torch.long)
    p_lab = torch.zeros(B, T, dtype=torch.long)
    for i, r in enumerate(rs):
        n = len(r["ids"])
        if "c_lab" in r:
            c_lab[i, :n] = torch.tensor(r["c_lab"])
            p_lab[i, :n] = torch.tensor(r["p_lab"])
        ids[i, :n] = torch.tensor(r["ids"])
        op[i, :n] = torch.tensor(r["op"])
        cnt[i, :n] = torch.tensor(r["cnt"])
        valid[i, :n] = 1.0
    return {"ids": ids, "op": op, "cnt": cnt, "valid": valid, "c_lab": c_lab, "p_lab": p_lab}


def eval_set(split: str, regime: str, n: int) -> List[P1Sample]:
    base = {"val": SEED_VAL, "test": SEED_TEST}[split]
    rng = random.Random(base + 7919 * list(REGIMES).index(regime))
    return [sample_program(rng, regime) for _ in range(n)]


def vocab_ids(tk: DigitTokenizer) -> List[int]:
    """Kapalı token kümesi: eğitim rejimlerinden (train, train_cov) 4000 program + istem. Etiket kullanmaz."""
    rng = random.Random(4242)
    ids = set(tk.encode(PROMPT["python"])[0]) | {UNIT_ID, PAD_ID}
    for i in range(4000):
        ids.update(render(sample_program(rng, "train" if i % 2 else "train_cov"), tk)["ids"])
    return sorted(ids)


def train_batch(seed: int, st: int, B: int, regime: str = "train") -> List[P1Sample]:
    rng = random.Random(SEED_TRAIN + 1_000_003 * seed + 7 * st + (0 if regime == "train" else 500_000_000))
    return [sample_program(rng, regime) for _ in range(B)]
