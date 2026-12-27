r"""ÇINAR V5.2b veri: V5.2a rejimleri + P1 iç içe rejimleri; Python girinti birimleriyle (bileşimsel), Türkçe açık BİTİR.

Etiketler YALNIZ eğitim/değerlendirme içindir:
  * op/dst/src/imm/q/y/gate: V5.2a `pack52` ile aynı (olay = satır sonu token'ı; ENDIF Python'da olay DEĞİL, sayım).
  * cnt: Python'da satırın ilk girinti-olmayan token'ında o satırdan önce kapanan blok sayısı (print satırı: kalan açık bloklar dahil).
         Türkçe'de 0 (BİTİR açık bir olaydır).
  * c_lab / p_lab: IndentScan ara gözetimi (satır başından beri girinti birimi; önceki satırın girintisi).
"""
from __future__ import annotations

import hashlib
import random
from typing import Dict, List, Tuple

import torch

from research.v5.v5a_execution.oracle import OP2ID, Instr, ProgramSample, execute_oracle
from research.v5.v5g_bridge.bridge import CEVAP_TOK, PROMPT, SORU_TOK, Event, Rendered, _stmt_py, render_sample
from research.v5_2 import v52_data as D
from research.v5_2.p1_syntax import p1_data as PD

UNIT_ID = 260
N_CNT = 16
MAX_TOK = 1800                       # LM RoPE/XPU güvenliği: daha uzun örnekler aynı rng ile yeniden örneklenir (raporlanır)
NOP = 0
ENDIF = OP2ID["ENDIF"]

# P1 tarzı rejimler (V5.2b sürümü; uzunluk sınırı nedeniyle P1'den daha kısa uzun-rejimler)
P1B = {
    "long_block": ((1, 2), (5, 16), "spine"),
    "deep": ((3, 8), (1, 4), "spine"),
    "deep_long": ((3, 6), (3, 6), "spine"),
    "ladder": ((3, 6), (1, 3), "ladder"),
    "cascade": ((3, 8), (1, 4), "cascade"),
    "deep_held": ((3, 8), (1, 4), "spine"),
    "nest_train": ((1, 2), (1, 4), "spine"),
}
REGIMES52B = tuple(D.REGIMES52) + ("long_block", "deep", "deep_long", "ladder", "cascade", "deep_held")


def _p1_program(rng: random.Random, reg: str, n_regs: int = 4) -> List[Instr]:
    (dlo, dhi), blen, fam = P1B[reg]
    Dp = rng.randint(dlo, dhi)
    pre = [PD._simple(rng, n_regs) for _ in range(rng.randint(1, 2))]
    if fam == "ladder":
        body = pre + PD._ladder(rng, Dp, blen, n_regs)
    elif fam == "cascade":
        body = pre + PD._block(rng, Dp, blen, True, n_regs, min_len=1, last=True)
    else:
        body = pre + PD._block(rng, Dp, blen, True, n_regs, min_len=2)
    if fam != "cascade":
        body += [PD._simple(rng, n_regs) for _ in range(rng.randint(0, 1))]
    if reg == "deep_held":
        body = [Instr(i.op, dst=i.dst, src1=i.src1, src2=i.src2, imm=D.HELD_VALUES[i.imm % len(D.HELD_VALUES)])
                if i.op in (OP2ID["SET"], OP2ID["ADDI"]) else i for i in body]
    return body


def to_ps(instrs: List[Instr], n_regs: int, q: int, fam: str) -> ProgramSample:
    trace, emask = execute_oracle(instrs, n_regs)
    key = repr([(i.op, i.dst, i.src1, i.src2, i.imm) for i in instrs]) + f"|{q}"
    return ProgramSample(instrs, n_regs, trace, emask, q, trace[-1][q], fam, hashlib.sha1(key.encode()).hexdigest()[:16])


def sample_p1b(rng: random.Random, reg: str, tk, fmt: str, n_regs: int = 4) -> ProgramSample:
    for _ in range(50):
        body = _p1_program(rng, reg, n_regs)
        s = to_ps(body, n_regs, rng.randrange(n_regs), "p1b_" + reg)
        if len(render52b(s, fmt, tk)[0].ids) <= MAX_TOK:
            return s
    raise RuntimeError("uzunluk sınırı aşıldı")


def _render_py_units(s: ProgramSample, tk) -> Tuple[Rendered, List[int], List[int]]:
    ids: List[int] = []
    cnt: List[int] = []
    ev_pos: List[int] = []
    events: List[Event] = []
    text = PROMPT["python"]
    h = tk.encode(text)[0]
    ids += h
    cnt += [0] * len(h)
    line_ends = [len(h) - 1]
    indent, pending = 0, 0

    def emit(units: int, line: str, ins, n_end: int, last: bool = False):
        nonlocal text
        ids.extend([UNIT_ID] * units)
        cnt.extend([0] * units)
        body = line if last else line + "\n"
        l_ids = tk.encode(body)[0]
        for j, t in enumerate(l_ids):
            ids.append(t)
            cnt.append(n_end if j == 0 else 0)
        if ins is not None:
            ev_pos.append(len(ids) - 1)
            events.append(Event(ins.op, ins.dst, ins.src1, ins.src2, ins.imm, []))
        if not last:
            line_ends.append(len(ids) - 1)
        text += "    " * units + body

    for ins in s.instrs:
        if ins.op == NOP:
            continue
        if ins.op == ENDIF:
            indent = max(0, indent - 1)
            pending += 1
            continue
        if ins.op == OP2ID["ELSE"]:
            indent = max(0, indent - 1)
            emit(indent, "else:", ins, pending)
            indent += 1
        else:
            emit(indent, _stmt_py(ins), ins, pending)
            if ins.op in (OP2ID["IF_GT"], OP2ID["IF_EQ"]):
                indent += 1
        pending = 0
    pending += indent          # kapanmamış bloklar print satırında örtük kapanır (V5-G ile aynı anlam)
    emit(0, f"print(r{s.query_reg})", None, pending, last=True)
    full = [SORU_TOK] + ids + [CEVAP_TOK]
    cnt = [0] + cnt + [0]
    r = Rendered(text, full, [p + 1 for p in ev_pos], events, s.target, s.query_reg, s.n_regs)
    return r, cnt, [p + 1 for p in line_ends]


def _counter_labels(ids: List[int], line_ends: List[int]) -> Tuple[List[int], List[int]]:
    le = set(line_ends)
    c = p = 0
    cl, pl = [], []
    for t, i in enumerate(ids):
        if t in le:
            p, c = c, 0
        elif i == UNIT_ID:
            c += 1
        cl.append(min(c, N_CNT - 1))
        pl.append(min(p, N_CNT - 1))
    return cl, pl


def render52b(s: ProgramSample, fmt: str, tk):
    """-> (Rendered, ans, cnt, c_lab, p_lab) hepsi Rendered.ids ile hizalı (cevap token'ları hariç)."""
    ans = tk.encode(str(s.target))[0] + [D.SON_TOK]
    if fmt == "python":
        r, cnt, le = _render_py_units(s, tk)
        cl, pl = _counter_labels(r.ids, le)
    else:
        r = render_sample(s, fmt, tk)
        cnt = [0] * len(r.ids)
        cl, pl = [0] * len(r.ids), [0] * len(r.ids)
    return r, ans, cnt, cl, pl


def pack52b(items) -> Dict[str, torch.Tensor]:
    b = D.pack52([(r, a) for r, a, _c, _cl, _pl in items])
    B, T = b["ids"].shape
    cnt = torch.full((B, T), -100, dtype=torch.long)
    c_lab = torch.full((B, T), -100, dtype=torch.long)
    p_lab = torch.full((B, T), -100, dtype=torch.long)
    for i, (r, a, c, cl, pl) in enumerate(items):
        n = len(r.ids)
        cnt[i, :n] = torch.tensor(c)
        cnt[i, n:n + len(a)] = 0
        c_lab[i, :n] = torch.tensor(cl)
        p_lab[i, :n] = torch.tensor(pl)
    b["cnt"] = cnt
    b["c_lab"] = c_lab
    b["p_lab"] = p_lab
    return b


def pack_negatives_b(seqs, lm_targets: bool = False) -> Dict[str, torch.Tensor]:
    nb = D.pack_negatives(seqs, lm_targets)
    nb["cnt"] = torch.where(nb["valid"] > 0, torch.zeros_like(nb["op"]), torch.full_like(nb["op"], -100))
    nb["c_lab"] = torch.full_like(nb["op"], -100)
    nb["p_lab"] = torch.full_like(nb["op"], -100)
    return nb


def eval_set52b(split: str, reg: str, fmt: str, n: int, tk) -> List[ProgramSample]:
    if reg in D.REGIMES52:
        return D.eval_set(split, reg, fmt, n)
    base = {"val": 7_100_000, "test": 7_700_000, "test2": 11_500_000}[split]          # V5.2b iç içe rejimleri için yeni ayrık tohum uzayı
    rng = random.Random(base + 7919 * list(P1B).index(reg) + 104_729 * D.FMTS.index(fmt))
    return [sample_p1b(rng, reg, tk, fmt) for _ in range(n)]


def train_programs52b(seed: int, st: int, B: int, tk, lit_frac: float = 0.25, nest_frac: float = 0.35):
    n_nest = int(round(B * nest_frac))
    fmt, samps, lit = D.train_programs(seed, 20_000 + st, B - n_nest, lit_frac)
    rng = random.Random(6_600_000 + 1_000_003 * seed + 13 * st)
    samps = samps + [sample_p1b(rng, "nest_train", tk, fmt) for _ in range(n_nest)]
    return fmt, samps
