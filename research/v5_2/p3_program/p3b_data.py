r"""P3b veri: P3a döngülü programları ham metin olarak (Python girinti birimleri + `while`; Türkçe `... OLDUĞU SÜRECE:` / `BİTİR`).

Etiketler (YALNIZ eğitim/değerlendirme): V5.2b etiketleri (op/dst/src/imm/q/y/gate + Python sayımı cnt, c_lab, p_lab) +
`loop`: IF olaylarında döngü biti (0/1), diğer konumlarda −100.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch

from research.v5.v5a_execution.oracle import OP2ID
from research.v5.v5g_bridge.bridge import CEVAP_TOK, PROMPT, SORU_TOK, Event, Rendered, _stmt_py, _stmt_tr
from research.v5_2 import v52_data as D
from research.v5_2.p3_program import p3_isa as I
from research.v5_2.v52b import v52b_data as BD

ENDIF = OP2ID["ENDIF"]
IF_OPS = (OP2ID["IF_GT"], OP2ID["IF_EQ"])
REGIMES = I.REGIMES


def _py_stmt(ins) -> str:
    if ins.loop and ins.op in IF_OPS:
        cmp = ">" if ins.op == OP2ID["IF_GT"] else "=="
        return f"while r{ins.src1} {cmp} r{ins.src2}:"
    return _stmt_py(ins)


def _tr_stmt(ins) -> str:
    if ins.loop and ins.op in IF_OPS:
        cmp = ">" if ins.op == OP2ID["IF_GT"] else "=="
        return f"r{ins.src1} {cmp} r{ins.src2} OLDUĞU SÜRECE:"
    return _stmt_tr(ins)


def _render_py(p: I.Prog, tk):
    ids: List[int] = []
    cnt: List[int] = []
    ev_pos: List[int] = []
    events: List[Event] = []
    loops: List[int] = []
    text = PROMPT["python"]
    h = tk.encode(text)[0]
    ids += h
    cnt += [0] * len(h)
    line_ends = [len(h) - 1]
    indent, pending = 0, 0

    def emit(units, line, ins, n_end, last=False):
        nonlocal text
        ids.extend([BD.UNIT_ID] * units)
        cnt.extend([0] * units)
        body = line if last else line + "\n"
        l_ids = tk.encode(body)[0]
        for j, t in enumerate(l_ids):
            ids.append(t)
            cnt.append(n_end if j == 0 else 0)
        if ins is not None:
            ev_pos.append(len(ids) - 1)
            events.append(Event(ins.op, ins.dst, ins.src1, ins.src2, ins.imm, []))
            loops.append(int(ins.loop))
        if not last:
            line_ends.append(len(ids) - 1)
        text += "    " * units + body

    for ins in p.instrs:
        if ins.op == 0:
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
            emit(indent, _py_stmt(ins), ins, pending)
            if ins.op in IF_OPS:
                indent += 1
        pending = 0
    pending += indent
    emit(0, f"print(r{p.query_reg})", None, pending, last=True)
    full = [SORU_TOK] + ids + [CEVAP_TOK]
    cnt = [0] + cnt + [0]
    r = Rendered(text, full, [q + 1 for q in ev_pos], events, p.target, p.query_reg, p.n_regs)
    cl, pl = BD._counter_labels(full, [q + 1 for q in line_ends])
    return r, cnt, cl, pl, loops


def _render_tr(p: I.Prog, tk):
    text = PROMPT["turkish"]
    marks = []
    clauses = [ins for ins in p.instrs if ins.op != 0]
    for j, ins in enumerate(clauses):
        text += ("; " if j > 0 else "") + _tr_stmt(ins)
        marks.append((len(text), ins))
    text += f". Son durumda r{p.query_reg} kaçtır?"
    ids, starts, ends = tk.encode(text)
    ev_pos, events, loops = [], [], []
    for c, ins in marks:
        t = next(ti for ti in range(len(ids)) if starts[ti] <= c < ends[ti])
        ev_pos.append(t + 1)
        events.append(Event(ins.op, ins.dst, ins.src1, ins.src2, ins.imm, []))
        loops.append(int(ins.loop))
    assert len(set(ev_pos)) == len(ev_pos), text
    full = [SORU_TOK] + ids + [CEVAP_TOK]
    z = [0] * len(full)
    return Rendered(text, full, ev_pos, events, p.target, p.query_reg, p.n_regs), z, z, z, loops


def render_p3b(p: I.Prog, fmt: str, tk):
    ans = tk.encode(str(p.target))[0] + [D.SON_TOK]
    r, cnt, cl, pl, loops = _render_py(p, tk) if fmt == "python" else _render_tr(p, tk)
    return r, ans, cnt, cl, pl, loops


def pack_p3b(items) -> Dict[str, torch.Tensor]:
    b = BD.pack52b([(r, a, c, cl, pl) for r, a, c, cl, pl, _l in items])
    B, T = b["ids"].shape
    lp = torch.full((B, T), -100, dtype=torch.long)
    for i, (r, _a, _c, _cl, _pl, loops) in enumerate(items):
        for pos, e, f in zip(r.ev_pos, r.events, loops):
            if e.op in IF_OPS:
                lp[i, pos] = f
    b["loop"] = lp
    return b


def as_p3b_item(s, fmt: str, tk):
    """V5.2b örneği (ProgramSample) -> P3b öğesi (loop=0)."""
    r, a, c, cl, pl = BD.render52b(s, fmt, tk)
    return r, a, c, cl, pl, [0] * len(r.events)


def train_batch_p3b(seed: int, st: int, B: int, tk, loop_frac: float = 0.5):
    """Karışım: döngülü P3a eğitim programları (n ≤ 8) + V5.2b eğitim karışımı (döngüsüz; iç içe IF, lit, sayılar)."""
    n_loop = int(round(B * loop_frac))
    fmt, samps = BD.train_programs52b(seed, 40_000 + st, B - n_loop, tk)
    progs = [p for p in I.train_batch(seed, 50_000 + st, n_loop * 2, noloop_frac=0.0)][:n_loop]
    items = [render_p3b(p, fmt, tk) for p in progs] + [as_p3b_item(s, fmt, tk) for s in samps]
    return fmt, items


def eval_items(split: str, reg: str, fmt: str, n: int, tk):
    return [render_p3b(p, fmt, tk) for p in I.eval_set(split, reg, n)]
