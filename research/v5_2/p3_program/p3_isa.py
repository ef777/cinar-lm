r"""P3a ISA: V5-A ISA + `loop` biti (IF_GT/IF_EQ + loop=1 ≡ while). Bağımsız oracle (YALNIZ veri/etiket/değerlendirme).

Oracle anlamı makine anlamıyla aynıdır (maskeli geçiş): koşul yanlışsa çerçeve etkisiz itilir, gövde maskeli geçilir, ENDIF çerçeveyi
çıkarır; çıkarılan çerçeve döngü çerçevesiyse VE adım öncesi bağlam etkinse PC çerçevenin adresine (döngü başı) döner.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import List, Tuple

from research.v5.v5a_execution.oracle import OP2ID, Instr

MODULUS = 64
N_REGS = 6
SEEDS = {"train": 8_400_000, "val": 8_500_000, "test_burned": 8_600_000, "test": 8_700_000}   # Ek 2: 8_600_000 duman koşularında görüldü
IF_OPS = (OP2ID["IF_GT"], OP2ID["IF_EQ"])
SIMPLE = ("SET", "COPY", "SWAP", "ADD", "SUB", "ADDI")


@dataclass(frozen=True)
class Ins:
    op: int
    dst: int = 0
    src1: int = 0
    src2: int = 0
    imm: int = 0
    loop: int = 0


@dataclass
class Prog:
    instrs: List[Ins]
    n_regs: int
    query_reg: int
    target: int
    final: List[int]
    pcs: List[int]            # oracle iç-adım PC dizisi (her adımda getirilen komut indeksi)
    halted: bool
    family: str
    prog_hash: str


def execute(instrs: List[Ins], n_regs: int = N_REGS, cap: int = 100_000) -> Tuple[List[int], List[int], bool]:
    regs = [0] * n_regs
    st: List[Tuple[bool, bool, bool, int, int]] = []          # (parent_act, cond, in_else, addr, loop)

    def active() -> bool:
        if not st:
            return True
        pa, c, e, _a, _l = st[-1]
        return pa and ((not c) if e else c)

    pc, pcs = 0, []
    while pc < len(instrs) and len(pcs) < cap:
        ins = instrs[pc]
        pcs.append(pc)
        act = active()
        op = ins.op
        nxt = pc + 1
        if op in IF_OPS:
            a, b = regs[ins.src1], regs[ins.src2]
            cond = (a > b if op == OP2ID["IF_GT"] else a == b) if act else False
            st.append((act, cond, False, pc, ins.loop))
        elif op == OP2ID["ELSE"]:
            if st:
                pa, c, _e, a_, l_ = st[-1]
                st[-1] = (pa, c, True, a_, l_)
        elif op == OP2ID["ENDIF"]:
            if st:
                _pa, _c, _e, addr, lp = st.pop()
                if lp and act:
                    nxt = addr
        elif act:
            o = op
            if o == OP2ID["SET"]:
                regs[ins.dst] = ins.imm % MODULUS
            elif o == OP2ID["COPY"]:
                regs[ins.dst] = regs[ins.src1]
            elif o == OP2ID["SWAP"]:
                regs[ins.dst], regs[ins.src1] = regs[ins.src1], regs[ins.dst]
            elif o == OP2ID["ADD"]:
                regs[ins.dst] = (regs[ins.src1] + regs[ins.src2]) % MODULUS
            elif o == OP2ID["SUB"]:
                regs[ins.dst] = (regs[ins.src1] - regs[ins.src2]) % MODULUS
            elif o == OP2ID["ADDI"]:
                regs[ins.dst] = (regs[ins.src1] + ins.imm) % MODULUS
            elif o in (OP2ID["MUL"], OP2ID["MOD"]):
                raise ValueError("P3a ISA'da MUL/MOD yok (mm=0 çekirdek)")
        pc = nxt
    return regs, pcs, pc >= len(instrs)


def run_python(instrs: List[Ins], n_regs: int = N_REGS) -> List[int]:
    """Gerçek Python ile (render + exec) bağımsız doğrulama — testlerde kullanılır."""
    lines, ind = [], 0
    for i in instrs:
        pad = "    " * ind
        o = i.op
        if o == OP2ID["SET"]:
            lines.append(f"{pad}r{i.dst} = {i.imm}")
        elif o == OP2ID["COPY"]:
            lines.append(f"{pad}r{i.dst} = r{i.src1}")
        elif o == OP2ID["SWAP"]:
            lines.append(f"{pad}r{i.dst}, r{i.src1} = r{i.src1}, r{i.dst}")
        elif o == OP2ID["ADD"]:
            lines.append(f"{pad}r{i.dst} = (r{i.src1} + r{i.src2}) % 64")
        elif o == OP2ID["SUB"]:
            lines.append(f"{pad}r{i.dst} = (r{i.src1} - r{i.src2}) % 64")
        elif o == OP2ID["ADDI"]:
            lines.append(f"{pad}r{i.dst} = (r{i.src1} + {i.imm}) % 64")
        elif o in IF_OPS:
            kw = "while" if i.loop else "if"
            cmp = ">" if o == OP2ID["IF_GT"] else "=="
            lines.append(f"{pad}{kw} r{i.src1} {cmp} r{i.src2}:")
            ind += 1
        elif o == OP2ID["ELSE"]:
            ind -= 1
            lines.append("    " * ind + "else:")
            ind += 1
        elif o == OP2ID["ENDIF"]:
            lines.append("    " * ind + "pass")
            ind -= 1
    env = {f"r{k}": 0 for k in range(n_regs)}
    exec("\n".join(lines) + "\n", {}, env)
    return [env[f"r{k}"] for k in range(n_regs)]


# ---------------------------------------------------------------------------
# Üreteçler
# ---------------------------------------------------------------------------

def _simple(rng: random.Random, regs: List[int]) -> Ins:
    name = rng.choice(SIMPLE)
    o = OP2ID[name]
    d = rng.choice(regs)
    if name == "SET":
        return Ins(o, dst=d, imm=rng.randint(0, 15))
    if name in ("COPY", "SWAP"):
        s = rng.choice([r for r in regs if r != d] or regs)
        return Ins(o, dst=d, src1=s)
    if name == "ADDI":
        return Ins(o, dst=d, src1=rng.choice(regs), imm=rng.randint(0, 15))
    return Ins(o, dst=d, src1=rng.choice(regs), src2=rng.choice(regs))


def _acc(rng: random.Random, regs: List[int]) -> Ins:
    """Döngü gövdesi işlemi: birikimli (idempotent değil) — ADDI d,d,c / ADD d,d,s / SUB d,d,s / SWAP (Ek 1)."""
    d = rng.choice(regs)
    u = rng.random()
    if u < 0.4:
        return Ins(OP2ID["ADDI"], dst=d, src1=d, imm=rng.randint(1, 15))
    if u < 0.65:
        return Ins(OP2ID["ADD"], dst=d, src1=d, src2=rng.choice(regs))
    if u < 0.85:
        return Ins(OP2ID["SUB"], dst=d, src1=d, src2=rng.choice(regs))
    s = rng.choice([r for r in regs if r != d] or regs)
    return Ins(OP2ID["SWAP"], dst=d, src1=s)


def _body(rng, data, lo=1, hi=3):
    """İlk işlem her zaman ADDI d,d,c (c ≥ 1): gövde döngüye duyarlı (Ek 1)."""
    n = max(1, rng.randint(lo, hi))
    d = rng.choice(data)
    return [Ins(OP2ID["ADDI"], dst=d, src1=d, imm=rng.randint(1, 15))] + [_acc(rng, data) for _ in range(n - 1)]


def _loop(rng, fam: str, n: int, regs: List[int]) -> List[Ins]:
    """regs: bu döngüye ayrılmış yazmaçlar (kontrol önce, sonra veri)."""
    GT, EQ, ELSE, END, ADDI, SET = (OP2ID[k] for k in ("IF_GT", "IF_EQ", "ELSE", "ENDIF", "ADDI", "SET"))
    if fam == "cnt_up":
        a, i, *data = regs
        return ([Ins(SET, dst=a, imm=n), Ins(SET, dst=i, imm=0), Ins(GT, src1=a, src2=i, loop=1)]
                + _body(rng, data) + [Ins(ADDI, dst=i, src1=i, imm=1), Ins(END)])
    if fam == "cnt_down":
        c, z, *data = regs
        return ([Ins(SET, dst=c, imm=n), Ins(SET, dst=z, imm=0), Ins(GT, src1=c, src2=z, loop=1)]
                + _body(rng, data) + [Ins(ADDI, dst=c, src1=c, imm=63), Ins(END)])
    if fam == "sub_while":
        x, t, k, *data = regs
        step = rng.randint(1, max(1, min(3, 56 // max(1, n))))
        thr = rng.randint(step - 1, max(step - 1, min(6, 63 - n * step)))
        x0 = thr + (n - 1) * step + rng.randint(1, step) if n > 0 else rng.randint(0, thr)
        assert x0 < MODULUS
        return ([Ins(SET, dst=x, imm=x0), Ins(SET, dst=t, imm=thr), Ins(SET, dst=k, imm=0), Ins(GT, src1=x, src2=t, loop=1),
                 Ins(ADDI, dst=x, src1=x, imm=MODULUS - step), Ins(ADDI, dst=k, src1=k, imm=1)] + _body(rng, data, 0, 1) + [Ins(END)])
    if fam == "loop_if":
        a, i, j, pp, *data = regs
        per = rng.randint(2, 4)
        return ([Ins(SET, dst=a, imm=n), Ins(SET, dst=i, imm=0), Ins(SET, dst=j, imm=0), Ins(SET, dst=pp, imm=per),
                 Ins(GT, src1=a, src2=i, loop=1), Ins(ADDI, dst=j, src1=j, imm=1), Ins(EQ, src1=j, src2=pp)]
                + [Ins(SET, dst=j, imm=0)] + _body(rng, data, 1, 1) + [Ins(ELSE)] + _body(rng, data, 1, 1)
                + [Ins(END), Ins(ADDI, dst=i, src1=i, imm=1), Ins(END)])
    raise KeyError(fam)


FAMS = ("cnt_up", "cnt_down", "sub_while", "loop_if")
N_CTRL = {"cnt_up": 2, "cnt_down": 2, "sub_while": 3, "loop_if": 4}
REGIMES = ("iid", "it16", "it32", "it63", "zero", "nested", "nested_long", "loop_in_if", "seq2", "noloop")
ITER = {"iid": (1, 8), "it16": (9, 16), "it32": (17, 32), "it63": (33, 63), "zero": (0, 0)}


def loop_written(instrs: List[Ins]) -> List[int]:
    """İlk (en dış) döngünün gövdesinde yazılan yazmaçlar (sorgu adayları; DESIGN Ek 1)."""
    h = next((k for k, i in enumerate(instrs) if i.loop), None)
    if h is None:
        return []
    depth, w = 0, set()
    for i in instrs[h:]:
        if i.op in IF_OPS:
            depth += 1
        elif i.op == OP2ID["ENDIF"]:
            depth -= 1
            if depth == 0:
                break
        elif i.op in (OP2ID[n] for n in SIMPLE):
            w.add(i.dst)
            if i.op == OP2ID["SWAP"]:
                w.add(i.src1)
    return sorted(w)


def _finish(rng, instrs, fam) -> Prog:
    final, pcs, halted = execute(instrs)
    cand = loop_written(instrs)
    q = rng.choice(cand) if cand else rng.randrange(N_REGS)
    key = repr([(i.op, i.dst, i.src1, i.src2, i.imm, i.loop) for i in instrs]) + f"|{q}"
    return Prog(instrs, N_REGS, q, final[q], final, pcs, halted, fam, hashlib.sha1(key.encode()).hexdigest()[:16])


def sample(rng: random.Random, regime: str) -> Prog:
    allr = list(range(N_REGS))
    pre = lambda: [_simple(rng, allr) for _ in range(rng.randint(0, 2))]  # noqa: E731
    if regime in ITER:
        fam = rng.choice(FAMS)
        lo, hi = ITER[regime]
        n = rng.randint(lo, hi)
        regs = rng.sample(allr, N_REGS)
        body = pre() + _loop(rng, fam, n, regs)
        return _finish(rng, body, fam)
    if regime in ("nested", "nested_long"):
        lo, hi = (1, 4) if regime == "nested" else (5, 8)
        n1, n2 = rng.randint(lo, hi), rng.randint(lo, hi)
        a, i, b, j, *data = rng.sample(allr, N_REGS)
        GT, END, ADDI, SET = (OP2ID[k] for k in ("IF_GT", "ENDIF", "ADDI", "SET"))
        inner = [Ins(SET, dst=b, imm=n2), Ins(SET, dst=j, imm=0), Ins(GT, src1=b, src2=j, loop=1)] + _body(rng, data) \
            + [Ins(ADDI, dst=j, src1=j, imm=1), Ins(END)]
        body = [Ins(SET, dst=a, imm=n1), Ins(SET, dst=i, imm=0), Ins(GT, src1=a, src2=i, loop=1)] + inner \
            + [Ins(ADDI, dst=i, src1=i, imm=1), Ins(END)]
        return _finish(rng, pre() + body, regime)
    if regime == "loop_in_if":
        fam = rng.choice(("cnt_up", "cnt_down", "sub_while"))
        n = rng.randint(1, 8)
        u, v, *rest = rng.sample(allr, N_REGS)
        GT, ELSE, END, SET = (OP2ID[k] for k in ("IF_GT", "ELSE", "ENDIF", "SET"))
        head = [Ins(SET, dst=u, imm=rng.randint(0, 15)), Ins(SET, dst=v, imm=rng.randint(0, 15)), Ins(GT, src1=u, src2=v)]
        lp = _loop(rng, fam, n, rest)                       # 4 yazmaç: kontrol (2–3) + veri
        other = _body(rng, [u, v], 1, 2)
        if rng.random() < 0.5:
            body = head + lp + [Ins(ELSE)] + other + [Ins(END)]
        else:
            body = head + other + [Ins(ELSE)] + lp + [Ins(END)]
        return _finish(rng, body, "loop_in_if")
    if regime == "seq2":
        f1, f2 = rng.choice(("cnt_up", "cnt_down")), rng.choice(("cnt_up", "cnt_down"))
        r1 = rng.sample(allr, N_REGS)
        r2 = rng.sample(allr, N_REGS)
        body = _loop(rng, f1, rng.randint(1, 8), r1) + _loop(rng, f2, rng.randint(1, 8), r2)
        return _finish(rng, pre() + body, "seq2")
    if regime == "noloop":
        from research.v5_2 import v52_data as D
        raise RuntimeError("noloop: eval_set ile üretilir")
    raise KeyError(regime)


def _from_v52(s) -> Prog:
    ins = [Ins(i.op, i.dst, i.src1, i.src2, i.imm, 0) for i in s.instrs]
    final, pcs, halted = execute(ins, s.n_regs)
    return Prog(ins, s.n_regs, s.query_reg, final[s.query_reg], final, pcs, halted, "noloop", s.prog_hash)


def eval_set(split: str, regime: str, n: int) -> List[Prog]:
    if regime == "noloop":
        from research.v5_2 import v52_data as D
        return [_from_v52(s) for s in D.eval_set(split, "iid", "python", n)]
    rng = random.Random(SEEDS[split] + 7_919 * REGIMES.index(regime))
    return [sample(rng, regime) for _ in range(n)]


def train_batch(seed: int, st: int, B: int, noloop_frac: float = 0.25) -> List[Prog]:
    rng = random.Random(SEEDS["train"] + 1_000_003 * seed + 17 * st)
    n_no = int(round(B * noloop_frac))
    out = [sample(rng, "iid") for _ in range(B - n_no)]
    if n_no:
        from research.v5_2 import v52_data as D
        _f, ss, _l = D.train_programs(seed, 30_000 + st, n_no, 0.0)
        out += [_from_v52(s) for s in ss]
    return out
