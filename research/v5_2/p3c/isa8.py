r"""P3c ISA-8: 8-bit ikiye-tümleyen değerler (−128..127), 16 yazmaç, döngü biti (P3a), REM / LOAD / STORE.

YALNIZ eğitim etiketi / bağımsız doğrulama içindir (çıkarımda kullanılmaz). `compile_code` V4 `code_exec` alt kümesini (Python
`ast`) ISA-8'e çevirir; `execute` P3a ile aynı maskeli-gezinme anlamını kullanır (koşulu yanlış gövde maskeli gezilir).

İşlemler (V5-A kimlikleri korunur; 7=MUL kullanılmaz; 8 artık REM):
  SET d,imm | COPY d,s1 | SWAP d,s1 | ADD d,s1,s2 | SUB d,s1,s2 | ADDI d,s1,imm | REM d,s1,imm (Python %, imm∈2..8)
  IF_GT s1,s2 (işaretli) | IF_EQ s1,s2 | ELSE | ENDIF | LOAD d,s1,imm: d=R[(imm+s1) mod 16] | STORE s1,s2,imm: R[(imm+s1) mod 16]=s2
"""
from __future__ import annotations

import ast
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

BITS = 8
MOD = 256
R = 16
LIST_BASE = 8
OPS = ["NOP", "SET", "COPY", "SWAP", "ADD", "SUB", "ADDI", "MUL", "REM", "IF_GT", "IF_EQ", "ELSE", "ENDIF", "LOAD", "STORE"]
OP = {n: i for i, n in enumerate(OPS)}
N_OPS = len(OPS)
IF_OPS = (OP["IF_GT"], OP["IF_EQ"])
USES_DST = {OP[n] for n in ("SET", "COPY", "SWAP", "ADD", "SUB", "ADDI", "REM", "LOAD")}
USES_S1 = {OP[n] for n in ("COPY", "SWAP", "ADD", "SUB", "ADDI", "REM", "IF_GT", "IF_EQ", "LOAD", "STORE")}
USES_S2 = {OP[n] for n in ("ADD", "SUB", "IF_GT", "IF_EQ", "STORE")}
USES_IMM = {OP[n] for n in ("SET", "ADDI", "REM", "LOAD", "STORE")}


def s8(v: int) -> int:
    v %= MOD
    return v - MOD if v >= 128 else v


@dataclass
class Ins:
    op: int
    dst: int = 0
    src1: int = 0
    src2: int = 0
    imm: int = 0
    loop: int = 0
    anchor: int = -1          # kaynak metindeki karakter konumu (P3c-b: hangi token'da üretilir)

    def __repr__(self):
        o = OPS[self.op]
        f = []
        if self.op in USES_DST:
            f.append(f"r{self.dst}")
        if self.op in USES_S1:
            f.append(f"r{self.src1}")
        if self.op in USES_S2:
            f.append(f"r{self.src2}")
        if self.op in USES_IMM:
            f.append(str(s8(self.imm)))
        return f"{o}{'*' if self.loop else ''} " + ",".join(f)


def execute(prog: List[Ins], cap: int = 20_000, trace: Optional[List[int]] = None) -> Tuple[List[int], int, bool]:
    regs = [0] * R
    st: List[Tuple[bool, bool, bool, int, int]] = []

    def active():
        if not st:
            return True
        pa, c, e, _a, _l = st[-1]
        return pa and ((not c) if e else c)

    pc = steps = 0
    while pc < len(prog) and steps < cap:
        ins = prog[pc]
        steps += 1
        if trace is not None:
            trace.append(pc)
        act = active()
        op = ins.op
        nxt = pc + 1
        if op in IF_OPS:
            a, b = s8(regs[ins.src1]), s8(regs[ins.src2])
            cond = (a > b if op == OP["IF_GT"] else a == b) if act else False
            st.append((act, cond, False, pc, ins.loop))
        elif op == OP["ELSE"]:
            if st:
                pa, c, _e, a_, l_ = st[-1]
                st[-1] = (pa, c, True, a_, l_)
        elif op == OP["ENDIF"]:
            if st:
                _pa, _c, _e, addr, lp = st.pop()
                if lp and act:
                    nxt = addr
        elif act:
            o = op
            if o == OP["SET"]:
                regs[ins.dst] = ins.imm % MOD
            elif o == OP["COPY"]:
                regs[ins.dst] = regs[ins.src1]
            elif o == OP["SWAP"]:
                regs[ins.dst], regs[ins.src1] = regs[ins.src1], regs[ins.dst]
            elif o == OP["ADD"]:
                regs[ins.dst] = (regs[ins.src1] + regs[ins.src2]) % MOD
            elif o == OP["SUB"]:
                regs[ins.dst] = (regs[ins.src1] - regs[ins.src2]) % MOD
            elif o == OP["ADDI"]:
                regs[ins.dst] = (regs[ins.src1] + ins.imm) % MOD
            elif o == OP["REM"]:
                regs[ins.dst] = s8(regs[ins.src1]) % ins.imm
            elif o == OP["LOAD"]:
                regs[ins.dst] = regs[(ins.imm + regs[ins.src1]) % R]
            elif o == OP["STORE"]:
                regs[(ins.imm + regs[ins.src1]) % R] = regs[ins.src2]
            elif o == OP["MUL"]:
                raise ValueError("MUL yok")
        pc = nxt
    return regs, steps, pc >= len(prog)


# ---------------------------------------------------------------------------
# Eğitim-zamanı derleyici: V4 code_exec alt kümesi (Python ast) -> ISA-8
# ---------------------------------------------------------------------------

class CompileError(Exception):
    pass


@dataclass
class Compiled:
    code: str
    prog: List[Ins]
    query: int
    answer: int
    names: Dict[str, int] = field(default_factory=dict)


class _C:
    def __init__(self, code: str):
        self.code = code
        self.lines = code.split("\n")
        self.off = [0]
        for ln in self.lines:
            self.off.append(self.off[-1] + len(ln) + 1)
        self.p: List[Ins] = []
        self.reg: Dict[str, int] = {}
        self.lists: Dict[str, int] = {}

    # --- yardımcılar
    def pos(self, node, end=False) -> int:
        if end:
            return self.off[node.end_lineno - 1] + node.end_col_offset - 1
        return self.off[node.lineno - 1] + node.col_offset

    def r(self, name: str) -> int:
        if name not in self.reg:
            if len(self.reg) >= LIST_BASE:
                raise CompileError("yazmaç taştı")
            self.reg[name] = len(self.reg)
        return self.reg[name]

    def emit(self, op, anchor, **kw):
        self.p.append(Ins(OP[op], anchor=anchor, **kw))

    def const(self, node) -> int:
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
            return -node.operand.value
        raise CompileError(f"sabit değil: {ast.dump(node)}")

    def is_const(self, node) -> bool:
        try:
            self.const(node)
            return True
        except CompileError:
            return False

    def operand(self, node, tmp: str) -> int:
        """Ad -> yazmaç; sabit -> SET tmp (sabitin bittiği karakterde)."""
        if isinstance(node, ast.Name):
            return self.r(node.id)
        v = self.const(node)
        t = self.r(tmp)
        self.emit("SET", self.pos(node, end=True), dst=t, imm=v % MOD)
        return t

    # --- koşullar: IF_* paketini üretir (anchor = başlığın ':' konumu)
    def cond(self, test, anchor, loop=0):
        if not (isinstance(test, ast.Compare) and len(test.ops) == 1):
            raise CompileError("koşul")
        op = test.ops[0]
        left, right = test.left, test.comparators[0]
        if isinstance(left, ast.BinOp) and isinstance(left.op, ast.Mod):
            a = self.r(left.left.id)
            k = self.const(left.right)
            t = self.r("_rem")
            self.emit("REM", self.pos(left.right, end=True), dst=t, src1=a, imm=k)
            a = t
        else:
            a = self.operand(left, "_ca")
        b = self.operand(right, "_cb")
        if isinstance(op, ast.Gt):
            self.emit("IF_GT", anchor, src1=a, src2=b, loop=loop)
        elif isinstance(op, ast.Lt):
            self.emit("IF_GT", anchor, src1=b, src2=a, loop=loop)
        elif isinstance(op, ast.Eq):
            self.emit("IF_EQ", anchor, src1=a, src2=b, loop=loop)
        else:
            raise CompileError("karşılaştırma")

    def header_colon(self, node) -> int:
        """`for/while/if ...:` başlığındaki ':' karakteri (gövdenin ilk deyiminden önceki son ':')."""
        b0 = node.body[0]
        start = self.pos(b0)
        k = self.code.rfind(":", 0, start)
        if k < 0:
            raise CompileError("':' yok")
        return k

    def next_stmt_anchor(self, end_char: int) -> int:
        """Blok kapanışı: bloğun bittiği satırdan sonraki ilk boşluk-olmayan karakter."""
        k = self.code.find("\n", end_char)
        if k < 0:
            return len(self.code) - 1
        k += 1
        while k < len(self.code) and self.code[k] in " \t":
            k += 1
        return min(k, len(self.code) - 1)

    # --- deyimler
    def stmts(self, body):
        for s in body:
            self.stmt(s)

    def stmt(self, s):
        if isinstance(s, ast.Assign):
            tgt = s.targets[0]
            if isinstance(tgt, ast.Tuple):
                vals = s.value
                if not isinstance(vals, ast.Tuple) or len(vals.elts) != len(tgt.elts):
                    raise CompileError("tuple")
                if all(self.is_const(v) for v in vals.elts):
                    for n_, v in zip(tgt.elts, vals.elts):
                        self.emit("SET", self.pos(v, end=True), dst=self.r(n_.id), imm=self.const(v) % MOD)
                elif (len(tgt.elts) == 2 and all(isinstance(v, ast.Name) for v in vals.elts)
                      and vals.elts[0].id == tgt.elts[1].id and vals.elts[1].id == tgt.elts[0].id):
                    self.emit("SWAP", self.pos(s, end=True), dst=self.r(tgt.elts[0].id), src1=self.r(tgt.elts[1].id))
                else:
                    raise CompileError("tuple atama")
                return
            name = tgt.id
            v = s.value
            if isinstance(v, ast.List):
                n = self.r(name + "#len")
                self.lists[name] = n
                self.emit("SET", self.pos(v), dst=n, imm=0)
                t = self.r("_el")
                for e in v.elts:
                    a = self.pos(e, end=True)
                    self.emit("SET", a, dst=t, imm=self.const(e) % MOD)
                    self.emit("STORE", a, src1=n, src2=t, imm=LIST_BASE)
                    self.emit("ADDI", a, dst=n, src1=n, imm=1)
                return
            if self.is_const(v):
                self.emit("SET", self.pos(v, end=True), dst=self.r(name), imm=self.const(v) % MOD)
                return
            if isinstance(v, ast.BinOp) and isinstance(v.op, (ast.Add, ast.Sub)) and all(isinstance(x, ast.Name) for x in (v.left, v.right)):
                self.emit("ADD" if isinstance(v.op, ast.Add) else "SUB", self.pos(s, end=True), dst=self.r(name),
                          src1=self.r(v.left.id), src2=self.r(v.right.id))
                return
            if isinstance(v, ast.Name):
                self.emit("COPY", self.pos(s, end=True), dst=self.r(name), src1=self.r(v.id))
                return
            raise CompileError("atama")
        if isinstance(s, ast.AugAssign):
            d = self.r(s.target.id)
            if self.is_const(s.value):
                c = self.const(s.value)
                c = c if isinstance(s.op, ast.Add) else -c
                self.emit("ADDI", self.pos(s, end=True), dst=d, src1=d, imm=c % MOD)
                return
            if isinstance(s.value, ast.Name):
                self.emit("ADD" if isinstance(s.op, ast.Add) else "SUB", self.pos(s, end=True), dst=d, src1=d, src2=self.r(s.value.id))
                return
            raise CompileError("augassign")
        if isinstance(s, ast.If):
            self.cond(s.test, self.header_colon(s))
            self.stmts(s.body)
            if s.orelse:
                k = self.code.rfind("else", 0, self.pos(s.orelse[0]))
                self.emit("ELSE", self.code.find(":", k))
                self.stmts(s.orelse)
            self.emit("ENDIF", self.next_stmt_anchor(self.pos(s, end=True)))
            return
        if isinstance(s, ast.While):
            self.cond(s.test, self.header_colon(s), loop=1)
            self.stmts(s.body)
            self.emit("ENDIF", self.next_stmt_anchor(self.pos(s, end=True)))
            return
        if isinstance(s, ast.For):
            it = s.iter
            if not (isinstance(it, ast.Call) and it.func.id == "range" and len(it.args) == 2):
                raise CompileError("for")
            # baş-artırım biçimi: v = a-1; L = b-1; while L > v: v += 1; gövde  (kapanış = yalnız ENDIF; çıkışta v = b-1 = Python)
            v = self.r(s.target.id)
            lim = self.r("_lim")
            a0, a1 = self.pos(it.args[0], end=True), self.pos(it.args[1], end=True)
            self.emit("SET", a0, dst=v, imm=self.const(it.args[0]) % MOD)
            self.emit("ADDI", a0, dst=v, src1=v, imm=MOD - 1)
            self.emit("SET", a1, dst=lim, imm=self.const(it.args[1]) % MOD)
            self.emit("ADDI", a1, dst=lim, src1=lim, imm=MOD - 1)
            hc = self.header_colon(s)
            self.emit("IF_GT", hc, src1=lim, src2=v, loop=1)
            self.emit("ADDI", hc, dst=v, src1=v, imm=1)
            self.stmts(s.body)
            self.emit("ENDIF", self.next_stmt_anchor(self.pos(s, end=True)))
            return
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call) and s.value.func.id == "print":
            return self.print_(s.value.args[0])
        raise CompileError(f"deyim: {type(s).__name__}")

    def _list_loop(self, lst: str, var: str, a_head: int):
        n = self.lists[lst]
        j = self.r("_j")
        self.emit("SET", a_head, dst=j, imm=0)
        x = self.r(var)
        self.emit("IF_GT", a_head, src1=n, src2=j, loop=1)
        self.emit("LOAD", a_head, dst=x, src1=j, imm=LIST_BASE)
        return j, x

    def print_(self, e):
        if isinstance(e, ast.Name):
            return self.r(e.id)
        end = len(self.code) - 1
        if isinstance(e, ast.Call) and e.func.id == "sum":
            g = e.args[0]
            comp = g.generators[0]
            acc = self.r("_acc")
            self.emit("SET", self.pos(e), dst=acc, imm=0)
            j, x = self._list_loop(comp.iter.id, comp.target.id, self.pos(comp.iter, end=True))
            self.cond(comp.ifs[0], self.pos(comp.ifs[0], end=True))
            if isinstance(g.elt, ast.Name):
                self.emit("ADD", end, dst=acc, src1=acc, src2=x)
            else:
                self.emit("ADDI", end, dst=acc, src1=acc, imm=self.const(g.elt) % MOD)
            self.emit("ENDIF", end)
            self.emit("ADDI", end, dst=j, src1=j, imm=1)
            self.emit("ENDIF", end)
            return acc
        if isinstance(e, ast.BinOp) and isinstance(e.op, ast.Sub) and all(isinstance(c, ast.Call) for c in (e.left, e.right)):
            outs = []
            for call in (e.left, e.right):
                fn, lst = call.func.id, call.args[0].id
                m = self.r("_" + fn)
                a0 = self.pos(call.func, end=True)
                j = self.r("_j")
                n = self.lists[lst]
                self.emit("SET", a0, dst=j, imm=0)
                self.emit("LOAD", a0, dst=m, src1=j, imm=LIST_BASE)
                ah = self.pos(call.args[0])
                x = self.r("_x")
                self.emit("IF_GT", ah, src1=n, src2=j, loop=1)
                self.emit("LOAD", ah, dst=x, src1=j, imm=LIST_BASE)
                am = self.pos(call.args[0], end=True)
                if fn == "max":
                    self.emit("IF_GT", am, src1=x, src2=m)
                else:
                    self.emit("IF_GT", am, src1=m, src2=x)
                self.emit("COPY", am, dst=m, src1=x)
                ae = self.pos(call, end=True)
                self.emit("ENDIF", ae)
                self.emit("ADDI", ae, dst=j, src1=j, imm=1)
                self.emit("ENDIF", ae)
                outs.append(m)
            d = self.r("_d")
            self.emit("SUB", end, dst=d, src1=outs[0], src2=outs[1])
            return d
        raise CompileError("print ifadesi")


def compile_code(code: str) -> Compiled:
    tree = ast.parse(code)
    c = _C(code)
    q = None
    for s in tree.body:
        r_ = c.stmt(s)
        if r_ is not None:
            q = r_
    if q is None:
        raise CompileError("print yok")
    regs, _steps, halted = execute(c.p)
    if not halted:
        raise CompileError("durmadı")
    return Compiled(code, c.p, q, s8(regs[q]), dict(c.reg))


def python_answer(code: str) -> int:
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return int(buf.getvalue().strip())


# ---------------------------------------------------------------------------
# Örnek kümeleri (V4 üreticisi; aile reddetmeli örnekleme) ve P3a programlarının ISA-8'e taşınması
# ---------------------------------------------------------------------------

SEEDS = {"train": 9_100_000, "val": 9_200_000, "test": 9_700_000}
FAMS = (0, 1, 2, 3)


def family(code: str) -> int:
    return 2 if "xs =" in code else (0 if "for " in code else (3 if "while" in code else 1))


@dataclass
class Sample:
    code: str
    prog: List[Ins]
    query: int
    target: int            # işaretli cevap
    final: List[int]       # 16 yazmacın son değeri (0..255)
    pcs: List[int]
    fam: int
    src: str


def from_code(code: str, src: str) -> Sample:
    c = compile_code(code)
    tr: List[int] = []
    regs, _st, halted = execute(c.prog, trace=tr)
    assert halted
    return Sample(code, c.prog, c.query, c.answer, regs, tr, family(code), src)


def v4_set(split: str, ood: bool, fam: int, n: int) -> List[Sample]:
    from research.v4.v4_lm.code_tasks import gen_code_exec
    rng = random.Random(SEEDS[split] + 1_000 * fam + (500 if ood else 0))
    out = []
    while len(out) < n:
        ex = gen_code_exec(rng, ood=ood)
        code = ex.prompt.split("\n", 1)[1]
        if family(code) == fam:
            s = from_code(code, f"v4_{'ood' if ood else 'iid'}")
            assert s.target == int(ex.answer)
            out.append(s)
    return out


def from_p3a(p) -> Optional[Sample]:
    prog = [Ins(i.op, i.dst, i.src1, i.src2, i.imm, int(i.loop)) for i in p.instrs]
    tr: List[int] = []
    regs, _st, halted = execute(prog, trace=tr)
    if not halted:
        return None
    return Sample("", prog, p.query_reg, s8(regs[p.query_reg]), regs, tr, -1, "p3a")


def train_batch8(seed: int, st: int, B: int) -> List[Sample]:
    from research.v4.v4_lm.code_tasks import gen_code_exec
    from research.v5_2.p3_program import p3_isa as P3
    rng = random.Random(SEEDS["train"] + 1_000_003 * seed + 7 * st)
    out = []
    for p in P3.train_batch(seed, 70_000 + st, B):
        s = from_p3a(p)
        if s is not None and len(out) < B // 2:
            out.append(s)
    while len(out) < B:
        ex = gen_code_exec(rng, ood=False)
        out.append(from_code(ex.prompt.split("\n", 1)[1], "v4_iid"))
    return out
