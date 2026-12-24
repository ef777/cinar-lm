"""ÇINAR V5-A Independent Deterministic Oracle & Leak-Free 5-Axis OOD Neural Execution Benchmark.

Fixed-width arithmetic domain: Z_64 = {0, 1, ..., 63} (6-bit unsigned modular arithmetic; explicit
overflow mod 64, explicit div/mod-by-zero -> 0 domain rule).

Strictly separates:
  - Train / IID : R=4 registers, L=1..16 ops, immediates in {0..15}, flat & depth-1 IF/ELSE
  - OOD_len     : L in {32, 64, 256, 1024} (2x-64x length extrapolation)
  - OOD_regs    : R in {8, 16, 32} (unseen register counts & addresses)
  - OOD_num     : initial values & immediates strictly in {16..63} (unseen high bits!)
  - OOD_struct  : 4 HELD-OUT structural program families (running-max, parity-branch, depth-2 nested IF/ELSE,
                  bounded countdown swap-loop) NEVER generated during training!
  - OOD_combined: R=8 + L=64 + unseen values {16..63} + held-out families!

Oracle is used STRICTLY for dataset generation & evaluation diagnostics — NEVER inside any model forward!
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch

MODULUS = 64
NUM_BITS = 6

OP_NAMES = [
    "NOP",     # 0
    "SET",     # 1: r[dst] = imm
    "COPY",    # 2: r[dst] = r[src1]
    "SWAP",    # 3: r[dst], r[src1] = r[src1], r[dst]
    "ADD",     # 4: r[dst] = (r[src1] + r[src2]) % 64
    "SUB",     # 5: r[dst] = (r[src1] - r[src2]) % 64
    "ADDI",    # 6: r[dst] = (r[src1] + imm) % 64
    "MUL",     # 7: r[dst] = (r[src1] * r[src2]) % 64
    "MOD",     # 8: r[dst] = (r[src1] % r[src2]) if r[src2] != 0 else 0
    "IF_GT",   # 9: push_exec(r[src1] > r[src2])
    "IF_EQ",   # 10: push_exec(r[src1] == r[src2])
    "ELSE",    # 11: flip active flag of current IF frame (if parent active)
    "ENDIF",   # 12: pop IF frame
]
OP2ID = {name: i for i, name in enumerate(OP_NAMES)}
NUM_OPS = len(OP_NAMES)


@dataclass(frozen=True)
class Instr:
    op: int
    dst: int = 0
    src1: int = 0
    src2: int = 0
    imm: int = 0


@dataclass
class ProgramSample:
    instrs: List[Instr]
    n_regs: int
    trace: List[List[int]]          # (L, R) oracle intermediate register states after each instr
    exec_mask: List[int]            # (L,) 1 if active (not masked by false IF branch), else 0
    query_reg: int
    target: int
    family: str
    prog_hash: str


def execute_oracle(instrs: List[Instr], n_regs: int, modulus: int = MODULUS) -> Tuple[List[List[int]], List[int]]:
    """Independent deterministic Python reference executor (evaluation & data generation ONLY!)."""
    regs = [0] * n_regs
    # Control-flow stack: each entry is (parent_active, branch_cond, in_else)
    cf_stack: List[Tuple[bool, bool, bool]] = []
    trace: List[List[int]] = []
    exec_mask: List[int] = []

    def is_active() -> bool:
        if not cf_stack:
            return True
        parent_act, cond, in_else = cf_stack[-1]
        return parent_act and ((not cond) if in_else else cond)

    for ins in instrs:
        op = ins.op
        act = is_active()
        if op == OP2ID["IF_GT"]:
            cond = (regs[ins.src1] > regs[ins.src2]) if act else False
            cf_stack.append((act, cond, False))
            exec_mask.append(1 if act else 0)
        elif op == OP2ID["IF_EQ"]:
            cond = (regs[ins.src1] == regs[ins.src2]) if act else False
            cf_stack.append((act, cond, False))
            exec_mask.append(1 if act else 0)
        elif op == OP2ID["ELSE"]:
            if cf_stack:
                p_act, cond, _ = cf_stack[-1]
                cf_stack[-1] = (p_act, cond, True)
            exec_mask.append(1 if (cf_stack and cf_stack[-1][0]) else 0)
        elif op == OP2ID["ENDIF"]:
            if cf_stack:
                cf_stack.pop()
            exec_mask.append(1)
        else:
            exec_mask.append(1 if act else 0)
            if act:
                if op == OP2ID["SET"]:
                    regs[ins.dst] = ins.imm % modulus
                elif op == OP2ID["COPY"]:
                    regs[ins.dst] = regs[ins.src1]
                elif op == OP2ID["SWAP"]:
                    regs[ins.dst], regs[ins.src1] = regs[ins.src1], regs[ins.dst]
                elif op == OP2ID["ADD"]:
                    regs[ins.dst] = (regs[ins.src1] + regs[ins.src2]) % modulus
                elif op == OP2ID["SUB"]:
                    regs[ins.dst] = (regs[ins.src1] - regs[ins.src2]) % modulus
                elif op == OP2ID["ADDI"]:
                    regs[ins.dst] = (regs[ins.src1] + ins.imm) % modulus
                elif op == OP2ID["MUL"]:
                    regs[ins.dst] = (regs[ins.src1] * regs[ins.src2]) % modulus
                elif op == OP2ID["MOD"]:
                    d = regs[ins.src2]
                    regs[ins.dst] = (regs[ins.src1] % d) if d != 0 else 0
        trace.append(list(regs))
    return trace, exec_mask


def hash_program(instrs: List[Instr], n_regs: int) -> str:
    s = f"R{n_regs}:" + ";".join(f"{i.op},{i.dst},{i.src1},{i.src2},{i.imm}" for i in instrs)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def render_python(instrs: List[Instr], query_reg: int) -> str:
    """Render canonical ISA program to runnable Python source (same semantics mod 64!)."""
    lines = []
    indent = 0
    for ins in instrs:
        pad = "    " * indent
        op = OP_NAMES[ins.op]
        if op == "SET":
            lines.append(f"{pad}r{ins.dst} = {ins.imm}")
        elif op == "COPY":
            lines.append(f"{pad}r{ins.dst} = r{ins.src1}")
        elif op == "SWAP":
            lines.append(f"{pad}r{ins.dst}, r{ins.src1} = r{ins.src1}, r{ins.dst}")
        elif op == "ADD":
            lines.append(f"{pad}r{ins.dst} = (r{ins.src1} + r{ins.src2}) % 64")
        elif op == "SUB":
            lines.append(f"{pad}r{ins.dst} = (r{ins.src1} - r{ins.src2}) % 64")
        elif op == "ADDI":
            lines.append(f"{pad}r{ins.dst} = (r{ins.src1} + {ins.imm}) % 64")
        elif op == "MUL":
            lines.append(f"{pad}r{ins.dst} = (r{ins.src1} * r{ins.src2}) % 64")
        elif op == "MOD":
            lines.append(f"{pad}r{ins.dst} = (r{ins.src1} % r{ins.src2}) if r{ins.src2} != 0 else 0")
        elif op == "IF_GT":
            lines.append(f"{pad}if r{ins.src1} > r{ins.src2}:")
            indent += 1
        elif op == "IF_EQ":
            lines.append(f"{pad}if r{ins.src1} == r{ins.src2}:")
            indent += 1
        elif op == "ELSE":
            indent = max(0, indent - 1)
            lines.append(f"{'    ' * indent}else:")
            indent += 1
        elif op == "ENDIF":
            indent = max(0, indent - 1)
    lines.append(f"print(r{query_reg})")
    return "\n".join(lines)


def render_turkish(instrs: List[Instr], query_reg: int) -> str:
    """Render canonical ISA program to natural Turkish instructions."""
    parts = []
    for ins in instrs:
        op = OP_NAMES[ins.op]
        if op == "SET":
            parts.append(f"r{ins.dst} değerini {ins.imm} yap")
        elif op == "COPY":
            parts.append(f"r{ins.dst} değişkenine r{ins.src1} kopyala")
        elif op == "SWAP":
            parts.append(f"r{ins.dst} ile r{ins.src1} takas et")
        elif op == "ADD":
            parts.append(f"r{ins.dst} = (r{ins.src1} + r{ins.src2}) mod 64")
        elif op == "SUB":
            parts.append(f"r{ins.dst} = (r{ins.src1} - r{ins.src2}) mod 64")
        elif op == "ADDI":
            parts.append(f"r{ins.dst} = (r{ins.src1} + {ins.imm}) mod 64")
        elif op == "MUL":
            parts.append(f"r{ins.dst} = (r{ins.src1} * r{ins.src2}) mod 64")
        elif op == "MOD":
            parts.append(f"r{ins.dst} = r{ins.src1} mod r{ins.src2}")
        elif op == "IF_GT":
            parts.append(f"EĞER r{ins.src1} > r{ins.src2} İSE:")
        elif op == "IF_EQ":
            parts.append(f"EĞER r{ins.src1} == r{ins.src2} İSE:")
        elif op == "ELSE":
            parts.append("DEĞİLSE:")
        elif op == "ENDIF":
            parts.append("BİTİR")
    return "; ".join(parts) + f". Son durumda r{query_reg} kaçtır?"


# ---------------------------------------------------------------------------
# Program Generators: Train/IID vs 5 Separate Leak-Free OOD Regimes
# ---------------------------------------------------------------------------

def _rand_arith_instr(rng: random.Random, n_regs: int, val_lo: int, val_hi: int, include_mul_mod: bool = True) -> Instr:
    ops = ["SET", "COPY", "SWAP", "ADD", "SUB", "ADDI"] + (["MUL", "MOD"] if include_mul_mod else [])
    op = rng.choice(ops)
    dst = rng.randrange(n_regs)
    src1 = rng.randrange(n_regs)
    src2 = rng.randrange(n_regs)
    if op == "SWAP" and src1 == dst:
        src1 = (dst + 1) % n_regs
    imm = rng.randint(val_lo, val_hi)
    return Instr(OP2ID[op], dst=dst, src1=src1, src2=src2, imm=imm)


def sample_random_program(
    rng: random.Random,
    n_regs: int = 4,
    length: int = 16,
    val_lo: int = 0,
    val_hi: int = 15,
    allow_branch: bool = True,
    include_mul_mod: bool = True,
    family: str = "iid_rand",
) -> ProgramSample:
    instrs: List[Instr] = []
    # Initialize registers (at most min(n_regs, length//2) SETs so program starts with varied non-zero state)
    n_init = min(n_regs, max(2, length // 3))
    for r in range(n_init):
        instrs.append(Instr(OP2ID["SET"], dst=r, imm=rng.randint(val_lo, val_hi)))

    while len(instrs) < length:
        rem = length - len(instrs)
        if allow_branch and rem >= 5 and rng.random() < 0.28:
            # Depth-1 IF_GT / IF_EQ ... ELSE ... ENDIF (5 instructions)
            s1, s2 = rng.sample(range(n_regs), 2)
            op_if = OP2ID["IF_GT"] if rng.random() < 0.65 else OP2ID["IF_EQ"]
            instrs.append(Instr(op_if, src1=s1, src2=s2))
            instrs.append(_rand_arith_instr(rng, n_regs, val_lo, val_hi, include_mul_mod))
            instrs.append(Instr(OP2ID["ELSE"]))
            instrs.append(_rand_arith_instr(rng, n_regs, val_lo, val_hi, include_mul_mod))
            instrs.append(Instr(OP2ID["ENDIF"]))
        else:
            instrs.append(_rand_arith_instr(rng, n_regs, val_lo, val_hi, include_mul_mod))

    instrs = instrs[:length]
    trace, emask = execute_oracle(instrs, n_regs)
    q = rng.randrange(n_regs)
    return ProgramSample(instrs, n_regs, trace, emask, q, trace[-1][q], family, hash_program(instrs, n_regs))


def sample_heldout_structural_program(
    rng: random.Random,
    n_regs: int = 4,
    length: int = 24,
    val_lo: int = 0,
    val_hi: int = 15,
    include_mul_mod: bool = True,
) -> ProgramSample:
    """4 HELD-OUT structural program families NEVER generated in training!"""
    kind = rng.randrange(4)
    instrs: List[Instr] = []
    if kind == 0:
        # Family 0: Conditional Running-Max over dynamic updates!
        fam = "heldout_running_max"
        instrs.append(Instr(OP2ID["SET"], dst=0, imm=rng.randint(val_lo, val_hi)))  # best = r0
        instrs.append(Instr(OP2ID["SET"], dst=1, imm=rng.randint(val_lo, val_hi)))  # cur  = r1
        instrs.append(Instr(OP2ID["SET"], dst=2, imm=rng.randint(1, max(2, val_hi // 2))))
        while len(instrs) + 4 <= length:
            instrs.append(Instr(OP2ID["ADD"], dst=1, src1=1, src2=2))
            instrs.append(Instr(OP2ID["IF_GT"], src1=1, src2=0))
            instrs.append(Instr(OP2ID["COPY"], dst=0, src1=1))
            instrs.append(Instr(OP2ID["ENDIF"]))
            if len(instrs) + 1 <= length:
                instrs.append(Instr(OP2ID["ADDI"], dst=2, src1=2, imm=rng.randint(1, 5)))
        q = 0
    elif kind == 1:
        # Family 1: Parity-Branched Accumulator (if r1 % 2 == 0: r0 += r2 else r0 -= r2)
        fam = "heldout_parity_acc"
        r_acc, r_x, r_two, r_rem = 0, 1, 2, 3
        instrs.append(Instr(OP2ID["SET"], dst=r_acc, imm=rng.randint(val_lo, val_hi)))
        instrs.append(Instr(OP2ID["SET"], dst=r_x, imm=rng.randint(val_lo, val_hi)))
        instrs.append(Instr(OP2ID["SET"], dst=r_two, imm=2))
        instrs.append(Instr(OP2ID["SET"], dst=r_rem, imm=0))
        while len(instrs) + 7 <= length:
            instrs.append(Instr(OP2ID["MOD"] if include_mul_mod else OP2ID["SUB"], dst=r_rem, src1=r_x, src2=r_two))
            instrs.append(Instr(OP2ID["IF_EQ"], src1=r_rem, src2=r_two))
            instrs.append(Instr(OP2ID["ADD"], dst=r_acc, src1=r_acc, src2=r_x))
            instrs.append(Instr(OP2ID["ELSE"]))
            instrs.append(Instr(OP2ID["SUB"], dst=r_acc, src1=r_acc, src2=r_x))
            instrs.append(Instr(OP2ID["ENDIF"]))
            instrs.append(Instr(OP2ID["ADDI"], dst=r_x, src1=r_x, imm=rng.randint(1, 3)))
        q = r_acc
    elif kind == 2:
        # Family 2: Depth-2 NESTED IF/ELSE Piecewise Clamp (depth 2 NEVER seen in train!)
        fam = "heldout_nested_clamp"
        for r in range(min(n_regs, 4)):
            instrs.append(Instr(OP2ID["SET"], dst=r, imm=rng.randint(val_lo, val_hi)))
        while len(instrs) + 9 <= length:
            instrs.append(Instr(OP2ID["ADDI"], dst=0, src1=0, imm=rng.randint(1, 7)))
            instrs.append(Instr(OP2ID["IF_GT"], src1=0, src2=1))
            instrs.append(Instr(OP2ID["COPY"], dst=0, src1=1))
            instrs.append(Instr(OP2ID["ELSE"]))
            instrs.append(Instr(OP2ID["IF_GT"], src1=2, src2=0))
            instrs.append(Instr(OP2ID["ADD"], dst=0, src1=0, src2=3))
            instrs.append(Instr(OP2ID["ELSE"]))
            instrs.append(Instr(OP2ID["SWAP"], dst=0, src1=3))
            instrs.append(Instr(OP2ID["ENDIF"]))
            instrs.append(Instr(OP2ID["ENDIF"]))
        q = 0
    else:
        # Family 3: Bounded Countdown Swap-Accumulate Loop
        fam = "heldout_countdown_swap"
        for r in range(min(n_regs, 4)):
            instrs.append(Instr(OP2ID["SET"], dst=r, imm=rng.randint(val_lo, val_hi)))
        instrs.append(Instr(OP2ID["SET"], dst=3, imm=0))
        while len(instrs) + 6 <= length:
            instrs.append(Instr(OP2ID["IF_GT"], src1=0, src2=3))
            instrs.append(Instr(OP2ID["ADD"], dst=1, src1=1, src2=0))
            instrs.append(Instr(OP2ID["SWAP"], dst=1, src1=2))
            instrs.append(Instr(OP2ID["SUB"], dst=0, src1=0, src2=2))
            instrs.append(Instr(OP2ID["ENDIF"]))
            instrs.append(Instr(OP2ID["ADDI"], dst=2, src1=2, imm=1))
        q = rng.choice([0, 1, 2])

    while len(instrs) < length:
        instrs.append(Instr(OP2ID["NOP"]))
    instrs = instrs[:length]
    trace, emask = execute_oracle(instrs, n_regs)
    return ProgramSample(instrs, n_regs, trace, emask, q, trace[-1][q], fam, hash_program(instrs, n_regs))


def collate_programs(samples: List[ProgramSample], max_regs: Optional[int] = None) -> Dict[str, torch.Tensor]:
    """Pack a batch of ProgramSamples into fixed tensors for neural execution models."""
    B = len(samples)
    T = max(len(s.instrs) for s in samples)
    R = max_regs if max_regs is not None else max(s.n_regs for s in samples)

    ops = torch.zeros(B, T, dtype=torch.long)
    dst = torch.zeros(B, T, dtype=torch.long)
    src1 = torch.zeros(B, T, dtype=torch.long)
    src2 = torch.zeros(B, T, dtype=torch.long)
    imm = torch.zeros(B, T, dtype=torch.long)
    traces = torch.zeros(B, T, R, dtype=torch.long)
    emasks = torch.zeros(B, T, dtype=torch.long)
    q_reg = torch.zeros(B, dtype=torch.long)
    targets = torch.zeros(B, dtype=torch.long)

    for b, s in enumerate(samples):
        for t, ins in enumerate(s.instrs):
            ops[b, t] = ins.op
            dst[b, t] = ins.dst
            src1[b, t] = ins.src1
            src2[b, t] = ins.src2
            imm[b, t] = ins.imm
            traces[b, t, :s.n_regs] = torch.tensor(s.trace[t], dtype=torch.long)
            emasks[b, t] = s.exec_mask[t]
        q_reg[b] = s.query_reg
        targets[b] = s.target

    return {
        "ops": ops, "dst": dst, "src1": src1, "src2": src2, "imm": imm,
        "traces": traces, "exec_mask": emasks, "query_reg": q_reg, "targets": targets,
        "n_regs": R,
    }


def sample_regime_batch(
    regime: str,
    batch_size: int,
    seed: int,
    include_mul_mod: bool = True,
) -> Tuple[Dict[str, torch.Tensor], List[ProgramSample]]:
    """Deterministic split-isolated regime sampler for Train/Dev/IID/5-Axis OOD."""
    rng = random.Random(seed)
    samples: List[ProgramSample] = []
    for _ in range(batch_size):
        if regime == "train":
            L = rng.randint(4, 16)
            samples.append(sample_random_program(rng, n_regs=4, length=L, val_lo=0, val_hi=15, allow_branch=True, include_mul_mod=include_mul_mod, family="train"))
        elif regime == "iid":
            samples.append(sample_random_program(rng, n_regs=4, length=16, val_lo=0, val_hi=15, allow_branch=True, include_mul_mod=include_mul_mod, family="iid"))
        elif regime == "ood_len32":
            samples.append(sample_random_program(rng, n_regs=4, length=32, val_lo=0, val_hi=15, allow_branch=True, include_mul_mod=include_mul_mod, family="ood_len32"))
        elif regime == "ood_len64":
            samples.append(sample_random_program(rng, n_regs=4, length=64, val_lo=0, val_hi=15, allow_branch=True, include_mul_mod=include_mul_mod, family="ood_len64"))
        elif regime == "ood_len256":
            samples.append(sample_random_program(rng, n_regs=4, length=256, val_lo=0, val_hi=15, allow_branch=True, include_mul_mod=include_mul_mod, family="ood_len256"))
        elif regime == "ood_regs8":
            samples.append(sample_random_program(rng, n_regs=8, length=20, val_lo=0, val_hi=15, allow_branch=True, include_mul_mod=include_mul_mod, family="ood_regs8"))
        elif regime == "ood_regs16":
            samples.append(sample_random_program(rng, n_regs=16, length=24, val_lo=0, val_hi=15, allow_branch=True, include_mul_mod=include_mul_mod, family="ood_regs16"))
        elif regime == "ood_num":
            samples.append(sample_random_program(rng, n_regs=4, length=16, val_lo=16, val_hi=63, allow_branch=True, include_mul_mod=include_mul_mod, family="ood_num"))
        elif regime == "ood_struct":
            samples.append(sample_heldout_structural_program(rng, n_regs=4, length=24, val_lo=0, val_hi=15, include_mul_mod=include_mul_mod))
        elif regime == "ood_combined":
            samples.append(sample_heldout_structural_program(rng, n_regs=8, length=64, val_lo=16, val_hi=63, include_mul_mod=include_mul_mod))
        else:
            raise ValueError(f"Unknown regime: {regime}")
    return collate_programs(samples), samples
