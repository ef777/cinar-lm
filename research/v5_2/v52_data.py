r"""ÇINAR V5.2a veri: program rejimleri, ayrık tohum uzayları (eğitim / doğrulama / test), sayı okuryazarlığı ayrımı,
Türkçe düzyazı ve doğal-dil QA negatifleri. Etiketler YALNIZ eğitim/teşhis içindir.

SAYI AYRIMI (ön kayıtlı, DESIGN.md §4):
  * Eğitim programları (aritmetikli): sabitler 0..15.
  * Sayı okuryazarlığı (`lit`, yalnız eğitim): YALNIZ `SET` satırlarından oluşan programlar (aritmetik YOK),
    sabitler 16..63 \ H. Cevap = bir sabitin kopyası.
  * Test `num_arith`: aritmetikli rastgele programlar, sabitler 16..63 \ H (bu değerlerle aritmetik eğitimde HİÇ yok).
  * Test `num_held`: aritmetikli programlar, sabitler YALNIZ H (bu değerler eğitimde girdi olarak HİÇ görülmedi).
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from research.v5.v5g_bridge.bridge import (
    CEVAP_TOK, PAD_TOK, R_MAX, SORU_TOK, NUM_BITS, NOP, Rendered, _CTRL_DST0, _CTRL_SRC0, _USES_DST, _USES_IMM,
    _USES_S1, _USES_S2, DigitTokenizer, render_sample,
)
from research.v5.v5a_execution.oracle import (
    OP2ID, Instr, ProgramSample, execute_oracle, hash_program, sample_heldout_structural_program, sample_random_program,
)

SON_TOK = 64022   # cinar_sohbet: SON_TOK == PAD_TOK
assert PAD_TOK == SON_TOK

HELD_VALUES: Tuple[int, ...] = (19, 26, 34, 41, 47, 53, 58, 62)
ARITH_OOD_VALUES: Tuple[int, ...] = tuple(v for v in range(16, 64) if v not in HELD_VALUES)   # 40 değer
LIT_TRAIN_VALUES: Tuple[int, ...] = ARITH_OOD_VALUES
IID_VALUES: Tuple[int, ...] = tuple(range(16))

SEED_TRAIN = 5_200_000
SEED_VAL = 6_100_000
SEED_TEST = 6_900_000
SEED_TEST2 = 11_000_000   # V5.2b iterasyon 2: test sonuçları görüldükten sonra açılan bağımsız test kümesi (2026-12-27)
PILOT_SEED = 100

FMTS = ("python", "turkish")
# ad: (L, tür, değer kümesi)
REGIMES52: Dict[str, Tuple[int, str, Tuple[int, ...]]] = {
    "iid": (16, "rand", IID_VALUES),
    "len32": (32, "rand", IID_VALUES),
    "len64": (64, "rand", IID_VALUES),
    "len128": (128, "rand", IID_VALUES),
    "struct": (24, "struct", IID_VALUES),
    "num_arith": (16, "rand", ARITH_OOD_VALUES),
    "num_held": (16, "rand", HELD_VALUES),
}


def remap_values(s: ProgramSample, vals: Sequence[int], tag: str) -> ProgramSample:
    """[0, len(vals)) aralığında örneklenmiş programın sabitlerini vals[i]'ye eşle ve oracle ile yeniden yürüt."""
    new = [Instr(i.op, dst=i.dst, src1=i.src1, src2=i.src2, imm=vals[i.imm]) for i in s.instrs]
    trace, emask = execute_oracle(new, s.n_regs)
    q = s.query_reg
    return ProgramSample(new, s.n_regs, trace, emask, q, trace[-1][q], s.family + tag, hash_program(new, s.n_regs))


def literal_values(s: ProgramSample) -> List[int]:
    return [i.imm for i in s.instrs if i.op in _USES_IMM]


def sample_regime(rng: random.Random, reg: str) -> ProgramSample:
    L, kind, vals = REGIMES52[reg]
    if kind == "struct":
        return sample_heldout_structural_program(rng, n_regs=4, length=L, val_lo=0, val_hi=15, include_mul_mod=False)
    s = sample_random_program(rng, n_regs=4, length=L, val_lo=0, val_hi=len(vals) - 1, allow_branch=True, include_mul_mod=False)
    if vals != IID_VALUES:
        s = remap_values(s, vals, "_" + reg)
    return s


def sample_lit_program(rng: random.Random, n_regs: int = 4) -> ProgramSample:
    """Sayı okuryazarlığı (YALNIZ eğitim): 2..6 SET satırı, aritmetik yok, sabitler 16..63 \\ H."""
    n = rng.randint(2, 6)
    instrs = [Instr(OP2ID["SET"], dst=rng.randrange(n_regs), imm=rng.choice(LIT_TRAIN_VALUES)) for _ in range(n)]
    trace, emask = execute_oracle(instrs, n_regs)
    q = rng.choice(sorted({i.dst for i in instrs}))
    return ProgramSample(instrs, n_regs, trace, emask, q, trace[-1][q], "lit_set_only", hash_program(instrs, n_regs))


def split_rng(split: str, reg: str, fmt: str) -> random.Random:
    base = {"val": SEED_VAL, "test": SEED_TEST, "test2": SEED_TEST2}[split]
    return random.Random(base + 7919 * list(REGIMES52).index(reg) + 104_729 * FMTS.index(fmt))


def eval_set(split: str, reg: str, fmt: str, n: int) -> List[ProgramSample]:
    rng = split_rng(split, reg, fmt)
    return [sample_regime(rng, reg) for _ in range(n)]


def train_programs(seed: int, st: int, B: int, lit_frac: float = 0.25) -> Tuple[str, List[ProgramSample], List[float]]:
    """V5-G v4c akışı: adım başına tek biçim (sırayla), L ~ U[4,16], 0..15; + lit (yalnız-SET, 16..63 \\ H)."""
    rng = random.Random(SEED_TRAIN + 1_000_003 * seed + st)
    fmt = FMTS[st % 2]
    L = rng.randint(4, 16)
    n_lit = int(round(B * lit_frac))
    samps = [sample_random_program(rng, n_regs=4, length=L, val_lo=0, val_hi=15, allow_branch=True, include_mul_mod=False)
             for _ in range(B - n_lit)]
    samps += [sample_lit_program(rng) for _ in range(n_lit)]
    return fmt, samps, [0.0] * (B - n_lit) + [1.0] * n_lit


# ---------------------------------------------------------------------------
# Paketleme: SAĞDAN dolgu (nedensel LM'de içerik konumları dolgudan etkilenmez)
# ---------------------------------------------------------------------------

def render52(s: ProgramSample, fmt: str, tk: DigitTokenizer) -> Tuple[Rendered, List[int]]:
    r = render_sample(s, fmt, tk)
    ans = tk.encode(str(s.target))[0] + [SON_TOK]
    return r, ans


def pack52(items: List[Tuple[Rendered, List[int]]], conv: bool = True) -> Dict[str, torch.Tensor]:
    B = len(items)
    T = max(len(r.ids) + len(a) for r, a in items)
    ids = torch.full((B, T), PAD_TOK, dtype=torch.long)
    valid = torch.zeros(B, T)
    op_t = torch.full((B, T), -100, dtype=torch.long)
    dst_t = torch.full((B, T), -100, dtype=torch.long)
    s1_t = torch.full((B, T), -100, dtype=torch.long)
    s2_t = torch.full((B, T), -100, dtype=torch.long)
    imm_t = torch.full((B, T, NUM_BITS), -100, dtype=torch.long)
    imm_v = torch.zeros(B, T, dtype=torch.long)
    q_pos = torch.full((B, T), -100, dtype=torch.long)
    y = torch.full((B, T), -100, dtype=torch.long)
    gate_t = torch.full((B, T), -1.0)
    query = torch.zeros(B, dtype=torch.long)
    target = torch.zeros(B, dtype=torch.long)
    cevap = torch.zeros(B, dtype=torch.long)
    for b, (r, ans) in enumerate(items):
        seq = r.ids + ans
        n = len(seq)
        ids[b, :n] = torch.tensor(seq)
        valid[b, :n] = 1.0
        op_t[b, :n] = NOP
        gate_t[b, :n] = 0.0
        for p, e in zip(r.ev_pos, r.events):
            op_t[b, p] = e.op
            if e.op in _USES_DST or (conv and e.op in _CTRL_DST0):
                dst_t[b, p] = e.dst
            if e.op in _USES_S1 or (conv and e.op in _CTRL_SRC0):
                s1_t[b, p] = e.src1
            if e.op in _USES_S2 or (conv and e.op in _CTRL_SRC0):
                s2_t[b, p] = e.src2
            if e.op in _USES_IMM:
                imm_t[b, p] = torch.tensor([(e.imm >> k) & 1 for k in range(NUM_BITS)])
            imm_v[b, p] = e.imm
        c = len(r.ids) - 1
        assert r.ids[c] == CEVAP_TOK and r.ids[0] == SORU_TOK
        for j, tid in enumerate(ans):
            y[b, c + j] = tid
            q_pos[b, c + j] = r.query_reg
            gate_t[b, c + j] = 1.0
        query[b] = r.query_reg
        target[b] = r.target
        cevap[b] = c
    train_ev = (op_t >= 0) & (op_t != NOP)
    return {"ids": ids, "valid": valid, "op": op_t, "dst": dst_t, "src1": s1_t, "src2": s2_t, "imm_bits": imm_t,
            "imm": imm_v, "q_pos": q_pos, "y": y, "gate_t": gate_t, "query": query, "target": target, "cevap": cevap,
            "train_ev": train_ev}


def pack_negatives(seqs: List[List[int]], lm_targets: bool) -> Dict[str, torch.Tensor]:
    """Programsız metin (Türkçe düzyazı / doğal-dil QA): op etiketi her yerde NOP, kapı hedefi 0.
    lm_targets=True ise y = sonraki token (Faz B Türkçe tekrar kaybı), değilse y yok."""
    B = len(seqs)
    T = max(len(s) for s in seqs) - (1 if lm_targets else 0)
    ids = torch.full((B, T), PAD_TOK, dtype=torch.long)
    valid = torch.zeros(B, T)
    y = torch.full((B, T), -100, dtype=torch.long)
    for b, s in enumerate(seqs):
        x = s[:-1] if lm_targets else s
        ids[b, : len(x)] = torch.tensor(x)
        valid[b, : len(x)] = 1.0
        if lm_targets:
            y[b, : len(x)] = torch.tensor(s[1:])
    op_t = torch.where(valid > 0, torch.full((B, T), NOP, dtype=torch.long), torch.full((B, T), -100, dtype=torch.long))
    neg = torch.full((B, T), -100, dtype=torch.long)
    return {"ids": ids, "valid": valid, "op": op_t, "dst": neg, "src1": neg.clone(), "src2": neg.clone(),
            "imm_bits": torch.full((B, T, NUM_BITS), -100, dtype=torch.long), "q_pos": neg.clone(), "y": y,
            "gate_t": torch.where(valid > 0, torch.zeros(B, T), torch.full((B, T), -1.0)),
            "train_ev": torch.zeros(B, T, dtype=torch.bool)}


def turkish_seqs(rng: random.Random, arr: np.memmap, B: int, T: int) -> List[List[int]]:
    hi = len(arr) - T - 2
    out = []
    for _ in range(B):
        s = rng.randrange(0, hi)
        out.append(arr[s:s + T + 1].astype(np.int64).tolist())
    return out


def nl_qa_seqs(rng: random.Random, tok, B: int, max_len: int = 192) -> List[List[int]]:
    """V4 doğal-dil QA (IID, ood=False) — kapı negatifi. Değerlendirme NL_OOD (ood=True) ve farklı tohumdur."""
    from research.v4.v4_lm.nl_tasks import sample_nl_example
    from research.v4.v4_lm.train_small_lm import NL_DOMAINS, encode_qa_pair
    out = []
    for i in range(B):
        ex = sample_nl_example(rng, NL_DOMAINS[rng.randrange(len(NL_DOMAINS))], ood=False)
        seq, _ = encode_qa_pair(tok, ex.prompt, ex.answer, max_len=max_len)
        out.append([int(t) for t in seq])
    return out


def to_dev(b: Dict[str, torch.Tensor], dev) -> Dict[str, torch.Tensor]:
    return {k: v.to(dev) for k, v in b.items()}


def overlap_report(n_train_steps: int, B: int, seed: int, n_eval: int, n_val: int) -> Dict:
    """Test programlarının doğrulama ve eğitim akışıyla çakışması (program hash'i)."""
    test_h, val_h = {}, set()
    for reg in REGIMES52:
        for fmt in FMTS:
            test_h[(reg, fmt)] = {s.prog_hash for s in eval_set("test", reg, fmt, n_eval)}
            val_h |= {s.prog_hash for s in eval_set("val", reg, fmt, n_val)}
    tr_h = set()
    for st in range(1, n_train_steps + 1):
        tr_h |= {s.prog_hash for s in train_programs(seed, st, B)[1]}
    all_test = set().union(*test_h.values())
    return {"n_test_unique": len(all_test), "n_val_unique": len(val_h), "n_train_unique": len(tr_h),
            "test_in_val": len(all_test & val_h), "test_in_train": len(all_test & tr_h),
            "val_in_train": len(val_h & tr_h),
            "per_regime_test_in_train": {f"{r}_{f}": len(h & tr_h) for (r, f), h in test_h.items()}}
