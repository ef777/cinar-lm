"""Deterministic Reference Solvers & Dataset Generators for P3: Hierarchical Reasoning & Dynamic Memory.

Protocol (Section 5 of CINAR_V4_RESEARCH_AGENT.md):
  Task ladder:
    1. Dyck-2 balanced bracket recognition: '(' ')' '[' ']' (valid vs invalid, including subtle mid-sequence swaps!)
    2. Stack machine tracking: PUSH(v), POP, TOP -> predict final top-of-stack value
    3. Boolean expression trees: NOT, AND, OR over {0, 1} with arbitrary nesting depth
    4. Modular arithmetic expression trees: (+, -, *) mod M (default M=7 or M=11) with arbitrary depth!

  Mandatory Scientific Controls (Section 5):
    - Train depth 1..4; OOD test depths 8, 16, 32, 64!
    - Independent depth vs token-length control:
        * `fixed_len_vary_depth`: SAME exact token length, different nesting depths (e.g. flat chain vs deep spine!)
        * `balanced_vs_skewed`: left-skewed, right-skewed, and balanced binary trees at same depth
        * `unseen_op_combo`: held-out operator pairs/sub-expressions
    - Pure Python independent recursive-descent parsers/evaluators (NEVER called inside any model forward!).
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import torch

P3_SPLIT_SEEDS = {
    "train": 100_000_000,
    "val": 200_000_000,
    "iid": 300_000_000,
    "ood": 400_000_000,
}

# ---------------------------------------------------------------------------
# 1. Task A: Dyck-2 Balanced Brackets (Reference Solver + Hard Negatives)
# ---------------------------------------------------------------------------

DYCK2_VOCAB = {"<PAD>": 0, "<BOS>": 1, "<EQ>": 2, "(": 3, ")": 4, "[": 5, "]": 6}


def solve_dyck2_reference(tokens: Sequence[str]) -> Tuple[int, int]:
    """Independent deterministic stack solver for Dyck-2.

    Returns (is_valid: 0 or 1, max_depth_reached: int).
    """
    stack: List[str] = []
    max_d = 0
    match = {")": "(", "]": "["}
    for ch in tokens:
        if ch in ("(", "["):
            stack.append(ch)
            if len(stack) > max_d:
                max_d = len(stack)
        elif ch in (")", "]"):
            if not stack or stack[-1] != match[ch]:
                return 0, max_d
            stack.pop()
    return (1 if len(stack) == 0 else 0), max_d


def generate_dyck2_sequence(rng: random.Random, target_depth: int, valid: bool, shape: str = "random") -> List[str]:
    """Generate a Dyck-2 string reaching exact `target_depth` (with balanced/skewed/random shapes)."""
    pairs = [("(", ")"), ("[", "]")]
    if shape == "spine":
        # Pure deep nested spine of exact depth target_depth, plus small random sibling bursts
        seq: List[str] = []
        opens = [rng.choice(pairs) for _ in range(target_depth)]
        for o, _ in opens:
            seq.append(o)
        for _, c in reversed(opens):
            seq.append(c)
    else:
        # Random Dyck-2 walk guaranteed to hit target_depth and return to 0
        stack: List[str] = []
        seq = []
        hit = False
        # First climb to target_depth (with occasional pops for variety)
        while len(stack) < target_depth:
            if stack and rng.random() < 0.25:
                seq.append(stack.pop())
            else:
                o, c = rng.choice(pairs)
                seq.append(o)
                stack.append(c)
        hit = True
        # Add some bounded fluctuation without exceeding target_depth, then close cleanly
        extra = rng.randint(0, max(2, target_depth // 2))
        for _ in range(extra):
            if not stack or (len(stack) < target_depth and rng.random() < 0.5):
                o, c = rng.choice(pairs)
                seq.append(o)
                stack.append(c)
            else:
                seq.append(stack.pop())
        while stack:
            seq.append(stack.pop())
        assert hit

    if not valid:
        # Construct HARD negative: keep exact open/close counts identical, corrupt ONE closing bracket type
        # (so simple counters/parity fail — MUST track exact stack ordering!)
        close_idxs = [i for i, ch in enumerate(seq) if ch in (")", "]")]
        if close_idxs:
            # Prefer a deeper closing bracket (near the middle) so local attention cannot catch it
            mid = close_idxs[len(close_idxs) // 2]
            seq[mid] = "]" if seq[mid] == ")" else ")"
        # Verify it is genuinely invalid
        if solve_dyck2_reference(seq)[0] == 1:
            seq.append(")")
    return seq


# ---------------------------------------------------------------------------
# 2. Task B: Boolean & Modular Arithmetic Expression Trees (Exact Recursive Parser)
# ---------------------------------------------------------------------------

def build_arith_vocab(mod: int = 7) -> Dict[str, int]:
    vocab = {"<PAD>": 0, "<BOS>": 1, "<EQ>": 2, "(": 3, ")": 4, "+": 5, "-": 6, "*": 7, "&": 8, "|": 9}
    for v in range(mod):
        vocab[str(v)] = 10 + v
    return vocab


def solve_mod_arith_reference(tokens: Sequence[str], mod: int = 7) -> Tuple[int, int]:
    """Independent deterministic recursive-descent evaluator for fully-parenthesized mod-M / Boolean trees.

    Grammar:
      expr := digit | '(' expr op expr ')'
      op   := '+' | '-' | '*' | '&' | '|'
    Returns (value in 0..mod-1, actual_nesting_depth).
    """
    pos = 0
    n = len(tokens)

    def parse_expr() -> Tuple[int, int]:
        nonlocal pos
        if pos >= n:
            raise ValueError("Unexpected end of expression")
        tok = tokens[pos]
        if tok == "(":
            pos += 1
            lv, ld = parse_expr()
            if pos >= n:
                raise ValueError("Missing operator")
            op = tokens[pos]
            pos += 1
            rv, rd = parse_expr()
            if pos >= n or tokens[pos] != ")":
                raise ValueError(f"Expected ')', got {tokens[pos] if pos < n else 'EOF'}")
            pos += 1
            if op == "+":
                val = (lv + rv) % mod
            elif op == "-":
                val = (lv - rv) % mod
            elif op == "*":
                val = (lv * rv) % mod
            elif op == "&":
                val = 1 if (lv and rv) else 0
            elif op == "|":
                val = 1 if (lv or rv) else 0
            else:
                raise ValueError(f"Unknown operator: {op}")
            return val, 1 + max(ld, rd)
        else:
            pos += 1
            return int(tok) % mod, 0

    val, depth = parse_expr()
    if pos != n:
        raise ValueError(f"Trailing tokens at pos {pos}: {tokens[pos:]}")
    return val, depth


def generate_mod_arith_tree(
    rng: random.Random,
    depth: int,
    mod: int = 7,
    shape: str = "spine_mixed",
    ops_allowed: Sequence[str] = ("+", "-", "*"),
) -> Tuple[List[str], int, int]:
    """Generate a fully-parenthesized modular arithmetic expression of EXACT nesting depth.

    Shapes:
      - 'spine_left'  : (((d op d) op d) ... op d) — left-skewed spine of exact depth D
      - 'spine_right' : (d op (d op (... (d op d)))) — right-skewed spine of exact depth D
      - 'spine_mixed' : at each level randomly chooses left or right child to continue deep spine,
                        so token length is O(4*D + 1) even at depth=64 (feasible & non-exponential!)
      - 'balanced'    : full balanced binary tree (use for depth <= 6; has 2^depth leaves)
      - 'wide_shallow': flat/shallow tree with MANY leaves (for fixed-token-length depth control!)
    """
    def rand_digit() -> List[str]:
        return [str(rng.randrange(mod))]

    def build_spine(d: int, side_mode: str) -> List[str]:
        if d <= 0:
            return rand_digit()
        op = rng.choice(ops_allowed)
        if side_mode == "left":
            left_deep = True
        elif side_mode == "right":
            left_deep = False
        else:
            left_deep = rng.random() < 0.5
        if left_deep:
            # Optional tiny branch of depth 1 on shallow side (25% chance) for structural variety
            shallow = build_spine(1, "mixed") if (d >= 3 and rng.random() < 0.2) else rand_digit()
            return ["("] + build_spine(d - 1, side_mode) + [op] + shallow + [")"]
        else:
            shallow = build_spine(1, "mixed") if (d >= 3 and rng.random() < 0.2) else rand_digit()
            return ["("] + shallow + [op] + build_spine(d - 1, side_mode) + [")"]

    def build_balanced(d: int) -> List[str]:
        if d <= 0:
            return rand_digit()
        op = rng.choice(ops_allowed)
        return ["("] + build_balanced(d - 1) + [op] + build_balanced(d - 1) + [")"]

    if shape == "spine_left":
        toks = build_spine(depth, "left")
    elif shape == "spine_right":
        toks = build_spine(depth, "right")
    elif shape == "spine_mixed":
        toks = build_spine(depth, "mixed")
    elif shape == "balanced":
        toks = build_balanced(depth)
    else:
        raise ValueError(f"Unknown tree shape: {shape}")

    val, actual_d = solve_mod_arith_reference(toks, mod=mod)
    return toks, val, actual_d


def generate_fixed_len_tree(
    rng: random.Random,
    n_ops: int,
    target_depth: int,
    mod: int = 7,
    ops_allowed: Sequence[str] = ("+", "-", "*"),
) -> Tuple[List[str], int, int]:
    """Fixed token-length (`4 * n_ops + 1` tokens!), variable nesting depth control (Section 5)!

    Any binary tree with `n_ops` internal nodes has EXACTLY `4 * n_ops + 1` tokens!
    - Minimum depth (balanced) ~ ceil(log2(n_ops + 1))
    - Maximum depth (spine)    = n_ops
    By varying `target_depth` at FIXED `n_ops`, we strictly separate token length from tree depth!
    """
    if target_depth <= 0 or n_ops <= 0:
        toks = [str(rng.randrange(mod))]
        return toks, int(toks[0]), 0

    def build(ops_rem: int, max_d: int, force_hit: bool) -> List[str]:
        if ops_rem == 0:
            return [str(rng.randrange(mod))]
        op = rng.choice(ops_allowed)
        # Split ops_rem - 1 across left & right children respecting max_d - 1 capacity (2^(max_d-1) - 1)
        cap = (1 << min(max_d - 1, 20)) - 1
        rem = ops_rem - 1
        lo = max(0, rem - cap)
        hi = min(rem, cap)
        if force_hit and max_d >= 2:
            # Ensure at least one side has >= max_d - 1 ops so exact target_depth is achieved
            min_for_hit = max_d - 1
            valid_l = [l for l in range(lo, hi + 1) if l >= min_for_hit or (rem - l) >= min_for_hit]
            l_ops = rng.choice(valid_l) if valid_l else (lo + hi) // 2
            r_ops = rem - l_ops
            if l_ops >= min_for_hit and r_ops >= min_for_hit:
                hit_l = rng.random() < 0.5
            else:
                hit_l = l_ops >= min_for_hit
            left = build(l_ops, max_d - 1, hit_l)
            right = build(r_ops, max_d - 1, not hit_l)
        else:
            l_ops = rng.randint(lo, hi)
            r_ops = rem - l_ops
            left = build(l_ops, max_d - 1, False)
            right = build(r_ops, max_d - 1, False)
        return ["("] + left + [op] + right + [")"]

    toks = build(n_ops, target_depth, True)
    val, actual_d = solve_mod_arith_reference(toks, mod=mod)
    return toks, val, actual_d


@dataclass(frozen=True)
class P3Batch:
    tokens: torch.Tensor    # (B, T) long, right-padded? NO -> left-padded so last token is ALWAYS <EQ>!
    targets: torch.Tensor   # (B,) long
    depths: torch.Tensor    # (B,) long
    lengths: torch.Tensor   # (B,) long (unpadded token count)


def encode_left_padded(seqs: List[List[int]], pad_id: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Left-pad token lists so index -1 is ALWAYS the final <EQ> query token."""
    max_t = max(len(s) for s in seqs)
    B = len(seqs)
    out = torch.full((B, max_t), pad_id, dtype=torch.long)
    lens = torch.zeros(B, dtype=torch.long)
    for i, s in enumerate(seqs):
        L = len(s)
        out[i, max_t - L :] = torch.tensor(s, dtype=torch.long)
        lens[i] = L
    return out, lens


def sample_mod_arith_batch(
    batch_size: int,
    depth_range: Tuple[int, int],
    seed: int,
    mod: int = 7,
    shape: str = "spine_mixed",
    ops_allowed: Sequence[str] = ("+", "-", "*"),
    fixed_n_ops: int | None = None,
) -> P3Batch:
    rng = random.Random(seed)
    vocab = build_arith_vocab(mod)
    seqs, tgts, deps = [], [], []
    d_lo, d_hi = depth_range
    for _ in range(batch_size):
        d = rng.randint(d_lo, d_hi)
        if fixed_n_ops is not None:
            toks, val, act_d = generate_fixed_len_tree(rng, fixed_n_ops, d, mod=mod, ops_allowed=ops_allowed)
        else:
            toks, val, act_d = generate_mod_arith_tree(rng, d, mod=mod, shape=shape, ops_allowed=ops_allowed)
        ids = [vocab["<BOS>"]] + [vocab[t] for t in toks] + [vocab["<EQ>"]]
        seqs.append(ids)
        tgts.append(val)
        deps.append(act_d)
    x, lens = encode_left_padded(seqs, pad_id=vocab["<PAD>"])
    return P3Batch(tokens=x, targets=torch.tensor(tgts, dtype=torch.long), depths=torch.tensor(deps, dtype=torch.long), lengths=lens)


def sample_dyck2_batch(
    batch_size: int,
    depth_range: Tuple[int, int],
    seed: int,
    shape: str = "random",
) -> P3Batch:
    rng = random.Random(seed)
    seqs, tgts, deps = [], [], []
    d_lo, d_hi = depth_range
    for i in range(batch_size):
        d = rng.randint(d_lo, d_hi)
        valid = (i % 2 == 0)
        toks = generate_dyck2_sequence(rng, d, valid=valid, shape=shape)
        is_v, act_d = solve_dyck2_reference(toks)
        ids = [DYCK2_VOCAB["<BOS>"]] + [DYCK2_VOCAB[t] for t in toks] + [DYCK2_VOCAB["<EQ>"]]
        seqs.append(ids)
        tgts.append(is_v)
        deps.append(act_d)
    x, lens = encode_left_padded(seqs, pad_id=DYCK2_VOCAB["<PAD>"])
    return P3Batch(tokens=x, targets=torch.tensor(tgts, dtype=torch.long), depths=torch.tensor(deps, dtype=torch.long), lengths=lens)
