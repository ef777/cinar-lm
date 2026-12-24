"""Deterministic T_n Transformation Monoid & Variable-Assignment Task Generators + Independent Solvers.

Composition convention (pinned by unit tests in tests/test_p1_monoid.py):
  Given initial function f_0 : {0..n-1} -> {0..n-1} and operation sequence [g_1, ..., g_L],
  state evolves by post-composition:
      f_t(x) = g_t(f_{t-1}(x))   for all x in {0..n-1}.
  In row-stochastic matrix form P(f)_{i, j} = 1[f(i) = j]:
      P(f_t) = P(f_{t-1}) @ P(g_t).

Generator vocabulary for T_n (size G = 4*n - 2):
  0                  : id                (x -> x)
  1 .. n-1           : swap(j, j+1)      for j in 0..n-2  (reversible, rank n)
  n .. 2n-2          : merge(j -> j+1)   for j in 0..n-2  (maps j to j+1, rank n-1, idempotent)
  2n-1 .. 3n-3       : merge(j+1 -> j)   for j in 0..n-2  (maps j+1 to j, rank n-1, idempotent)
  3n-2 .. 4n-3       : reset(c)          for c in 0..n-1  (maps all x to c, rank 1)

Token ID layout (shared across identity-init and random-init):
  0      : PAD
  1      : BOS
  2      : SEP (separates initial state tokens from operation tokens)
  3      : EQ  (query position; model predicts image vector (f_L(0), ..., f_L(n-1)))
  4 .. 4+n-1         : STATE_VAL(0 .. n-1)  (used when random_init=True)
  16 .. 16+G-1       : OP(0 .. G-1)
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import torch

PAD_ID = 0
BOS_ID = 1
SEP_ID = 2
EQ_ID = 3
VAL_OFFSET = 4
OP_OFFSET = 16


# ---------------------------------------------------------------------------
# 1. Pure-Python Independent Reference Solver for T_n (Zero Tensor Logic)
# ---------------------------------------------------------------------------

def build_tn_generators(n: int) -> Tuple[List[Tuple[int, ...]], List[str]]:
    """Return (gen_tuples, gen_names) for T_n. Each tuple g represents x -> g[x]."""
    assert n >= 2, "n must be >= 2"
    gens: List[Tuple[int, ...]] = []
    names: List[str] = []

    # 0: identity
    gens.append(tuple(range(n)))
    names.append("id")

    # 1 .. n-1: adjacent swaps
    for j in range(n - 1):
        g = list(range(n))
        g[j], g[j + 1] = g[j + 1], g[j]
        gens.append(tuple(g))
        names.append(f"swap({j},{j+1})")

    # n .. 2n-2: forward adjacent merges j -> j+1
    for j in range(n - 1):
        g = list(range(n))
        g[j] = j + 1
        gens.append(tuple(g))
        names.append(f"merge({j}->{j+1})")

    # 2n-1 .. 3n-3: backward adjacent merges j+1 -> j
    for j in range(n - 1):
        g = list(range(n))
        g[j + 1] = j
        gens.append(tuple(g))
        names.append(f"merge({j+1}->{j})")

    # 3n-2 .. 4n-3: constant resets all -> c
    for c in range(n):
        gens.append(tuple([c] * n))
        names.append(f"reset({c})")

    return gens, names


def compose_tn(f: Tuple[int, ...], g: Tuple[int, ...]) -> Tuple[int, ...]:
    """Post-composition (g o f)(x) = g(f(x))."""
    return tuple(g[y] for y in f)


def solve_tn_reference(
    n: int,
    ops: Sequence[int],
    f0: Sequence[int] | None = None,
) -> Tuple[int, ...]:
    """Independent deterministic reference solver for T_n.

    Strictly forbidden inside model forward/inference; used ONLY for data generation & grading.
    """
    gens, _ = build_tn_generators(n)
    state = tuple(range(n)) if f0 is None else tuple(int(v) for v in f0)
    assert len(state) == n
    for op in ops:
        g = gens[int(op)]
        state = tuple(g[y] for y in state)
    return state


def fn_rank(f: Sequence[int]) -> int:
    """Rank of function f in T_n = cardinality of its image |Im(f)| in {1..n}."""
    return len(set(int(v) for v in f))


def fn_to_key(f: Sequence[int], n: int) -> int:
    """Bijective base-n integer encoding of f in {0 .. n^n - 1}."""
    k = 0
    mult = 1
    for v in f:
        k += int(v) * mult
        mult *= n
    return k


def key_to_fn(k: int, n: int) -> Tuple[int, ...]:
    out = []
    for _ in range(n):
        out.append(k % n)
        k //= n
    return tuple(out)


# ---------------------------------------------------------------------------
# 2. Seed-Isolated Dataset / Batch Generators with Rank-Collapse Prevention
# ---------------------------------------------------------------------------

SPLIT_SEED_OFFSETS = {
    "train": 100_000,
    "val": 2_000_000,
    "iid": 4_000_000,
    "ood": 7_000_000,
}


@dataclass(frozen=True)
class TnBatch:
    tokens: torch.Tensor        # (B, T) long
    targets: torch.Tensor       # (B, n) long — image vector (f_L(0), ..., f_L(n-1))
    keys: torch.Tensor          # (B,) long — exact function equivalence key (base-n)
    ranks: torch.Tensor         # (B,) long — image rank in 1..n
    init_fns: torch.Tensor      # (B, n) long — f_0


class TnGenerator:
    """Fast, strictly seed-isolated generator for T_n with 7 rank-controlled regimes."""

    def __init__(self, n: int):
        self.n = int(n)
        self.gens, self.gen_names = build_tn_generators(n)
        self.num_ops = len(self.gens)
        self.vocab_size = OP_OFFSET + self.num_ops + 4
        # Operator index groups
        self.id_ops = [0]
        self.swap_ops = list(range(1, n))
        self.merge_ops = list(range(n, 3 * n - 2))
        self.reset_ops = list(range(3 * n - 2, 4 * n - 2))
        self.perm_ops = self.id_ops + self.swap_ops
        self._gen_tensor = torch.tensor(self.gens, dtype=torch.long)  # (G, n)

    def _sample_ops_regime(
        self,
        rng: random.Random,
        L: int,
        regime: str,
        target_rank: int | None = None,
    ) -> Tuple[Tuple[int, ...], List[int], Tuple[int, ...]]:
        """Sample (f0, ops, fL) under a specified regime using pure Python RNG."""
        n = self.n
        if regime == "random_init":
            f0 = tuple(rng.randrange(n) for _ in range(n))
        else:
            f0 = tuple(range(n))

        if regime == "pure_perm":
            ops = [rng.choice(self.perm_ops) for _ in range(L)]
            return f0, ops, solve_tn_reference(n, ops, f0)

        if regime == "pure_merge":
            pool = self.id_ops + self.merge_ops
            # Scale merge rate inversely with L so sequences don't trivially all hit rank 1
            p_merge = min(0.85, max(0.05, (n * 1.1) / max(1, L)))
            ops = [rng.choice(self.merge_ops) if rng.random() < p_merge else 0 for _ in range(L)]
            return f0, ops, solve_tn_reference(n, ops, f0)

        if regime == "delayed_overwrite":
            # Long reversible prefix, then 1..2 late merges or a reset, then reversible suffix
            if L < 4:
                ops = [rng.choice(self.perm_ops) for _ in range(L)]
                if L >= 2:
                    ops[-2] = rng.choice(self.merge_ops + self.reset_ops)
                return f0, ops, solve_tn_reference(n, ops, f0)
            cut = rng.randint(max(1, L // 2), max(1, L - 2))
            ops = [rng.choice(self.perm_ops) for _ in range(L)]
            ops[cut] = rng.choice(self.merge_ops if rng.random() < 0.75 else self.reset_ops)
            if cut + 2 < L and rng.random() < 0.4:
                ops[cut + 1] = rng.choice(self.merge_ops)
            return f0, ops, solve_tn_reference(n, ops, f0)

        if regime == "rank_stratified" or regime == "iid_mixed" or regime == "random_init":
            # Choose target rank uniformly over 1..n (or use caller-provided stratum)
            if target_rank is None:
                if regime == "random_init":
                    # Cannot increase rank above rank(f0); target <= rank(f0)
                    r0 = fn_rank(f0)
                    target_rank = rng.randint(1, r0)
                else:
                    target_rank = rng.randint(1, n)
            else:
                if regime == "random_init":
                    # Resample f0 until rank(f0) >= target_rank
                    while fn_rank(f0) < target_rank:
                        f0 = tuple(rng.randrange(n) for _ in range(n))

            # Construct natural length-L sequence reaching exact rank == target_rank
            # by placing swaps everywhere and injecting merges/resets at random positions
            # while tracking rank step-by-step (zero bias toward end-only merges!).
            if target_rank == n:
                ops = [rng.choice(self.perm_ops) for _ in range(L)]
                return f0, ops, solve_tn_reference(n, ops, f0)

            if target_rank == 1 and rng.random() < 0.35:
                # Reset path: permutations + 1 reset at a random position + permutations
                ops = [rng.choice(self.perm_ops) for _ in range(L)]
                pos = rng.randrange(L)
                ops[pos] = rng.choice(self.reset_ops)
                return f0, ops, solve_tn_reference(n, ops, f0)

            # General merge path: choose how many rank-dropping merge events we need
            r_cur = fn_rank(f0)
            need_drops = max(0, r_cur - target_rank)
            # Pick candidate positions across the ENTIRE sequence [0..L-1]
            if need_drops == 0:
                ops = [rng.choice(self.perm_ops) for _ in range(L)]
                return f0, ops, solve_tn_reference(n, ops, f0)

            # Random merge positions spread throughout 0..L-1
            k_slots = min(L, need_drops)
            drop_positions = set(rng.sample(range(L), k_slots))
            state = f0
            ops = []
            for t in range(L):
                if t in drop_positions and fn_rank(state) > target_rank:
                    # Pick a merge that ACTUALLY drops rank by 1 (avoids silent no-op!)
                    img = set(state)
                    valid_merges = [
                        op for op in self.merge_ops
                        if fn_rank(compose_tn(state, self.gens[op])) == fn_rank(state) - 1
                    ]
                    if valid_merges:
                        op = rng.choice(valid_merges)
                    else:
                        # Swap first so two active image elements become adjacent later
                        op = rng.choice(self.swap_ops)
                else:
                    # Either permute (keeps rank) or (rarely) apply a rank-preserving no-op merge
                    if rng.random() < 0.08 and fn_rank(state) < n:
                        noop_merges = [
                            op for op in self.merge_ops
                            if fn_rank(compose_tn(state, self.gens[op])) == fn_rank(state)
                        ]
                        op = rng.choice(noop_merges) if noop_merges else rng.choice(self.perm_ops)
                    else:
                        op = rng.choice(self.perm_ops)
                ops.append(op)
                state = compose_tn(state, self.gens[op])
            return f0, ops, state

        raise ValueError(f"Unknown T_n regime: {regime}")

    def encode_sequence(self, f0: Sequence[int], ops: Sequence[int], include_init: bool) -> List[int]:
        if include_init:
            return [BOS_ID] + [VAL_OFFSET + int(v) for v in f0] + [SEP_ID] + [OP_OFFSET + int(o) for o in ops] + [EQ_ID]
        return [BOS_ID] + [OP_OFFSET + int(o) for o in ops] + [EQ_ID]

    def sample_batch(
        self,
        batch_size: int,
        L: int,
        seed: int,
        regime: str = "rank_stratified",
        include_init: bool = False,
        ensure_pairs: bool = False,
    ) -> TnBatch:
        """Generate a batch of length-L T_n sequences.

        If ensure_pairs=True (for ProtoCE training), generates matched equivalence pairs
        sharing the same target function via genuinely different operation sequences!
        """
        rng = random.Random(seed)
        n = self.n
        toks_list, tgts_list, keys_list, ranks_list, inits_list = [], [], [], [], []

        if regime == "multi_path_equiv" or ensure_pairs:
            # Generate pairs of DISTINCT sequences that produce the SAME final function f_L!
            # Method: generate a large pool at length L, group by exact key, pick pairs with ops1 != ops2.
            pool_n = max(batch_size * 4, 256 if n == 3 else (768 if n == 4 else (1536 if n == 5 else 2048)))
            by_key: Dict[int, List[Tuple[Tuple[int, ...], List[int], Tuple[int, ...]]]] = {}
            for idx in range(pool_n):
                tr = 1 + (idx % n)
                base_reg = "random_init" if include_init else "rank_stratified"
                f0, ops, fL = self._sample_ops_regime(rng, L, base_reg, target_rank=tr)
                k = fn_to_key(fL, n)
                by_key.setdefault(k, []).append((f0, ops, fL))

            # Collect distinct-path pairs
            pairs = []
            keys_avail = list(by_key.keys())
            rng.shuffle(keys_avail)
            for k in keys_avail:
                items = by_key[k]
                # Deduplicate identical (f0, ops) so pairs are genuinely different paths
                uniq_items = []
                seen_seq = set()
                for item in items:
                    sig = (item[0], tuple(item[1]))
                    if sig not in seen_seq:
                        seen_seq.add(sig)
                        uniq_items.append(item)
                if len(uniq_items) >= 2:
                    for i in range(0, len(uniq_items) - 1, 2):
                        pairs.append((uniq_items[i], uniq_items[i + 1]))
                        if len(pairs) * 2 >= batch_size:
                            break
                if len(pairs) * 2 >= batch_size:
                    break

            for it1, it2 in pairs:
                for f0, ops, fL in (it1, it2):
                    toks_list.append(self.encode_sequence(f0, ops, include_init))
                    tgts_list.append(list(fL))
                    keys_list.append(fn_to_key(fL, n))
                    ranks_list.append(fn_rank(fL))
                    inits_list.append(list(f0))

            # Fallback fill if L is very small or T_n huge (e.g., T_6 rare collisions):
            # Explicitly construct an equivalent pair by inserting an algebraic identity/cancellation
            # only when sampling collisions are sparse — WAIT: never leak synthetic patterns into eval!
            # For eval ("multi_path_equiv"), we ONLY use genuine random-walk collisions;
            # for training ("ensure_pairs"), fill remaining slots with normal rank-stratified samples.
            while len(toks_list) < batch_size and regime != "multi_path_equiv":
                tr = 1 + (len(toks_list) % n)
                base_reg = "random_init" if include_init else "rank_stratified"
                f0, ops, fL = self._sample_ops_regime(rng, L, base_reg, target_rank=tr)
                toks_list.append(self.encode_sequence(f0, ops, include_init))
                tgts_list.append(list(fL))
                keys_list.append(fn_to_key(fL, n))
                ranks_list.append(fn_rank(fL))
                inits_list.append(list(f0))
        else:
            for idx in range(batch_size):
                tr = (1 + (idx % n)) if regime in ("rank_stratified", "iid_mixed", "random_init") else None
                f0, ops, fL = self._sample_ops_regime(rng, L, regime, target_rank=tr)
                toks_list.append(self.encode_sequence(f0, ops, include_init or regime == "random_init"))
                tgts_list.append(list(fL))
                keys_list.append(fn_to_key(fL, n))
                ranks_list.append(fn_rank(fL))
                inits_list.append(list(f0))

        return TnBatch(
            tokens=torch.tensor(toks_list, dtype=torch.long),
            targets=torch.tensor(tgts_list, dtype=torch.long),
            keys=torch.tensor(keys_list, dtype=torch.long),
            ranks=torch.tensor(ranks_list, dtype=torch.long),
            init_fns=torch.tensor(inits_list, dtype=torch.long),
        )


def check_split_leakage(batch_a: TnBatch, batch_b: TnBatch) -> int:
    """Count exact token-sequence overlaps between two batches (train vs val/test audit)."""
    set_a = {hashlib.blake2b(row.numpy().tobytes(), digest_size=16).digest() for row in batch_a.tokens}
    overlaps = 0
    for row in batch_b.tokens:
        if hashlib.blake2b(row.numpy().tobytes(), digest_size=16).digest() in set_a:
            overlaps += 1
    return overlaps


# ---------------------------------------------------------------------------
# 3. Separate Variable Assignment / Copy / Reset Task (NOT conflated with T_n)
# ---------------------------------------------------------------------------

def solve_var_assign_reference(
    num_vars: int,
    ops: Sequence[Tuple[str, int, int]],
    init_vals: Sequence[int] | None = None,
) -> Tuple[int, ...]:
    """Independent reference solver for Register Assignment/Copy/Swap/Reset.

    Supported ops:
      ('SET', dst, val)       : r[dst] = val
      ('COPY', dst, src)      : r[dst] = r[src]
      ('SWAP', i, j)          : r[i], r[j] = r[j], r[i]
      ('RESET_ALL', val, 0)   : r[:] = val
    """
    state = [0] * num_vars if init_vals is None else [int(v) for v in init_vals]
    assert len(state) == num_vars
    for kind, a, b in ops:
        if kind == "SET":
            state[a] = b
        elif kind == "COPY":
            state[a] = state[b]
        elif kind == "SWAP":
            state[a], state[b] = state[b], state[a]
        elif kind == "RESET_ALL":
            state = [a] * num_vars
        else:
            raise ValueError(f"Unknown var op: {kind}")
    return tuple(state)
