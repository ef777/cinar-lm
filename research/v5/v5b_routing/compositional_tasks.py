"""ÇINAR V5-B Compositional Multi-Operator Reasoning Benchmark (ZERO Task-ID, ZERO Oracle Routing!).

Tests cross-domain information transfer across 4 distinct algebraic operator families inside ONE
unified sequence without any task-ID:
  - Domain 0 (PERM)  : S_4 permutation swaps over 4 slots (A, B, C, D)
  - Domain 1 (GEOM)  : 3D cube face orientation in SO(3) subgroup ({+X,-X,+Y,-Y,+Z,-Z})
  - Domain 2 (ARITH) : Modular accumulator register x in Z_16 (SET / ADD / SUB)
  - Domain 3 (XFLOW) : Cross-domain dependent operators!
                       * `X_PERM_TO_ARITH`: x = (x + pos(A)) mod 16
                       * `X_GEOM_TO_ARITH`: if face == +Z: x = (x + 5) mod 16 else x = (x + 1) mod 16
                       * `X_ARITH_TO_PERM`: if x >= 8: swap(0,3) else swap(1,2)
                       * `X_ARITH_TO_GEOM`: if x % 2 == 0: rot X+90 else rot Y+90

Strict Compositional Split (Section 4):
  - Train : Chains of 1-2 operator families (max 6 steps, <= 2 distinct families per sequence!)
  - IID   : Same distribution (<= 2 families, unseen seeds)
  - OOD_3 : 3 dependent operator families chained together (unseen composition!)
  - OOD_4 : All 4 families chained in unseen dependency order (8-12 steps!)
  - OOD_8 : 8-stage / 16-step multi-domain dependency chain!
  - OOD_16: 16-stage / 32-step long-horizon cross-domain chain!
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch

# Unified vocabulary (ZERO task-ID prefix!)
TOKENS = [
    "<PAD>",
    # Perm ops (1..3)
    "SWAP_01", "SWAP_12", "SWAP_23",
    # Geom 3D SO(3) ops (4..7)
    "ROT_X+", "ROT_X-", "ROT_Y+", "ROT_Z+",
    # Arith mod-16 ops (8..13)
    "ADD_1", "ADD_3", "ADD_5", "SUB_2", "SUB_4", "SET_7",
    # Cross-domain dependent operators (14..17)
    "X_PERM_TO_ARITH", "X_GEOM_TO_ARITH", "X_ARITH_TO_PERM", "X_ARITH_TO_GEOM",
    # Query tokens (18..20)
    "Q_PERM_POS0", "Q_GEOM_FACE", "Q_ARITH_VAL",
]
TOK2ID = {t: i for i, t in enumerate(TOKENS)}
VOCAB_SIZE = len(TOKENS)

# True operator family ID (STRICTLY for eval-only router-trace diagnostics — NEVER given to model!)
TOK_FAMILY = {
    0: -1,
    1: 0, 2: 0, 3: 0,
    4: 1, 5: 1, 6: 1, 7: 1,
    8: 2, 9: 2, 10: 2, 11: 2, 12: 2, 13: 2,
    14: 3, 15: 3, 16: 3, 17: 3,
    18: -1, 19: -1, 20: -1,
}

FACES = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
FACE2ID = {f: i for i, f in enumerate(FACES)}
NUM_CLASSES = 16  # Unified output space: Arith in 0..15, Perm pos0 in 0..3, Geom face in 0..5!


def _rot(v: Tuple[int, int, int], op: str) -> Tuple[int, int, int]:
    x, y, z = v
    if op == "ROT_X+":
        return (x, -z, y)
    elif op == "ROT_X-":
        return (x, z, -y)
    elif op == "ROT_Y+":
        return (z, y, -x)
    elif op == "ROT_Z+":
        return (-y, x, z)
    return v


def execute_v5b_oracle(tok_ids: List[int]) -> Tuple[int, int, int, int]:
    """Independent deterministic oracle returning (target, perm_pos0, geom_face_id, arith_val)."""
    perm = [0, 1, 2, 3]
    vec = (0, 0, 1)  # starts +Z
    val = 0
    q_tok = TOK2ID["Q_ARITH_VAL"]

    for tid in tok_ids:
        nm = TOKENS[tid]
        if nm == "SWAP_01":
            perm[0], perm[1] = perm[1], perm[0]
        elif nm == "SWAP_12":
            perm[1], perm[2] = perm[2], perm[1]
        elif nm == "SWAP_23":
            perm[2], perm[3] = perm[3], perm[2]
        elif nm.startswith("ROT_"):
            vec = _rot(vec, nm)
        elif nm == "ADD_1":
            val = (val + 1) % 16
        elif nm == "ADD_3":
            val = (val + 3) % 16
        elif nm == "ADD_5":
            val = (val + 5) % 16
        elif nm == "SUB_2":
            val = (val - 2) % 16
        elif nm == "SUB_4":
            val = (val - 4) % 16
        elif nm == "SET_7":
            val = 7
        elif nm == "X_PERM_TO_ARITH":
            val = (val + perm.index(0)) % 16
        elif nm == "X_GEOM_TO_ARITH":
            val = (val + (5 if vec == (0, 0, 1) else 1)) % 16
        elif nm == "X_ARITH_TO_PERM":
            if val >= 8:
                perm[0], perm[3] = perm[3], perm[0]
            else:
                perm[1], perm[2] = perm[2], perm[1]
        elif nm == "X_ARITH_TO_GEOM":
            vec = _rot(vec, "ROT_X+" if (val % 2 == 0) else "ROT_Y+")
        elif nm.startswith("Q_"):
            q_tok = tid

    if q_tok == TOK2ID["Q_PERM_POS0"]:
        tgt = perm[0]
    elif q_tok == TOK2ID["Q_GEOM_FACE"]:
        tgt = FACE2ID[vec]
    else:
        tgt = val
    return tgt, perm[0], FACE2ID[vec], val


FAM_TOKS = {
    0: [TOK2ID["SWAP_01"], TOK2ID["SWAP_12"], TOK2ID["SWAP_23"]],
    1: [TOK2ID["ROT_X+"], TOK2ID["ROT_X-"], TOK2ID["ROT_Y+"], TOK2ID["ROT_Z+"]],
    2: [TOK2ID["ADD_1"], TOK2ID["ADD_3"], TOK2ID["ADD_5"], TOK2ID["SUB_2"], TOK2ID["SUB_4"], TOK2ID["SET_7"]],
    3: [TOK2ID["X_PERM_TO_ARITH"], TOK2ID["X_GEOM_TO_ARITH"], TOK2ID["X_ARITH_TO_PERM"], TOK2ID["X_ARITH_TO_GEOM"]],
}
Q_TOKS = [TOK2ID["Q_PERM_POS0"], TOK2ID["Q_GEOM_FACE"], TOK2ID["Q_ARITH_VAL"]]


def sample_v5b_batch(regime: str, batch_size: int, seed: int) -> Dict[str, torch.Tensor]:
    rng = random.Random(seed)
    seqs, tgts, q_fams, tok_fams = [], [], [], []

    for _ in range(batch_size):
        seq = []
        if regime in ("train", "iid"):
            # Strictly <= 2 operator families per training sequence!
            k_fams = rng.choice([1, 2])
            if k_fams == 1:
                f = rng.choice([0, 1, 2])
                n_st = rng.randint(2, 6)
                seq = [rng.choice(FAM_TOKS[f]) for _ in range(n_st)]
                q = Q_TOKS[f]
            else:
                # 2-family pairs (including 1 base family + its cross-domain link, NEVER 3+ families!)
                pair = rng.choice([(0, 2), (1, 2), (0, 3), (1, 3), (2, 3)])
                if 3 in pair:
                    base = pair[0] if pair[1] == 3 else pair[1]
                    n1 = rng.randint(2, 4)
                    seq = [rng.choice(FAM_TOKS[base]) for _ in range(n1)]
                    # Pick cross-domain op touching base
                    if base == 0:
                        xop = rng.choice([TOK2ID["X_PERM_TO_ARITH"], TOK2ID["X_ARITH_TO_PERM"]])
                        q = rng.choice([TOK2ID["Q_PERM_POS0"], TOK2ID["Q_ARITH_VAL"]])
                    elif base == 1:
                        xop = rng.choice([TOK2ID["X_GEOM_TO_ARITH"], TOK2ID["X_ARITH_TO_GEOM"]])
                        q = rng.choice([TOK2ID["Q_GEOM_FACE"], TOK2ID["Q_ARITH_VAL"]])
                    else:
                        xop = rng.choice(FAM_TOKS[3])
                        q = rng.choice(Q_TOKS)
                    seq.append(xop)
                    seq.append(rng.choice(FAM_TOKS[base]))
                else:
                    f1, f2 = pair
                    seq = [rng.choice(FAM_TOKS[f1]) for _ in range(rng.randint(2, 3))] + [rng.choice(FAM_TOKS[f2]) for _ in range(rng.randint(2, 3))]
                    q = Q_TOKS[rng.choice([f1, f2])]
        elif regime == "ood_single_long":
            # Single-domain length OOD (32 steps) to check <=5pt specialist retention!
            f = rng.choice([0, 1, 2])
            seq = [rng.choice(FAM_TOKS[f]) for _ in range(32)]
            q = Q_TOKS[f]
        elif regime == "ood_comp3":
            # 3-operator unseen composition: PERM -> X_PERM_TO_ARITH -> ARITH -> X_ARITH_TO_GEOM -> GEOM
            seq = (
                [rng.choice(FAM_TOKS[0]) for _ in range(3)]
                + [TOK2ID["X_PERM_TO_ARITH"]]
                + [rng.choice(FAM_TOKS[2]) for _ in range(2)]
                + [TOK2ID["X_ARITH_TO_GEOM"]]
                + [rng.choice(FAM_TOKS[1]) for _ in range(2)]
            )
            q = rng.choice(Q_TOKS)
        elif regime == "ood_comp4":
            # All 4 families chained in unseen dependency graph (12 steps)!
            seq = (
                [rng.choice(FAM_TOKS[1]) for _ in range(2)]
                + [TOK2ID["X_GEOM_TO_ARITH"]]
                + [rng.choice(FAM_TOKS[2]) for _ in range(2)]
                + [TOK2ID["X_ARITH_TO_PERM"]]
                + [rng.choice(FAM_TOKS[0]) for _ in range(2)]
                + [TOK2ID["X_PERM_TO_ARITH"]]
                + [rng.choice(FAM_TOKS[2]) for _ in range(2)]
                + [TOK2ID["X_ARITH_TO_GEOM"]]
            )
            q = rng.choice(Q_TOKS)
        elif regime in ("ood_comp8", "ood_comp16"):
            n_stages = 8 if regime == "ood_comp8" else 16
            order = [0, 1, 2, 3]
            for st_i in range(n_stages):
                f = order[(st_i + rng.randrange(2)) % 4]
                seq.append(rng.choice(FAM_TOKS[f]))
                seq.append(rng.choice(FAM_TOKS[(f + 1) % 4]))
            q = rng.choice(Q_TOKS)
        else:
            raise ValueError(regime)

        seq.append(q)
        tgt, _, _, _ = execute_v5b_oracle(seq)
        seqs.append(seq)
        tgts.append(tgt)
        q_fams.append(Q_TOKS.index(q))
        tok_fams.append([TOK_FAMILY[t] for t in seq])

    max_l = max(len(s) for s in seqs)
    X = torch.zeros(batch_size, max_l, dtype=torch.long)
    F_true = torch.full((batch_size, max_l), -1, dtype=torch.long)
    lens = torch.zeros(batch_size, dtype=torch.long)
    for b, (s, tf) in enumerate(zip(seqs, tok_fams)):
        X[b, :len(s)] = torch.tensor(s, dtype=torch.long)
        F_true[b, :len(tf)] = torch.tensor(tf, dtype=torch.long)
        lens[b] = len(s) - 1

    return {
        "tokens": X,
        "lens": lens,
        "targets": torch.tensor(tgts, dtype=torch.long),
        "q_fam": torch.tensor(q_fams, dtype=torch.long),
        "true_tok_fam": F_true,  # eval-only diagnostic!
    }
