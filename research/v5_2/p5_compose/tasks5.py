r"""P5 görevleri: V5-B bileşimsel benchmark'ı (DEĞİŞTİRİLMEDEN içe aktarılır) + görülmemiş sıra / bağımlılık grafiği rejimleri.
Oracle YALNIZ veri/etiket/değerlendirme içindir."""
from __future__ import annotations

import random
from typing import Dict, List

import torch

from research.v5.v5b_routing import compositional_tasks as C

# yeni rejimler: aileler arası rastgele yürüyüş (merkez ARITH), her geçiş bir X op; segment uzunluğu 1-3
X_FROM = {0: [C.TOK2ID["X_PERM_TO_ARITH"]], 1: [C.TOK2ID["X_GEOM_TO_ARITH"]],
          2: [C.TOK2ID["X_ARITH_TO_PERM"], C.TOK2ID["X_ARITH_TO_GEOM"]]}
X_TO = {C.TOK2ID["X_PERM_TO_ARITH"]: 2, C.TOK2ID["X_GEOM_TO_ARITH"]: 2,
        C.TOK2ID["X_ARITH_TO_PERM"]: 0, C.TOK2ID["X_ARITH_TO_GEOM"]: 1}
BASE_REGIMES = ("iid", "ood_single_long", "ood_comp3", "ood_comp4", "ood_comp8", "ood_comp16")
NEW_REGIMES = ("ood_walk4", "ood_walk8")
ALL_REGIMES = BASE_REGIMES + NEW_REGIMES
SPLIT_BASE = {"val": 9_100_000, "test": 9_200_000}


def _walk(rng: random.Random, n_links: int) -> List[int]:
    f = rng.choice([0, 1, 2])
    seq = [rng.choice(C.FAM_TOKS[f]) for _ in range(rng.randint(1, 3))]
    for _ in range(n_links):
        x = rng.choice(X_FROM[f])
        seq.append(x)
        f = X_TO[x]
        seq += [rng.choice(C.FAM_TOKS[f]) for _ in range(rng.randint(1, 3))]
    return seq


def sample_batch(regime: str, n: int, seed: int) -> Dict[str, torch.Tensor]:
    if regime in BASE_REGIMES or regime == "train":
        return C.sample_v5b_batch(regime, n, seed)
    rng = random.Random(seed)
    seqs = []
    for _ in range(n):
        s = _walk(rng, 4 if regime == "ood_walk4" else 8)
        s.append(rng.choice(C.Q_TOKS))
        seqs.append(s)
    return pack(seqs)


def pack(seqs: List[List[int]]) -> Dict[str, torch.Tensor]:
    B = len(seqs)
    max_l = max(len(s) for s in seqs)
    X = torch.zeros(B, max_l, dtype=torch.long)
    Ft = torch.full((B, max_l), -1, dtype=torch.long)
    lens = torch.zeros(B, dtype=torch.long)
    tg, qf = [], []
    for b, s in enumerate(seqs):
        X[b, : len(s)] = torch.tensor(s)
        Ft[b, : len(s)] = torch.tensor([C.TOK_FAMILY[t] for t in s])
        lens[b] = len(s) - 1
        tg.append(C.execute_v5b_oracle(s)[0])
        qf.append(C.Q_TOKS.index(s[-1]))
    return {"tokens": X, "lens": lens, "targets": torch.tensor(tg), "q_fam": torch.tensor(qf), "true_tok_fam": Ft}


def eval_batch(split: str, regime: str, n: int) -> Dict[str, torch.Tensor]:
    return sample_batch(regime, n, SPLIT_BASE[split] + 10_007 * ALL_REGIMES.index(regime))


def factor_states(tokens: torch.Tensor, lens: torch.Tensor):
    """Oracle'dan (yalnız prob değerlendirmesi): sorgu öncesi (perm_id 0..23, yüz 0..5, değer 0..15)."""
    import itertools
    perms = {p: i for i, p in enumerate(itertools.permutations(range(4)))}
    out = []
    for row, l in zip(tokens.tolist(), lens.tolist()):
        perm = [0, 1, 2, 3]
        vec = (0, 0, 1)
        val = 0
        for tid in row[:l]:
            nm = C.TOKENS[tid]
            # oracle'ın adım semantiği (C.execute_v5b_oracle ile aynı)
            if nm == "SWAP_01":
                perm[0], perm[1] = perm[1], perm[0]
            elif nm == "SWAP_12":
                perm[1], perm[2] = perm[2], perm[1]
            elif nm == "SWAP_23":
                perm[2], perm[3] = perm[3], perm[2]
            elif nm.startswith("ROT_"):
                vec = C._rot(vec, nm)
            elif nm in ("ADD_1", "ADD_3", "ADD_5"):
                val = (val + int(nm[-1])) % 16
            elif nm in ("SUB_2", "SUB_4"):
                val = (val - int(nm[-1])) % 16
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
                vec = C._rot(vec, "ROT_X+" if val % 2 == 0 else "ROT_Y+")
        out.append((perms[tuple(perm)], C.FACE2ID[vec], val))
    t = torch.tensor(out)
    return t[:, 0], t[:, 1], t[:, 2]
