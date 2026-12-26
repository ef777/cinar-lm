r"""P6 görevleri: TAM en kısa yol mesafesi (V5-C parite/erişilebilirlik görevinden AYRI). Bağımsız BFS oracle'ı YALNIZ veri/etiket/
değerlendirme içindir; modelin içinde yoktur.

Graf kurulumu V5-C `_gen_shortest_path_one` katmanlı omurga yöntemiyle aynıdır (kısa yol yaratmayan kirişler), aralıklar
parametreleştirildi. Düğüm başına BFS mesafesi (kaynağa) eğitim etiketi olarak döner: r_i(t) = 1[dist_i <= t].
"""
from __future__ import annotations

import random
from collections import deque
from typing import Dict, List, Tuple

import torch

from research.v5.v5c_adaptive.tasks import EDGE_FEAT_DIM, NODE_FEAT_DIM

UNREACH = 999
SEEDS = {"train": 7_100_000, "val": 7_200_000, "test": 7_300_000}
# rejim: (n_min, n_max, d seçenekleri, erişilemez olasılığı)
REGIMES: Dict[str, Tuple[int, int, Tuple[int, ...], float]] = {
    "train": (6, 10, (0, 1, 2, 3, 4), 1 / 6),
    "iid": (6, 10, (0, 1, 2, 3, 4), 1 / 6),
    "ood_d6_10": (12, 18, (6, 7, 8, 9, 10), 0.0),
    "ood_d12_16": (18, 24, (12, 13, 14, 15, 16), 0.0),
    "ood_d18_24": (26, 32, (18, 19, 20, 21, 22, 23, 24), 0.0),
    "mix_1_16": (18, 24, tuple(range(1, 17)), 0.1),          # eşit-bütçe kıyası: örnek başına gereken adım çok değişken
}
EVAL_REGIMES = ("iid", "ood_d6_10", "ood_d12_16", "ood_d18_24", "mix_1_16")


def bfs_all(n: int, edges: List[Tuple[int, int]], src: int) -> List[int]:
    adj: List[List[int]] = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    dist = [UNREACH] * n
    dist[src] = 0
    q = deque([src])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if dist[v] == UNREACH:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def gen_one(regime: str, rng: random.Random) -> Tuple[int, List[Tuple[int, int]], int, int, List[int]]:
    n_lo, n_hi, ds, p_un = REGIMES[regime]
    n = rng.randint(n_lo, n_hi)
    perm = list(range(n))
    rng.shuffle(perm)
    if rng.random() < p_un:                                       # iki bileşen: erişilemez
        split = rng.randint(2, n - 2)
        c1, c2 = perm[:split], perm[split:]
        edges = []
        for comp in (c1, c2):
            for i in range(len(comp) - 1):
                edges.append((comp[i], comp[i + 1]))
            for _ in range(rng.randint(0, len(comp))):
                u, v = rng.sample(comp, 2)
                edges.append((u, v))
        edges = list({(min(u, v), max(u, v)) for u, v in edges if u != v})
        src, dst = c1[0], c2[0]
        return n, edges, src, dst, bfs_all(n, edges, src)
    d_target = min(rng.choice(ds), n - 1)
    if d_target == 0:
        src = dst = perm[0]
        edges = [(perm[i], perm[i + 1]) for i in range(n - 1) if rng.random() < 0.45]
        edges = list({(min(u, v), max(u, v)) for u, v in edges})
        return n, edges, src, dst, bfs_all(n, edges, src)
    backbone = perm[: d_target + 1]
    layers = {backbone[i]: i for i in range(d_target + 1)}
    edges = [(backbone[i], backbone[i + 1]) for i in range(d_target)]
    for u in perm[d_target + 1:]:
        lay = rng.randint(0, d_target)
        layers[u] = lay
        cands = [v for v, lv in layers.items() if v != u and abs(lv - lay) <= 1]
        if cands:
            for v in rng.sample(cands, min(len(cands), rng.randint(1, 2))):
                edges.append((u, v))
    nodes = list(layers.keys())
    for _ in range(rng.randint(1, max(2, n // 2))):
        u, v = rng.sample(nodes, 2)
        if abs(layers[u] - layers[v]) <= 1:
            edges.append((u, v))
    edges = list({(min(u, v), max(u, v)) for u, v in edges if u != v})
    src, dst = backbone[0], backbone[-1]
    dist = bfs_all(n, edges, src)
    assert dist[dst] == d_target, (dist[dst], d_target)
    return n, edges, src, dst, dist


def make_batch(items) -> Dict[str, torch.Tensor]:
    B = len(items)
    max_n = max(it[0] for it in items)
    node_x = torch.zeros(B, max_n, NODE_FEAT_DIM)
    adj = torch.zeros(B, max_n, max_n, EDGE_FEAT_DIM)
    node_mask = torch.zeros(B, max_n, dtype=torch.bool)
    query_idx = torch.zeros(B, dtype=torch.long)
    node_dist = torch.full((B, max_n), UNREACH, dtype=torch.long)
    target = torch.zeros(B, dtype=torch.long)                    # dst mesafesi (UNREACH = erişilemez)
    for b, (n, edges, src, dst, dist) in enumerate(items):
        node_mask[b, :n] = True
        node_x[b, :n, 0] = 1.0
        node_x[b, src, 1] = 1.0
        node_x[b, dst, 2] = 1.0
        deg = [0] * n
        for i in range(n):
            adj[b, i, i, 2] = 1.0
        for u, v in edges:
            adj[b, u, v, 0] = adj[b, v, u, 0] = 1.0
            deg[u] += 1
            deg[v] += 1
        for i in range(n):
            node_x[b, i, 5] = deg[i] / max(1.0, float(n))
        query_idx[b] = dst
        node_dist[b, :n] = torch.tensor(dist)
        target[b] = dist[dst]
    return {"node_x": node_x, "adj": adj, "node_mask": node_mask, "query_idx": query_idx, "node_dist": node_dist,
            "target": target}


def train_batch(seed: int, st: int, B: int) -> Dict[str, torch.Tensor]:
    rng = random.Random(SEEDS["train"] + 1_000_003 * seed + st)
    return make_batch([gen_one("train", rng) for _ in range(B)])


def eval_batch(split: str, regime: str, n: int) -> Dict[str, torch.Tensor]:
    rng = random.Random(SEEDS[split] + 7_919 * list(REGIMES).index(regime))
    return make_batch([gen_one(regime, rng) for _ in range(n)])
