"""ÇINAR V5-C Adaptive Latent Thinking — Independent Oracles & Zero-Leakage OOD Task Generators.

Two algorithmic graph/constraint families with mathematically provable Ω(D) iteration lower bounds:
  1. `shortest_path`   : Predict shortest-path distance d ∈ {0..15} (or unreachable=16) between (src, dst)
                         on graphs where OOD paths strictly exceed training depth!
     - Train / IID     : N ∈ [6, 10],  d ∈ {0, 1, 2, 3, 4} or unreachable (16)
     - iid_easy        : N ∈ [6, 10],  d ∈ {1, 2}          (early-halting test!)
     - ood_d6_10       : N ∈ [12, 18], d ∈ {6, 7, 8, 9, 10}
     - ood_d12_16      : N ∈ [18, 24], d ∈ {12, 13, 14, 15}

  2. `constraint_prop` : Multi-hop binary constraint satisfaction (edges: EQ `u==v` or NEQ `u!=v`,
                         source node pinned to 0/1; predict forced value of query node `0`, `1`, or `conflict=2`).
     - Train / IID     : N ∈ [6, 10],  propagation depth d ∈ [1, 4]
     - iid_easy        : N ∈ [6, 10],  depth d ∈ [1, 2]
     - ood_d6_10       : N ∈ [12, 18], depth d ∈ [6, 10]
     - ood_d12_16      : N ∈ [18, 24], depth d ∈ [12, 16]

IMPORTANT: All oracles run STRICTLY for data generation and evaluation — NEVER inside any model!
"""
from __future__ import annotations

from collections import deque
import random
from typing import Dict, List, Tuple

import torch

MAX_DIST_CLASS = 16  # 16 = unreachable
# Shortest-Path Parity + Reachability (3 classes present in BOTH train d=1..4 and OOD d=6..16!):
#   0 = reachable with EVEN shortest-path distance
#   1 = reachable with ODD shortest-path distance
#   2 = UNREACHABLE
SP_NUM_CLASSES = 3
CP_NUM_CLASSES = 3   # 0, 1, 2 (conflict)

# Node feature schema (6 floats per node):
#   [is_valid, is_src, is_dst/query, init_val_0, init_val_1, degree_norm]
NODE_FEAT_DIM = 6
# Edge channel schema (3 channels in adj (N, N, 3)):
#   [has_edge / eq_edge, neq_edge, self_loop]
EDGE_FEAT_DIM = 3


def bfs_shortest_path(n: int, edges: List[Tuple[int, int]], src: int, dst: int) -> int:
    """Independent BFS oracle for shortest-path distance (returns 16 if unreachable or >15)."""
    adj: List[List[int]] = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    dist = [-1] * n
    dist[src] = 0
    q = deque([src])
    while q:
        u = q.popleft()
        if u == dst:
            return dist[u] if dist[u] <= 15 else MAX_DIST_CLASS
        for v in adj[u]:
            if dist[v] == -1:
                dist[v] = dist[u] + 1
                q.append(v)
    return MAX_DIST_CLASS


def _gen_shortest_path_one(regime: str, rng: random.Random) -> Tuple[int, List[Tuple[int, int]], int, int, int]:
    """Generate a single graph with controlled exact shortest-path distance via backbone + safe chords."""
    if regime == "train":
        n = rng.randint(6, 10)
        # Balanced mix across d=0,1,2,3,4 and unreachable!
        choice = rng.choice([0, 1, 2, 3, 4, 16])
    elif regime == "iid_easy":
        n = rng.randint(6, 10)
        choice = rng.choice([1, 2])
    elif regime == "ood_d6_10":
        n = rng.randint(12, 18)
        choice = rng.randint(6, min(10, n - 1))
    elif regime == "ood_d12_16":
        n = rng.randint(18, 24)
        choice = rng.randint(12, min(15, n - 1))
    else:
        raise ValueError(regime)

    perm = list(range(n))
    rng.shuffle(perm)

    if choice == 0:
        src = dst = perm[0]
        edges = []
        for i in range(n - 1):
            if rng.random() < 0.45:
                edges.append((perm[i], perm[i + 1]))
        return n, edges, src, dst, 0

    if choice == 16:
        # Two disconnected components
        split = rng.randint(2, n - 2)
        c1, c2 = perm[:split], perm[split:]
        edges = []
        for comp in (c1, c2):
            for i in range(len(comp) - 1):
                edges.append((comp[i], comp[i + 1]))
            # Extra internal edges
            for _ in range(rng.randint(0, len(comp))):
                u, v = rng.sample(comp, 2)
                if u != v:
                    edges.append((u, v))
        src, dst = c1[0], c2[0]
        d = bfs_shortest_path(n, edges, src, dst)
        return n, list(set(edges)), src, dst, d

    # Layered backbone of exact length `choice` so BFS distance is GUARANTEED == choice!
    d_target = choice
    # Assign every node a BFS layer in [0..d_target]
    backbone = perm[: d_target + 1]
    layers: Dict[int, int] = {backbone[i]: i for i in range(d_target + 1)}
    edges = [(backbone[i], backbone[i + 1]) for i in range(d_target)]

    # Attach remaining distractor nodes to random layers without creating shortcuts
    for u in perm[d_target + 1 :]:
        lay = rng.randint(0, d_target)
        layers[u] = lay
        # Connect to 1..2 nodes in layer lay or lay-1 (never jumping >1 layer!)
        cands = [v for v, lv in layers.items() if v != u and abs(lv - lay) <= 1]
        if cands:
            for v in rng.sample(cands, min(len(cands), rng.randint(1, 2))):
                edges.append((u, v))

    # Add random same-layer / adjacent-layer chords (provably preserves exact distance d_target!)
    all_nodes = list(layers.keys())
    n_extra = rng.randint(1, max(2, n // 2))
    for _ in range(n_extra):
        u, v = rng.sample(all_nodes, 2)
        if abs(layers[u] - layers[v]) <= 1:
            edges.append((u, v))

    edges = list({(min(u, v), max(u, v)) for u, v in edges if u != v})
    src, dst = backbone[0], backbone[-1]
    d_true = bfs_shortest_path(n, edges, src, dst)
    assert d_true == d_target, f"Expected {d_target}, got {d_true}"
    return n, edges, src, dst, d_true


def solve_constraint_prop(
    n: int, edges: List[Tuple[int, int, int]], src: int, src_val: int, query: int
) -> int:
    """Independent BFS 2-coloring/parity oracle on connected component of `src`.
    edge = (u, v, rel) where rel=0 means EQ (u==v), rel=1 means NEQ (u!=v).
    Returns 0 or 1 if consistent and determined, or 2 if component has an odd-NEQ contradiction!
    """
    adj: List[List[Tuple[int, int]]] = [[] for _ in range(n)]
    for u, v, rel in edges:
        adj[u].append((v, rel))
        adj[v].append((u, rel))
    val = [-1] * n
    val[src] = src_val
    q = deque([src])
    conflict = False
    while q:
        u = q.popleft()
        for v, rel in adj[u]:
            nv = val[u] ^ rel
            if val[v] == -1:
                val[v] = nv
                q.append(v)
            elif val[v] != nv:
                conflict = True
    if conflict:
        return 2
    assert val[query] in (0, 1)
    return val[query]


def _gen_constraint_one(regime: str, rng: random.Random) -> Tuple[int, List[Tuple[int, int, int]], int, int, int, int]:
    """Generate a single binary constraint propagation graph of controlled depth d."""
    if regime == "train":
        n = rng.randint(6, 10)
        d = rng.randint(1, 4)
    elif regime == "iid_easy":
        n = rng.randint(6, 10)
        d = rng.randint(1, 2)
    elif regime == "ood_d6_10":
        n = rng.randint(12, 18)
        d = rng.randint(6, min(10, n - 1))
    elif regime == "ood_d12_16":
        n = rng.randint(18, 24)
        d = rng.randint(12, min(15, n - 1))
    else:
        raise ValueError(regime)

    perm = list(range(n))
    rng.shuffle(perm)
    chain = perm[: d + 1]
    src, query = chain[0], chain[-1]
    src_val = rng.randint(0, 1)

    # Assign ground-truth consistent bits to all nodes first
    gt = [rng.randint(0, 1) for _ in range(n)]
    gt[src] = src_val
    edges: List[Tuple[int, int, int]] = []
    # Backbone chain of length d (ensures query is at exact depth d from src!)
    for i in range(d):
        u, v = chain[i], chain[i + 1]
        edges.append((u, v, gt[u] ^ gt[v]))

    # Attach remaining nodes as distractor branches of depth 1..2 off the chain (never shortcutting!)
    for u in perm[d + 1 :]:
        anchor = rng.choice(chain[:-1])
        edges.append((anchor, u, gt[anchor] ^ gt[u]))

    # With probability 0.28, inject a genuine conflict triangle attached at the tail of the chain
    # (uses an auxiliary node off chain[d-1]..chain[d] so exact BFS distance src -> query stays == d!)
    aux_nodes = perm[d + 1 :]
    if aux_nodes and rng.random() < 0.28 and d >= 2:
        w = aux_nodes[0]
        # Connect w to chain[d-1] and chain[d] with odd parity around triangle (w, chain[d-1], chain[d])!
        # Replace w's prior anchor edge so w sits strictly at the tail:
        edges = [e for e in edges if w not in (e[0], e[1])]
        u, v = chain[d - 1], chain[d]
        edges.append((u, w, gt[u] ^ gt[w]))
        edges.append((w, v, (gt[w] ^ gt[v]) ^ 1))
    elif aux_nodes and rng.random() < 0.35 and d >= 2:
        # Consistent closing triangle at the tail (same exact distance d, no conflict!)
        w = aux_nodes[0]
        edges = [e for e in edges if w not in (e[0], e[1])]
        u, v = chain[d - 1], chain[d]
        edges.append((u, w, gt[u] ^ gt[w]))
        edges.append((w, v, gt[w] ^ gt[v]))

    target = solve_constraint_prop(n, edges, src, src_val, query)
    return n, edges, src, src_val, query, target


def sample_v5c_batch(task: str, regime: str, batch_size: int, seed: int) -> Dict[str, torch.Tensor]:
    """Sample a padded batch of graphs for `shortest_path` or `constraint_prop`."""
    rng = random.Random(seed)
    items = []
    max_n = 0
    for _ in range(batch_size):
        if task == "shortest_path":
            n, edges, src, dst, dist_val = _gen_shortest_path_one(regime, rng)
            tgt = 2 if dist_val >= MAX_DIST_CLASS else (dist_val % 2)
            items.append((n, edges, src, -1, dst, tgt, dist_val))
        elif task == "constraint_prop":
            n, edges, src, sv, q, tgt = _gen_constraint_one(regime, rng)
            items.append((n, edges, src, sv, q, tgt, -1))
        else:
            raise ValueError(task)
        max_n = max(max_n, n)

    node_x = torch.zeros(batch_size, max_n, NODE_FEAT_DIM)
    adj = torch.zeros(batch_size, max_n, max_n, EDGE_FEAT_DIM)
    node_mask = torch.zeros(batch_size, max_n, dtype=torch.bool)
    query_idx = torch.zeros(batch_size, dtype=torch.long)
    targets = torch.zeros(batch_size, dtype=torch.long)
    depths = torch.zeros(batch_size, dtype=torch.long)

    for b, (n, edges, src, sv, dst, tgt, dist_val) in enumerate(items):
        node_mask[b, :n] = True
        node_x[b, :n, 0] = 1.0
        node_x[b, src, 1] = 1.0
        node_x[b, dst, 2] = 1.0
        if sv == 0:
            node_x[b, src, 3] = 1.0
        elif sv == 1:
            node_x[b, src, 4] = 1.0
        deg = [0] * n
        for i in range(n):
            adj[b, i, i, 2] = 1.0  # self-loop channel
        if task == "shortest_path":
            for u, v in edges:
                adj[b, u, v, 0] = 1.0
                adj[b, v, u, 0] = 1.0
                deg[u] += 1
                deg[v] += 1
            depths[b] = min(dist_val, 16)
        else:
            for u, v, rel in edges:
                ch = 0 if rel == 0 else 1
                adj[b, u, v, ch] = 1.0
                adj[b, v, u, ch] = 1.0
                deg[u] += 1
                deg[v] += 1
            depths[b] = bfs_shortest_path(n, [(u, v) for u, v, _ in edges], src, dst)
        for i in range(n):
            node_x[b, i, 5] = deg[i] / max(1.0, float(n))
        query_idx[b] = dst
        targets[b] = tgt

    return {
        "node_x": node_x,
        "adj": adj,
        "node_mask": node_mask,
        "query_idx": query_idx,
        "targets": targets,
        "depths": depths,
    }
