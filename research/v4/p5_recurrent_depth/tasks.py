"""Deterministic BFS Reference Solver & OOD Graph Reasoning Datasets for P5: Latent Recurrent Depth.

Protocol (Section 7 of CINAR_V4_RESEARCH_AGENT.md):
  Tasks:
    - Graph Reachability (binary: is t reachable from s?)
    - Shortest-Path Next-Hop Planning (given graph G, source s, target t: output optimal next node on shortest path,
      or exact bounded distance class!) — verified by independent deterministic BFS!
  Independent OOD Axes:
    - Node count N: train N in 6..12 -> OOD test N in {16, 24, 32, 48}
    - Shortest-path distance d: train d in 1..6 -> OOD test d in {8, 12, 16, 24, 32}!
    - Branching factor / density: sparse chains, trees with decoys, random Erdős–Rényi graphs!
  Hard Negatives for Reachability:
    - Unreachable pairs ALWAYS live in components of non-trivial diameter (>= d/2) so degree/component-size
      shortcuts fail — the model MUST actually propagate reachability across hops!
"""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch

P5_SPLIT_SEEDS = {
    "train": 500_000_000,
    "val": 600_000_000,
    "iid": 700_000_000,
    "ood": 800_000_000,
}


def bfs_shortest_paths(adj: List[List[int]], src: int) -> Tuple[List[int], List[int]]:
    """Independent deterministic BFS reference solver (NEVER called inside any model forward!).

    Returns:
      dist[v] = shortest hop distance from src to v (-1 if unreachable)
      parent[v] = predecessor of v on a shortest path (-1 for src or unreachable)
    """
    n = len(adj)
    dist = [-1] * n
    parent = [-1] * n
    dist[src] = 0
    q = deque([src])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if dist[v] == -1:
                dist[v] = dist[u] + 1
                parent[v] = u
                q.append(v)
    return dist, parent


def generate_reachability_graph(
    rng: random.Random,
    n_nodes: int,
    target_dist: int,
    reachable: bool,
    extra_edges_ratio: float = 0.25,
) -> Tuple[torch.Tensor, int, int, int, int]:
    """Generate a graph with EXACT shortest-path distance `target_dist` (if reachable)
    or a hard unreachable pair with long decoy chains (if unreachable).

    Returns:
      adj_mat: (n_nodes, n_nodes) float32 symmetric adjacency matrix (no self-loops)
      src: int
      dst: int
      label: 1 if reachable else 0
      true_dist: int (exact BFS distance, or -1 if unreachable)
    """
    perm = list(range(n_nodes))
    rng.shuffle(perm)
    adj_list: List[List[int]] = [[] for _ in range(n_nodes)]

    def add_edge(u: int, v: int) -> None:
        if u != v and v not in adj_list[u]:
            adj_list[u].append(v)
            adj_list[v].append(u)

    if reachable:
        d = min(target_dist, n_nodes - 1)
        # Main backbone path of length d: perm[0] - perm[1] - ... - perm[d]
        for i in range(d):
            add_edge(perm[i], perm[i + 1])
        # Attach remaining nodes as decoy side-branches (track root backbone index so extra edges NEVER shortcut!)
        root_idx = {perm[i]: i for i in range(d + 1)}
        for k in range(d + 1, n_nodes):
            attach = rng.randrange(0, k)
            add_edge(perm[k], perm[attach])
            root_idx[perm[k]] = root_idx[perm[attach]]
        # Add sparse edges ONLY between nodes sharing the same backbone root (guaranteed zero shortcuts!)
        n_extra = int(extra_edges_ratio * n_nodes)
        if d + 1 < n_nodes:
            for _ in range(n_extra):
                u = perm[rng.randrange(d + 1, n_nodes)]
                v = perm[rng.randrange(d + 1, n_nodes)]
                if root_idx[u] == root_idx[v]:
                    add_edge(u, v)
        src, dst = perm[0], perm[d]
    else:
        # Hard negative: split nodes into TWO disconnected components of comparable length!
        split = max(2, min(n_nodes - 2, max(target_dist // 2 + 1, n_nodes // 2)))
        c1 = perm[:split]
        c2 = perm[split:]
        # Build chain + branches inside c1
        for i in range(len(c1) - 1):
            add_edge(c1[i], c1[i + 1])
        # Build chain + branches inside c2
        for i in range(len(c2) - 1):
            add_edge(c2[i], c2[i + 1])
        # Random extra edges strictly WITHIN each component
        for comp in (c1, c2):
            for _ in range(max(1, int(extra_edges_ratio * len(comp)))):
                add_edge(rng.choice(comp), rng.choice(comp))
        src, dst = c1[0], c2[-1]

    # Independently verify with deterministic BFS!
    dist, _ = bfs_shortest_paths(adj_list, src)
    true_dist = dist[dst]
    label = 1 if true_dist >= 0 else 0

    adj_mat = torch.zeros(n_nodes, n_nodes, dtype=torch.float32)
    for u in range(n_nodes):
        for v in adj_list[u]:
            adj_mat[u, v] = 1.0
    return adj_mat, src, dst, label, true_dist


@dataclass(frozen=True)
class P5GraphBatch:
    adj: torch.Tensor        # (B, N, N) float32 adjacency
    node_feat: torch.Tensor  # (B, N, 3) float32: [is_src, is_dst, deg_norm]
    src: torch.Tensor        # (B,) long
    dst: torch.Tensor        # (B,) long
    labels: torch.Tensor     # (B,) long (0 or 1 for reachability)
    dists: torch.Tensor      # (B,) long (-1 if unreachable)


def sample_p5_batch(
    batch_size: int,
    n_nodes: int,
    dist_range: Tuple[int, int],
    seed: int,
    extra_edges_ratio: float = 0.25,
) -> P5GraphBatch:
    rng = random.Random(seed)
    adjs, feats, srcs, dsts, labs, ds = [], [], [], [], [], []
    d_lo, d_hi = dist_range
    for i in range(batch_size):
        reachable = (i % 2 == 0)
        td = rng.randint(d_lo, min(d_hi, n_nodes - 1))
        adj, s, t, lab, true_d = generate_reachability_graph(rng, n_nodes, td, reachable, extra_edges_ratio)
        deg = adj.sum(dim=-1) / max(1.0, float(n_nodes))
        nf = torch.zeros(n_nodes, 3, dtype=torch.float32)
        nf[s, 0] = 1.0
        nf[t, 1] = 1.0
        nf[:, 2] = deg
        adjs.append(adj)
        feats.append(nf)
        srcs.append(s)
        dsts.append(t)
        labs.append(lab)
        ds.append(true_d)
    return P5GraphBatch(
        adj=torch.stack(adjs),
        node_feat=torch.stack(feats),
        src=torch.tensor(srcs, dtype=torch.long),
        dst=torch.tensor(dsts, dtype=torch.long),
        labels=torch.tensor(labs, dtype=torch.long),
        dists=torch.tensor(ds, dtype=torch.long),
    )
