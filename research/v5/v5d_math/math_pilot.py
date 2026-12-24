"""ÇINAR V5-D Mathematical Reasoning & Semantic ProtoCE Pilot (100% XPU-Native, ZERO External Solver at Inference!).

Two controlled algebraic reasoning tasks with strict OOD splits (n=512/regime):
  1. `linear_eq`  : Solve `a1*v + b1 + a2*v + b2 = c1*v + d1 + c2*v + d2` over integer solutions
                    v ∈ {-16..16} + domain edge cases: `no_solution` (0*v = nonzero) and `infinite` (0*v = 0)!
                    Total 35 classes: 0..32 -> (sol + 16), 33 -> NO_SOLUTION, 34 -> INFINITE!
  2. `poly_equiv` : Given two algebraic expressions over a variable symbol `v` (sum of linear/quadratic
                    terms & factored parentheses `k*(v + m)`), classify EQUIVALENT (1) vs NOT_EQUIVALENT (0)
                    with hard near-miss negatives (1 sign/coeff/distributive error)!

OOD Regimes:
  - `iid`       : Train symbols {x, a}, coeffs in [-5, 5], 2..3 terms
  - `ood_sym`   : Unseen variable symbols {m, n, p, q, u, v}
  - `ood_coeff` : Unseen larger coefficients [-12..-6] ∪ [6..12]
  - `ood_tree`  : Unseen deeper 4..5-term nested distributive/reordered expressions

Models (Equal Parameter & Step Budget):
  1. `cinar_semantic_proto`: Fixed-state Algebraic Sequence Encoder + Semantic ProtoCE contrastive
                             representation on unit sphere (aligns equivalent expressions / equations,
                             repels hard near-miss negatives!).
  2. `cinar_ce_only`       : Exact same architecture with λ_proto = 0.0 (ablation!).
  3. `transformer_math`    : Equal-parameter XPU-native Causal Transformer control.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from research.v5.v5a_execution.multiformat_exec import XpuAttnBlock  # noqa: E402

# Compact character-level math vocabulary (covers all digits, operators, parens, =, |, and 8 variable symbols)
CHARS = list("0123456789+-*()=|^ xamnpquv")
PAD_ID = 0
CHAR2ID = {ch: i + 1 for i, ch in enumerate(CHARS)}
VOCAB_SIZE = len(CHAR2ID) + 1

TRAIN_SYMS = ["x", "a"]
OOD_SYMS = ["m", "n", "p", "q", "u", "v"]


def encode_math_str(s: str, max_len: int = 72) -> List[int]:
    ids = [CHAR2ID[c] for c in s if c in CHAR2ID][:max_len]
    return ids


# ---------------------------------------------------------------------------
# Independent Exact Symbolic Oracles (DATA GENERATION & EVAL ONLY!)
# ---------------------------------------------------------------------------

def solve_linear_oracle(lhs_a: int, lhs_b: int, rhs_a: int, rhs_b: int) -> int:
    """Solve lhs_a * v + lhs_b = rhs_a * v + rhs_b exactly.
    Returns class in 0..34: 0..32 -> sol+16, 33 -> NO_SOLUTION, 34 -> INFINITE."""
    A = lhs_a - rhs_a
    B = rhs_b - lhs_b
    if A == 0:
        return 34 if B == 0 else 33
    assert B % A == 0
    sol = B // A
    assert -16 <= sol <= 16
    return sol + 16


def _fmt_coeff_term(c: int, var: str, deg: int, first: bool) -> str:
    sign = "" if (first and c >= 0) else ("+" if c >= 0 else "-")
    ac = abs(c)
    if deg == 0:
        return f"{sign}{ac}"
    v_str = var if deg == 1 else f"{var}^2"
    return f"{sign}{v_str}" if ac == 1 else f"{sign}{ac}*{v_str}"


def _build_linear_side(target_a: int, target_b: int, var: str, n_terms: int, rng: random.Random, use_dist: bool) -> str:
    """Build a syntactic expression whose exact canonical form is target_a * var + target_b."""
    parts: List[str] = []
    rem_a, rem_b = target_a, target_b
    if use_dist and n_terms >= 3:
        k = rng.choice([-4, -3, -2, 2, 3, 4])
        m = rng.randint(-4, 4)
        # k*(var + m) contributes k*var + k*m
        s_m = f"+{m}" if m >= 0 else str(m)
        parts.append(f"{k}*({var}{s_m})")
        rem_a -= k
        rem_b -= k * m
        n_terms -= 2
    # Split remaining a and b across terms
    for _ in range(max(0, n_terms - 2)):
        if rng.random() < 0.5:
            da = rng.randint(-5, 5)
            if da != 0:
                parts.append(_fmt_coeff_term(da, var, 1, len(parts) == 0))
                rem_a -= da
        else:
            db = rng.randint(-6, 6)
            if db != 0:
                parts.append(_fmt_coeff_term(db, var, 0, len(parts) == 0))
                rem_b -= db
    if rem_a != 0:
        parts.append(_fmt_coeff_term(rem_a, var, 1, len(parts) == 0))
    if rem_b != 0 or not parts:
        parts.append(_fmt_coeff_term(rem_b, var, 0, len(parts) == 0))
    rng.shuffle(parts)
    # Fix leading '+' cleanly
    expr = "".join(p if (i > 0 or not p.startswith("+")) else p[1:] for i, p in enumerate(parts))
    # Normalize any accidental missing '+' between shuffled unsigned terms
    out_parts = []
    for i, p in enumerate(parts):
        if i == 0:
            out_parts.append(p[1:] if p.startswith("+") else p)
        else:
            out_parts.append(p if p[0] in "+-" else "+" + p)
    return "".join(out_parts)


def _gen_linear_eq_pair(regime: str, rng: random.Random) -> Tuple[str, str, str, int]:
    """Return (expr_main, expr_equiv_pos, expr_hard_neg, label_main)."""
    syms = TRAIN_SYMS if regime in ("train", "iid") else (OOD_SYMS if regime == "ood_sym" else TRAIN_SYMS)
    var = rng.choice(syms)
    n_terms = 2 if regime in ("train", "iid", "ood_sym", "ood_coeff") else rng.randint(4, 5)
    use_dist = (regime == "ood_tree") or (rng.random() < 0.35)

    # Choose domain case: 80% unique integer sol, 10% no_solution, 10% infinite
    r = rng.random()
    if r < 0.10:
        # 0*v = nonzero -> NO_SOLUTION
        a_same = rng.choice([-4, -3, -2, 2, 3, 4]) if regime != "ood_coeff" else rng.choice([-9, -7, 7, 9])
        b1 = rng.randint(-5, 5)
        b2 = b1 + rng.choice([-5, -3, -2, -1, 1, 2, 3, 5])
        lhs_a, lhs_b, rhs_a, rhs_b = a_same, b1, a_same, b2
    elif r < 0.20:
        # 0*v = 0 -> INFINITE
        a_same = rng.choice([-4, -3, -2, 2, 3, 4]) if regime != "ood_coeff" else rng.choice([-9, -7, 7, 9])
        b1 = rng.randint(-5, 5)
        lhs_a, lhs_b, rhs_a, rhs_b = a_same, b1, a_same, b1
    else:
        if regime == "ood_coeff":
            A = rng.choice([-11, -9, -8, -7, -6, 6, 7, 8, 9, 11])
            sol = rng.randint(-12, 12)
        else:
            A = rng.choice([-5, -4, -3, -2, -1, 1, 2, 3, 4, 5])
            sol = rng.randint(-6, 6)
        rhs_a = rng.randint(-4, 4)
        lhs_a = rhs_a + A
        lhs_b = rng.randint(-6, 6)
        rhs_b = A * sol + lhs_b

    lbl = solve_linear_oracle(lhs_a, lhs_b, rhs_a, rhs_b)
    s_main = f"{_build_linear_side(lhs_a, lhs_b, var, n_terms, rng, use_dist)}={_build_linear_side(rhs_a, rhs_b, var, n_terms, rng, use_dist)}"

    # Semantically equivalent positive equation (shifted by +k*v + m on both sides, or re-distributed!)
    shift_a = rng.randint(-3, 3)
    shift_b = rng.randint(-4, 4)
    s_pos = f"{_build_linear_side(lhs_a + shift_a, lhs_b + shift_b, var, n_terms, rng, True)}={_build_linear_side(rhs_a + shift_a, rhs_b + shift_b, var, n_terms, rng, False)}"

    # Hard near-miss negative (perturb rhs_b by +A or +1 so solution changes by 1 or flips NO_SOL <-> INF!)
    if lbl == 34:
        nb = rhs_b + 1
    elif lbl == 33:
        nb = lhs_b  # flips to infinite!
    else:
        A_cur = lhs_a - rhs_a
        nb = rhs_b + A_cur if (lbl - 16) < 15 else rhs_b - A_cur
    s_neg = f"{_build_linear_side(lhs_a, lhs_b, var, n_terms, rng, use_dist)}={_build_linear_side(rhs_a, nb, var, n_terms, rng, use_dist)}"
    return s_main, s_pos, s_neg, lbl


def _build_quad_expr(c2: int, c1: int, c0: int, var: str, n_terms: int, rng: random.Random, use_dist: bool) -> str:
    """Build expression whose canonical polynomial is c2*v^2 + c1*v + c0."""
    parts: List[str] = []
    r2, r1, r0 = c2, c1, c0
    if use_dist:
        k = rng.choice([-3, -2, 2, 3])
        m = rng.randint(-4, 4)
        s_m = f"+{m}" if m >= 0 else str(m)
        parts.append(f"{k}*({var}{s_m})")
        r1 -= k
        r0 -= k * m
    for _ in range(max(0, n_terms - 2)):
        deg = rng.choice([0, 1, 2])
        d = rng.choice([-3, -2, -1, 1, 2, 3])
        if deg == 2:
            parts.append(_fmt_coeff_term(d, var, 2, False)); r2 -= d
        elif deg == 1:
            parts.append(_fmt_coeff_term(d, var, 1, False)); r1 -= d
        else:
            parts.append(_fmt_coeff_term(d, var, 0, False)); r0 -= d
    if r2 != 0:
        parts.append(_fmt_coeff_term(r2, var, 2, False))
    if r1 != 0:
        parts.append(_fmt_coeff_term(r1, var, 1, False))
    if r0 != 0 or not parts:
        parts.append(_fmt_coeff_term(r0, var, 0, False))
    rng.shuffle(parts)
    out_parts = []
    for i, p in enumerate(parts):
        if i == 0:
            out_parts.append(p[1:] if p.startswith("+") else p)
        else:
            out_parts.append(p if p[0] in "+-" else "+" + p)
    return "".join(out_parts)


def _gen_poly_equiv_item(regime: str, rng: random.Random) -> Tuple[str, str, str, int]:
    """Return (pair_str 'E1|E2', e1_str, e2_str, is_equiv_label)."""
    syms = TRAIN_SYMS if regime in ("train", "iid") else (OOD_SYMS if regime == "ood_sym" else TRAIN_SYMS)
    var = rng.choice(syms)
    n_terms = 2 if regime in ("train", "iid", "ood_sym", "ood_coeff") else rng.randint(4, 5)
    c_range = (-5, 5) if regime != "ood_coeff" else (-11, 11)
    c2 = rng.randint(max(-4, c_range[0]), min(4, c_range[1]))
    c1 = rng.randint(*c_range)
    c0 = rng.randint(*c_range)
    if regime == "ood_coeff" and abs(c1) < 6 and abs(c0) < 6:
        c1 = rng.choice([-9, -7, 7, 9])

    e1 = _build_quad_expr(c2, c1, c0, var, n_terms, rng, use_dist=True)
    is_equiv = rng.randint(0, 1)
    if is_equiv == 1:
        e2 = _build_quad_expr(c2, c1, c0, var, n_terms, rng, use_dist=(regime == "ood_tree"))
    else:
        # Hard near-miss negative: perturb exactly ONE coefficient by ±1 or ±2 (classic distributive bug!)
        which = rng.choice([0, 1, 2])
        delta = rng.choice([-2, -1, 1, 2])
        nc2 = c2 + (delta if which == 2 else 0)
        nc1 = c1 + (delta if which == 1 else 0)
        nc0 = c0 + (delta if which == 0 else 0)
        e2 = _build_quad_expr(nc2, nc1, nc0, var, n_terms, rng, use_dist=(regime == "ood_tree"))
    return f"{e1}|{e2}", e1, e2, is_equiv


def sample_v5d_batch(task: str, regime: str, batch_size: int, seed: int) -> Dict[str, torch.Tensor]:
    rng = random.Random(seed)
    mains, poses, negs, labels = [], [], [], []
    for _ in range(batch_size):
        if task == "linear_eq":
            sm, sp, sn, lb = _gen_linear_eq_pair(regime, rng)
        else:
            sm, sp, sn, lb = _gen_poly_equiv_item(regime, rng)
        mains.append(encode_math_str(sm))
        poses.append(encode_math_str(sp))
        negs.append(encode_math_str(sn))
        labels.append(lb)

    def _pad(seqs: List[List[int]]) -> Tuple[torch.Tensor, torch.Tensor]:
        ml = max(len(s) for s in seqs)
        t = torch.zeros(batch_size, ml, dtype=torch.long)
        ln = torch.zeros(batch_size, dtype=torch.long)
        for i, s in enumerate(seqs):
            t[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            ln[i] = max(0, len(s) - 1)
        return t, ln

    x_m, l_m = _pad(mains)
    x_p, l_p = _pad(poses)
    x_n, l_n = _pad(negs)
    return {
        "x_main": x_m, "l_main": l_m,
        "x_pos": x_p, "l_pos": l_p,
        "x_neg": x_n, "l_neg": l_n,
        "targets": torch.tensor(labels, dtype=torch.long),
    }


# ---------------------------------------------------------------------------
# Models: CinarAlgebraicProtoModel (Fixed-State GRU/Gated-Linear + Semantic ProtoCE) vs Transformer
# ---------------------------------------------------------------------------

class CinarAlgebraicProtoModel(nn.Module):
    """Fixed-state recurrent algebraic encoder + unit-sphere Semantic ProtoCE head (XPU-native!)."""

    def __init__(self, num_classes: int, d: int = 96, use_proto: bool = True):
        super().__init__()
        self.d = d
        self.use_proto = use_proto
        self.emb = nn.Embedding(VOCAB_SIZE, d, padding_idx=0)
        # 2-layer bidirectional-free strictly causal fixed-state recurrent encoder (O(1) state = 2*d floats!)
        self.gru = nn.GRU(d, d, num_layers=2, batch_first=True)
        self.proto_proj = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.cls_head = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, num_classes))

    def state_bytes(self) -> int:
        return 2 * self.d * 4

    def encode_sphere(self, x: torch.Tensor, lens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h_all, _ = self.gru(self.emb(x))
        B = x.shape[0]
        h = h_all.gather(1, lens.view(B, 1, 1).expand(B, 1, h_all.shape[-1])).squeeze(1)  # (B, d)
        z = F.normalize(self.proto_proj(h), dim=-1, eps=1e-6)
        return h, z

    def forward(self, batch: Dict[str, torch.Tensor], task: str = "linear_eq") -> Dict[str, torch.Tensor]:
        h_m, z_m = self.encode_sphere(batch["x_main"], batch["l_main"])
        logits = self.cls_head(h_m)
        proto_loss = h_m.new_zeros(())
        if self.use_proto and self.training:
            if task == "linear_eq":
                _, z_p = self.encode_sphere(batch["x_pos"], batch["l_pos"])
                _, z_n = self.encode_sphere(batch["x_neg"], batch["l_neg"])
                # Pull equivalent equations together, push hard near-miss negative apart (margin cosine loss!)
                cos_pos = (z_m * z_p).sum(dim=-1)
                cos_neg = (z_m * z_n).sum(dim=-1)
                proto_loss = (1.0 - cos_pos).mean() + F.relu(cos_neg - 0.15).mean()
            else:
                # For poly_equiv: x_pos = E1, x_neg = E2, target = 1 if equiv else 0!
                _, z1 = self.encode_sphere(batch["x_pos"], batch["l_pos"])
                _, z2 = self.encode_sphere(batch["x_neg"], batch["l_neg"])
                cos12 = (z1 * z2).sum(dim=-1)
                y = batch["targets"].float()
                proto_loss = (y * (1.0 - cos12) + (1.0 - y) * F.relu(cos12 - 0.15)).mean()
        return {"logits": logits, "proto_loss": proto_loss}


class MathTransformerControl(nn.Module):
    """Equal-parameter XPU-native causal Transformer baseline."""

    def __init__(self, num_classes: int, d: int = 80, layers: int = 2, max_len: int = 128):
        super().__init__()
        self.d = d
        self.layers = layers
        self.emb = nn.Embedding(VOCAB_SIZE, d, padding_idx=0)
        self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList([XpuAttnBlock(d, n_heads=4) for _ in range(layers)])
        self.head = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, num_classes))

    def state_bytes(self, seq_len: int = 64) -> int:
        return self.layers * 2 * seq_len * self.d * 4

    def forward(self, batch: Dict[str, torch.Tensor], task: str = "linear_eq") -> Dict[str, torch.Tensor]:
        x, lens = batch["x_main"], batch["l_main"]
        B, T = x.shape
        pos = torch.arange(T, device=x.device).clamp_max(self.pos.num_embeddings - 1)
        h = self.emb(x) + self.pos(pos).unsqueeze(0)
        for blk in self.blocks:
            h = blk(h, causal=True)
        h_last = h.gather(1, lens.view(B, 1, 1).expand(B, 1, h.shape[-1])).squeeze(1)
        return {"logits": self.head(h_last), "proto_loss": h.new_zeros(())}


V5D_REGIMES = [
    ("iid", 512, 940_000),
    ("ood_sym", 512, 950_000),
    ("ood_coeff", 512, 960_000),
    ("ood_tree", 512, 970_000),
]


def run_v5d(args: argparse.Namespace) -> Dict:
    dev = torch.device("xpu" if args.device == "xpu" and torch.xpu.is_available() else "cpu")
    torch.manual_seed(args.seed)
    n_cls = 35 if args.task == "linear_eq" else 2

    if args.model == "cinar_semantic_proto":
        model: nn.Module = CinarAlgebraicProtoModel(n_cls, d=96, use_proto=True).to(dev)
    elif args.model == "cinar_ce_only":
        model = CinarAlgebraicProtoModel(n_cls, d=96, use_proto=False).to(dev)
    elif args.model == "transformer_math":
        model = MathTransformerControl(n_cls, d=80, layers=2).to(dev)
    else:
        raise ValueError(args.model)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== V5-D MATH PILOT | task={args.task} model={args.model} seed={args.seed} dev={dev} params={n_params:,} state={model.state_bytes()}B ===", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)
    t0 = time.time()

    @torch.no_grad()
    def evaluate(n_scale: float = 1.0) -> Dict[str, float]:
        model.eval()
        scores = {}
        for reg, nb, s0 in V5D_REGIMES:
            nt = max(64, int(round(nb * n_scale)))
            ok = 0
            done = 0
            while done < nt:
                cur = min(128, nt - done)
                b = {k: v.to(dev) for k, v in sample_v5d_batch(args.task, reg, cur, s0 + done).items()}
                lg = model(b, task=args.task)["logits"]
                ok += int((lg.argmax(-1) == b["targets"]).sum().item())
                done += cur
            scores[reg] = round(100.0 * ok / nt, 2)
        model.train()
        return scores

    for st in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        b = {k: v.to(dev) for k, v in sample_v5d_batch(args.task, "train", args.batch_size, 80_000_000 + args.seed * 100_000 + st).items()}
        out = model(b, task=args.task)
        ce = F.cross_entropy(out["logits"], b["targets"])
        loss = ce + args.proto_w * out["proto_loss"]
        if torch.isfinite(loss):
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if st % args.log_every == 0 or st == args.steps:
            sc = evaluate(0.25 if st < args.steps else 1.0)
            sn = round(time.time() - t0, 1)
            print(
                f"  st={st:4d}/{args.steps} ({sn:5.1f}s) ce={ce.item():.3f} pr={out['proto_loss'].item():.3f} | "
                f"IID={sc['iid']:5.1f} SYM={sc['ood_sym']:5.1f} COEFF={sc['ood_coeff']:5.1f} TREE={sc['ood_tree']:5.1f}",
                flush=True,
            )

    res = {
        "task": args.task, "model": args.model, "seed": args.seed, "device": str(dev),
        "params": n_params, "state_bytes": model.state_bytes(), "steps": args.steps,
        "elapsed_s": round(time.time() - t0, 1), "final_scores": sc,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    out_p = os.path.join(args.out_dir, f"v5d_{args.task}_{args.model}_s{args.seed}.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f">>> SAVED {out_p}", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["linear_eq", "poly_equiv"])
    ap.add_argument("--model", required=True, choices=["cinar_semantic_proto", "cinar_ce_only", "transformer_math"])
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--proto_w", type=float, default=0.5)
    ap.add_argument("--log_every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--out_dir", default="results/v5/v5d_math")
    run_v5d(ap.parse_args())
