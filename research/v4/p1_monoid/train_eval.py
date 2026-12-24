"""Training & Comprehensive Evaluation CLI for ÇINAR v4 · P1 (Transformation Monoid T_n)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from katmanlar import Muon  # noqa: E402
from research.v4.p1_monoid.models import P1MonoidModel, active_per_head_proto_ce, hamming_isometry_loss  # noqa: E402
from research.v4.p1_monoid.tasks import SPLIT_SEED_OFFSETS, TnGenerator  # noqa: E402


def get_git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_DIR, text=True).strip()
    except Exception:
        return "unknown"


@torch.no_grad()
def evaluate_p1(
    model: P1MonoidModel,
    gen: TnGenerator,
    lengths: List[int],
    regimes: List[str],
    n_eval: int,
    device: torch.device,
    include_init: bool = False,
    split: str = "ood",
) -> Dict[str, dict]:
    """Comprehensive evaluation across lengths, regimes, rank strata, and multi-path consistency."""
    model.eval()
    base_seed = SPLIT_SEED_OFFSETS[split]
    out: Dict[str, dict] = {}
    n_dom = gen.n

    for reg in regimes:
        reg_res: Dict[str, dict] = {}
        for L in lengths:
            if device.type == "xpu" and L >= 256:
                torch.xpu.empty_cache()
            # Keep random_init separate from identity-init
            use_init = include_init or (reg == "random_init")
            seed = base_seed + n_dom * 100_000 + (abs(hash(reg)) % 997) * 1000 + L
            batch = gen.sample_batch(batch_size=n_eval, L=L, seed=seed, regime=reg, include_init=use_init)
            B = batch.tokens.shape[0]
            chunk = 32 if L <= 128 else (16 if L <= 256 else (8 if L <= 512 else 4))

            preds_all = []
            t_start = time.perf_counter()
            for xb in batch.tokens.split(chunk):
                lg, _ = model(xb.to(device))
                preds_all.append(lg.argmax(-1).cpu())
            elapsed = max(1e-6, time.perf_counter() - t_start)

            preds = torch.cat(preds_all, dim=0)  # (B, n_dom)
            tgts = batch.targets                 # (B, n_dom)
            exact_mask = (preds == tgts).all(dim=-1)
            pos_acc = float((preds == tgts).float().mean().item()) * 100.0
            exact_acc = float(exact_mask.float().mean().item()) * 100.0

            # Per-rank breakdown (crucial anti-collapse metric!)
            by_rank = {}
            for r in range(1, n_dom + 1):
                rm = batch.ranks == r
                if int(rm.sum()) > 0:
                    by_rank[str(r)] = {
                        "n": int(rm.sum()),
                        "exact": round(float(exact_mask[rm].float().mean().item()) * 100.0, 2),
                    }

            entry = {
                "n": int(B),
                "exact": round(exact_acc, 2),
                "pos_acc": round(pos_acc, 2),
                "tok_per_s": round((B * batch.tokens.shape[1]) / elapsed, 1),
                "by_rank": by_rank,
            }
            if reg == "multi_path_equiv" and B >= 2:
                # Consistency: fraction of equivalent pairs where model produces IDENTICAL prediction!
                p1, p2 = preds[0 : B - 1 : 2], preds[1:B:2]
                cons = float((p1 == p2).all(dim=-1).float().mean().item()) * 100.0
                entry["pair_consistency"] = round(cons, 2)
            reg_res[str(L)] = entry
        out[reg] = reg_res

    model.train()
    return out


def train_p1(args: argparse.Namespace) -> dict:
    dev = torch.device(args.device)
    if dev.type == "xpu":
        torch.xpu.set_per_process_memory_fraction(0.60)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    gen = TnGenerator(args.n)
    m_dim = args.m if args.m > 0 else (args.n + 1)
    model = P1MonoidModel(
        arch=args.arch,
        vocab_size=gen.vocab_size,
        n_domain=args.n,
        d=args.d,
        n_layers=args.layers,
        h=args.heads,
        m=m_dim,
        hg=args.hg,
        T_max=max(args.eval_max_len + 64, 1088),
        swa_w=args.swa_w,
    ).to(dev)

    # Fair optimizer setup: Muon on 2D non-embedding non-recurrent-core weights + AdamW on rest
    # (for GRU, pure AdamW since PyTorch GRU weight tensors are stacked 3*H matrices)
    if args.arch == "gru":
        opts = [torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.01)]
        opts[0].param_groups[0]["lr0"] = args.lr
    else:
        muon_p = [
            p for nm, p in model.named_parameters()
            if p.ndim == 2 and "emb" not in nm and ".core." not in nm and "head" not in nm
        ]
        muon_ids = {id(p) for p in muon_p}
        adam_p = [p for p in model.parameters() if id(p) not in muon_ids]
        opts = []
        if muon_p:
            o_m = Muon(muon_p, 0.015)
            o_m.param_groups[0]["lr0"] = 0.015
            opts.append(o_m)
        o_a = torch.optim.AdamW(adam_p, lr=args.lr, betas=(0.9, 0.98), weight_decay=0.0)
        o_a.param_groups[0]["lr0"] = args.lr
        opts.append(o_a)

    n_params = model.count_params()
    state_f = model.recurrent_state_floats(seq_len=256)
    print(
        f"\n=== P1 T_{args.n} ({args.n**args.n} states) | arch={args.arch} m={m_dim} hg={args.hg} "
        f"proto_w={args.proto_w} init={args.include_init} seed={args.seed} | "
        f"params={n_params:,} state256={state_f}f ({state_f*4}B) ===",
        flush=True,
    )

    t0 = time.time()
    tokens_seen = 0
    history = []
    train_base = SPLIT_SEED_OFFSETS["train"] + args.seed * 50_000 + args.n * 1000
    eval_lengths = [int(x) for x in args.eval_lengths.split(",")]
    regimes = args.eval_regimes.split(",")

    for step in range(1, args.steps + 1):
        # Warmup + cosine decay
        if step <= 150:
            mult = step / 150.0
        else:
            prog = (step - 150) / max(1, args.steps - 150)
            mult = 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for o in opts:
            for pg in o.param_groups:
                pg["lr"] = pg["lr0"] * mult

        # Short curriculum for first 25% of steps (L=2..6) so all defining monoid relations have dense collisions,
        # then for large monoids (n>=6) keep 40% short collision batches mixed with full 1..max_train_len!
        if step <= int(args.steps * 0.25):
            L = 2 + (step - 1) % min(5, max(1, args.max_train_len - 1))
        elif args.n >= 6 and (step % 5 in (0, 1)):
            L = 2 + (step - 1) % 5
        else:
            L = 1 + (step - 1) % args.max_train_len

        use_init = args.include_init and (step % 2 == 0)
        batch = gen.sample_batch(
            batch_size=args.batch_size,
            L=L,
            seed=train_base + step,
            regime=("random_init" if use_init else "rank_stratified"),
            include_init=use_init,
            ensure_pairs=((args.proto_w > 0.0 or args.eq_w > 0.0) and L >= 2),
        )
        xb = batch.tokens.to(dev)
        yb = batch.targets.to(dev)
        kb = batch.keys.to(dev)
        tokens_seen += int(xb.numel())

        logits, state_last = model(xb)
        ce = F.cross_entropy(logits.reshape(-1, args.n), yb.reshape(-1))
        pce = ce.new_zeros(())
        win = ce.new_zeros(())
        if (args.proto_w > 0.0 or args.eq_w > 0.0) and state_last is not None and L >= 2:
            # For cinar_dual under eq_w (monoid equivalence pull), apply to the monoid half-heads cleanly
            if args.arch == "cinar_dual" and args.eq_w > 0.0 and args.proto_w == 0.0:
                B_s = state_last.shape[0]
                s_mon = state_last.view(B_s, args.hg, m_dim * m_dim)[:, args.hg // 2 :, :].reshape(B_s, -1)
                pce, win = active_per_head_proto_ce(s_mon, kb, args.hg // 2, m_dim, tau=args.tau)
            else:
                pce, win = active_per_head_proto_ce(state_last, kb, args.hg, m_dim, tau=args.tau)
        iso_loss = ce.new_zeros(())
        if args.iso_w > 0.0 and state_last is not None and L >= 2:
            if args.arch == "cinar_dual":
                B_s = state_last.shape[0]
                s_mon = state_last.view(B_s, args.hg, m_dim * m_dim)[:, args.hg // 2 :, :].reshape(B_s, -1)
                iso_loss = hamming_isometry_loss(s_mon, yb, args.hg // 2, m_dim)
            else:
                iso_loss = hamming_isometry_loss(state_last, yb, args.hg, m_dim)
        ent_loss = ce.new_zeros(())
        if args.ent_w > 0.0:
            ents = [
                getattr(b.core, "_last_col_entropy", None)
                for b in model.blocks
                if hasattr(b, "core") and getattr(b.core, "_last_col_entropy", None) is not None
            ]
            if ents:
                ramp = min(1.0, max(0.0, (step - 250) / 400.0))
                ent_loss = ramp * (sum(ents) / len(ents))
        # Self-gated equivalence pull: full strength while CE >= 0.05, automatically turns off as CE -> 0 (zero collapse!)
        if args.eq_anneal:
            eq_cur = args.eq_w * min(1.0, float(ce.detach().item()) / 0.05)
        else:
            eq_cur = args.eq_w
        loss = ce + args.proto_w * pce + eq_cur * win + args.iso_w * iso_loss + args.ent_w * ent_loss

        if not torch.isfinite(loss):
            for o in opts:
                o.zero_grad(set_to_none=True)
            continue
        loss.backward()
        gn = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gn):
            for o in opts:
                o.zero_grad(set_to_none=True)
            continue
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)

        if step % args.log_every == 0 or step == args.steps:
            val_lens = [args.max_train_len, 64, 256] if step < args.steps else eval_lengths
            val_regs = ["rank_stratified", "pure_perm"] if step < args.steps else regimes
            n_ev = min(128, args.n_eval) if step < args.steps else args.n_eval
            res = evaluate_p1(
                model, gen, val_lens, val_regs, n_eval=n_ev, device=dev,
                include_init=args.include_init, split=("val" if step < args.steps else "ood"),
            )
            rs_str = {L_k: f"{v['exact']}%" for L_k, v in res["rank_stratified"].items()}
            pp_str = {L_k: f"{v['exact']}%" for L_k, v in res["pure_perm"].items()}
            print(
                f"  [{args.arch:12s} s={args.seed} st={step:4d}] CE={ce.item():.4f} pce={pce.item():.3f} "
                f"| rank_strat={rs_str} | pure_perm={pp_str} | {time.time()-t0:.1f}s",
                flush=True,
            )
            history.append({
                "step": step, "ce": round(ce.item(), 5), "pce": round(pce.item(), 5),
                "win": round(win.item(), 6), "elapsed_s": round(time.time() - t0, 1),
                "eval": res,
            })

    peak_vram_mb = 0.0
    if dev.type == "xpu":
        try:
            peak_vram_mb = round(torch.xpu.max_memory_allocated() / (1024 ** 2), 2)
        except Exception:
            pass

    os.makedirs(args.out_dir, exist_ok=True)
    suf = f"_{args.tag_suffix}" if args.tag_suffix else ""
    tag = f"p1_t{args.n}_{args.arch}_pw{str(args.proto_w).replace('.','')}_s{args.seed}{suf}"
    pt_path = os.path.join(args.ckpt_dir, f"{tag}.pt")
    os.makedirs(args.ckpt_dir, exist_ok=True)
    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "args": vars(args)}, pt_path)

    h = hashlib.sha256()
    with open(pt_path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)

    report = {
        "tag": tag,
        "git_sha": get_git_sha(),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": str(dev),
        "n_domain": args.n,
        "monoid_size": args.n ** args.n,
        "arch": args.arch,
        "m": m_dim,
        "hg": args.hg,
        "d": args.d,
        "layers": args.layers,
        "params": n_params,
        "state_floats_at_256": state_f,
        "state_bytes_fp32_at_256": state_f * 4,
        "peak_vram_mb": peak_vram_mb,
        "tokens_seen": tokens_seen,
        "train_steps": args.steps,
        "max_train_len": args.max_train_len,
        "proto_w": args.proto_w,
        "seed": args.seed,
        "elapsed_s": round(time.time() - t0, 1),
        "ckpt_path": pt_path,
        "ckpt_sha256": h.hexdigest(),
        "final_eval": history[-1]["eval"],
        "history": history,
    }
    json_path = os.path.join(args.out_dir, f"{tag}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f">>> SAVED {json_path} ({report['elapsed_s']}s, peak_vram={peak_vram_mb}MB)", flush=True)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4, help="Domain size n for T_n (3->27, 4->256, 5->3125, 6->46656)")
    ap.add_argument("--arch", default="cinar_monoid",
                    choices=["cinar_ortho", "cinar_sc", "cinar_monoid", "cinar_dual", "transformer", "gru", "deltaproduct"])
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--m", type=int, default=0, help="Matrix state dim (0 -> n+1)")
    ap.add_argument("--hg", type=int, default=8)
    ap.add_argument("--swa_w", type=int, default=4)
    ap.add_argument("--tag_suffix", default="")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--max_train_len", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--proto_w", type=float, default=1.0)
    ap.add_argument("--eq_w", type=float, default=0.0, help="Within-class equivalence pull (no Hamming distortion)")
    ap.add_argument("--eq_anneal", action="store_true", help="Linearly anneal eq_w to 0 at 60% of training")
    ap.add_argument("--iso_w", type=float, default=0.0, help="Metric-preserving Hamming-Isometry semigroup loss")
    ap.add_argument("--ent_w", type=float, default=0.0, help="Column-entropy sharpness toward 0/1 vertices of S_m")
    ap.add_argument("--tau", type=float, default=0.04)
    ap.add_argument("--include_init", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--log_every", type=int, default=500)
    ap.add_argument("--n_eval", type=int, default=256)
    ap.add_argument("--eval_lengths", default="16,32,64,128,256,512")
    ap.add_argument("--eval_max_len", type=int, default=512)
    ap.add_argument("--eval_regimes", default="rank_stratified,pure_perm,pure_merge,delayed_overwrite,multi_path_equiv")
    ap.add_argument("--out_dir", default=os.path.join(REPO_DIR, "results", "v4", "p1_pilot"))
    ap.add_argument("--ckpt_dir", default=r"E:\cinar_cikti\v4_p1")
    train_p1(ap.parse_args())
