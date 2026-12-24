"""Step 3 & 4: Small ÇINAR v4-LM Prototype Integration & Controlled Ablation Harness.

Validates EVERY new v4 neural layer inside a real Turkish Language Model (ekintok V=64,064,
clean Turkish Wikipedia/corpus LM BPB + 6-domain Natural-Language Reasoning IID & OOD!) BEFORE
scaling to 150M ÇINAR:

  Controlled Equal-Budget Ablations (same tokenizer, same token budget, same optimizer schedule):
    1. `transformer`       : Equal-budget causal Transformer LM baseline
    2. `cinar_v32`         : V3.2 baseline (Anchored HP-SO(6) + Hippocampus + SWAX, NO v4 modules)
    3. `cinar_v4_monslot`  : V3.2 + P1 MonoidSlotCore (S_m + parallel NeuralSlotRouter)
    4. `cinar_v4_full`     : V3.2 + P1 MonoidSlotCore + P3 NeuralSoftStack + P5 LatentRecurrentRefiner

Measures & Reports:
  - Clean Turkish validation BPB (`temiz_tr_val.u16`) — verifies LM quality does NOT regress!
  - 6-Domain Natural-Language Reasoning Exact Match (BOTH IID and OOD!):
      `nl_perm` (V3.2 preservation), `nl_vars`, `nl_arith`, `nl_bool`, `nl_geom`, `nl_graph`
  - Test-time latent thinking curve (`k_think = 0 vs 2 vs 4`) on `cinar_v4_full`!
  - Strict separate memory telemetry: `fixed_core_bytes`, `dynamic_stack_bytes`, `attention_kv_bytes`,
    `peak_vram_mb`, `tok_per_s`, `latency_ms`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
CIKTI_DIR = r"E:\cinar_cikti"
VERI_DIR = r"E:\cinar_veri"
TOK_YOL = r"E:\code\turkce_llm\tok\t4\a8b.ekt"
sys.path[:0] = [REPO_DIR, r"E:\code\turkce_llm\tok"]

from ekintok import Tokenizer  # noqa: E402
from cinar_sohbet import CEVAP_TOK, PAD_TOK, SON_TOK, SORU_TOK, V_SOHBET, val_bpb_olc  # noqa: E402
from katmanlar import Muon  # noqa: E402
from research.v4.v4_lm.modules import CinarV4LM  # noqa: E402
from research.v4.v4_lm.nl_tasks import sample_nl_example  # noqa: E402

NL_DOMAINS = ["nl_perm", "nl_vars", "nl_arith", "nl_bool", "nl_geom", "nl_graph"]


def encode_qa_pair(tok: Tokenizer, prompt: str, answer: str, max_len: int) -> Tuple[List[int], int]:
    """Encode [SORU] prompt [CEVAP] answer [SON] -> (token_ids, cevap_pos)."""
    q_ids = [SORU_TOK] + list(tok.kodla(prompt.strip())) + [CEVAP_TOK]
    a_ids = list(tok.kodla(answer.strip())) + [SON_TOK]
    cevap_pos = len(q_ids) - 1
    seq = q_ids + a_ids
    if len(seq) > max_len + 1:
        seq = seq[:max_len + 1]
    return seq, cevap_pos


def sample_mixed_batch(
    tok: Tokenizer,
    tr_arr: np.memmap,
    B: int,
    T: int,
    rng: random.Random,
    tr_ratio: float = 0.25,
    domains: List[str] = NL_DOMAINS,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build mixed LM (clean Turkish prose) + NL reasoning QA batch (answer-masked loss on QA, full LM loss on prose!)."""
    X = np.full((B, T), PAD_TOK, dtype=np.int64)
    Y = np.full((B, T), -100, dtype=np.int64)
    n_tr = max(1, int(round(B * tr_ratio)))
    tr_hi = len(tr_arr) - T - 2

    for b in range(n_tr):
        s = rng.randrange(0, tr_hi)
        seg = tr_arr[s:s + T + 1].astype(np.int64)
        X[b] = seg[:-1]
        Y[b] = seg[1:]

    for b in range(n_tr, B):
        dom = domains[(b - n_tr) % len(domains)]
        ex = sample_nl_example(rng, dom, ood=False)
        seq, cb = encode_qa_pair(tok, ex.prompt, ex.answer, max_len=T)
        L = len(seq) - 1
        if L <= 1:
            continue
        X[b, :L] = seq[:L]
        # Full causal supervision on QA (prompt weight 0.15 implicit via mixing, answer strictly trained!)
        # Mask prompt tokens as -100 so 100% of reasoning gradient concentrates on computing the exact answer!
        if cb < L:
            Y[b, cb:L] = seq[cb + 1:L + 1]
    return torch.from_numpy(X), torch.from_numpy(Y)


@torch.no_grad()
def greedy_answer(model: nn.Module, tok: Tokenizer, prompt: str, dev: torch.device, max_new: int = 12, k_think: int | None = None) -> str:
    ids = [SORU_TOK] + list(tok.kodla(prompt.strip())) + [CEVAP_TOK]
    x = torch.tensor([ids], dtype=torch.long, device=dev)
    gen = []
    bf16 = (dev.type == "xpu")
    vocab_lim = getattr(tok, "boy", 64000)
    for _ in range(max_new):
        with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
            lg = model(x, k_think=k_think) if isinstance(model, CinarV4LM) else model(x)
        nxt = int(lg[0, -1].float().argmax().item())
        if nxt in (SON_TOK, SORU_TOK, PAD_TOK):
            break
        if nxt < vocab_lim:
            gen.append(nxt)
        x = torch.cat([x, torch.tensor([[nxt]], dtype=torch.long, device=dev)], dim=1)
    return tok.coz(gen).strip()


@torch.no_grad()
def evaluate_nl_suite(
    model: nn.Module,
    tok: Tokenizer,
    dev: torch.device,
    domains: List[str] = NL_DOMAINS,
    n_per_dom: int = 40,
    ood: bool = False,
    k_think: int | None = None,
) -> Dict[str, float]:
    model.eval()
    rng = random.Random(770000 + (999 if ood else 0))
    res = {}
    t0 = time.time()
    total_q = 0
    for dom in domains:
        ok = 0
        for _ in range(n_per_dom):
            ex = sample_nl_example(rng, dom, ood=ood)
            pred = greedy_answer(model, tok, ex.prompt, dev, max_new=10, k_think=k_think)
            # Clean exact match on first whitespace token / stripped string
            p_clean = pred.split()[0].strip(".,;:") if pred.split() else ""
            if pred == ex.answer or p_clean == ex.answer:
                ok += 1
            total_q += 1
        res[dom] = round(100.0 * ok / n_per_dom, 2)
    res["avg"] = round(sum(res[d] for d in domains) / len(domains), 2)
    res["latency_ms_per_q"] = round(1000.0 * (time.time() - t0) / max(1, total_q), 2)
    model.train()
    return res


def build_optimizer(M: nn.Module, lr_adam: float = 1.5e-3, lr_muon: float = 0.012, wd: float = 0.01):
    muon_p = [
        p for nm, p in M.named_parameters()
        if p.ndim == 2 and "gom" not in nm and ".lie." not in nm and "durum_ek" not in nm
        and "monoid_slot" not in nm and "soft_stack" not in nm
    ]
    muon_ids = {id(p) for p in muon_p}
    adam_p = [p for p in M.parameters() if id(p) not in muon_ids]
    o1 = Muon(muon_p, lr=lr_muon)
    o2 = torch.optim.AdamW(adam_p, lr=lr_adam, betas=(0.9, 0.95), weight_decay=wd)
    o1.param_groups[0]["lr0"] = lr_muon
    o2.param_groups[0]["lr0"] = lr_adam
    return [o1, o2]


def run_small_lm(args: argparse.Namespace) -> Dict:
    dev = torch.device("xpu" if args.device == "xpu" and torch.xpu.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = random.Random(400_000 + args.seed * 1009)
    tok = Tokenizer(TOK_YOL)

    eg_arr = np.memmap(os.path.join(VERI_DIR, "temiz_tr_egitim.u16"), dtype=np.uint16, mode="r")
    val_arr = np.memmap(os.path.join(VERI_DIR, "temiz_tr_val.u16"), dtype=np.uint16, mode="r")
    with np.load(r"E:\code\dusun\veri\dusun_veri.npz") as z:
        pb = z["bayt"].astype(np.int64)

    variant = args.variant
    if variant == "transformer":
        M = CinarV4LM(V=V_SOHBET, d=args.d, n=args.n, h=args.h, T_max=256, backbone="transformer").to(dev)
    elif variant == "cinar_v32":
        M = CinarV4LM(
            V=V_SOHBET, d=args.d, n=args.n, h=args.h, hg=8, T_max=256, w_pencere=64, hp_katmanlar=[2], hp_m=6,
            backbone="cinar_v4", use_monoid=False, use_slot=False, use_stack=False, use_think=False,
        ).to(dev)
    elif variant == "cinar_v4_monslot":
        M = CinarV4LM(
            V=V_SOHBET, d=args.d, n=args.n, h=args.h, hg=8, T_max=256, w_pencere=64, hp_katmanlar=[2], hp_m=6,
            backbone="cinar_v4", use_monoid=True, use_slot=True, use_stack=False, use_think=False,
            v4_gate_bias=-1.0,
        ).to(dev)
    elif variant == "cinar_v4_full":
        M = CinarV4LM(
            V=V_SOHBET, d=args.d, n=args.n, h=args.h, hg=8, T_max=256, w_pencere=64, hp_katmanlar=[2], hp_m=6,
            backbone="cinar_v4", use_monoid=True, use_slot=True, use_stack=True, use_think=True,
            stack_cap=12, k_think=2, v4_gate_bias=-1.0,
        ).to(dev)
    else:
        raise ValueError(variant)

    prof = M.memory_profile(256)
    print(
        f"\n=== SMALL V4-LM | variant={variant} d={args.d} n={args.n} seed={args.seed} dev={dev} ===\n"
        f"  params={prof['params_total']/1e6:.2f}M (v4_added={prof['params_v4_added']:,}) | "
        f"fixed={prof['fixed_core_bytes']:,}B | dyn_stack={prof['dynamic_stack_bytes']:,}B | "
        f"attn_kv={prof['attention_kv_bytes_at_L']:,}B",
        flush=True,
    )

    opts = build_optimizer(M, lr_adam=args.lr, lr_muon=args.lr_muon, wd=0.01)
    bf16 = (dev.type == "xpu")
    if bf16:
        torch.xpu.reset_peak_memory_stats()

    t0 = time.time()
    tokens_seen = 0
    history = []

    for st in range(1, args.steps + 1):
        lr_s = min(1.0, st / 100.0) * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * st / args.steps)))
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["lr0"] * lr_s
            o.zero_grad(set_to_none=True)

        X, Y = sample_mixed_batch(tok, eg_arr, args.batch_size, args.T, rng, tr_ratio=0.25)
        X, Y = X.to(dev), Y.to(dev)
        tokens_seen += int(X.numel())

        n_tr = max(1, int(round(args.batch_size * 0.25)))
        with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
            lg = M(X)
            ce_lm = F.cross_entropy(lg[:n_tr].float().flatten(0, 1), Y[:n_tr].flatten(), ignore_index=-100)
            ce_qa = F.cross_entropy(lg[n_tr:].float().flatten(0, 1), Y[n_tr:].flatten(), ignore_index=-100)
            ce = 0.35 * ce_lm + 0.65 * ce_qa
            aux_ent = M.aux_entropy_loss()
            ent_w = 0.01 * min(1.0, max(0.0, (st - 250) / 350.0))
            loss = ce + ent_w * aux_ent

        if torch.isfinite(loss):
            loss.backward()
            gn = nn.utils.clip_grad_norm_(M.parameters(), 1.0)
            if torch.isfinite(gn):
                for o in opts:
                    o.step()

        if st % args.log_every == 0 or st == args.steps:
            vbpb = val_bpb_olc(M, val_arr, pb, dev, B=8, T=args.T, n_batch=12, bf16=bf16)
            ev_iid = evaluate_nl_suite(M, tok, dev, n_per_dom=20 if st < args.steps else args.n_eval, ood=False)
            sn = round(time.time() - t0, 1)
            tok_s = round(tokens_seen / max(1.0, sn), 0)
            print(
                f"  st={st:4d}/{args.steps} ({sn:5.1f}s | {tok_s:5.0f} tok/s) ce={ce.item():.3f} | "
                f"val_BPB={vbpb:.4f} | IID_avg={ev_iid['avg']:.1f}% "
                f"(perm={ev_iid['nl_perm']:.0f} var={ev_iid['nl_vars']:.0f} ari={ev_iid['nl_arith']:.0f} "
                f"boo={ev_iid['nl_bool']:.0f} geo={ev_iid['nl_geom']:.0f} grp={ev_iid['nl_graph']:.0f})",
                flush=True,
            )
            history.append({"step": st, "sn": sn, "val_bpb": vbpb, "iid": ev_iid})

    ev_iid_final = history[-1]["iid"]
    ev_ood_final = evaluate_nl_suite(M, tok, dev, n_per_dom=args.n_eval, ood=True)
    print(f"  FINAL OOD ({args.n_eval}/dom): {ev_ood_final}", flush=True)

    # Test-time latent thinking ablation on cinar_v4_full (k_think = 0 vs 2 vs 4!)
    think_curve = {}
    if variant == "cinar_v4_full":
        for kt in (0, 1, 2, 4):
            think_curve[str(kt)] = evaluate_nl_suite(M, tok, dev, n_per_dom=25, ood=True, k_think=kt)["avg"]
        print(f"  LATENT THINKING CURVE (OOD avg by k_think): {think_curve}", flush=True)

    peak_vram_mb = round(torch.xpu.max_memory_allocated() / (1024 ** 2), 1) if bf16 else 0.0
    elapsed = round(time.time() - t0, 1)
    out = {
        "variant": variant,
        "seed": args.seed,
        "device": str(dev),
        "steps": args.steps,
        "tokens_seen": tokens_seen,
        "elapsed_s": elapsed,
        "tok_per_s": round(tokens_seen / max(1.0, elapsed), 1),
        "peak_vram_mb": peak_vram_mb,
        "memory_profile_256": prof,
        "val_bpb_final": history[-1]["val_bpb"],
        "eval_iid": ev_iid_final,
        "eval_ood": ev_ood_final,
        "think_curve_ood": think_curve,
        "history": history,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    out_p = os.path.join(args.out_dir, f"small_lm_{variant}_s{args.seed}.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    if args.ckpt_dir:
        os.makedirs(args.ckpt_dir, exist_ok=True)
        torch.save({"variant": variant, "model": {k: v.cpu() for k, v in M.state_dict().items()}, "args": vars(args)},
                   os.path.join(args.ckpt_dir, f"small_lm_{variant}_s{args.seed}.pt"))
    print(f">>> SAVED {out_p} (VRAM={peak_vram_mb} MB)", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="cinar_v4_full", choices=["transformer", "cinar_v32", "cinar_v4_monslot", "cinar_v4_full"])
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--h", type=int, default=4)
    ap.add_argument("--T", type=int, default=192)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--lr_muon", type=float, default=0.012)
    ap.add_argument("--n_eval", type=int, default=40)
    ap.add_argument("--log_every", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--out_dir", default="results/v4/v4_lm_small")
    ap.add_argument("--ckpt_dir", default=r"E:\cinar_cikti\v4_lm_small")
    run_small_lm(ap.parse_args())
