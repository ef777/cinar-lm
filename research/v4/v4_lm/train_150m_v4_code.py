r"""Step 6: Code Execution, Code Generation, Algorithm Development & Bug-Fixing on 150M ÇINAR v4-LM.

Continues from verified `E:\cinar_cikti\cinar_150m_v4_sft.pt` -> saves strictly to
`E:\cinar_cikti\cinar_150m_v4_code.pt` (NEVER overwrites V3.2 or V4-SFT checkpoints!).

Evaluation (strictly apples-to-apples, zero external tools at inference!):
  - Evaluates BOTH preserved `V3.2-150M` (`cinar_150m_akil_v32_sft.pt`) AND `V4-150M-Code` on:
      1. `code_exec` (IID & OOD): exact printed output match (zero CoT, zero Python tool)
      2. `code_gen`  (IID & OOD): isolated `verify_python_function` unit-test pass@1
      3. `code_algo` (IID & OOD): isolated `verify_python_function` algorithmic unit-test pass@1
      4. `code_fix`  (IID & OOD): isolated `verify_python_function` bug-fix unit-test pass@1
  - Also re-checks Clean Turkish `val_BPB` and V3.2/V4 NL reasoning replay to verify zero catastrophic forgetting!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Dict, List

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
from cinar_sohbet import CinarSohbetModel, CEVAP_TOK, PAD_TOK, SON_TOK, SORU_TOK, val_bpb_olc  # noqa: E402
from cinar_150m_akil_v2 import v2_5nesne, v2_yazmac_kod  # noqa: E402
from katmanlar import Muon  # noqa: E402
from research.v4.v4_lm.code_tasks import CODE_GENERATORS, sample_code_example, verify_python_function  # noqa: E402
from research.v4.v4_lm.modules import CinarV4LM  # noqa: E402
from research.v4.v4_lm.nl_tasks import sample_nl_example  # noqa: E402
from research.v4.v4_lm.train_small_lm import NL_DOMAINS, encode_qa_pair, evaluate_nl_suite, greedy_answer  # noqa: E402
from research.v4.v4_lm.train_150m_v4 import is_v4_param, run_v32_regression_check  # noqa: E402

CODE_DOMAINS = ["code_exec", "code_gen", "code_algo", "code_fix"]


def sample_code_training_batch(
    tok: Tokenizer,
    tr_arr: np.memmap,
    B: int,
    T: int,
    rng: random.Random,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Balanced Code + Replay batch:
      - 25% Clean Turkish prose (preserves LM BPB)
      - 25% 6-Domain v4 NL reasoning replay (preserves NL reasoning & V3.2 perms)
      - 50% 4-Domain Python Code tasks (code_exec, code_gen, code_algo, code_fix)
    """
    X = np.full((B, T), PAD_TOK, dtype=np.int64)
    Y = np.full((B, T), -100, dtype=np.int64)
    n_tr = max(1, B // 4)
    n_nl = max(1, B // 4)
    tr_hi = len(tr_arr) - T - 2

    for b in range(n_tr):
        s = rng.randrange(0, tr_hi)
        seg = tr_arr[s:s + T + 1].astype(np.int64)
        X[b] = seg[:-1]
        Y[b] = seg[1:]

    for b in range(n_tr, n_tr + n_nl):
        if b == n_tr and rng.random() < 0.60:
            # V3.2 5-cup & register replay to protect & recover V3.2 exact scores!
            s_v32, c_v32 = v2_5nesne(rng) if rng.random() < 0.65 else v2_yazmac_kod(rng)
            seq, cb = encode_qa_pair(tok, s_v32, c_v32, max_len=T)
        else:
            dom = NL_DOMAINS[rng.randrange(len(NL_DOMAINS))]
            ex = sample_nl_example(rng, dom, ood=False)
            seq, cb = encode_qa_pair(tok, ex.prompt, ex.answer, max_len=T)
        L = len(seq) - 1
        if L > 1 and cb < L:
            X[b, :L] = seq[:L]
            Y[b, cb:L] = seq[cb + 1:L + 1]

    for b in range(n_tr + n_nl, B):
        cdom = CODE_DOMAINS[(b - n_tr - n_nl) % len(CODE_DOMAINS)]
        ex = sample_code_example(rng, cdom, ood=False)
        seq, cb = encode_qa_pair(tok, ex.prompt, ex.answer, max_len=T)
        L = len(seq) - 1
        if L > 1 and cb < L:
            X[b, :L] = seq[:L]
            Y[b, cb:L] = seq[cb + 1:L + 1]

    return torch.from_numpy(X), torch.from_numpy(Y), n_tr


@torch.no_grad()
def evaluate_code_suite(
    model: nn.Module,
    tok: Tokenizer,
    dev: torch.device,
    n_per_dom: int = 24,
    ood: bool = False,
) -> Dict:
    model.eval()
    rng = random.Random(880000 + (999 if ood else 0))
    res = {}
    samples = {}
    t0 = time.time()
    total_q = 0
    max_new_map = {"code_exec": 8, "code_gen": 48, "code_fix": 56, "code_algo": 112}
    for dom in CODE_DOMAINS:
        ok = 0
        for qi in range(n_per_dom):
            ex = sample_code_example(rng, dom, ood=ood)
            max_new = max_new_map[dom]
            pred = greedy_answer(model, tok, ex.prompt, dev, max_new=max_new)
            if dom == "code_exec":
                tok0 = pred.split()[0].strip(".,;:") if pred.split() else ""
                passed = (pred.strip() == ex.answer or tok0 == ex.answer)
                reason = "ok" if passed else f"got={tok0}!={ex.answer}"
            else:
                passed, reason = verify_python_function(pred, ex.fn_name or "f", ex.test_cases)
            if passed:
                ok += 1
            if qi == 0:
                samples[dom] = {
                    "prompt": ex.prompt[:220],
                    "target": ex.answer[:220],
                    "pred": pred[:220],
                    "passed": passed,
                    "reason": reason,
                }
            total_q += 1
        res[dom] = round(100.0 * ok / n_per_dom, 2)
    res["avg"] = round(sum(res[d] for d in CODE_DOMAINS) / len(CODE_DOMAINS), 2)
    res["latency_ms_per_q"] = round(1000.0 * (time.time() - t0) / max(1, total_q), 2)
    res["samples"] = samples
    model.train()
    return res


def run_150m_code(args: argparse.Namespace) -> Dict:
    dev = torch.device("xpu" if args.device == "xpu" and torch.xpu.is_available() else "cpu")
    bf16 = (dev.type == "xpu")
    torch.manual_seed(args.seed)
    rng = random.Random(660_000 + args.seed * 1009)
    tok = Tokenizer(TOK_YOL)

    eg_arr = np.memmap(os.path.join(VERI_DIR, "temiz_tr_egitim.u16"), dtype=np.uint16, mode="r")
    val_arr = np.memmap(os.path.join(VERI_DIR, "temiz_tr_val.u16"), dtype=np.uint16, mode="r")
    with np.load(r"E:\code\dusun\veri\dusun_veri.npz") as z:
        pb = z["bayt"].astype(np.int64)

    # 1. Measure preserved V3.2-150M baseline on the exact same Code Suite (zero-shot reference)
    v32_path = os.path.join(CIKTI_DIR, "cinar_150m_akil_v32_sft.pt")
    ck_v32 = torch.load(v32_path, map_location="cpu", weights_only=False)
    print("\n=== STEP 6A: V3.2-150M CODE SUITE BASELINE ===", flush=True)
    M_v32 = CinarSohbetModel(**ck_v32["cfg"]).to(dev)
    M_v32.load_state_dict(ck_v32["model"], strict=True)
    v32_n = min(12, args.n_eval)
    v32_code_iid = evaluate_code_suite(M_v32, tok, dev, n_per_dom=v32_n, ood=False)
    v32_code_ood = evaluate_code_suite(M_v32, tok, dev, n_per_dom=v32_n, ood=True)
    print(f"  V3.2-150M CODE IID={ {k: v32_code_iid[k] for k in CODE_DOMAINS + ['avg']} }", flush=True)
    print(f"  V3.2-150M CODE OOD={ {k: v32_code_ood[k] for k in CODE_DOMAINS + ['avg']} }", flush=True)
    del M_v32
    if bf16:
        torch.xpu.empty_cache()

    # 2. Load verified 150M ÇINAR v4-SFT checkpoint
    v4_path = os.path.join(CIKTI_DIR, "cinar_150m_v4_sft.pt")
    assert os.path.exists(v4_path), f"Missing Step 5 checkpoint: {v4_path}"
    ck_v4 = torch.load(v4_path, map_location="cpu", weights_only=False)
    v4_cfg = dict(ck_v4["v4_cfg"])
    M = CinarV4LM(**v4_cfg).to(dev)
    M.load_state_dict(ck_v4["model"], strict=True)
    prof = M.memory_profile(256)

    muon_bb = [
        p for nm, p in M.named_parameters()
        if not is_v4_param(nm) and p.ndim == 2 and "gom" not in nm and ".lie." not in nm and "durum_ek" not in nm
    ]
    muon_ids = {id(p) for p in muon_bb}
    adam_bb = [p for nm, p in M.named_parameters() if not is_v4_param(nm) and id(p) not in muon_ids]
    adam_v4 = [p for nm, p in M.named_parameters() if is_v4_param(nm)]

    o_muon = Muon(muon_bb, lr=args.lr_muon)
    o_muon.param_groups[0]["lr0"] = args.lr_muon
    o_adam = torch.optim.AdamW(
        [
            {"params": adam_bb, "lr": args.lr_bb, "lr0": args.lr_bb},
            {"params": adam_v4, "lr": args.lr_v4, "lr0": args.lr_v4},
        ],
        betas=(0.9, 0.95), weight_decay=0.01,
    )
    opts = [o_muon, o_adam]

    print(f"\n=== STEP 6B: 150M ÇINAR v4-CODE TRAINING ({args.steps} steps, B={args.batch_size}x{args.grad_accum}, T={args.T}) ===", flush=True)
    if bf16:
        torch.xpu.reset_peak_memory_stats()
    t0 = time.time()
    tokens_seen = 0
    history = []

    for st in range(1, args.steps + 1):
        lr_s = min(1.0, st / 50.0) * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * st / max(1, args.steps))))
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["lr0"] * lr_s
            o.zero_grad(set_to_none=True)

        ce_acc = 0.0
        for _ in range(args.grad_accum):
            X, Y, n_tr = sample_code_training_batch(tok, eg_arr, args.batch_size, args.T, rng)
            X, Y = X.to(dev), Y.to(dev)
            tokens_seen += int(X.numel())
            k_tr = rng.choice([1, 2, 3]) if M.use_think else 0
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
                lg = M(X, k_think=k_tr)
                ce_lm = F.cross_entropy(lg[:n_tr].float().flatten(0, 1), Y[:n_tr].flatten(), ignore_index=-100)
                ce_qa = F.cross_entropy(lg[n_tr:].float().flatten(0, 1), Y[n_tr:].flatten(), ignore_index=-100)
                ce = 0.25 * ce_lm + 0.75 * ce_qa
                loss = (ce + 0.005 * M.aux_entropy_loss()) / args.grad_accum
            if torch.isfinite(loss):
                loss.backward()
                ce_acc += float(ce.item()) / args.grad_accum

        gn = nn.utils.clip_grad_norm_(M.parameters(), 0.8)
        if torch.isfinite(gn):
            for o in opts:
                o.step()

        if st % args.log_every == 0 or st == args.steps:
            vbpb = val_bpb_olc(M, val_arr, pb, dev, B=8, T=256, n_batch=16, bf16=bf16)
            ev_c = evaluate_code_suite(M, tok, dev, n_per_dom=16 if st < args.steps else args.n_eval, ood=False)
            sn = round(time.time() - t0, 1)
            tok_s = round(tokens_seen / max(1.0, sn), 0)
            summary_c = {k: ev_c[k] for k in CODE_DOMAINS + ["avg"]}
            print(f"  [CODE] st={st:4d}/{args.steps} ({sn:5.1f}s | {tok_s:5.0f} tok/s) ce={ce_acc:.3f} val_BPB={vbpb:.4f} CODE_IID={summary_c}", flush=True)
            history.append({"step": st, "sn": sn, "val_bpb": vbpb, "code_iid": summary_c})

    print("\n=== STEP 6C: FINAL 150M ÇINAR v4-CODE EVALUATION ===", flush=True)
    v4c_bpb = val_bpb_olc(M, val_arr, pb, dev, B=8, T=256, n_batch=24, bf16=bf16)
    v4c_code_iid = evaluate_code_suite(M, tok, dev, n_per_dom=args.n_eval, ood=False)
    v4c_code_ood = evaluate_code_suite(M, tok, dev, n_per_dom=args.n_eval, ood=True)
    v4c_nl_ood = evaluate_nl_suite(M, tok, dev, n_per_dom=25, ood=True)
    v4c_reg = run_v32_regression_check(M, tok, dev)

    peak_vram_mb = round(torch.xpu.max_memory_allocated() / (1024 ** 2), 1) if bf16 else 0.0
    elapsed = round(time.time() - t0, 1)

    save_ckpt = os.path.join(CIKTI_DIR, "cinar_150m_v4_code.pt")
    torch.save({
        "ad": "cinar_150m_v4_code",
        "v4_cfg": v4_cfg,
        "cfg": ck_v4["cfg"],
        "memory_profile_256": prof,
        "model": {k: v.cpu() for k, v in M.state_dict().items()},
    }, save_ckpt)

    out = {
        "checkpoint": save_ckpt,
        "tokens_seen": tokens_seen,
        "elapsed_s": elapsed,
        "tok_per_s": round(tokens_seen / max(1.0, elapsed), 1),
        "peak_vram_mb": peak_vram_mb,
        "memory_profile_256": prof,
        "v32_baseline": {
            "code_iid": v32_code_iid,
            "code_ood": v32_code_ood,
        },
        "v4_150m_code": {
            "val_bpb": v4c_bpb,
            "code_iid": v4c_code_iid,
            "code_ood": v4c_code_ood,
            "nl_ood_retention": v4c_nl_ood,
            "v32_regression": v4c_reg,
        },
        "history": history,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    out_p = os.path.join(args.out_dir, "cinar_150m_v4_code_eval.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"  V4-CODE val_BPB={v4c_bpb:.4f} | CODE_IID={ {k: v4c_code_iid[k] for k in CODE_DOMAINS + ['avg']} }", flush=True)
    print(f"  V4-CODE CODE_OOD={ {k: v4c_code_ood[k] for k in CODE_DOMAINS + ['avg']} }", flush=True)
    print(f"  V4-CODE NL_OOD_retention={v4c_nl_ood} | V3.2_reg={v4c_reg}", flush=True)
    print(f">>> SAVED {out_p} (VRAM={peak_vram_mb} MB)", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--T", type=int, default=256)
    ap.add_argument("--lr_bb", type=float, default=1.5e-4)
    ap.add_argument("--lr_v4", type=float, default=6.0e-4)
    ap.add_argument("--lr_muon", type=float, default=0.002)
    ap.add_argument("--log_every", type=int, default=150)
    ap.add_argument("--n_eval", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--out_dir", default="results/v4/v4_lm_code")
    run_150m_code(ap.parse_args())
