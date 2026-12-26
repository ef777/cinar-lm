r"""P3c-a C2/C3: ISA-8 W_pc (P3a reçetesi) + REM (donmuş, önceden eğitilmiş) -> P3a test rejimleri (ISA-8 anlamı) ve V4 code_exec
oracle-paket tavanı. Ön kayıt research/v5_2/p3c/DESIGN.md. CPU."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from research.v5_2.p3_program import p3_isa as P3  # noqa: E402
from research.v5_2.p3_program.p3_core import load_core  # noqa: E402
from research.v5_2.p3c import isa8 as I  # noqa: E402
from research.v5_2.p3c.core8 import B8, R16, ProgramCore8, RemAutomaton, program_memory8, values8  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "v5_2", "p3c")
OUT = r"E:\cinar_cikti\v5_2\p3c"
CORE = r"E:\cinar_cikti\v5_2\core_v2_p2h4_s0.pt"
N_SLOTS = 64
P3_REGS = ("iid", "it16", "it32", "it63", "nested", "nested_long", "loop_in_if", "seq2")


def targets(ss):
    B = len(ss)
    t = torch.zeros(B, R16, B8, dtype=torch.long)
    for i, s in enumerate(ss):
        for r in range(R16):
            for k in range(B8):
                t[i, r, k] = (s.final[r] >> k) & 1
    return t


def pc_targets(ss, steps):
    B = len(ss)
    t = torch.zeros(B, steps, dtype=torch.long)
    m = torch.zeros(B, steps)
    for i, s in enumerate(ss):
        seq = s.pcs[1:] + [len(s.prog)]
        for k in range(min(steps, len(seq))):
            t[i, k] = seq[k]
            m[i, k] = 1.0
    return t, m


@torch.no_grad()
def run_eval(model, ss, bs=64):
    ss = sorted(ss, key=lambda s: len(s.pcs))
    ok = halt = 0
    for off in range(0, len(ss), bs):
        ch = ss[off:off + bs]
        Mem, v = program_memory8([s.prog for s in ch], N_SLOTS)
        S = 2 * max(len(s.pcs) for s in ch) + 32
        o = model(Mem, v, S, halt_every=16)
        q = torch.tensor([s.query for s in ch])
        pred = values8(o["M"]).gather(1, q[:, None]).squeeze(1)
        ok += int((pred == torch.tensor([s.target for s in ch])).sum())
        halt += int((o["halted"] > 0.5).sum())
    return round(100.0 * ok / len(ss), 2), round(100.0 * halt / len(ss), 2)


def p3_set(split, reg, n):
    out = []
    for p in P3.eval_set(split, reg, n):
        s = I.from_p3a(p)
        assert s is not None
        out.append(s)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--B", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--rem", required=True)
    ap.add_argument("--n_val", type=int, default=64)
    ap.add_argument("--n_test", type=int, default=256)
    ap.add_argument("--no_test", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    os.makedirs(RES, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    core = load_core(CORE, {"product_exec": True, "local_frames": True})
    rem = RemAutomaton(a.seed)
    rem.load_state_dict(torch.load(a.rem, map_location="cpu", weights_only=False)["state_dict"])
    for p in rem.parameters():
        p.requires_grad_(False)
    model = ProgramCore8(core, N=N_SLOTS, seed=a.seed, rem=rem)
    params = [model.W_pc]
    print(f"=== P3c-a W_pc seed={a.seed} rem={a.rem} trainable={sum(p.numel() for p in params)} ===", flush=True)
    opt = torch.optim.Adam(params, lr=a.lr)
    t0 = time.time()
    hist = []
    for st in range(1, a.steps + 1):
        model.it_pc = 1.0 + 11.0 * min(1.0, st / (0.6 * a.steps))
        ss = I.train_batch8(a.seed, st, a.B)
        Mem, v = program_memory8([s.prog for s in ss], N_SLOTS)
        S = max(len(s.pcs) for s in ss) + 8
        tb = targets(ss)
        fp, fm = pc_targets(ss, S)
        fcur = torch.cat([torch.zeros(len(ss), 1, dtype=torch.long), fp[:, :-1]], 1)
        fmc = torch.cat([torch.ones(len(ss), 1), fm[:, :-1]], 1)
        o = model(Mem, v, S, record=True, force_pc=fcur, force_mask=fmc)
        lp = o["M"].clamp_min(1e-6).log().gather(-1, tb.unsqueeze(-1)).squeeze(-1).sum(-1)
        loss = -lp.mean()
        lpp = o["pcs_raw"].clamp_min(1e-9).log().gather(-1, fp.unsqueeze(-1)).squeeze(-1)
        lpc = -(lpp * fm).sum() / fm.sum()
        loss = loss + lpc
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if st % 20 == 0 or st == 1:
            print(f"  st={st:4d} loss={loss.item():.4f} pc={lpc.item():.4f} S={S} ({time.time() - t0:.0f}s)", flush=True)
        if st % 100 == 0:
            model.eval()
            ev = {f"p3_{r}": run_eval(model, p3_set("val", r, a.n_val))[0] for r in ("iid", "it16", "nested")}
            ev.update({f"v4_f{f}": run_eval(model, I.v4_set("val", False, f, a.n_val))[0] for f in I.FAMS})
            model.train()
            print(f"  VAL st={st} {ev}", flush=True)
            hist.append({"step": st, "val": ev, "loss": loss.item(), "pc_loss": lpc.item()})
    model.eval()
    model.it_pc = None
    out = {"seed": a.seed, "args": vars(a), "W_pc": model.W_pc.detach().tolist(), "history": hist,
           "state_bytes": model.state_bytes(), "train_elapsed_s": round(time.time() - t0, 1)}
    val = {f"p3_{r}": run_eval(model, p3_set("val", r, a.n_val)) for r in P3_REGS}
    val.update({f"v4_{'ood' if o_ else 'iid'}_f{f}": run_eval(model, I.v4_set("val", o_, f, a.n_val)) for f in I.FAMS for o_ in (False, True)})
    out["val"] = val
    print("VAL_FULL", val, flush=True)
    if not a.no_test:
        t1 = time.time()
        test = {f"p3_{r}": run_eval(model, p3_set("test", r, a.n_test)) for r in P3_REGS}
        test.update({f"v4_{'ood' if o_ else 'iid'}_f{f}": run_eval(model, I.v4_set("test", o_, f, a.n_test))
                     for f in I.FAMS for o_ in (False, True)})
        out["test"] = test
        out["test_elapsed_s"] = round(time.time() - t1, 1)
        print("TEST", test, flush=True)
        tr_codes = set()
        for st in range(1, a.steps + 1, 7):
            tr_codes.update(s.code for s in I.train_batch8(a.seed, st, a.B) if s.code)
        out["test_code_in_train_sampled"] = {f"{'ood' if o_ else 'iid'}_f{f}": sum(s.code in tr_codes for s in I.v4_set("test", o_, f, a.n_test))
                                             for f in I.FAMS for o_ in (False, True)}
    out["elapsed_s"] = round(time.time() - t0, 1)
    torch.save({"W_pc": model.W_pc.detach(), "rem": a.rem, "args": vars(a)}, os.path.join(OUT, f"pc8{a.tag}_s{a.seed}.pt"))
    json.dump(out, open(os.path.join(RES, f"pc8{a.tag}_s{a.seed}.json"), "w", encoding="utf-8"), indent=1)
    print(">>> bitti", out["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
