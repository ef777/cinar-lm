r"""P3a eğitimi + değerlendirme (ön kayıt research/v5_2/p3_program/DESIGN.md). CPU.

Varyantlar: pc (W_pc + PC gözetimi), final_only (W_pc, PC gözetimi yok), gru (eşit veri GRU + düşünme adımları), nopc (eğitimsiz;
aynı çekirdek tek geçiş). Çıktı: results/v5_2/p3_program/p3_{variant}_s{seed}.json, ağırlık E:\cinar_cikti\v5_2\p3\.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")), r"E:\code\turkce_llm\tok"]
from research.v5_2.p3_program import p3_isa as I  # noqa: E402
from research.v5_2.p3_program.p3_core import ProgramCore, load_core, program_memory, values  # noqa: E402
from research.v5_2.v52_model import NUM_BITS, NUM_OPS, R_MAX  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "v5_2", "p3_program")
OUT_W = r"E:\cinar_cikti\v5_2\p3"
CORE = r"E:\cinar_cikti\v5_2\core_v2_p2h4_s0.pt"     # v52b DESIGN Ek 1 doğrulama seçimi (core_select_val.json)
N_SLOTS = 48


def bit_targets(progs):
    B = len(progs)
    t = torch.zeros(B, R_MAX, NUM_BITS, dtype=torch.long)
    m = torch.zeros(B, R_MAX)
    for i, s in enumerate(progs):
        for r in range(s.n_regs):
            for k in range(NUM_BITS):
                t[i, r, k] = (s.final[r] >> k) & 1
            m[i, r] = 1.0
    return t, m


def pc_targets(progs, steps):
    B = len(progs)
    t = torch.zeros(B, steps, dtype=torch.long)
    m = torch.zeros(B, steps)
    for i, s in enumerate(progs):
        seq = s.pcs[1:] + [len(s.instrs)]
        for k in range(min(steps, len(seq))):
            t[i, k] = seq[k]
            m[i, k] = 1.0
    return t, m


class GRUThink(nn.Module):
    """Eşit veri kontrolü: paketleri okur, S düşünme adımı (sıfır giriş), tüm yazmaçların son değerini sınıflar."""

    def __init__(self, d: int = 96):
        super().__init__()
        self.d_in = NUM_OPS + 3 * R_MAX + NUM_BITS * 2 + 2 + 1
        self.cell = nn.GRUCell(self.d_in, d)
        self.out = nn.Linear(d, R_MAX * 64)

    def forward(self, Mem, valid, steps):
        B, S = valid.shape
        x = torch.cat([Mem["op"], Mem["dst"], Mem["src1"], Mem["src2"], Mem["imm"].reshape(B, S, -1), Mem["loop"],
                       valid.unsqueeze(-1)], -1)
        h = torch.zeros(B, self.cell.hidden_size)
        for t in range(S):
            h = self.cell(x[:, t], h)
        z = torch.zeros(B, self.d_in)
        for _ in range(steps):
            h = self.cell(z, h)
        return self.out(h).view(B, R_MAX, 64)


def steps_for(progs, train: bool):
    m = max(len(s.pcs) for s in progs)
    return m + 8 if train else 2 * m + 32


@torch.no_grad()
def evaluate(model, variant, split, regimes, n, bs=64):
    res = {}
    for reg in regimes:
        ss = I.eval_set(split, reg, n)
        ss_sorted = sorted(ss, key=lambda s: len(s.pcs))
        ok = halt = 0
        for off in range(0, n, bs):
            ch = ss_sorted[off:off + bs]
            Mem, v = program_memory(ch, N_SLOTS)
            S = steps_for(ch, False)
            q = torch.tensor([s.query_reg for s in ch])
            tgt = torch.tensor([s.target for s in ch])
            if variant == "gru":
                lg = model(Mem, v, S)
                pred = lg.argmax(-1).gather(1, q[:, None]).squeeze(1)
                halt += len(ch)
            else:
                o = model(Mem, v, S if variant != "nopc" else max(len(s.instrs) for s in ch) + 2, jump=(variant != "nopc"))
                pred = values(o["M"]).gather(1, q[:, None]).squeeze(1)
                halt += int(((o["p"] * (1 - v)).sum(-1) > 0.5).sum())
            ok += int((pred == tgt).sum())
        res[reg] = round(100.0 * ok / n, 2)
        res[f"halt_{reg}"] = round(100.0 * halt / n, 2)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="pc", choices=("pc", "final_only", "gru", "nopc"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--B", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--pc_sup", type=float, default=1.0)
    ap.add_argument("--teacher", type=int, default=1, help="PC öğretmen zorlaması (yalnız eğitim)")
    ap.add_argument("--param", default="walsh", choices=("walsh", "table"))
    ap.add_argument("--no_test", type=int, default=0, help="duman/keşif: test kümesini hiç değerlendirme")
    ap.add_argument("--n_val", type=int, default=64)
    ap.add_argument("--n_test", type=int, default=256)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--core", default=CORE)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    os.makedirs(RES, exist_ok=True)
    os.makedirs(OUT_W, exist_ok=True)
    core = load_core(a.core)
    if a.variant == "gru":
        model = GRUThink()
        lr = 3e-3 if a.lr == 1e-2 else a.lr
    else:
        model = ProgramCore(core, N=N_SLOTS, seed=a.seed, param=a.param)
        lr = a.lr
    params = [p for p in model.parameters() if p.requires_grad]
    n_par = sum(p.numel() for p in params)
    print(f"=== P3a variant={a.variant} seed={a.seed} trainable={n_par} core={a.core} ===", flush=True)
    hist = []
    t0 = time.time()
    val_regs = ["iid", "it16", "nested", "loop_in_if", "noloop"]
    if a.variant != "nopc":
        opt = torch.optim.Adam(params, lr=lr)
        for st in range(1, a.steps + 1):
            if a.variant != "gru":
                model.it_pc = 1.0 + 11.0 * min(1.0, st / (0.6 * a.steps))      # PC sıcaklık tavlaması 1 -> 12 (= çekirdek inv_t)
            progs = I.train_batch(a.seed, st, a.B)
            Mem, v = program_memory(progs, N_SLOTS)
            S = steps_for(progs, True)
            tb, mb = bit_targets(progs)
            if a.variant == "gru":
                lg = model(Mem, v, max(len(s.pcs) for s in progs))
                tv = (tb * (2 ** torch.arange(NUM_BITS))).sum(-1)
                loss = (F.cross_entropy(lg.reshape(-1, 64), tv.reshape(-1), reduction="none") * mb.reshape(-1)).sum() / mb.sum()
                lpc = torch.zeros(())
            else:
                if a.pc_sup > 0 and a.teacher:
                    fp, fm = pc_targets(progs, S)
                    fcur = torch.cat([torch.zeros(len(progs), 1, dtype=torch.long), fp[:, :-1]], 1)   # adım s'de getirilen = oracle pcs[s]
                    fmc = torch.cat([torch.ones(len(progs), 1), fm[:, :-1]], 1)
                    o = model(Mem, v, S, record=True, force_pc=fcur, force_mask=fmc)
                else:
                    o = model(Mem, v, S, record=a.pc_sup > 0)
                lp = o["M"].clamp_min(1e-6).log().gather(-1, tb.unsqueeze(-1)).squeeze(-1).sum(-1)     # (B,R)
                loss = -(lp * mb).sum() / mb.sum()
                lpc = torch.zeros(())
                if a.pc_sup > 0:
                    tp, mp = pc_targets(progs, S)
                    lpp = o["pcs_raw"].clamp_min(1e-9).log().gather(-1, tp.unsqueeze(-1)).squeeze(-1)
                    lpc = -(lpp * mp).sum() / mp.sum()
                    loss = loss + a.pc_sup * lpc
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if st % 20 == 0 or st == 1:
                print(f"  st={st:4d} loss={loss.item():.4f} pc={lpc.item():.4f} S={S} ({time.time() - t0:.0f}s)", flush=True)
            if st % a.eval_every == 0:
                model.eval()
                ev = evaluate(model, a.variant, "val", val_regs, a.n_val)
                model.train()
                print(f"  VAL st={st} {ev}", flush=True)
                hist.append({"step": st, "val": ev, "loss": loss.item(), "pc_loss": lpc.item()})
    model.eval()
    if a.variant != "gru" and hasattr(model, "it_pc"):
        model.it_pc = None                                                   # değerlendirme: çekirdek inv_t (12)
    val = evaluate(model, a.variant, "val", list(I.REGIMES), a.n_val)
    print("VAL_FULL", val, flush=True)
    test = {} if a.no_test else evaluate(model, a.variant, "test", list(I.REGIMES), a.n_test)
    print("TEST", test, flush=True)
    tr_h = set()
    for st in range(1, a.steps + 1, 7):
        tr_h.update(s.prog_hash for s in I.train_batch(a.seed, st, a.B))
    leak = {reg: sum(s.prog_hash in tr_h for s in I.eval_set("test", reg, a.n_test)) for reg in I.REGIMES}
    out = {"variant": a.variant, "seed": a.seed, "args": vars(a), "params_trainable": n_par, "history": hist, "val_full": val,
           "test": test, "test_in_train_sampled": leak, "elapsed_s": round(time.time() - t0, 1)}
    if a.variant in ("pc", "final_only"):
        out["W_pc"] = model.W_pc.detach().tolist()
        out["state_bytes"] = model.state_bytes()
        torch.save({"W_pc": model.W_pc.detach(), "args": vars(a), "core": a.core}, os.path.join(OUT_W, f"p3_{a.variant}{a.tag}_s{a.seed}.pt"))
    elif a.variant == "gru":
        torch.save({"state_dict": model.state_dict(), "args": vars(a)}, os.path.join(OUT_W, f"p3_gru{a.tag}_s{a.seed}.pt"))
    json.dump(out, open(os.path.join(RES, f"p3_{a.variant}{a.tag}_s{a.seed}.json"), "w", encoding="utf-8"), indent=1)
    print(">>> SAVED", a.variant, a.seed, out["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
