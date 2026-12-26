r"""P7a — V5-D linear_eq: karakter ayrıştırıcı -> ISA-8 programı -> DONMUŞ sinirsel bilgisayar (ProgramCore8, P3c-a) -> sınıf.
Ön kayıt: research/v5_2/p7_math/DESIGN.md. CPU.

Modeller (aynı gövde: gömme + nedensel evrişim + 2 katman GRU, d=96):
  alg         : yuva + okuyucu başları, YALNIZ-PARSE eğitimi (çekirdekten gradyan yok); cevap = çekirdeğin r4 yazmacı.
  noproc      : aynı gövde + 35 sınıflı baş (END konumunda), cevap CE'si (eşit veri/hesap kontrolü).
  noproc_aux  : noproc + aynı yuva/okuyucu etiket kayıpları (eşit gözetim kontrolü).
`--data cov` : ikincil kol (eğitimde taraf başına 2–3 terim + dağıtma).
Çıkarımda derleyici/oracle/Python çözücü YOK: program ayrıştırıcının argmax çıktısından kurulur (sabit çözüm kuyruğu eklenir)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from research.v5_2.p3_program.p3_core import load_core  # noqa: E402
from research.v5_2.p3c import isa8 as I  # noqa: E402
from research.v5_2.p3c.core8 import ProgramCore8, RemAutomaton, program_memory8, values8  # noqa: E402
from research.v5_2.p7_math import p7_eq as Q  # noqa: E402
from research.v5_2.p7_math import p7_poly as QP  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "v5_2", "p7_math")
OUT = r"E:\cinar_cikti\v5_2\p7"
CORE = r"E:\cinar_cikti\v5_2\core_v2_p2h4_s0.pt"
SEL = os.path.join(RES, "..", "p3c", "wpc8_select_val.json")
N_SLOTS = 64
FIELDS = (("op", I.N_OPS), ("dst", I.R), ("src1", I.R), ("src2", I.R), ("loop", 2), ("isrc", 3), ("iconst", I.MOD))
N_CLS = 35


class CharParser(nn.Module):
    def __init__(self, d: int = 96, E: int = Q.E_SLOTS, n_act: int = 3, n_cls: int = N_CLS):
        super().__init__()
        self.E = E
        self.emb = nn.Embedding(Q.VOCAB, d, padding_idx=0)
        self.conv = nn.Conv1d(d, d, 3, groups=d)
        self.gru = nn.GRU(d, d, num_layers=2, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.heads = nn.ModuleDict({k: nn.Linear(d, E * n) for k, n in FIELDS})
        self.r_act = nn.Linear(d, n_act)
        self.r_dig = nn.Linear(d, 10)
        self.cls = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, n_cls))

    def forward(self, x):
        e = self.emb(x)
        c = self.conv(F.pad(e.transpose(1, 2), (2, 0))).transpose(1, 2)
        h, _ = self.gru(e + c)
        h = self.norm(h)
        B, T, _ = h.shape
        out = {k: self.heads[k](h).view(B, T, self.E, n) for k, n in FIELDS}
        out["r_act"] = self.r_act(h)
        out["r_dig"] = self.r_dig(h)
        out["h"] = h
        return out


def encode(items, signed: bool = False, E: int = Q.E_SLOTS, lit=()):
    """items: (denklem, sınıf); lit: okuryazarlık dizileri (Ek 1; yalnız okuyucu etiketi, yuva/cevap kaybı maskeli)."""
    texts, bodies = [], []
    for s, _ in items:
        t, body, _p = Q.compile_eq(s, signed=signed)
        texts.append(t)
        bodies.append(body)
    texts += list(lit)
    bodies += [None] * len(lit)
    T = max(len(t) for t in texts)
    B = len(texts)
    x = torch.zeros(B, T, dtype=torch.long)
    m = torch.zeros(B, T)
    lab = {k: torch.zeros(B, T, E, dtype=torch.long) for k, _ in FIELDS}
    eq = torch.zeros(B)
    eq[:len(items)] = 1.0
    ra = torch.zeros(B, T, dtype=torch.long)
    rd = torch.zeros(B, T, dtype=torch.long)
    rdm = torch.zeros(B, T)
    last = torch.zeros(B, dtype=torch.long)
    for i, (t, body) in enumerate(zip(texts, bodies)):
        x[i, :len(t)] = torch.tensor([Q.CHAR2ID[c] for c in t])
        m[i, :len(t)] = 1
        last[i] = len(t) - 1
        if body is not None:
            sl = Q.slot_labels(t, body, E=E)
            for k, _ in FIELDS:
                lab[k][i, :len(t)] = torch.tensor(sl[k])
        a, dg, _v = (Q.reader_labels_signed if signed else Q.reader_labels)(t)
        ra[i, :len(t)] = torch.tensor(a)
        rd[i, :len(t)] = torch.tensor(dg)
        rdm[i, :len(t)] = torch.tensor([1.0 if c.isdigit() else 0.0 for c in t])
    y = torch.tensor([lb for _, lb in items])
    return {"x": x, "m": m, "lab": lab, "ra": ra, "rd": rd, "rdm": rdm, "last": last, "y": y, "texts": texts[:len(items)],
            "eq": eq, "signed": signed, "n_eq": len(items)}


def parse_loss(out, b, ev_w: float):
    m = b["m"]
    ev = (b["lab"]["op"] != 0).float()
    w = (1.0 + (ev_w - 1.0) * ev) * (m * b["eq"][:, None])[..., None]
    tot = 0.0
    for k, n in FIELDS:
        ce = F.cross_entropy(out[k].reshape(-1, n), b["lab"][k].reshape(-1), reduction="none").view_as(w)
        tot = tot + (ce * w).sum() / w.sum()
    ce_a = F.cross_entropy(out["r_act"].reshape(-1, out["r_act"].shape[-1]), b["ra"].reshape(-1), reduction="none").view_as(m)
    ce_d = F.cross_entropy(out["r_dig"].reshape(-1, 10), b["rd"].reshape(-1), reduction="none").view_as(m)
    tot = tot + (ce_a * m).sum() / m.sum() + (ce_d * b["rdm"]).sum() / b["rdm"].sum().clamp_min(1.0)
    return tot


def cls_logits(out, b):
    h = out["h"][:b["n_eq"]]
    hl = h.gather(1, b["last"][:b["n_eq"]].view(-1, 1, 1).expand(-1, 1, h.shape[-1])).squeeze(1)
    return hl


@torch.no_grad()
def decode_batch(out, b):
    """argmax yuvaları + sert Horner okuyucu -> programlar."""
    progs, exact = [], []
    am = {k: out[k].argmax(-1) for k, _ in FIELDS}
    act = out["r_act"].argmax(-1)
    dig = out["r_dig"].argmax(-1)
    for i, t in enumerate(b["texts"]):
        L = len(t)
        if b["signed"]:
            vals = Q.horner_signed(act[i, :L].tolist(), dig[i, :L].tolist())
            use = Q.shift_prev(vals)
        else:
            v = 0
            vals = []
            for j in range(L):
                a = int(act[i, j])
                if a == 1:
                    v = int(dig[i, j])
                elif a == 2:
                    v = (10 * v + int(dig[i, j])) % I.MOD
                vals.append(v)
            use = vals
        slots = {k: am[k][i, :L].tolist() for k, _ in FIELDS}
        progs.append(Q.decode_program(t, slots, use))
        # zincir doğruluğu: tüm yuvalar (çağrı kuralı) + okuyucu değerleri derleyici etiketleriyle aynı mı
        ok = all(torch.equal(am[k][i, :L], b["lab"][k][i, :L]) for k, _ in FIELDS)
        _a, _d, gold_v = (Q.reader_labels_signed if b["signed"] else Q.reader_labels)(t)
        ok = ok and vals == gold_v
        exact.append(ok)
    return progs, exact


def load_computer():
    sel = json.load(open(SEL, encoding="utf-8"))["selected"]
    core = load_core(CORE, {"product_exec": True, "local_frames": True})
    rem = RemAutomaton(0)
    rem.load_state_dict(torch.load(sel["rem"], map_location="cpu", weights_only=False)["state_dict"])
    ck = torch.load(sel["w_pc"], map_location="cpu", weights_only=False)
    comp = ProgramCore8(core, N=N_SLOTS, seed=0, w_pc_init=ck["W_pc"], rem=rem).eval()
    for p in comp.parameters():
        p.requires_grad_(False)
    return comp, sel


@torch.no_grad()
def run_core(comp, progs):
    ok_len = [len(p) <= N_SLOTS for p in progs]
    progs = [p[:N_SLOTS] for p in progs]
    Mem, v = program_memory8(progs, N_SLOTS)
    o = comp(Mem, v, 512, halt_every=16)
    return values8(o["M"])[:, Q.ROUT].tolist(), (o["halted"] > 0.5).tolist(), ok_len


@torch.no_grad()
def evaluate(model, comp, variant, split, n, bs=128, signed=False, E=Q.E_SLOTS):
    model.eval()
    res = {}
    for reg in Q.REGIMES:
        items = Q.eval_set(split, reg, n)
        c = {"acc": 0, "chain": 0, "sym": 0, "halt": 0, "too_long": 0, "ceiling": 0, "ovf": 0}
        for off in range(0, len(items), bs):
            ch = items[off:off + bs]
            b = encode(ch, signed=signed, E=E)
            out = model(b["x"])
            y = b["y"].tolist()
            if variant.startswith("noproc"):
                pred = model.cls(cls_logits(out, b)).argmax(-1).tolist()
                c["acc"] += sum(int(p == t) for p, t in zip(pred, y))
                _p, ex = decode_batch(out, b)
                c["chain"] += sum(ex)
            else:
                progs, ex = decode_batch(out, b)
                pred, halted, okl = run_core(comp, progs)
                c["acc"] += sum(int(p == t) for p, t in zip(pred, y))
                c["chain"] += sum(ex)
                c["halt"] += sum(halted)
                c["too_long"] += sum(1 for k in okl if not k)
                for p, t in zip(progs, y):            # tanı: sembolik yürütme ayrıştırma mı çekirdek mi ayırır (cevapta KULLANILMAZ)
                    try:
                        r, _s, _d = I.execute(p[:N_SLOTS])
                        c["sym"] += int(I.s8(r[Q.ROUT]) == t)
                    except (ZeroDivisionError, ValueError):   # ayrıştırıcı REM imm=0 / MUL üretebilir: tanıda yanlış sayılır
                        pass
            for s, t in ch:
                c["ovf"] += int(Q.overflow(s))
        N = len(items)
        res[reg] = {k: round(100.0 * v / N, 2) for k, v in c.items()}
    model.train()
    return res


@torch.no_grad()
def ceiling(comp, split, n, signed=False):
    out = {}
    for reg in Q.REGIMES:
        items = Q.eval_set(split, reg, n)
        ok = 0
        for off in range(0, len(items), 128):
            ch = items[off:off + 128]
            pred, _h, _l = run_core(comp, [Q.compile_eq(s, signed=signed)[2] for s, _ in ch])
            ok += sum(int(p == t) for p, (_s, t) in zip(pred, ch))
        out[reg] = round(100.0 * ok / len(items), 2)
    return out


def main():
    global Q
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["alg", "noproc", "noproc_aux"])
    ap.add_argument("--data", default="v5d", choices=["v5d", "cov"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--B", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--d", type=int, default=96)
    ap.add_argument("--ev_w", type=float, default=10.0)
    ap.add_argument("--n_val", type=int, default=256)
    ap.add_argument("--n_test", type=int, default=512)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--tag", default="")
    ap.add_argument("--reader", default="unsigned", choices=["unsigned", "signed"], help="Ek 1 iterasyon 2: signed")
    ap.add_argument("--E", type=int, default=Q.E_SLOTS, help="Ek 1 iterasyon 2: 8")
    ap.add_argument("--lit", type=int, default=0, help="Ek 1 iterasyon 2: adım başına EK okuryazarlık dizisi (32)")
    ap.add_argument("--task", default="linear", choices=["linear", "poly"], help="P7b: poly (V5-D poly_equiv)")
    a = ap.parse_args()
    SG = a.reader == "signed"
    if a.task == "poly":
        Q = QP
        assert SG, "P7b yalnız işaretli okuyucu"
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    os.makedirs(RES, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    pre = "p7b" if a.task == "poly" else "p7a"
    name = f"{pre}_{a.variant}{'_cov' if a.data == 'cov' else ''}{a.tag}_s{a.seed}"
    model = CharParser(d=a.d, E=a.E, n_act=5 if SG else 3, n_cls=QP.N_CLS if a.task == "poly" else N_CLS)
    comp, sel = load_computer()
    n_par = sum(p.numel() for p in model.parameters())
    print(f"=== {name} params={n_par:,} W_pc={sel['w_pc']} ===", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps, eta_min=a.lr * 0.05)
    t0 = time.time()
    hist = []
    seen = set()
    for st in range(1, a.steps + 1):
        items = Q.train_batch(a.seed, st, a.B, a.data)
        if st <= 1500:
            seen.update(s for s, _ in items)
        lit = ()
        if a.lit:
            import random as _r
            rl = _r.Random(91_000_000 + a.seed * 100_000 + st)
            lit = [Q.gen_literacy(rl) for _ in range(a.lit)]
        b = encode(items, signed=SG, E=a.E, lit=lit)
        out = model(b["x"])
        loss = 0.0
        lp = parse_loss(out, b, a.ev_w)
        if a.variant in ("alg", "noproc_aux"):
            loss = loss + lp
        if a.variant.startswith("noproc"):
            lc = F.cross_entropy(model.cls(cls_logits(out, b)), b["y"])
            loss = loss + lc
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if st % 250 == 0 or st == a.steps:
            v = evaluate(model, comp, a.variant, "val", a.n_val, signed=SG, E=a.E)
            hist.append({"step": st, "loss": round(float(loss), 4), "parse": round(float(lp), 4), "val": v})
            print(f"  st={st:5d} ({time.time() - t0:6.1f}s) loss={float(loss):.4f} parse={float(lp):.4f} VAL "
                  + " ".join(f"{r}={v[r]['acc']:.1f}/{v[r]['chain']:.1f}" for r in Q.REGIMES), flush=True)
    torch.save({"state_dict": model.state_dict(), "args": vars(a)}, os.path.join(OUT, name + ".pt"))
    test = evaluate(model, comp, a.variant, "test", a.n_test, signed=SG, E=a.E)
    leak = {r: sum(1 for s, _ in Q.eval_set("test", r, a.n_test) if s in seen) for r in Q.REGIMES}
    rec = {"name": name, "variant": a.variant, "data": a.data, "seed": a.seed, "params": n_par, "args": vars(a),
           "computer": sel, "computer_state_bytes": comp.state_bytes(), "val_hist": hist, "test": test,
           "test_ceiling_oracle_program": ceiling(comp, "test", a.n_test, signed=SG) if a.variant == "alg" else None,
           "test_in_train_first1500": leak, "elapsed_s": round(time.time() - t0, 1)}
    json.dump(rec, open(os.path.join(RES, name + ".json"), "w", encoding="utf-8"), indent=1)
    print("TEST", json.dumps({r: test[r]["acc"] for r in Q.REGIMES}), "SAVED", name, flush=True)


if __name__ == "__main__":
    main()
