r"""P2-W: donmuş çekirdeğin bit genişliği genellemesi (ampirik, W1) + kesinlik sertifikası (W2). Ön kayıt DESIGN_width.md."""
from __future__ import annotations

import itertools
import json
import math
import os
import random
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from research.v5.v5a_execution.oracle import OP2ID  # noqa: E402
from research.v5_2.p3_program.p3_core import load_core  # noqa: E402

CORE = r"E:\cinar_cikti\v5_2\core_v2_p2h4_s0.pt"
RES = os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "v5_2", "p2_core")


def to_bits(vals, w):
    v = torch.tensor(vals, dtype=torch.long)
    b = torch.stack([(v >> k) & 1 for k in range(w)], 1)
    return F.one_hot(b, 2).float()                         # (N,w,2)


def from_bits(bits):
    w = bits.shape[1]
    return (bits.argmax(-1) * (2 ** torch.arange(w))).sum(-1)


def alu(core, op, a_bits, r_bits):
    it = core.inv_t
    nc = core.n_carry
    W = core.W_fwd[op]                                      # (2+nc, 4nc)
    N, w, _ = a_bits.shape
    c = torch.zeros(N, nc)
    c[:, 0] = 1.0
    out = []
    for k in range(w):
        u = (a_bits[:, k, :, None, None] * r_bits[:, k, None, :, None] * c[:, None, None, :]).reshape(N, 4 * nc)
        raw = u @ W.t()
        out.append(F.softmax(it * raw[:, :2], -1))
        c = F.softmax(it * raw[:, 2:], -1)
    return torch.stack(out, 1)


def cmp_state(core, op, a_bits, b_bits, signed=True):
    it = core.inv_t
    nm = core.n_cmp
    W = core.W_cmp[op]
    N, w, _ = a_bits.shape
    if signed:
        a_bits = torch.cat([a_bits[:, :w - 1], a_bits[:, w - 1:].flip(-1)], 1)
        b_bits = torch.cat([b_bits[:, :w - 1], b_bits[:, w - 1:].flip(-1)], 1)
    s = torch.zeros(N, nm)
    s[:, 0] = 1.0
    for k in range(w):
        q = (a_bits[:, k, :, None, None] * b_bits[:, k, None, :, None] * s[:, None, None, :]).reshape(N, 4 * nm)
        s = F.softmax(it * (q @ W.t()), -1)
    return s


@torch.no_grad()
def empirical(core):
    out = {}
    rng = random.Random(20261226)
    # karşılaştırıcı son durumlarının anlamı: 6-bit'te bilinen çiftlerden (eşit / büyük / küçük) durum argmax'ı
    for w in (6, 8, 12, 16, 24, 32):
        M = 1 << w
        H = 1 << (w - 1)
        sp = [0, 1, M - 1, M - 2, H - 1, H, H + 1, 2, M // 3]
        pairs = [(rng.randrange(M), rng.randrange(M)) for _ in range(20_000)]
        pairs += [(a, b) for a in sp for b in sp] + [(M - 1, 1), (0, M - 1), (H - 1, 1), (H, M - 1)]
        A = [a for a, _ in pairs]
        Bv = [b for _, b in pairs]
        ab, bb = to_bits(A, w), to_bits(Bv, w)
        res = {}
        for name, op, f in (("ADD", OP2ID["ADD"], lambda a, b: (a + b) % M), ("SUB", OP2ID["SUB"], lambda a, b: (a - b) % M),
                            ("ADDI", OP2ID["ADDI"], lambda a, b: (a + b) % M)):
            got = from_bits(alu(core, op, ab, bb)).tolist()
            res[name] = sum(int(g != f(a, b)) for g, a, b in zip(got, A, Bv))
        sg = lambda x: x - M if x >= H else x
        for name, op, f in (("IF_GT", OP2ID["IF_GT"], lambda a, b: sg(a) > sg(b)), ("IF_EQ", OP2ID["IF_EQ"], lambda a, b: a == b)):
            st = cmp_state(core, op, ab, bb).argmax(-1).tolist()
            # durum -> doğruluk değeri eşlemesi 6-bit kalibrasyonundan DEĞİL, çoğunluk eşlemesinden (tutarlılık testi):
            tab = {}
            for s_, a, b in zip(st, A, Bv):
                tab.setdefault(s_, []).append(bool(f(a, b)))
            res[name] = sum(min(sum(v), len(v) - sum(v)) for v in tab.values())     # tutarsız (karışık) durum sayısı
            res[name + "_states"] = {str(k): [sum(v), len(v)] for k, v in tab.items()}
        res["n"] = len(pairs)
        out[f"w{w}"] = res
        print(w, {k: v for k, v in res.items() if not k.endswith("_states")}, flush=True)
    return out


def class_certificate(W, T, phi, nc, it, e_w, e_sel):
    """Bölüm (φ-sınıfı) sertifikası. Hata = yanlış sınıftaki (ya da ulaşılamayan) taşıma durumlarının kütlesi."""
    col = lambda a, b, c: a * 2 * nc + b * nc + c
    cls_of = lambda c: phi.get(c, None)
    worst_b = worst_c = float("inf")
    D2b = D2c = 0.0
    n_wrong_max = 0
    for a, b in itertools.product((0, 1), (0, 1)):
        for kappa in (0, 1):
            Jstar = [col(a, b, c) for c in phi if phi[c] == kappa]
            if not Jstar:
                continue
            c0 = next(c for c in phi if phi[c] == kappa)
            ob, nx = T[(a, b, c0)]
            target = phi[nx]
            correct = [k for k in range(nc) if cls_of(k) == target]
            wrong = [k for k in range(nc) if cls_of(k) != target]
            n_wrong_max = max(n_wrong_max, len(wrong))
            best_m = -float("inf")
            for r in correct:
                m = min(float(W[2 + r, j] - W[2 + w_, j]) for j in Jstar for w_ in wrong)
                best_m = max(best_m, m)
            worst_c = min(worst_c, best_m)
            worst_b = min(worst_b, min(float(W[ob, j] - W[1 - ob, j]) for j in Jstar))
            rbest = max(correct, key=lambda r: min(float(W[2 + r, j] - W[2 + w_, j]) for j in Jstar for w_ in wrong))
            for j in range(4 * nc):
                for js in Jstar:
                    d = W[:, j] - W[:, js]
                    D2b = max(D2b, abs(float(d[ob] - d[1 - ob])))
                    D2c = max(D2c, max(abs(float(d[2 + rbest] - d[2 + w_])) for w_ in wrong))
    g_b = lambda dl: math.exp(-it * (worst_b - dl * D2b))
    g_c = lambda dl: n_wrong_max * math.exp(-it * (worst_c - dl * D2c))
    found = None
    for eR in [x / 1000 for x in range(1, 50)]:
        for eC in [x / 1000 for x in range(1, 50)]:
            d = 2 * eR + e_sel + eC
            if g_c(d) <= eC and g_b(d) + e_w <= eR:
                found = (eR, eC)
                break
        if found:
            break
    return {"margin_bit": round(worst_b, 4), "margin_class": round(worst_c, 4), "D2_bit": round(D2b, 4), "D2_class": round(D2c, 4),
            "g_b0": g_b(0.0), "g_c0": g_c(0.0), "certificate": found}


def cmp_class_certificate(W, T, R, nm, it, name):
    """Karşılaştırıcı (LSB->MSB) için bölüm sertifikası. Anlam: GT: {LT,EQ,GT}; EQ: {EQ,NE}. Başlangıç sınıfı EQ."""
    # GT kararı için en küçük anlam: {LE, GT} (LT/EQ ayrımı gereksiz); EQ için {EQ, NE}. Başlangıç: LE / EQ.
    labels = ("LE", "GT") if name == "IF_GT" else ("EQ", "NE")
    init = "LE" if name == "IF_GT" else "EQ"
    def sem(a, b, k):
        if name == "IF_GT":
            return "GT" if a > b else ("LE" if a < b else k)
        return "NE" if a != b else k
    col = lambda a, b, s_: a * 2 * nm + b * nm + s_
    phis = []
    for lab in itertools.product(labels, repeat=len(R)):
        phi = dict(zip(R, lab))
        if phi[0] != init:
            continue
        if all(phi[T[(a, b, s_)]] == sem(a, b, phi[s_]) for (a, b, s_) in T):
            phis.append(phi)
    if not phis:
        return {"semantics_ok": False}
    phi = phis[0]
    worst, D2, nw = float("inf"), 0.0, 0
    for a, b in itertools.product((0, 1), (0, 1)):
        for k in set(phi.values()):
            Js = [col(a, b, s_) for s_ in R if phi[s_] == k]
            tgt = sem(a, b, k)
            correct = [s_ for s_ in range(nm) if phi.get(s_) == tgt]
            wrong = [s_ for s_ in range(nm) if phi.get(s_) != tgt]
            nw = max(nw, len(wrong))
            r = max(correct, key=lambda r_: min(float(W[r_, j] - W[w_, j]) for j in Js for w_ in wrong))
            worst = min(worst, min(float(W[r, j] - W[w_, j]) for j in Js for w_ in wrong))
            for j in range(4 * nm):
                for js in Js:
                    d = W[:, j] - W[:, js]
                    D2 = max(D2, max(abs(float(d[r] - d[w_])) for w_ in wrong))
    g = lambda dl: nw * math.exp(-it * (worst - dl * D2))
    cert = {}
    for eR in (0.005, 0.009, 0.013):
        cert[str(eR)] = next((x / 1000 for x in range(1, 50) if g(2 * eR + x / 1000) <= x / 1000), None)
    return {"semantics_ok": True, "phi": {str(k): v for k, v in phi.items()}, "margin_class": round(worst, 4), "D2_class": round(D2, 4),
            "g0": g(0.0), "eps_M_given_eps_R": cert}


def certificate(core):
    it = core.inv_t
    nc, nm = core.n_carry, core.n_cmp
    rep = {}
    for name, op, sem in (("ADD", OP2ID["ADD"], lambda a, b, c: ((a + b + c) % 2, (a + b + c) // 2)),
                          ("SUB", OP2ID["SUB"], lambda a, b, c: ((a - b - c) % 2, int(a - b - c < 0))),
                          ("ADDI", OP2ID["ADDI"], lambda a, b, c: ((a + b + c) % 2, (a + b + c) // 2))):
        W = core.W_fwd[op].double()
        def col(a, b, c):
            return a * 2 * nc + b * nc + c
        # ayrık otomat + ulaşılabilir durumlar
        reach, frontier = {0}, [0]
        T = {}
        while frontier:
            c = frontier.pop()
            for a, b in itertools.product((0, 1), (0, 1)):
                L = W[:, col(a, b, c)]
                ob, nx = int(L[:2].argmax()), int(L[2:].argmax())
                T[(a, b, c)] = (ob, nx)
                if nx not in reach:
                    reach.add(nx)
                    frontier.append(nx)
        phis = []
        R = sorted(reach)
        for bits in itertools.product((0, 1), repeat=len(R)):
            phi = dict(zip(R, bits))
            if phi[0] != 0:
                continue
            if all(T[(a, b, c)] == (sem(a, b, phi[c])[0], T[(a, b, c)][1]) and phi[T[(a, b, c)][1]] == sem(a, b, phi[c])[1]
                   for a, b, c in T):
                phis.append(phi)
        ok_sem = len(phis) > 0
        # marjlar ve D2 (tüm sütunlara sapma — ulaşılamayan durumlar dahil)
        m_b = m_c = float("inf")
        D2b = D2c = 0.0
        for (a, b, c), (ob, nx) in T.items():
            js = col(a, b, c)
            L = W[:, js]
            m_b = min(m_b, float(L[ob] - L[1 - ob]))
            others = [2 + k for k in range(nc) if k != nx]
            m_c = min(m_c, float(L[2 + nx] - max(L[o] for o in others)))
            for j in range(4 * nc):
                d = W[:, j] - L
                D2b = max(D2b, abs(float(d[ob] - d[1 - ob])))
                D2c = max(D2c, max(abs(float(d[2 + nx] - d[o])) for o in others))
        g_b = lambda dl: math.exp(-it * (m_b - dl * D2b))
        g_c = lambda dl: (nc - 1) * math.exp(-it * (m_c - dl * D2c))
        wl = float(core.write_logits[op, 0])
        sel = float(core.sel_imm[op]) if core.sel_imm.dim() == 1 else float(core.sel_imm[op].squeeze())
        e_w = 1.0 / (1.0 + math.exp(it * wl))                # yazma kapısı (kök çerçevede exec≈1 varsayımı ayrıca ölçülür)
        e_sel = 1.0 / (1.0 + math.exp(it * abs(sel)))
        found = None
        for eR in [x / 1000 for x in range(1, 50)]:
            for eC in [x / 1000 for x in range(1, 50)]:
                d = 2 * eR + e_sel + eC
                if g_c(d) <= eC and g_b(d) + e_w <= eR:
                    found = (eR, eC)
                    break
            if found:
                break
        cls = class_certificate(W, T, phis[0] if phis else None, nc, it, e_w, e_sel) if phis else None
        rep[name] = {"class_certificate": cls, "reachable_carry_states": R, "semantics_ok": ok_sem, "phi": [{str(k): v for k, v in p.items()} for p in phis][:2],
                     "margin_bit": round(m_b, 4), "margin_carry": round(m_c, 4), "D2_bit": round(D2b, 4), "D2_carry": round(D2c, 4),
                     "eps_write": e_w, "eps_sel": e_sel, "certificate": found}
        print(name, rep[name], flush=True)
    # karşılaştırıcı zinciri (işaretli: girişte MSB takası; zincirin kendisi aynı tablo)
    for name, op in (("IF_GT", OP2ID["IF_GT"]), ("IF_EQ", OP2ID["IF_EQ"])):
        W = core.W_cmp[op].double()
        col = lambda a, b, s: a * 2 * nm + b * nm + s
        reach, frontier, T = {0}, [0], {}
        while frontier:
            s = frontier.pop()
            for a, b in itertools.product((0, 1), (0, 1)):
                nx = int(W[:, col(a, b, s)].argmax())
                T[(a, b, s)] = nx
                if nx not in reach:
                    reach.add(nx)
                    frontier.append(nx)
        m = float("inf")
        D2 = 0.0
        for (a, b, s), nx in T.items():
            L = W[:, col(a, b, s)]
            others = [k for k in range(nm) if k != nx]
            m = min(m, float(L[nx] - max(L[o] for o in others)))
            for j in range(4 * nm):
                d = W[:, j] - L
                D2 = max(D2, max(abs(float(d[nx] - d[o])) for o in others))
        g = lambda dl: (nm - 1) * math.exp(-it * (m - dl * D2))
        found = None
        for eM in [x / 1000 for x in range(1, 50)]:
            if g(2 * 0.01 + eM) <= eM:          # kayıt bit hatası ε_R = 0,01 varsayımıyla
                found = eM
                break
        cc = cmp_class_certificate(W, T, sorted(reach), nm, it, name)
        rep[name] = {"class_certificate": cc, "reachable_states": sorted(reach), "transitions": {f"{a}{b}{s}": v for (a, b, s), v in T.items()},
                     "margin": round(m, 4), "D2": round(D2, 4), "certificate_eps_M_at_eR_0.01": found}
        print(name, {k: v for k, v in rep[name].items() if k != "transitions"}, flush=True)
    return rep


def main():
    torch.set_num_threads(2)
    core = load_core(CORE, {"product_exec": True, "local_frames": True})
    # kök çerçevede exec kapısı
    cf0 = core.cf_stack.init_state(1, "cpu").float()
    ex = float(torch.sigmoid(core.inv_t * core.cf_stack.exec_head(cf0)).prod())
    out = {"core": CORE, "inv_t": core.inv_t, "exec_gate_root": ex}
    out["certificate"] = certificate(core)
    out["empirical"] = empirical(core)
    os.makedirs(RES, exist_ok=True)
    json.dump(out, open(os.path.join(RES, "width_cert.json"), "w", encoding="utf-8"), indent=1)
    print("exec_gate_root", ex)


if __name__ == "__main__":
    main()
