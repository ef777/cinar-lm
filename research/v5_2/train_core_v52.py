r"""V5.2a+ (ÖN KAYIT DIŞI, keşif) — Çekirdek v2: donmuş V5-A çekirdeğinin (2.800p) ara-iz gözetimli ince ayarı.

Teşhis (diag_core.py, doğrulama kümesi): oracle paketlerle bile hataların TAMAMI ELSE içeren programlarda; ilk sapma
derinlik-1 IF gövdesindeki yazmalar (yürütülmesi gereken yazmanın bulanık yapılması / maskeli dalın yazması).
Mimari kesin çözümü taşıyabilir (4 durumlu yığın: kök, then-aktif, then-pasif, ebeveyn-pasif) — sorun eğitim.

GÜNCELLEME (kapsamlı test, exh): aritmetik (SET/COPY/SWAP/ADD/SUB/ADDI) 0..63'te 4096/4096 KUSURSUZ; kusur YALNIZ
öğrenilmiş karşılaştırıcıda (W_cmp): IF_EQ a==b'de 64/64 yanlış, IF_GT 180/4096 yanlış (düşük-bit farkları). Rastgele
0..15'te eşitlik ~1/16 olduğu için genel ince ayar (ilk deneme, logs/core_v2_generic_STOPPED_s0.log) sinyali bulamadı.
Hedefli reçete (--train_only W_cmp): yalnız karşılaştırıcı (13x3x12) eğitilir; diğer her tensör V5-A'dan donmuş.
Müfredat: eğitim dağılımındaki IF/ELSE bloğu (derinlik 1, ELSE'li), değerler 0..15, eşit/komşu çiftler sık.
GÜNCELLEME 2 (dump_core_tables.py): V5-A kontrol yığını kanonik değil (IF_EQ kök-dışı üstte "güncelle", ENDIF yalnız
s0'da pop, pasif durum s1'in exec kapısı 0,138 -> maskeli dallar %14 sızar). Doymuş tablolar (inv_t=12) gradyanla
düzelmedi (2 durdurulmuş deneme loglarda). Reçete 3 (--reinit cf): W_cmp + kontrol yığını (W_act/W_push/W_upd/
exec_head) V5-A başlangıç dağılımıyla RASTGELE yeniden başlatılır ve V5-A'nın tavlamasıyla (1,5 -> 12) iz-gözetimli
öğrenilir; aritmetik tablolar (W_fwd, sel_imm, write_logits; 0..63'te kusursuz) donmuş.
Genelleme sınavı: 0..63 tüm 4096 çift (eğitimde 16..63 hiç yok; bit-paylaşımlı otomat genellemeli).

Reçete: aynı mimari ve aynı inv_t=12 (çıkarımla birebir), V5-A ağırlıklarından başlat, her olaydan SONRAKİ yazmaç
bitlerine NLL (oracle izi). Veri: YALNIZ eğitim dağılımı (derinlik-1 IF/ELSE, L 4..16, sabitler 0..15; yapısal
aileler/derinlik-2, 16..63 değerleri, uzun programlar YOK) — böylece len/struct/num yine OOD kalır.
Tohum uzayı SEED_CORE (eğitim/doğrulama/test tohumlarından ayrık). Seçim: yalnız doğrulama kümesi.
Çıktı: E:\cinar_cikti\v5_2\core_v2_s{seed}.pt (V5-A ağırlığına dokunulmaz).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")), r"E:\code\turkce_llm\tok"]
from research.v5.v5g_bridge.bridge import DigitTokenizer, NUM_BITS  # noqa: E402
from research.v5.v5a_execution.oracle import (Instr, OP2ID, ProgramSample, _rand_arith_instr, execute_oracle,  # noqa: E402
                                              hash_program, sample_random_program)
from research.v5.v5g_bridge.bridge import (NUM_OPS, _CTRL_DST0, _CTRL_SRC0, _USES_DST, _USES_IMM, _USES_S1,  # noqa: E402
                                           _USES_S2)
from research.v5_2 import v52_data as D  # noqa: E402
from research.v5_2.v52_model import BackEnd, OUT_W, R_MAX, StatefulCore, oracle_packets52  # noqa: E402

RES_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "v5_2", "v52a_plus")
SEED_CORE = 7_300_000


def compact(b, P):
    """Olay konumlarını sıkıştır: (B,K,...) paketler + geçerlilik."""
    sel = (b["op"] > 0) & (b["valid"] > 0)
    rows = [torch.nonzero(r).flatten().tolist() for r in sel]
    B = len(rows)
    K = max(1, max(len(r) for r in rows))
    idx = torch.zeros(B, K, dtype=torch.long)
    vc = torch.zeros(B, K)
    for i, r in enumerate(rows):
        idx[i, :len(r)] = torch.tensor(r)
        vc[i, :len(r)] = 1.0
    Pc = {}
    for k in ("op", "dst", "src1", "src2"):
        Pc[k] = P[k].gather(1, idx.view(B, K, 1).expand(B, K, P[k].shape[-1]))
    Pc["imm"] = P["imm"].gather(1, idx.view(B, K, 1, 1).expand(B, K, NUM_BITS, 2))
    return Pc, vc, rows


def trace_targets(samples, K):
    """(B,K,R,6) oracle bitleri + (B,K) maske. Kullanılmayan yazmaçlar 0 kalmalı."""
    B = len(samples)
    tgt = torch.zeros(B, K, R_MAX, NUM_BITS, dtype=torch.long)
    m = torch.zeros(B, K)
    for i, s in enumerate(samples):
        for k, regs in enumerate(s.trace[:K]):
            for r, v in enumerate(regs):
                for j in range(NUM_BITS):
                    tgt[i, k, r, j] = (v >> j) & 1
            m[i, k] = 1.0
    return tgt, m


def cmp_targets(samples, K):
    """P2 (H4): IF adımlarında karşılaştırma sonucu etiketi 0=EŞİT, 1=BÜYÜK, 2=KÜÇÜK (adım ÖNCESİ yazmaçlar) + maske. Yalnız eğitim."""
    B = len(samples)
    tgt = torch.zeros(B, K, dtype=torch.long)
    m = torch.zeros(B, K)
    for i, s in enumerate(samples):
        prev = [0] * s.n_regs
        for k, ins in enumerate(s.instrs[:K]):
            if ins.op in (OP2ID["IF_GT"], OP2ID["IF_EQ"]):
                a, b = prev[ins.src1], prev[ins.src2]
                tgt[i, k] = 0 if a == b else (1 if a > b else 2)
                m[i, k] = 1.0
            prev = s.trace[k]
    return tgt, m


def smooth(P, eps):
    if eps <= 0:
        return P
    out = {}
    for k, v in P.items():
        if k == "q":
            out[k] = v
            continue
        out[k] = (1 - eps) * v + eps / v.shape[-1]
    return out


def direct_packets(progs):
    """pack52+oracle_packets52 ile birebir aynı çağrı kuralı (kullanılmayan alan -> 0), render'sız."""
    B = len(progs)
    K = max(len(p) for p in progs)
    P = {"op": torch.zeros(B, K, NUM_OPS), "dst": torch.zeros(B, K, R_MAX), "src1": torch.zeros(B, K, R_MAX),
         "src2": torch.zeros(B, K, R_MAX), "imm": torch.zeros(B, K, NUM_BITS, 2)}
    vc = torch.zeros(B, K)
    for i, p in enumerate(progs):
        for k, ins in enumerate(p):
            o = ins.op
            P["op"][i, k, o] = 1
            P["dst"][i, k, ins.dst if (o in _USES_DST or o in _CTRL_DST0) else 0] = 1
            P["src1"][i, k, ins.src1 if (o in _USES_S1 or o in _CTRL_SRC0) else 0] = 1
            P["src2"][i, k, ins.src2 if (o in _USES_S2 or o in _CTRL_SRC0) else 0] = 1
            im = ins.imm if o in _USES_IMM else 0
            for j in range(NUM_BITS):
                P["imm"][i, k, j, (im >> j) & 1] = 1
            vc[i, k] = 1
    return P, vc


def sample_cmp_program(rng: random.Random, n_regs: int = 4, eq_frac: float = 0.35) -> ProgramSample:
    """Karşılaştırma müfredatı (eğitim dağılımı içinde): SET s1=a, SET s2=b, [0..2 aritmetik], IF a?b, X, ELSE, Y, ENDIF, [0..3]."""
    a = rng.randint(0, 15)
    u = rng.random()
    b = a if u < eq_frac else (min(15, max(0, a + rng.choice((-1, 1)))) if u < eq_frac + 0.3 else rng.randint(0, 15))
    s1, s2 = rng.sample(range(n_regs), 2)
    ins = [Instr(OP2ID["SET"], dst=s1, imm=a), Instr(OP2ID["SET"], dst=s2, imm=b)]
    others = [r for r in range(n_regs) if r not in (s1, s2)]
    for _ in range(rng.randint(0, 2)):
        ins.append(Instr(OP2ID["SET"], dst=rng.choice(others), imm=rng.randint(0, 15)))
    op_if = OP2ID["IF_GT"] if rng.random() < 0.5 else OP2ID["IF_EQ"]
    ins += [Instr(op_if, src1=s1, src2=s2), _rand_arith_instr(rng, n_regs, 0, 15, False), Instr(OP2ID["ELSE"]),
            _rand_arith_instr(rng, n_regs, 0, 15, False), Instr(OP2ID["ENDIF"])]
    for _ in range(rng.randint(0, 3)):
        ins.append(_rand_arith_instr(rng, n_regs, 0, 15, False))
    tr, em = execute_oracle(ins, n_regs)
    q = rng.randrange(n_regs)
    return ProgramSample(ins, n_regs, tr, em, q, tr[-1][q], "cmp_curriculum", hash_program(ins, n_regs))


@torch.no_grad()
def exhaustive_cmp(core, hi: int = 64) -> dict:
    """a,b in 0..hi-1: SET r1=a, SET r2=b, IF r1?r2, SET r3=5, ELSE, SET r3=9, ENDIF -> r3."""
    S, E = OP2ID["SET"], OP2ID
    out = {}
    for opn in ("IF_GT", "IF_EQ"):
        progs, want = [], []
        for a in range(hi):
            for b in range(hi):
                p = [Instr(S, dst=1, imm=a), Instr(S, dst=2, imm=b), Instr(E[opn], src1=1, src2=2),
                     Instr(S, dst=3, imm=5), Instr(E["ELSE"]), Instr(S, dst=3, imm=9), Instr(E["ENDIF"])]
                progs.append(p)
                want.append(5 if ((a > b) if opn == "IF_GT" else (a == b)) else 9)
        bad = 0
        for i in range(0, len(progs), 512):
            P, vc = direct_packets(progs[i:i + 512])
            tr, _ = core.run(P, vc)
            regs = tr[:, -1].view(-1, R_MAX, NUM_BITS, 2).argmax(-1)[:, 3]
            got = (regs * (2 ** torch.arange(NUM_BITS))).sum(-1).tolist()
            bad += sum(1 for j, g in enumerate(got) if g != want[i + j])
        out[f"{opn}_wrong_of_{hi * hi}"] = bad
    return out


def run_grad(core, Pc, vc):
    return StatefulCore.run.__wrapped__(core, Pc, vc, None)


@torch.no_grad()
def val_eval(core, tk, regimes, n, split="val"):
    core.eval()
    res = {}
    for reg in regimes:
        for fmt in D.FMTS:
            ok = 0
            samples = D.eval_set(split, reg, fmt, n)
            for off in range(0, n, 64):
                ss = samples[off:off + 64]
                b = D.pack52([D.render52(s, fmt, tk) for s in ss])
                Pc, vc, rows = compact(b, oracle_packets52(b))
                tr, _ = core.run(Pc, vc)
                for i, s in enumerate(ss):
                    k = len(rows[i]) - 1
                    bits = tr[i, k].view(R_MAX, NUM_BITS, 2).argmax(-1)[s.query_reg]
                    ok += int(int((bits * (2 ** torch.arange(NUM_BITS))).sum()) == s.target)
            res[f"{fmt}_{reg}"] = round(100 * ok / n, 2)
    core.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--B", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--eps_max", type=float, default=0.05)
    ap.add_argument("--log_every", type=int, default=250)
    ap.add_argument("--n_val", type=int, default=128)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--train_only", default="W_cmp", help="virgüllü parametre adı önekleri; 'all' = hepsi")
    ap.add_argument("--cmp_frac", type=float, default=0.6)
    ap.add_argument("--tag", default="")
    ap.add_argument("--cmp_sup", type=float, default=0.0, help="P2 H4: karşılaştırıcı sonucu gözetim ağırlığı (yalnız eğitim)")
    ap.add_argument("--cmp_msb_first", type=int, default=0, help="P2 keşif H3: karşılaştırma taraması MSB->LSB")
    ap.add_argument("--tie_cmp", type=int, default=0, help="P2 keşif: IF_EQ ile IF_GT karşılaştırıcı tablosunu paylaşır")
    ap.add_argument("--eq_frac", type=float, default=0.35, help="karşılaştırma müfredatında a==b oranı (v2: 0,35)")
    ap.add_argument("--local_frames", type=int, default=0, help="V5.2b keşif: eylem/itme ebeveyni okumaz (kök bağlamı)")
    ap.add_argument("--product_exec", type=int, default=0, help="V5.2b keşif: VE-monoidi yığın (exec = Π çerçeve kapıları)")
    ap.add_argument("--restart", type=int, default=0, help="yeniden başlatma indeksi (init üreteci 4242+seed+1000*r)")
    ap.add_argument("--reinit", default="", help="'cf': W_cmp + cf_stack rastgele yeniden başlat (V5-A init dağılımı)")
    ap.add_argument("--inv_t_lo", type=float, default=3.0, help="eğitim sıcaklığı tavlaması lo->12 (değerlendirme hep 12)")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    tk = DigitTokenizer()
    core = BackEnd("bridge").core
    if a.reinit == "cf":
        g = torch.Generator().manual_seed(4_242 + a.seed + 1_000 * a.restart)
        with torch.no_grad():
            core.W_cmp.copy_(torch.randn(core.W_cmp.shape, generator=g) * 0.2)
            for nm in ("W_act", "W_push", "W_upd"):
                t = getattr(core.cf_stack, nm)
                t.copy_(torch.randn(t.shape, generator=g) * 0.2)
            core.cf_stack.exec_head.weight.zero_()
            core.cf_stack.exec_head.weight[0, 0] = 2.0
            core.cf_stack.exec_head.bias.zero_()
    train_names = []
    for n_, p in core.named_parameters():
        on = a.train_only == "all" or any(n_.startswith(x) for x in a.train_only.split(","))
        p.requires_grad_(on)
        if on:
            train_names.append(n_)
    print("eğitilen:", train_names, sum(p.numel() for p in core.parameters() if p.requires_grad), flush=True)
    core.snap = False
    core.product_exec = bool(a.product_exec)
    core.local_frames = bool(a.local_frames)
    core.tie_cmp = bool(a.tie_cmp)
    core.cmp_msb_first = bool(a.cmp_msb_first)
    core.record_cmp = a.cmp_sup > 0
    core.to(dev).train()
    opt = torch.optim.AdamW([p for p in core.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    regs_val = ["iid", "len32", "len64"]
    hist = [{"step": 0, "val": val_eval(core, tk, regs_val, a.n_val), "exh16": exhaustive_cmp(core, 16)}]
    print("st=0 VAL", hist[0]["val"], hist[0]["exh16"], flush=True)
    best = (sum(hist[0]["val"].values()) - sum(hist[0]["exh16"].values()), 0, {k: v.detach().clone() for k, v in core.state_dict().items()})
    t0 = time.time()
    for st in range(1, a.steps + 1):
        rng = random.Random(SEED_CORE + 1_000_003 * a.seed + st)
        L = rng.randint(4, 16)
        fmt = D.FMTS[st % 2]
        n_cmp = int(round(a.B * a.cmp_frac))
        ss = [sample_cmp_program(rng, eq_frac=a.eq_frac) for _ in range(n_cmp)]
        ss += [sample_random_program(rng, n_regs=4, length=L, val_lo=0, val_hi=15, allow_branch=True,
                                     include_mul_mod=False) for _ in range(a.B - n_cmp)]
        Pc, vc = direct_packets([s.instrs for s in ss])
        Pc = smooth(Pc, rng.uniform(0, a.eps_max))
        Pc = {k: v.to(dev) for k, v in Pc.items()}
        frac = min(1.0, st / (0.8 * a.steps))
        core.inv_t = a.inv_t_lo + (12.0 - a.inv_t_lo) * frac      # doymuş kapılardan gradyan geçsin
        tr, st_out = run_grad(core, Pc, vc.to(dev))
        core.inv_t = 12.0
        K = tr.shape[1]
        tgt, m = trace_targets(ss, K)
        logp = tr.view(a.B, K, R_MAX, NUM_BITS, 2).clamp_min(1e-6).log()
        nll = -logp.gather(-1, tgt.to(dev).unsqueeze(-1)).squeeze(-1)          # (B,K,R,6)
        loss = (nll.sum((-1, -2)) * m.to(dev)).sum() / m.sum()     # program-adım başına toplam bit NLL
        if a.cmp_sup > 0:
            ct, cm = cmp_targets(ss, K)
            lp_c = st_out["cmp"].clamp_min(1e-6).log().gather(-1, ct.to(dev).unsqueeze(-1)).squeeze(-1)
            loss = loss + a.cmp_sup * (-(lp_c * cm.to(dev)).sum() / cm.sum().clamp_min(1.0))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0)
        opt.step()
        if st % 50 == 0:
            print(f"  st={st} loss={loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
        if st % a.log_every == 0 or st == a.steps:
            v = val_eval(core, tk, regs_val, a.n_val)
            e16 = exhaustive_cmp(core, 16)
            hist.append({"step": st, "loss": round(loss.item(), 5), "val": v, "exh16": e16})
            print(f"st={st} VAL", v, e16, flush=True)
            score = sum(v.values()) - sum(e16.values())
            if score > best[0]:
                best = (score, st, {k: t.detach().clone() for k, t in core.state_dict().items()})
    core.load_state_dict(best[2])
    best_e16 = exhaustive_cmp(core, 16)
    full = val_eval(core, tk, ["iid", "len32", "len64", "len128", "struct", "num_arith", "num_held"], a.n_val)
    e64 = exhaustive_cmp(core, 64)
    print("BEST step", best[1], "VAL full", full, "EXH64", e64, flush=True)
    os.makedirs(OUT_W, exist_ok=True)
    os.makedirs(RES_DIR, exist_ok=True)
    path = os.path.join(OUT_W, f"core_v2{a.tag}_s{a.seed}.pt")
    torch.save({"state_dict": {k: v.cpu() for k, v in core.state_dict().items()}, "args": vars(a),
                "best_step": best[1], "val_full": full, "exh64": e64}, path)
    json.dump({"args": vars(a), "trained": train_names, "history": hist, "best_step": best[1], "val_full": full,
               "exh64_generalization": e64, "best_exh16": best_e16, "restart": a.restart,
               "criterion_met": sum(best_e16.values()) == 0,
               "elapsed_s": round(time.time() - t0, 1), "weights": path},
              open(os.path.join(RES_DIR, f"core_v2{a.tag}_s{a.seed}.json"), "w", encoding="utf-8"), indent=1)
    print("SAVED", path)


if __name__ == "__main__":
    main()
