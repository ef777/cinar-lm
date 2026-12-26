r"""P3c-b eğitimi + değerlendirme (ön kayıt research/v5_2/p3c/DESIGN_P3c_b.md). LM 161M DONMUŞ; ayrıştırıcı yalnız parse
kaybıyla (çekirdekten gradyan yok); okuma MLP'si altın değerle; çekirdek + REM + W_pc (P3c-a) donmuş.

Varyantlar (aynı batch, aynı LM özellikleri, eşit parametre):
  bridge — ParserC + BackEndC(ProgramCore8)
  noproc — ayrı ParserC + çekirdeksiz okuma (cevap kaybı ayrıştırıcıya akar) = eşit bütçeli kontrol
  bridge@oracle (yalnız değerlendirme) — derleyici etiket paketleri (tavan)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")), r"E:\code\turkce_llm\tok"]
from research.v5.v5g_bridge.bridge import DigitTokenizer  # noqa: E402
from research.v5_2 import v52_data as D  # noqa: E402
from research.v5_2.p3_program.p3_core import load_core  # noqa: E402
from research.v5_2.p3c import isa8 as I  # noqa: E402
from research.v5_2.p3c import p3c_data as C  # noqa: E402
from research.v5_2.p3c.core8 import ProgramCore8, RemAutomaton, bits_table, values8  # noqa: E402
from research.v5_2.p3c.p3c_model import MODV, BackEndC, ParserC, parse_loss_c  # noqa: E402
from research.v5_2.train_v52a import (VERI_DIR, answer_logits, answer_rows, gate_loss, gen_correct, load_lm, lr_at,  # noqa: E402
                                      sha256_file)
from research.v5_2.v52_model import LM_CKPT, LM_SHA256, lm_features  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "v5_2", "p3c", "p3c_b")
OUT = r"E:\cinar_cikti\v5_2\p3c"
CORE = r"E:\cinar_cikti\v5_2\core_v2_p2h4_s0.pt"


def oracle_P(b):
    op = b["op"].clamp_min(0)
    P = {"op": F.one_hot(op, I.N_OPS).float()}
    for k in ("dst", "src1", "src2"):
        P[k] = F.one_hot(b[k].clamp_min(0), I.R).float()
    P["loop"] = F.one_hot(b["loop"].clamp_min(0), 2).float()
    P["imm"] = bits_table(I.MOD, I.BITS).to(op.device)[b["imm"].clamp_min(0)]
    return P


def gold_pval(b, dev):
    """Cevap konumlarında altın değerin tek-sıcak dağılımı (eğitim: okuma MLP'si)."""
    B, T = b["ids"].shape
    pv = torch.zeros(B, T, MODV, device=dev)
    tgt = (b["target"] % MODV).to(dev)
    pv[:, :, :] = F.one_hot(tgt, MODV).float().unsqueeze(1)
    return pv


def build_prog(w_pc_path: str, rem_path: str):
    core = load_core(CORE, {"product_exec": True, "local_frames": True})
    rem = RemAutomaton(0)
    rem.load_state_dict(torch.load(rem_path, map_location="cpu", weights_only=False)["state_dict"])
    w = torch.load(w_pc_path, map_location="cpu", weights_only=False)["W_pc"]
    return ProgramCore8(core, N=64, w_pc_init=w, rem=rem).eval()


@torch.no_grad()
def evaluate(LM, P, Pn, BE, BEn, tk, dev, split, n, oracle=True, fams=I.FAMS, oods=(False, True), bs=16):
    for m in (P, Pn, BE, BEn):
        m.eval()
    res = {"bridge": {}, "noproc": {}}
    if oracle:
        res["bridge@oracle"] = {}
        res["lm_only"] = {}
    for ood in oods:
        for f in fams:
            key = f"{'ood' if ood else 'iid'}_f{f}"
            items = C.eval_items_c(split, ood, f, n, tk)
            cnt = {k: [0, 0, 0, 0, 0] for k in res}       # gen, reg, seg, halt, ovf
            for off in range(0, n, bs):
                bc = C.pack_c(items[off:off + bs])
                b = D.to_dev(bc, dev)
                B, T = b["ids"].shape
                rows = answer_rows(bc["y"]).to(dev)
                y_rows = b["y"].reshape(-1).index_select(0, rows)
                row_sample = rows // T
                with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "xpu")):
                    z, feats = lm_features(LM, b["ids"])
                    a, lg = P(feats, b["valid"])
                    an, lgn = Pn(feats, b["valid"])
                for name in res:
                    if name == "lm_only":
                        inj = torch.zeros_like(z)
                    elif name == "noproc":
                        inj, _ = BEn(an, lgn, b["valid"])
                    else:
                        Pk = oracle_P(b) if name.endswith("@oracle") else BE.packets(lg)
                        o, n_ev, ovf = BE.run_core(Pk, b["valid"])
                        pv = BE.value_dist(o["M"], F.softmax(lg["q"].float() * 12.0, -1) if not name.endswith("@oracle")
                                           else F.one_hot(b["query"], I.R).float().unsqueeze(1).expand(B, T, I.R))
                        got = values8(o["M"]).gather(1, b["query"].view(-1, 1)).squeeze(1)
                        cnt[name][1] += int((got == b["target"]).sum())
                        cnt[name][3] += int((o["halted"] > 0.5).sum())
                        cnt[name][4] += int(ovf.sum())
                        inj, _ = BE(a, lg, b["valid"], p_val=pv)
                    ok = gen_correct(answer_logits(LM, z, inj, rows), y_rows, row_sample, B)
                    cnt[name][0] += int(ok.sum())
                    if name in ("bridge", "noproc"):
                        lgx = lg if name == "bridge" else lgn
                        v = b["valid"] > 0
                        okp = ((lgx["op"].argmax(-1) == b["op"].clamp_min(0)) | (b["op"] < 0)).all(-1).all(-1)
                        for k_ in ("dst", "src1", "src2", "loop"):
                            okp &= ((lgx[k_].argmax(-1) == b[k_]) | (b[k_] < 0)).all(-1).all(-1)
                        cnt[name][2] += int(okp.sum())
            for name in res:
                res[name][key] = round(100.0 * cnt[name][0] / n, 2)
                if name not in ("noproc", "lm_only"):
                    res[name][f"reg_{key}"] = round(100.0 * cnt[name][1] / n, 2)
                    res[name][f"halt_{key}"] = round(100.0 * cnt[name][3] / n, 2)
                    res[name][f"ovf_{key}"] = cnt[name][4]
                if name in ("bridge", "noproc"):
                    res[name][f"seg_{key}"] = round(100.0 * cnt[name][2] / n, 2)
    for m in (P, Pn, BE, BEn):
        m.train()
    return res


@torch.no_grad()
def lm_preservation(LM, P, BE, dev, n_batch: int = 24, B: int = 8, T: int = 256) -> dict:
    """Eşleştirilmiş Türkçe val BPB (köprü KAPALI = saf LM; AÇIK = ayrıştırıcı+çekirdek+kapılı enjeksiyon) + kapı etkinliği."""
    import math
    val_arr = np.memmap(os.path.join(VERI_DIR, "temiz_tr_val.u16"), dtype=np.uint16, mode="r")
    with np.load(r"E:\code\dusun\veri\dusun_veri.npz") as zf:
        pb = zf["bayt"].astype(np.int64)
    P.eval(); BE.eval()
    n_off = n_on = 0.0
    nbytes = 0
    g_sum = g_hi = ev = n_tok = 0.0
    for i in range(n_batch):
        s0 = i * B * T
        xb = torch.tensor(np.stack([val_arr[s0 + j * T:s0 + (j + 1) * T + 1].astype(np.int64) for j in range(B)]), device=dev)
        x, yv = xb[:, :-1], xb[:, 1:]
        valid = torch.ones(x.shape, device=dev)
        with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "xpu")):
            z, feats = lm_features(LM, x)
            a, lg = P(feats, valid)
        Pk = BE.packets(lg)
        o, _n, _ovf = BE.run_core(Pk, valid, cap_steps=256)
        pv = BE.value_dist(o["M"], F.softmax(lg["q"].float() * 12.0, -1))
        inj, aux = BE(a, lg, valid, p_val=pv)
        lo = LM.cik(LM.s(z.float()))
        ln = LM.cik(LM.s(z.float() + inj.float()))
        n_off += float(F.cross_entropy(lo.float().flatten(0, 1), yv.flatten(), reduction="sum"))
        n_on += float(F.cross_entropy(ln.float().flatten(0, 1), yv.flatten(), reduction="sum"))
        nbytes += int(pb[np.clip(yv.cpu().numpy(), 0, len(pb) - 1)].sum())
        g = torch.sigmoid(aux["gate_logit"].float())
        g_sum += float(g.sum()); g_hi += float((g > 0.5).float().sum())
        ev += float((lg["op"].argmax(-1) != 0).any(-1).float().sum()); n_tok += x.numel()
    P.train(); BE.train()
    f = lambda v: round((v / max(1, nbytes)) / math.log(2.0), 4)
    return {"bpb_off": f(n_off), "bpb_on": f(n_on), "delta": round(f(n_on) - f(n_off), 4), "gate_mean": round(g_sum / n_tok, 6),
            "gate_open_frac": round(g_hi / n_tok, 6), "event_tok_frac": round(ev / n_tok, 6), "n_tokens": int(n_tok)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch_size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lit_frac", type=float, default=0.25)
    ap.add_argument("--n_tr_neg", type=int, default=6)
    ap.add_argument("--n_nl_neg", type=int, default=6)
    ap.add_argument("--W", type=int, default=256)
    ap.add_argument("--log_every", type=int, default=250)
    ap.add_argument("--n_val", type=int, default=32)
    ap.add_argument("--n_test", type=int, default=256)
    ap.add_argument("--w_pc", required=True)
    ap.add_argument("--rem", required=True)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--eval_test", type=int, default=1)
    ap.add_argument("--tag", default="")
    ap.add_argument("--lm_pres_batches", type=int, default=24)
    ap.add_argument("--n_val_full", type=int, default=64)
    ap.add_argument("--eval_only", type=int, default=0, help="1: eğitim yok; kayıtlı ağırlıktan, eksik değerlendirme aşamalarını tamamla")
    args = ap.parse_args()
    dev = torch.device(args.device)
    bf16 = dev.type == "xpu"
    torch.manual_seed(args.seed)
    tk = DigitTokenizer()
    sha = sha256_file(LM_CKPT)
    assert sha == LM_SHA256, sha
    cfg, LM = load_lm(dev, T_max=2048)
    LM.eval()
    for q in LM.parameters():
        q.requires_grad_(False)
    d_lm, n_feats = cfg["d"], cfg["n"] + 2
    torch.manual_seed(11_000 + args.seed)
    P = ParserC(d_lm, n_feats, W=args.W).to(dev)
    Pn = ParserC(d_lm, n_feats, W=args.W).to(dev)
    prog = build_prog(args.w_pc, args.rem).to(dev)
    BE = BackEndC("bridge", d=P.d, d_lm=d_lm, prog=prog).to(dev)
    BEn = BackEndC("noproc", d=P.d, d_lm=d_lm).to(dev)
    groups = {"P": list(P.parameters()) + list(BE.r_in.parameters()) + list(BE.r_out.parameters()) + list(BE.gate.parameters()),
              "Pn": list(Pn.parameters()) + list(BEn.parameters())}
    opts = {k: torch.optim.AdamW(v, lr=args.lr, weight_decay=0.01) for k, v in groups.items()}
    n_par = {k: sum(q.numel() for q in v) for k, v in groups.items()}
    print(f"=== P3c-b seed={args.seed} steps={args.steps} W={args.W} | LM DONMUŞ (sha ok) | {n_par} | w_pc={args.w_pc} ===", flush=True)
    eg_arr = np.memmap(os.path.join(VERI_DIR, "temiz_tr_egitim.u16"), dtype=np.uint16, mode="r")
    rng_neg = random.Random(D.SEED_TRAIN + 991 + 7_919 * args.seed)
    t0 = time.time()
    hist = []
    run_name = f"p3c_b{args.tag}_s{args.seed}"
    part_path = os.path.join(RES, f"{run_name}.partial.json")
    for st in range(1, (0 if args.eval_only else args.steps) + 1):
        for o in opts.values():
            for g in o.param_groups:
                g["lr"] = lr_at(st, args.steps, args.lr)
        items = C.train_batch_c(args.seed, st, args.batch_size, tk, args.lit_frac)
        bc = C.pack_c(items)
        rows = answer_rows(bc["y"])
        b = D.to_dev(bc, dev)
        rows_d = rows.to(dev)
        y_rows = b["y"].reshape(-1).index_select(0, rows_d)
        negs = D.turkish_seqs(rng_neg, eg_arr, args.n_tr_neg, 256) + D.nl_qa_seqs(rng_neg, tk.tok, args.n_nl_neg)
        nb = D.to_dev(C.pack_neg_c(negs), dev)
        with torch.no_grad(), torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
            z, feats = lm_features(LM, b["ids"])
            _zn, feats_n = lm_features(LM, nb["ids"])
        for o in opts.values():
            o.zero_grad(set_to_none=True)
        logs = {}
        with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
            loss = 0.0
            for name, p, be in (("bridge", P, BE), ("noproc", Pn, BEn)):
                a, lg = p(feats, b["valid"])
                an, lgn = p(feats_n, nb["valid"])
                lp = parse_loss_c(lg, b, neg_idx=BE.neg_idx) + parse_loss_c(lgn, nb, digit_w=0.0, neg_idx=BE.neg_idx)
                inj, aux = be(a, lg, b["valid"], p_val=gold_pval(b, dev) if name == "bridge" else None)
                l_ans = F.cross_entropy(answer_logits(LM, z, inj, rows_d).float(), y_rows)
                g_n = be.gate((an.detach() if name == "bridge" else an).float()).squeeze(-1)
                l_g = gate_loss(aux["gate_logit"], b["gate_t"]) + gate_loss(g_n, nb["gate_t"])
                loss = loss + lp + l_ans + l_g
                logs[f"parse_{name}"] = float(lp.detach())
                logs[f"ans_{name}"] = float(l_ans.detach())
        if torch.isfinite(loss):
            loss.backward()
            for k, ps in groups.items():
                nn.utils.clip_grad_norm_(ps, 1.0)
            for o in opts.values():
                o.step()
        else:
            print(f"  [UYARI] st={st} sonlu olmayan kayıp", flush=True)
        if st % 50 == 0 or st == 1:
            print(f"  st={st:5d}/{args.steps} ({time.time() - t0:7.1f}s) " + " ".join(f"{k}={v:.3f}" for k, v in logs.items()), flush=True)
        if st % args.log_every == 0:
            ev = evaluate(LM, P, Pn, BE, BEn, tk, dev, "val", args.n_val, oracle=False, oods=(False,))
            for k, v in ev.items():
                print(f"      VAL {k:8s} {v}", flush=True)
            hist.append({"step": st, "losses": logs, "val": ev})
    el = round(time.time() - t0, 1)
    os.makedirs(RES, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    ck_path = os.path.join(OUT, run_name + ".pt")
    if args.eval_only:
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        P.load_state_dict(ck["P"])
        Pn.load_state_dict(ck["Pn"])
        BEn.load_state_dict(ck["BEn"])
        miss, unexp = BE.load_state_dict(ck["BE"], strict=False)
        assert not unexp and all(k.startswith("prog.") for k in miss), (miss, unexp)
        out = json.load(open(part_path, encoding="utf-8")) if os.path.exists(part_path) else \
            {"phase": "P3c-b", "seed": args.seed, "args": ck["args"], "params_trainable": n_par, "history": None, "lm_sha256": sha}
        out.setdefault("eval_resumes", 0)
        out["eval_resumes"] += 1
        print(f"=== yalnız-değerlendirme (devam #{out['eval_resumes']}) ===", flush=True)
    else:
        torch.save({"P": P.state_dict(), "Pn": Pn.state_dict(), "BE": {k: v for k, v in BE.state_dict().items() if not k.startswith("prog.")},
                    "BEn": BEn.state_dict(), "args": vars(args), "lm_sha256": sha}, ck_path)
        out = {"phase": "P3c-b", "seed": args.seed, "args": vars(args), "params_trainable": n_par, "elapsed_s": el, "history": hist,
               "lm_sha256": sha}

    def dump_partial():
        json.dump(out, open(part_path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)

    dump_partial()
    t1 = time.time()
    # Aşama aşama değerlendirme (XPU segfault'una karşı): her aşamadan sonra kısmi JSON; --eval_only eksikleri tamamlar.
    if "val_full" not in out:
        out["val_full"] = evaluate(LM, P, Pn, BE, BEn, tk, dev, "val", args.n_val_full)
        print("VAL_FULL", json.dumps(out["val_full"], ensure_ascii=False), flush=True)
        dump_partial()
    if args.eval_test:
        out.setdefault("test", {})
        out.setdefault("test_parts_done", [])
        for o_ in (False, True):
            for f in I.FAMS:
                pk = f"{'ood' if o_ else 'iid'}_f{f}"
                if pk in out["test_parts_done"]:
                    continue
                r = evaluate(LM, P, Pn, BE, BEn, tk, dev, "test", args.n_test, fams=(f,), oods=(o_,))
                for var, m in r.items():
                    out["test"].setdefault(var, {}).update(m)
                out["test_parts_done"].append(pk)
                print(f"TEST part {pk}: " + json.dumps({v: m.get(pk) for v, m in r.items()}), flush=True)
                dump_partial()
        for k, v in out["test"].items():
            print(f"TEST {k:14s} {v}", flush=True)
        if "test_code_in_train_sampled" not in out:
            tr = set()
            for st in range(1, args.steps + 1, 3):
                tr.update(it.code for it in C.train_batch_c(args.seed, st, args.batch_size, tk, args.lit_frac))
            out["test_code_in_train_sampled"] = {f"{'ood' if o_ else 'iid'}_f{f}": sum(s.code in tr for s in I.v4_set("test", o_, f, args.n_test))
                                                 for f in I.FAMS for o_ in (False, True)}
            dump_partial()
    if args.lm_pres_batches > 0 and "lm_preservation" not in out:
        out["lm_preservation"] = lm_preservation(LM, P, BE, dev, n_batch=args.lm_pres_batches)
        print("LM_PRESERVATION", out["lm_preservation"], flush=True)
        dump_partial()
    out["eval_elapsed_s"] = round(time.time() - t1, 1)
    json.dump(out, open(os.path.join(RES, f"{run_name}.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f">>> P3c-b bitti ({el}s)", flush=True)


if __name__ == "__main__":
    main()
