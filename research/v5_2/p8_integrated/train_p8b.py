r"""P8b: doğal-dil değişken takibi (V4 `nl_vars`) -> 161M CinarV5LM (DONMUŞ) + V5.2a+ köprü. Ön kayıt: DESIGN_P8b.md.

Başlangıç: V5.2a+ (v52p_A_bridge_s{seed}) parser + Horner okuyucu + okuma katmanı + core_v2 (DONMUŞ).
Varyantlar (aynı adımda, aynı LM özellikleri):
  bridge    : ParserP (yalnız parse kaybı) -> core_v2 -> okuma (a.detach())
  randproc  : AYNI ParserP -> rastgele donmuş çekirdek -> okuma (a.detach())        [işlemci gerekliliği]
  noproc_e2e: AYRI ParserP kopyası (aynı başlangıç) + çekirdeksiz okuma; cevap kaybı parser'a AKAR (uçtan uca, eşit bütçe)
Veri: adım başına bv `nl_vars` eğitim sorusu (adlar a–o,t–z; p,q,r,s YOK; 2–5 işlem) + bp V5.2a+ program (unutmayı önler)
      + Türkçe düzyazı ve diğer 5 NL alanı (nl_vars HARİÇ) kapı negatifleri. Test: nlvars_data.eval_items(test).
Çıkarımda harici Python / ayrıştırıcı / oracle YOK (etiketler yalnız eğitim kaybında).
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
from research.v5_2.p8_integrated import nlvars_data as N  # noqa: E402
from research.v5_2.train_v52a import (VERI_DIR, answer_logits, answer_rows, ce_safe, gate_loss, gen_correct,  # noqa: E402
                                      load_lm, lr_at, sha256_file)
from research.v5_2.v52_model import (LM_CKPT, LM_SHA256, MODULUS, NOP, NUM_OPS, OUT_W, RES_ROOT, lm_features,  # noqa: E402
                                     oracle_packets52)
from research.v5_2.v52p_model import BackEndP, ParserP  # noqa: E402
from research.v5_2.p8_integrated.symtab import make_parser_s  # noqa: E402  (Ek 1)
from research.v6 import nlvars_free as FR  # noqa: E402  (V6-0 Ek 7: serbest Türkçe biçimler)
from research.v6 import nlvars_pool as PL  # noqa: E402  (V6-0 Ek 8: bileşimsel ifade havuzu)
from research.v6 import nlvars_frames as FM  # noqa: E402  (V6-0 Ek 10: argüman çerçevesi dilbilgisi, 2–6 değişken)
from research.v6 import nlvars_infl as NI  # noqa: E402  (V6-0 Ek 11: çekim çeşitliliği)
from research.v6 import nlvars_lex as LX  # noqa: E402  (V6-0 Ek 12: geniş fiil sözlüğü)
from research.v6 import nlvars_post as LP  # noqa: E402  (V6-0 Ek 13: Ek 12 verisi, sözcük sonrası çapası)
from research.v6 import nlvars_adapt as LA  # noqa: E402  (V6-0 Ek 14: Ek 12 verisi, uyarlanır çapa)

RES_DIR = os.path.join(RES_ROOT, "p8_integrated")
SPACE_DIGITS = (1009, 422, 431, 444, 485, 499, 583, 616, 674, 825)   # ekintok ' 0'..' 9' (tek token)


def digit_lut(V: int = 64_064) -> torch.Tensor:
    lut = torch.full((V,), -100, dtype=torch.long)
    for d in range(10):
        lut[48 + d] = d
        lut[SPACE_DIGITS[d]] = d
    return lut


def parse_loss_p8b(lg, b, lut, ev_w: float = 10.0, digit_w: float = 1.0) -> torch.Tensor:
    """parse_loss52p ile aynı + rakam yardımcı etiketi ' 0'..' 9' (boşluklu rakam) token'larını da kapsar."""
    w_op = torch.full((NUM_OPS,), float(ev_w), device=lg["op"].device)
    w_op[NOP] = 1.0
    l = (ce_safe(lg["op"], b["op"], weight=w_op) + ce_safe(lg["dst"], b["dst"]) + ce_safe(lg["src1"], b["src1"])
         + ce_safe(lg["src2"], b["src2"]) + ce_safe(lg["q"], b["q_pos"]))
    m = (b["imm_bits"][..., 0] != -100).float()
    if float(m.sum()) > 0:
        pL = lg["imm_L"].float().gather(-1, b["imm"].clamp(0, MODULUS - 1).unsqueeze(-1)).squeeze(-1)
        l = l + (-(pL.clamp_min(1e-6).log()) * m).sum() / m.sum()
    dlab = lut.index_select(0, b["ids"].reshape(-1)).view_as(b["ids"])
    return l + digit_w * ce_safe(lg["digit"], dlab)


def decl_labels(items, bc, n_nl: int) -> torch.Tensor:
    """Ek 1 (yalnız eğitim): nl_vars tanımlarındaki ad token'ı = tanım SET olayının 2 token öncesi (' a' '=' '1'; ', s' de olur)."""
    lab = torch.where(bc["valid"] > 0, 0.0, -100.0)
    for i in range(n_nl):
        r = items[i][0]
        if hasattr(r, "decl_pos"):      # V6-0 Ek 7 serbest biçim: tanım adı konumları üreteçten
            for p in r.decl_pos:
                lab[i, p] = 1.0
            continue
        n_decl = r.text.split(". İşlemler")[0].count("=")
        for k in range(n_decl):
            lab[i, r.ev_pos[k] - 2] = 1.0
    return lab


def decl_loss(logit: torch.Tensor, lab: torch.Tensor, pos_w: float) -> torch.Tensor:
    m = (lab >= 0).float()
    l = F.binary_cross_entropy_with_logits(logit.float(), lab.clamp_min(0.0), reduction="none",
                                           pos_weight=torch.tensor(pos_w, device=logit.device))
    return (l * m).sum() / m.sum().clamp_min(1.0)


def nl_neg_seqs(rng: random.Random, tok, B: int, max_len: int = 192):
    """V4 doğal-dil QA, nl_vars HARİÇ 5 alan (IID, ood=False) — kapı negatifi."""
    from research.v4.v4_lm.nl_tasks import sample_nl_example
    from research.v4.v4_lm.train_small_lm import NL_DOMAINS, encode_qa_pair
    doms = [d for d in NL_DOMAINS if d != "nl_vars"]
    out = []
    for _ in range(B):
        ex = sample_nl_example(rng, doms[rng.randrange(len(doms))], ood=False)
        seq, _ = encode_qa_pair(tok, ex.prompt, ex.answer, max_len=max_len)
        out.append([int(t) for t in seq])
    return out


def load_init(seed: int, d_lm: int, n_feats: int, symtab: int = 0, name_rule: int = 0):
    ckb = torch.load(os.path.join(OUT_W, f"v52p_A_bridge_s{seed}.pt"), map_location="cpu", weights_only=False)
    ckr = torch.load(os.path.join(OUT_W, f"v52p_A_randproc_s{seed}.pt"), map_location="cpu", weights_only=False)
    a = ckb["args"]
    if symtab:   # Ek 1: ParserP ağırlıkları aynen + yeni sembol tablosu (aynı tohumla aynı başlangıç, P ve P2 özdeş)
        def mk_p():
            torch.manual_seed(1_000 + seed)
            return make_parser_s(d_lm, n_feats, {**a, "symtab": symtab, "name_rule": name_rule})
    else:
        mk_p = lambda: ParserP(d_lm=d_lm, n_feats=n_feats, d=a["d_a"], n=a["n_a"])  # noqa: E731
    P, P2 = mk_p(), mk_p()
    psd = {k[len("parser."):]: v for k, v in ckb["bridge"].items() if k.startswith("parser.")}
    for PP in (P, P2):
        miss, unexp = PP.load_state_dict(psd, strict=not symtab)
        assert not unexp and all(k.startswith("symtab.") for k in miss), (miss, unexp)
    BEb = BackEndP("bridge", d=a["d_a"], d_lm=d_lm, core_seed=seed, codec=a.get("codec", "decimal"))
    BEb.load_state_dict({k[len("backend."):]: v for k, v in ckb["bridge"].items() if k.startswith("backend.")}, strict=True)
    BEr = BackEndP("randproc", d=a["d_a"], d_lm=d_lm, core_seed=seed, codec=a.get("codec", "decimal"))
    BEr.load_state_dict({k[len("backend."):]: v for k, v in ckr["bridge"].items() if k.startswith("backend.")}, strict=True)
    BEn = BackEndP("noproc", d=a["d_a"], d_lm=d_lm, core_seed=seed, codec=a.get("codec", "decimal"))
    keep = {k[len("backend."):]: v for k, v in ckb["bridge"].items()
            if k.startswith("backend.") and not k.startswith("backend.core.")}
    miss, unexp = BEn.load_state_dict(keep, strict=False)
    assert not miss and not unexp, (miss, unexp)
    for be in (BEb, BEr):
        for p in be.core.parameters():
            p.requires_grad_(False)
    return a, P, P2, BEb, BEr, BEn


def load_warm(seed: int, d_lm: int, n_feats: int, symtab: int, warm_dir: str, warm_tag: str, name_rule: int = 0):
    """V6-0 sıcak başlangıç: önceki gövdede eğitilmiş P8b köprülerinin TAMAMI (ayrıştırıcı + sembol tablosu + okuyucu +
    arka uç; kontroller kendi ağırlıklarından) katı yüklenir. Mimari, kaydın kendi ayarlarından kurulur."""
    ck = {k: torch.load(os.path.join(warm_dir, f"p8b_{k}{warm_tag}_s{seed}.pt"), map_location="cpu", weights_only=False)
          for k in ("bridge", "randproc", "noproc_e2e")}
    a = dict(ck["bridge"]["args"])
    assert int(a.get("symtab", 0)) == int(symtab), (a.get("symtab"), symtab)

    def mk_p():
        torch.manual_seed(1_000 + seed)
        return make_parser_s(d_lm, n_feats, {**a, "symtab": symtab, "name_rule": name_rule}) if symtab else \
            ParserP(d_lm=d_lm, n_feats=n_feats, d=a["d_a"], n=a["n_a"])

    def part(k, pre):
        return {kk[len(pre):]: v for kk, v in ck[k]["bridge"].items() if kk.startswith(pre)}
    P, P2 = mk_p(), mk_p()
    P.load_state_dict(part("bridge", "parser."), strict=True)
    P2.load_state_dict(part("noproc_e2e", "parser."), strict=True)
    mk_be = lambda kind: BackEndP(kind, d=a["d_a"], d_lm=d_lm, core_seed=seed, codec=a.get("codec", "decimal"))  # noqa: E731
    BEb, BEr, BEn = mk_be("bridge"), mk_be("randproc"), mk_be("noproc")
    BEb.load_state_dict(part("bridge", "backend."), strict=True)
    BEr.load_state_dict(part("randproc", "backend."), strict=True)
    BEn.load_state_dict(part("noproc_e2e", "backend."), strict=True)
    for be in (BEb, BEr):
        for p in be.core.parameters():
            p.requires_grad_(False)
    return a, P, P2, BEb, BEr, BEn


@torch.no_grad()
def eval_nlvars(LM, variants, tok, dev, split: str, regimes, n: int, oracle_for=("bridge",), bs: int = 64, data=None):
    """variants: ad -> (Parser, BackEnd) veya None (LM tek başına, enjeksiyon yok). gen% / reg% / seg%.
    data: soru üreteci modülü (eval_items(tok, split, regime, n)); None = nlvars_data (V6-0 Ek 7: nlvars_free)."""
    for v in variants.values():
        if v is not None:
            v[0].eval(); v[1].eval()
    keys = list(variants) + [k + "@oracle" for k in oracle_for if k in variants]
    res = {k: {} for k in keys}
    for reg in regimes:
        items, skipped = (data or N).eval_items(tok, split, reg, n)
        cnt = {k: [0, 0, 0] for k in keys}
        for off in range(0, n, bs):
            bc = D.pack52(items[off:off + bs])
            rows = answer_rows(bc["y"])
            b = D.to_dev(bc, dev)
            B = b["ids"].shape[0]
            rows_d = rows.to(dev)
            y_rows = b["y"].reshape(-1).index_select(0, rows_d)
            row_sample = rows_d // b["ids"].shape[1]
            tgt = bc["target"]
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "xpu")):
                z, feats = lm_features(LM, b["ids"])
                for name, v in variants.items():
                    if v is None:
                        ok = gen_correct(answer_logits(LM, z, torch.zeros_like(z), rows_d), y_rows, row_sample, B)
                        cnt[name][0] += int(ok.sum())
                        continue
                    p, be = v
                    a, lg = p(feats, b["valid"], ids=b["ids"]) if hasattr(p, "symtab") else p(feats, b["valid"])
                    modes = [(name, None)] + ([(name + "@oracle", oracle_packets52(b))] if name in oracle_for else [])
                    for key, oP in modes:
                        inj, aux = be(a, lg, b["valid"], oracle_P=oP)
                        ok = gen_correct(answer_logits(LM, z, inj, rows_d), y_rows, row_sample, B)
                        cnt[key][0] += int(ok.sum())
                        if "p_val" in aux:
                            pv = aux["p_val"].gather(1, b["cevap"].view(B, 1, 1).expand(B, 1, MODULUS)).squeeze(1)
                            vv = pv.argmax(-1).cpu()
                            sv = torch.where(vv >= 32, vv - 64, vv)
                            cnt[key][1] += int((torch.remainder(sv, 10) == tgt).sum())
                            if oP is None:
                                lab = b["train_ev"].cpu()
                                for i, r in enumerate(aux["ev_rows"]):
                                    cnt[key][2] += int(r == torch.nonzero(lab[i], as_tuple=False).flatten().tolist())
        for k in keys:
            res[k][reg] = round(100.0 * cnt[k][0] / n, 2)
            base = k.split("@")[0]
            if variants.get(base) is not None and variants[base][1].core is not None:
                res[k]["reg_" + reg] = round(100.0 * cnt[k][1] / n, 2)
                if "@" not in k:
                    res[k]["seg_" + reg] = round(100.0 * cnt[k][2] / n, 2)
        res.setdefault("_skipped", {})[reg] = skipped
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--bv", type=int, default=32, help="adım başına nl_vars sorusu")
    ap.add_argument("--bp", type=int, default=16, help="adım başına V5.2a+ programı (unutma önleyici)")
    ap.add_argument("--lr_new", type=float, default=1e-3)
    ap.add_argument("--lr_base", type=float, default=2e-4)
    ap.add_argument("--ev_w", type=float, default=10.0)
    ap.add_argument("--digit_w", type=float, default=1.0)
    ap.add_argument("--lit_frac", type=float, default=0.25)
    ap.add_argument("--neg_w", type=float, default=1.0)
    ap.add_argument("--n_tr_neg", type=int, default=8)
    ap.add_argument("--n_nl_neg", type=int, default=8)
    ap.add_argument("--n_val_log", type=int, default=128)
    ap.add_argument("--log_every", type=int, default=250)
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--symtab", type=int, default=0, help="Ek 1 (1): öğrenilen sabit bellekli sembol tablosu (ParserS); Ek 2 (2): ad-sırası işaretçisi + ad göstergesi girdisi")
    ap.add_argument("--decl_w", type=float, default=1.0, help="Ek 1: tanım (yazma) etiketi BCE ağırlığı")
    ap.add_argument("--warm_dir", default="", help="V6-0: önceki gövdenin P8b köprü klasörü (sıcak başlangıç; boş = V5.2a+ başlangıcı)")
    ap.add_argument("--warm_tag", default="_st2", help="V6-0: sıcak başlangıç kayıtlarının etiketi")
    ap.add_argument("--free_frac", type=float, default=0.0,
                    help="V6-0 Ek 7: adım başına nl_vars sorularının bu kesri serbest Türkçe biçim (nlvars_free F1–F5); 0 = kapalı")
    ap.add_argument("--free_pool", type=int, default=0,
                    help="V6-0 Ek 8 (1): serbest eğitim soruları 5 sabit aile yerine bileşimsel havuzdan (nlvars_pool); doğrulama aynı. "
                         "Ek 9 (2): havuz + olay çapası sözcüğün son tokenında (wordend). Ek 10 (3): çerçeve dilbilgisi (nlvars_frames, 2–6 değişken, wordend); eğitim içi doğrulama V2 ailesi (fr_val_ood) de kaydedilir. Ek 11 (4): Ek 10 üreteci + çekimli havuz (nlvars_infl); eğitim içi doğrulama V3 aileleri (ci_val_ood) de kaydedilir. Ek 12 (5): geniş fiil sözlüğü (nlvars_lex; bütün çekim türleri, önceki tutulan kökler); eğitim içi doğrulama V5 ailesi (lx_val_ood) de kaydedilir. Ek 13 (6): Ek 12 verisinin aynısı, olay çapası sözcükten SONRAKİ tokende (nlvars_post); görülen ailelerin doğrulaması (free_seen_ood, val bölmesi) de kaydedilir. Ek 14 (7): Ek 12 verisinin aynısı, olay yalnız belirsiz kök tokenlarında bir token sağa (nlvars_adapt, ambig_tokens.json); doğrulamalar Ek 13 ile aynı")
    ap.add_argument("--name_rule", type=int, default=0, help="sembol tablosu ad önseli (0: 1–2 harf; 1: 1 harf, sözcük başı, kesmesiz)")
    ap.add_argument("--warm_seed", type=int, default=-1,
                    help="V6-0 Ek 5: sıcak başlangıç kaydının tohumu (-1 = --seed ile aynı; veri sırası her zaman --seed)")
    args = ap.parse_args()
    dev = torch.device(args.device)
    bf16 = dev.type == "xpu"
    tk = DigitTokenizer()
    sha = sha256_file(LM_CKPT)
    assert sha == LM_SHA256, sha
    cfg, LM = load_lm(dev)
    LM.eval()
    for p in LM.parameters():
        p.requires_grad_(False)
    d_lm, n_feats = cfg["d"], cfg["n"] + 2
    if args.warm_dir:
        ws = args.seed if args.warm_seed < 0 else args.warm_seed
        ia, P, P2, BEb, BEr, BEn = load_warm(ws, d_lm, n_feats, args.symtab, args.warm_dir, args.warm_tag, args.name_rule)
        init_from = os.path.join(args.warm_dir, f"p8b_*{args.warm_tag}_s{ws}")
    else:
        ia, P, P2, BEb, BEr, BEn = load_init(args.seed, d_lm, n_feats, args.symtab, args.name_rule)
        init_from = f"v52p_A_bridge_s{args.seed}"
    ia = {**ia, "symtab": args.symtab}
    P, P2, BEb, BEr, BEn = (m.to(dev) for m in (P, P2, BEb, BEr, BEn))
    lut = digit_lut().to(dev)
    tr = lambda m: [p for p in m.parameters() if p.requires_grad]  # noqa: E731
    groups = {
        "parser": [{"params": [p for n_, p in P.named_parameters() if not n_.startswith(("reader.", "symtab."))], "lr": args.lr_base},
                   {"params": list(P.reader.parameters()), "lr": args.lr_base}]
                  + ([{"params": list(P.symtab.parameters()), "lr": args.lr_new}] if args.symtab else []),
        "be_bridge": [{"params": tr(BEb), "lr": args.lr_new}],
        "be_randproc": [{"params": tr(BEr), "lr": args.lr_new}],
        "noproc_e2e": [{"params": [p for n_, p in P2.named_parameters() if not n_.startswith("symtab.")], "lr": args.lr_base},
                       {"params": tr(BEn), "lr": args.lr_new}]
                      + ([{"params": list(P2.symtab.parameters()), "lr": args.lr_new}] if args.symtab else []),
    }
    opts = {k: torch.optim.AdamW(v, weight_decay=0.01) for k, v in groups.items()}
    base_lr = {k: [g["lr"] for g in o.param_groups] for k, o in opts.items()}
    n_par = {k: sum(p.numel() for g in v for p in g["params"]) for k, v in groups.items()}
    print(f"=== P8b seed={args.seed} steps={args.steps} bv={args.bv} bp={args.bp} | LM DONMUŞ (sha ok) | eğitilen {n_par} ===",
          flush=True)
    variants = {"bridge": (P, BEb), "randproc": (P, BEr), "noproc_e2e": (P2, BEn)}
    eg_arr = np.memmap(os.path.join(VERI_DIR, "temiz_tr_egitim.u16"), dtype=np.uint16, mode="r")
    rng_neg = random.Random(N.SEED_TRAIN + 55 + 7_919 * args.seed)
    t0 = time.time()
    hist = []
    for st in range(1, args.steps + 1):
        for k, o in opts.items():
            for g, b0 in zip(o.param_groups, base_lr[k]):
                g["lr"] = lr_at(st, args.steps, b0)
        n_free = int(round(args.bv * args.free_frac))
        items = N.train_items(tk.tok, args.seed, st, args.bv - n_free)
        if n_free:
            if args.free_pool == 7:
                items += LA.train_items(tk.tok, args.seed, st, n_free, name_rule=args.name_rule)
            elif args.free_pool == 6:
                items += LP.train_items(tk.tok, args.seed, st, n_free, name_rule=args.name_rule)
            elif args.free_pool == 5:
                items += LX.train_items(tk.tok, args.seed, st, n_free, name_rule=args.name_rule, wordend=True)
            elif args.free_pool == 4:
                items += NI.train_items(tk.tok, args.seed, st, n_free, name_rule=args.name_rule, wordend=True)
            elif args.free_pool == 3:
                items += FM.train_items(tk.tok, args.seed, st, n_free, name_rule=args.name_rule, wordend=True)
            elif args.free_pool:
                items += PL.train_items(tk.tok, args.seed, st, n_free, name_rule=args.name_rule, wordend=args.free_pool == 2)
            else:
                items += FR.train_items(tk.tok, args.seed, st, n_free, name_rule=args.name_rule)
        fmt, samps, _ = D.train_programs(args.seed, 20_000 + st, args.bp, args.lit_frac)
        items += [D.render52(s, fmt, tk) for s in samps]
        bc = D.pack52(items)
        if args.symtab:
            bc["decl"] = decl_labels(items, bc, args.bv)
        rows = answer_rows(bc["y"])
        b = D.to_dev(bc, dev)
        rows_d = rows.to(dev)
        y_rows = b["y"].reshape(-1).index_select(0, rows_d)
        negs = D.turkish_seqs(rng_neg, eg_arr, args.n_tr_neg, 256) + nl_neg_seqs(rng_neg, tk.tok, args.n_nl_neg)
        nbc = D.pack_negatives(negs, lm_targets=False)
        if args.symtab:
            nbc["decl"] = torch.where(nbc["valid"] > 0, 0.0, -100.0)
        nb = D.to_dev(nbc, dev)
        with torch.no_grad(), torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
            z, feats = lm_features(LM, b["ids"])
            _zn, feats_n = lm_features(LM, nb["ids"])
        for o in opts.values():
            o.zero_grad(set_to_none=True)
        logs = {}
        with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
            loss = 0.0
            for pname, PP in (("P", P), ("P2", P2)):
                if args.symtab:
                    a, lg = PP(feats, b["valid"], ids=b["ids"])
                    an, lgn = PP(feats_n, nb["valid"], ids=nb["ids"])
                else:
                    a, lg = PP(feats, b["valid"])
                    an, lgn = PP(feats_n, nb["valid"])
                l_parse = (parse_loss_p8b(lg, b, lut, args.ev_w, args.digit_w)
                           + args.neg_w * parse_loss_p8b(lgn, nb, lut, args.ev_w, args.digit_w))
                if args.symtab:
                    l_parse = l_parse + args.decl_w * (decl_loss(lg["decl"], b["decl"], args.ev_w)
                                                       + args.neg_w * decl_loss(lgn["decl"], nb["decl"], args.ev_w))
                loss = loss + l_parse
                logs["parse_" + pname] = float(l_parse.detach())
                bes = (("bridge", BEb), ("randproc", BEr)) if pname == "P" else (("noproc_e2e", BEn),)
                for k, BE in bes:
                    inj, aux = BE(a, lg, b["valid"], train_ev=b["train_ev"])
                    l_ans = F.cross_entropy(answer_logits(LM, z, inj, rows_d).float(), y_rows)
                    a_neg = an if BE.core is None else an.detach()
                    l_g = gate_loss(aux["gate_logit"], b["gate_t"]) + gate_loss(BE.gate(a_neg.float()).squeeze(-1), nb["gate_t"])
                    loss = loss + l_ans + l_g
                    logs["ans_" + k] = float(l_ans.detach())
                    logs["gate_" + k] = float(l_g.detach())
        if torch.isfinite(loss):
            loss.backward()
            for k, gs in groups.items():
                nn.utils.clip_grad_norm_([p for g in gs for p in g["params"]], 1.0)
            for o in opts.values():
                o.step()
        else:
            print(f"  [UYARI] st={st} sonlu olmayan kayıp", flush=True)
        if st % args.log_every == 0 or st == 1:
            ev = {}
            if st % args.log_every == 0:
                ev = eval_nlvars(LM, variants, tk.tok, dev, "val", ("iid", "ood"), args.n_val_log, oracle_for=())
                if args.free_frac > 0:
                    evf = eval_nlvars(LM, variants, tk.tok, dev, "val", ("free_val_ood",), args.n_val_log, oracle_for=(), data=FR)
                    for k, v in evf.items():
                        ev.setdefault(k, {}).update(v)
                    if args.free_pool in (3, 4, 5, 6, 7):
                        evf = eval_nlvars(LM, variants, tk.tok, dev, "val", ("fr_val_ood",), args.n_val_log, oracle_for=(), data=FM)
                        for k, v in evf.items():
                            ev.setdefault(k, {}).update(v)
                    if args.free_pool in (4, 5, 6, 7):
                        evf = eval_nlvars(LM, variants, tk.tok, dev, "val", ("ci_val_ood",), args.n_val_log, oracle_for=(), data=NI)
                        for k, v in evf.items():
                            ev.setdefault(k, {}).update(v)
                    if args.free_pool in (6, 7):
                        evf = eval_nlvars(LM, variants, tk.tok, dev, "val", ("free_seen_ood",), args.n_val_log, oracle_for=(), data=FR)
                        for k, v in evf.items():
                            ev.setdefault(k, {}).update(v)
                    if args.free_pool in (5, 6, 7):
                        evf = eval_nlvars(LM, variants, tk.tok, dev, "val", ("lx_val_ood",), args.n_val_log, oracle_for=(), data=LX)
                        for k, v in evf.items():
                            ev.setdefault(k, {}).update(v)
                for m in (P, P2, BEb, BEr, BEn):
                    m.train()
            sn = round(time.time() - t0, 1)
            print(f"  st={st:5d}/{args.steps} ({sn:7.1f}s) " + " ".join(f"{k}={v:.3f}" for k, v in logs.items()), flush=True)
            for k, v in ev.items():
                print(f"      VAL {k:11s} {v}", flush=True)
            if ev:
                hist.append({"step": st, "sn": sn, "losses": logs, "val": ev})
    el = round(time.time() - t0, 1)
    os.makedirs(RES_DIR, exist_ok=True)
    names = {}
    for k, (p, be) in variants.items():
        sd = {**{"parser." + kk: vv.detach().cpu() for kk, vv in p.state_dict().items()},
              **{"backend." + kk: vv.detach().cpu() for kk, vv in be.state_dict().items()}}
        name = f"p8b_{k}{args.tag}_s{args.seed}"
        torch.save({"bridge": sd, "kind": be.kind, "seed": args.seed, "args": {**ia, **vars(args)},
                    "init_from": init_from, "lm_sha256": sha}, os.path.join(OUT_W, name + ".pt"))
        names[k] = name
    json.dump({"phase": "P8b", "seed": args.seed, "args": vars(args), "params_trainable": n_par, "elapsed_s": el,
               "history": hist, "ckpts": names, "lm_sha256": sha},
              open(os.path.join(RES_DIR, f"p8b_train{args.tag}_s{args.seed}.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    print(f">>> P8b eğitim bitti ({el}s): {names}", flush=True)


if __name__ == "__main__":
    main()
