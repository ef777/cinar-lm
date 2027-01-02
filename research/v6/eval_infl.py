r"""V6-0 Ek 10-Ç (ikincil teşhis, kapı değil): BİLİNEN kök + eğitimde görülmemiş ÇEKİM.

Aileler V3a–V3d yalnız eğitim köklerini (artır, azalt, yap, kopyala, değiştir, yükselt, düşür, çoğalt, eksilt, ata) kullanır; bildirim,
bağlaç ve soru biçimleri eğitimdekiyle aynıdır. Yeni olan yalnız fiil çekimidir: ulaç (-ıp), şimdiki zaman (-ıyoruz), geçmiş
zaman (-dık), edilgen geniş zaman (-ılır). Bütün çekimli biçimlerin Ek 8 ve Ek 10 eğitim metinlerinde geçmediği `--check` ile
denetlenir. Test aileleri kullanılmaz.

  python research/v6/eval_infl.py --check
  python research/v6/eval_infl.py --models _ek8:8,_ek10:6 --device cpu
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys

import torch

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")), os.path.dirname(__file__)]
import diag_ek7 as G  # noqa: E402
from research.v5_2.p8_integrated import nlvars_data as N  # noqa: E402
from research.v5_2.p8_integrated.train_p8b import eval_nlvars  # noqa: E402
from research.v6 import nlvars_frames as FM  # noqa: E402
from research.v6 import nlvars_pool as PL  # noqa: E402

FR = G.FR
Q = " Son olarak {q} kaç olur?"        # F1 sorusu (eğitimde)
INF = {
    "V3a": FR.fam("{x} {k} ^olsun", "{x.acc} {k} ^yapıp", "{y.gen} değerini {x.dat} ^kopyalayıp",
                  "{x} ile {y.gen} yerini ^değiştirip", "{x.acc} {k} ^artırıp", "{x.acc} {k} ^azaltıp", Q,
                  decl_pre="Önce ", op_sep=", ", op_post=" bitirelim."),
    "V3b": FR.fam("{x} {k} ^olsun", "{x.acc} {k} ^yapıyoruz", "{y.gen} değerini {x.dat} ^kopyalıyoruz",
                  "{x} ile {y.gen} yerini ^değiştiriyoruz", "{x.acc} {k} ^yükseltiyoruz", "{x.acc} {k} ^düşürüyoruz", Q,
                  decl_pre="Önce ", op_sep=". "),
    "V3c": FR.fam("{x} {k} ^olsun", "{x.acc} {k} ^yaptık", "{y.gen} değerini {x.dat} ^kopyaladık",
                  "{x} ile {y.gen} yerini ^değiştirdik", "{x.acc} {k} ^çoğalttık", "{x.acc} {k} ^eksilttik", Q,
                  decl_pre="Önce ", op_sep=". "),
    "V3d": FR.fam("{x} {k} ^olsun", "{x.dat} {k} ^atanır", "{y.gen} değeri {x.dat} ^kopyalanır",
                  "{x} ile {y} ^yer değiştirir", "{x} {k} ^artırılır", "{x} {k} ^azaltılır", Q,
                  decl_pre="Önce ", op_sep=". "),
}
FORMS = ["yapıp", "kopyalayıp", "değiştirip", "artırıp", "azaltıp", "yapıyoruz", "kopyalıyoruz", "değiştiriyoruz", "yükseltiyoruz",
         "düşürüyoruz", "yaptık", "kopyaladık", "değiştirdik", "çoğalttık", "eksilttik", "atanır", "kopyalanır", "değiştirir",
         "artırılır", "azaltılır"]
REGS = ["inf_val_iid", "inf_val_ood"]
FAM_REGS = [f"inf_{f}_{d}" for f in ("V3a", "V3b", "V3c", "V3d") for d in ("iid", "ood")]
SEEDI = 8_670_000


class Data:
    @staticmethod
    def eval_items(tok, split, regime, n):
        assert split == "val" and regime in REGS + FAM_REGS, (split, regime)
        rng = random.Random(SEEDI + 1000 * (REGS + FAM_REGS).index(regime))
        fams = sorted(INF) if regime in REGS else [regime.split("_")[1]]
        out, skipped = [], 0
        while len(out) < n:
            vnames, nops = (N.IID_NAMES, rng.randint(2, 5)) if regime.endswith("iid") else (N.OOD_NAMES, rng.randint(8, 12))
            fname = fams[rng.randrange(len(fams))]
            init, ops, q, ans = FR.gen_vars_nowrap(rng, nops, vnames)
            try:
                out.append(FM.render10(tok, INF[fname], vnames, init, ops, q, ans))
            except ValueError:
                skipped += 1
        return out, skipped


def check(tok):
    """Çekimli biçimler Ek 8 (havuz) ve Ek 10 (çerçeve) eğitim metinlerinde geçiyor mu?"""
    texts = []
    for st in range(0, 4000, 8):
        texts += [r.text for r, _ in FM.train_items(tok, 6, st, 8, name_rule=1)]
        texts += [r.text for r, _ in PL.train_items(tok, 6, st, 8, name_rule=1)] if hasattr(PL, "train_items") else []
    pool_txt = json.dumps([PL.POOL, FM.POOL, FM.DECL, PL.DECL], ensure_ascii=False)
    hits = {f: sum(bool(re.search(r"\b" + f + r"\b", t)) for t in texts) + pool_txt.count(f) for f in FORMS}
    print("eğitim metni:", len(texts), "| geçen biçimler:", {k: v for k, v in hits.items() if v} or "YOK")
    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="_ek8:8,_ek10:6")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--by_family", action="store_true", help="aile başına ayrı rejim (n/aile)")
    a = ap.parse_args()
    tk = G.DigitTokenizer()
    if a.check:
        check(tk.tok)
        items, _ = Data.eval_items(tk.tok, "val", "inf_val_iid", 4)
        for r, ans in items:
            print(repr(r.text), "→", tk.tok.coz(ans[:-1]))
        return
    dev = torch.device(a.device)
    cfg, LM = G.load_lm(dev)
    LM.eval()
    variants = {}
    for spec in a.models.split(","):
        tag, seed = spec.split(":")
        variants[f"{tag}_s{seed}"] = G.load_variant_p(f"p8b_bridge{tag}_s{seed}", cfg["d"], cfg["n"] + 2, dev)
    variants["lm_only"] = None
    with torch.no_grad():
        regs = FAM_REGS if a.by_family else REGS
        res = eval_nlvars(LM, variants, tk.tok, dev, "val", regs, a.n, oracle_for=tuple(k for k in variants if k != "lm_only"),
                          bs=32, data=Data)
    for k, v in res.items():
        print(k, json.dumps({r: v.get(r) for r in regs}, ensure_ascii=False), flush=True)
    path = os.path.join(G.RES_DIR, "ek10c_infl_val_" + ("fam_" if a.by_family else "") + "_".join(s.replace(":", "s") for s in a.models.split(",")) + ".json")
    json.dump({"split": "val", "n": a.n, "regimes": regs, "results": res}, open(path, "w", encoding="utf-8"), indent=2,
              ensure_ascii=False)
    print(">>>", path)


if __name__ == "__main__":
    main()
