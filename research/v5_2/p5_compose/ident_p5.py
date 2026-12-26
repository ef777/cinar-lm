r"""P5 tanımlanabilirlik analizi (yalnız veri üreteci; MODEL YOK). Eğitim dağılımında görülen X-op (kontrol, hedef) bileşimlerinden,
test dizilerinin cevabının "eğitimden belirlenip belirlenmediğini" iki varsayım altında sayar:
  lookup  — her X-op uygulaması (kontrol, hedef durum) eğitimde görülmüş olmalı (tablo/ezber öğrenici üst sınırı)
  equiv   — H-P5: hedefi ARITH olan X-op'lar (öteleme eşdeğişimi) kontrol değeri eğitimde görüldüyse belirlenir;
            hedefi PERM/GEOM olanlar yalnız (kontrol, hedef) görüldüyse.
Belirsiz uygulama hedef faktörü "kirletir"; X-op kirli kontrolden hedefe kiri taşır; SET_7 aritmetik kiri temizler.
Cevap, sorgulanan faktör kirli değilse belirlenmiş sayılır. Çıktı: results/v5_2/p5_compose/ident_p5.json"""
import json
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, REPO)
from research.v5.v5b_routing import compositional_tasks as C  # noqa: E402
from research.v5_2.p5_compose import tasks5 as T5  # noqa: E402

TK = C.TOKENS
FAM_OF_Q = {C.TOK2ID["Q_PERM_POS0"]: 0, C.TOK2ID["Q_GEOM_FACE"]: 1, C.TOK2ID["Q_ARITH_VAL"]: 2}
XSPEC = {"X_PERM_TO_ARITH": (0, 2), "X_GEOM_TO_ARITH": (1, 2), "X_ARITH_TO_PERM": (2, 0), "X_ARITH_TO_GEOM": (2, 1)}


def step(nm, perm, vec, val):
    perm = list(perm)
    if nm == "SWAP_01":
        perm[0], perm[1] = perm[1], perm[0]
    elif nm == "SWAP_12":
        perm[1], perm[2] = perm[2], perm[1]
    elif nm == "SWAP_23":
        perm[2], perm[3] = perm[3], perm[2]
    elif nm.startswith("ROT_"):
        vec = C._rot(vec, nm)
    elif nm in ("ADD_1", "ADD_3", "ADD_5"):
        val = (val + int(nm[-1])) % 16
    elif nm in ("SUB_2", "SUB_4"):
        val = (val - int(nm[-1])) % 16
    elif nm == "SET_7":
        val = 7
    elif nm == "X_PERM_TO_ARITH":
        val = (val + perm.index(0)) % 16
    elif nm == "X_GEOM_TO_ARITH":
        val = (val + (5 if vec == (0, 0, 1) else 1)) % 16
    elif nm == "X_ARITH_TO_PERM":
        if val >= 8:
            perm[0], perm[3] = perm[3], perm[0]
        else:
            perm[1], perm[2] = perm[2], perm[1]
    elif nm == "X_ARITH_TO_GEOM":
        vec = C._rot(vec, "ROT_X+" if val % 2 == 0 else "ROT_Y+")
    return tuple(perm), vec, val


def ctrl_val(nm, perm, vec, val):
    return {"X_PERM_TO_ARITH": perm.index(0), "X_GEOM_TO_ARITH": vec, "X_ARITH_TO_PERM": val, "X_ARITH_TO_GEOM": val}[nm]


def tgt_val(nm, perm, vec, val):
    return {"X_PERM_TO_ARITH": val, "X_GEOM_TO_ARITH": val, "X_ARITH_TO_PERM": perm, "X_ARITH_TO_GEOM": vec}[nm]


def walk(seq):
    perm, vec, val = (0, 1, 2, 3), (0, 0, 1), 0
    for tid in seq:
        nm = TK[tid]
        yield nm, perm, vec, val
        perm, vec, val = step(nm, perm, vec, val)


def main():
    seen_joint, seen_ctrl = set(), set()
    for st in range(1, 2001):
        b = C.sample_v5b_batch("train", 128, 61_000_000 + st)
        for row, l in zip(b["tokens"].tolist(), b["lens"].tolist()):
            for nm, perm, vec, val in walk(row[:l]):
                if nm in XSPEC:
                    seen_joint.add((nm, ctrl_val(nm, perm, vec, val), tgt_val(nm, perm, vec, val)))
                    seen_ctrl.add((nm, ctrl_val(nm, perm, vec, val)))
    out = {"n_seen_joint": len(seen_joint), "n_seen_ctrl": len(seen_ctrl)}
    for reg in T5.ALL_REGIMES:
        b = T5.eval_batch("test", reg, 512)
        res = {"lookup": 0, "equiv": 0}
        for row, l in zip(b["tokens"].tolist(), b["lens"].tolist()):
            qf = FAM_OF_Q[row[l]]
            for mode in ("lookup", "equiv"):
                taint = [False, False, False]
                for nm, perm, vec, val in walk(row[:l]):
                    if nm == "SET_7":
                        taint[2] = False
                    if nm in XSPEC:
                        src, dst = XSPEC[nm]
                        cv, tv = ctrl_val(nm, perm, vec, val), tgt_val(nm, perm, vec, val)
                        if mode == "equiv" and dst == 2:
                            known = (nm, cv) in seen_ctrl
                        else:
                            known = (nm, cv, tv) in seen_joint
                        taint[dst] = taint[dst] or taint[src] or not known
                res[mode] += int(not taint[qf])
        out[reg] = {k: round(100.0 * v / 512, 2) for k, v in res.items()}
    os.makedirs(os.path.join(REPO, "results", "v5_2", "p5_compose"), exist_ok=True)
    json.dump(out, open(os.path.join(REPO, "results", "v5_2", "p5_compose", "ident_p5.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
