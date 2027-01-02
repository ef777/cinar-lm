r"""V6-0 Ek 11 verisi: ÇEKİM ÇEŞİTLİLİĞİ (bilinen kökler, çok sayıda çekim) + çekim türüne göre ayrılmış doğrulama / test.

Gerekçe (yalnız doğrulama teşhisleri): Ek 10-S2 — gövde görülmemiş KÖKÜ doğrusal olarak genellemiyor (şans düzeyi); Ek 10-Ç —
bilinen kökün görülmemiş ÇEKİMİ kısmen tanınıyor (Ek 10 s6 iid 85,2; ulaç -ıp 46,9). Eğitim verisindeki fiiller neredeyse yalnız
emir / istek / -sın biçiminde. Hipotez: eğitimde aynı köklerin birçok çekimi görülürse ayrıştırıcı kökü çekimden ayırmayı öğrenir ve
görülmemiş çekim TÜRLERİNE genelleşir.

Bölme (çekim TÜRÜ düzeyinde; kökler her bölmede aynı eğitim kökleri):
  eğitim     : şimdiki zaman 1. çoğul, gelecek zaman 1. çoğul, gereklilik 1. çoğul, geniş zaman 1. çoğul, edilgen şimdiki zaman,
               ulaç -(y)IncA  (+ Ek 10 çerçeve havuzunun özgün biçimleri, örneklerin yarısı)
  doğrulama  : ulaç -(y)Ip, geçmiş zaman 1. çoğul, edilgen geniş zaman  (V3a, V3c, V3d — Ek 10-Ç ile aynı aileler)
  test       : ulaç -(y)ArAk, -DIktAn sonra, geçmiş zaman 3. tekil  (T5, T6, T7; yalnız son ölçüm)
Bildirim, soru ve bağlaçlar doğrulama / testte eğitimdeki biçimlerdendir (V3a'nın ", " ayracı ve " bitirelim." kapanışı hariç).
"""
from __future__ import annotations

import random
from typing import Dict, List

from research.v5_2.p8_integrated import nlvars_data as N
from research.v6 import nlvars_frames as FM
from research.v6 import nlvars_free as FR
from research.v6 import tr_inflect as I

TRAIN_KINDS = ("prog1pl", "fut1pl", "nec1pl", "aor1pl", "pass_prog3sg", "cv_inca")
VAL_KINDS = ("cv_ip", "past1pl", "pass_aor3sg")
TEST_KINDS = ("cv_arak", "cv_dikten", "past3sg")
PASSIVE = ("pass_prog3sg", "pass_aor3sg")

# işlem -> [(etken çerçeve, edilgen çerçeve, kökler)]; {V} çekimli fiil. Edilgen çerçevede özne yalın.
FRAMES = {
    "add": [("{x.acc} {k} ^{V}", "{x} {k} ^{V}", ["artır", "yükselt", "çoğalt"]),
            ("{x.gen} değerini {k} ^{V}", "{x.gen} değeri {k} ^{V}", ["artır", "yükselt", "çoğalt"]),
            ("{x.dat} {k} ^{V}", "{x.dat} {k} ^{V}", ["ekle", "kat", "ilave et"]),
            ("{x.dat} {k} daha ^{V}", "{x.dat} {k} daha ^{V}", ["ekle", "ilave et"])],
    "sub": [("{x.acc} {k} ^{V}", "{x} {k} ^{V}", ["azalt", "düşür", "eksilt"]),
            ("{x.gen} değerini {k} ^{V}", "{x.gen} değeri {k} ^{V}", ["azalt", "düşür", "eksilt"]),
            ("{x.abl} {k} ^{V}", "{x.abl} {k} ^{V}", ["çıkar"])],
    "set": [("{x.acc} {k} ^{V}", "{x} {k} ^{V}", ["yap"]),
            ("{x.dat} {k} ^{V}", "{x.dat} {k} ^{V}", ["ata", "yaz"]),
            ("{x.acc} {k} ^olarak {V}", "{x} {k} ^olarak {V}", ["ayarla", "güncelle"])],
    "copy": [("{y.gen} değerini {x.dat} ^{V}", "{y.gen} değeri {x.dat} ^{V}", ["ata", "kopyala", "yaz", "ver"]),
             ("{x.dat} {y.gen} değerini ^{V}", "{x.dat} {y.gen} değeri ^{V}", ["ata", "kopyala", "yaz", "ver"])],
    "swap": [("{x} ile {y.gen} yerini ^{V}", "{x} ile {y.gen} yerleri ^{V}", ["değiştir"]),
             ("{x} ile {y.acc} ^{V}", "{x} ile {y} ^{V}", ["takas et"]),
             ("{x.acc} ve {y.acc} ^{V}", "{x} ve {y} ^{V}", ["takas et"])],
}


def patterns(kinds) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {k: [] for k in FRAMES}
    for op, rows in FRAMES.items():
        for act, pas, roots in rows:
            for kind in kinds:
                frame = pas if kind in PASSIVE else act
                out[op] += [frame.replace("{V}", I.inflect(r, kind)) for r in roots]
    return {k: sorted(set(v)) for k, v in out.items()}


POOL11 = patterns(TRAIN_KINDS)
P_INFL = 0.5       # eğitim işlem cümlesinin çekimli havuzdan gelme olasılığı
Q1 = " Son olarak {q} kaç olur?"       # F1 sorusu (eğitimde)

FAM11 = {
    # doğrulama (seçim) — Ek 10-Ç'nin V3a / V3c / V3d aileleriyle aynı kalıplar
    "V3a": FR.fam("{x} {k} ^olsun", "{x.acc} {k} ^yapıp", "{y.gen} değerini {x.dat} ^kopyalayıp",
                  "{x} ile {y.gen} yerini ^değiştirip", "{x.acc} {k} ^artırıp", "{x.acc} {k} ^azaltıp", Q1,
                  decl_pre="Önce ", op_sep=", ", op_post=" bitirelim."),
    "V3c": FR.fam("{x} {k} ^olsun", "{x.acc} {k} ^yaptık", "{y.gen} değerini {x.dat} ^kopyaladık",
                  "{x} ile {y.gen} yerini ^değiştirdik", "{x.acc} {k} ^çoğalttık", "{x.acc} {k} ^eksilttik", Q1,
                  decl_pre="Önce ", op_sep=". "),
    "V3d": FR.fam("{x} {k} ^olsun", "{x.dat} {k} ^atanır", "{y.gen} değeri {x.dat} ^kopyalanır",
                  "{x} ile {y} ^yer değiştirir", "{x} {k} ^artırılır", "{x} {k} ^azaltılır", Q1,
                  decl_pre="Önce ", op_sep=". "),
    # test (yalnız son ölçüm) — görülmemiş çekim türleri, eğitim kökleri ve eğitim bağlaçları
    "T5": FR.fam("{x} {k} ^olsun", "{x.acc} {k} ^yaparak", "{x.dat} {y.gen} değerini ^yazarak",
                 "{x} ile {y.gen} yerini ^değiştirerek", "{x.dat} {k} ^ekleyerek", "{x.abl} {k} ^çıkararak", Q1,
                 decl_pre="Önce ", op_sep=", sonra ", op_post=" devam edelim."),
    "T6": FR.fam("{x} {k} ^olsun", "{x.dat} {k} ^atadıktan sonra", "{y.gen} değerini {x.dat} ^verdikten sonra",
                 "{x} ile {y.acc} ^takas ettikten sonra", "{x.acc} {k} ^yükselttikten sonra",
                 "{x.acc} {k} ^düşürdükten sonra", Q1, decl_pre="Önce ", op_sep=", ", op_post=" duralım."),
    "T7": FR.fam("{x} {k} ^olsun", "{x.acc} {k} ^yaptı", "{y.gen} değerini {x.dat} ^kopyaladı",
                 "{x} ile {y.gen} yerini ^değiştirdi", "{x.acc} {k} ^çoğalttı", "{x.acc} {k} ^eksiltti", Q1,
                 decl_pre="Önce ", op_sep=". Sonra "),
}
VAL11, TEST11 = ("V3a", "V3c", "V3d"), ("T5", "T6", "T7")
REGIMES11 = ("ci_val_iid", "ci_val_ood", "ci_new_iid", "ci_new_ood")
SEED11 = {"val": 8_680_000, "test": 8_780_000}


def build_infl(rng: random.Random, vnames, init, ops, q):
    """nlvars_frames.build_frames ile aynı; her işlem cümlesi P_INFL olasılıkla çekimli havuzdan (POOL11), yoksa Ek 10 havuzundan."""
    from research.v5.v5a_execution.oracle import OP2ID
    from research.v5.v5g_bridge.bridge import Event
    fam = FM.sample_fam(rng)
    reg = {v: i for i, v in enumerate(vnames)}
    t = FR._Txt()
    t.s = fam["decl_pre"]
    evs, decl_chars = [], []
    for i, v in enumerate(vnames):
        if i:
            t.s += fam["decl_last"] if i == len(vnames) - 1 else fam["decl_sep"]
        t.put(fam["decl"], x=v, k=init[v])
        decl_chars.append(t.names[-1])
        evs.append((t.anchor[-1], Event(OP2ID["SET"], dst=reg[v], imm=init[v])))
    t.s += fam["decl_post"] + fam["op_pre"]
    for j, op in enumerate(ops):
        if j:
            t.s += rng.choice(FM.OP_SEP)
        na = len(t.anchor)
        kind = op[0] if op[0] != "mod" else ("add" if op[2] > 0 else "sub")
        pat = rng.choice(POOL11[kind] if rng.random() < P_INFL else FM.POOL[kind])
        if kind == "set":
            t.put(pat, x=op[1], k=op[2])
            evs.append((t.anchor[na], Event(OP2ID["SET"], dst=reg[op[1]], imm=op[2])))
        elif kind == "copy":
            t.put(pat, x=op[1], y=op[2])
            evs.append((t.anchor[na], Event(OP2ID["COPY"], dst=reg[op[1]], src1=reg[op[2]])))
        elif kind == "swap":
            t.put(pat, x=op[1], y=op[2])
            evs.append((t.anchor[na], Event(OP2ID["SWAP"], dst=reg[op[1]], src1=reg[op[2]])))
        elif kind == "add":
            t.put(pat, x=op[1], k=op[2])
            evs.append((t.anchor[na], Event(OP2ID["ADDI"], dst=reg[op[1]], src1=reg[op[1]], imm=op[2])))
        else:
            t.put(pat, x=op[1], k=-op[2])
            evs.append((t.anchor[na], Event(OP2ID["SET"], dst=FR.R_TMP, imm=-op[2])))
            evs.append((("next", len(evs) - 1), Event(OP2ID["SUB"], dst=reg[op[1]], src1=reg[op[1]], src2=FR.R_TMP)))
        assert len(t.anchor) == na + 1, (kind, pat)
    t.s += fam["op_post"]
    t.put(fam["q"], q=q)
    return t.s, evs, decl_chars, reg[q], t.names


def train_items(tok, seed: int, st: int, B: int, name_rule=None, wordend: bool = True):
    """Eğitim (Ek 11): Ek 10 ile aynı (2–6 değişken, 2–5 işlem, eğitim adları, sözcük sonu çapası) + çekimli havuz."""
    rng = random.Random(SEED11["val"] - 444_444 + 100_003 * seed + st)
    out: List = []
    while len(out) < B:
        vnames, n = rng.sample(N.POOL, rng.choice(FM.TRAIN_NVARS)), rng.randint(2, 5)
        init, ops, q, ans = FR.gen_vars_nowrap(rng, n, vnames)
        try:
            r = FM._finish(tok, *build_infl(rng, vnames, init, ops, q), ans, wordend)
        except ValueError:
            continue
        if name_rule is None or FR.names_ok(r[0], name_rule):
            out.append(r)
    return out


def sample11(rng: random.Random, regime: str):
    _, grp, dist = regime.split("_")
    fams = {"val": VAL11, "new": TEST11}[grp]
    base, n = (N.IID_NAMES, rng.randint(2, 5)) if dist == "iid" else (N.OOD_NAMES, rng.randint(8, 12))
    vnames = base[:rng.choice(FM.EVAL_NVARS)]
    fname = fams[rng.randrange(len(fams))]
    init, ops, q, ans = FR.gen_vars_nowrap(rng, n, vnames)
    return fname, vnames, init, ops, q, ans


def eval_items(tok, split: str, regime: str, n: int):
    """REGIMES11 buradan; diğer rejimler nlvars_frames'e (o da nlvars_free'ye) devredilir."""
    if regime not in REGIMES11:
        return FM.eval_items(tok, split, regime, n)
    rng = random.Random(SEED11[split] + 1000 * REGIMES11.index(regime))
    out, skipped = [], 0
    while len(out) < n:
        fname, *it = sample11(rng, regime)
        try:
            out.append(FM.render10(tok, FAM11[fname], *it))
        except ValueError:
            skipped += 1
    return out, skipped
