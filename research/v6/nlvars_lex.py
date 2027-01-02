r"""V6-0 Ek 12 verisi: GENİŞ FİİL SÖZLÜĞÜ (kapsama) — deneme prototipi köprüsü.

Gerekçe (Ek 10 teşhisleri, `REPORT_V6_0.md` §5.9–§5.10): kalan hatanın ana kaynağı eğitimde görülmemiş fiil kökleri. Kökü-dışarıda-
bırak sondası gövdenin fiil sınıfını görülmemiş köklere doğrusal olarak taşımadığını gösterdi (V6-0 39,6; eski 161M 42,4; denetim
40,6); V2'de fiili yeni olan takas / artırma / çıkarma olayları üç tohumda da %0–6 bulunuyor. Görülmemiş kök genellemesi bu gövdeden
beklenmiyor; kullanılabilir bir prototip için kökler eğitimde KAPSANMALI.

Tasarım:
  * Eğitim sözlüğü = Ek 10 havuzu + Ek 11 çekimli havuzu + önceki bütün "tutulan" kökler (V1/T1/T2: başla, büyüt, küçült, aktar, koy,
    seç, eşitle, kabul et; V2/T3/T4: fazlalaştır, indir, in-, devral, taşı, belirle) + bütün 12 çekim türü (Ek 11'in doğrulama ve
    test türleri dahil) + önceki ailelerin bağlaçları ve soru biçimleri. Bu yüzden T1–T7 / V1–V3 artık genelleme ölçümü DEĞİL,
    yalnız kapsama ölçümüdür (raporda böyle yazılır).
  * Yeni tutulan kökler (eğitimde HİÇ yok; yalnız kontrol ailesi T10'da): artırma "ilerlet", azaltma "gerilet", atama "sabitle",
    kopya "yansıt", takas "trampa et". T10 görülmemiş kök sınırını uçtan uca ölçer (beklenti düşük; kapı değil).
  * Yeni aileler V5 (doğrulama, seçim) ve T8/T9 (test): eğitim kökleri, ama eğitimde geçmeyen bağlaç / soru / tanım girişleri ve
    karışık çekimler. Değişken sayısı 2–4 (adlar a–d / p–s), ood: 8–12 işlem.
  * Derleme ve çapa Ek 10/11 ile aynı (taşmasız, ad kuralı 1, sözcük sonu çapası).
"""
from __future__ import annotations

import random
from typing import Dict, List

from research.v5_2.p8_integrated import nlvars_data as N
from research.v6 import nlvars_frames as FM
from research.v6 import nlvars_free as FR
from research.v6 import nlvars_infl as NI
from research.v6 import tr_inflect as I

ALL_KINDS = tuple(I.KINDS)
CONV_KINDS = ("cv_ip", "cv_inca", "cv_arak", "cv_dikten")    # ulaçlar: cümle sonunda duramaz; ardından virgüllü bağlaç gelir
CONV_SEP = [", ", ", sonra ", ", ardından "]
CONV_POST = [" bitirelim.", " devam edelim.", " duralım."]
ACTIVE_KINDS = tuple(k for k in ALL_KINDS if k not in NI.PASSIVE)

# işlem -> [(etken çerçeve, edilgen çerçeve ya da None, kökler)]; {V} çekimli fiil. Edilgen çerçevede özne yalın.
# Bu satırlar Ek 11'in FRAMES'ine EK olarak gelir (NI.FRAMES da bütün çekim türleriyle kullanılır).
FRAMES12 = {
    "add": [("{x.acc} {k} ^{V}", "{x} {k} ^{V}", ["büyüt", "arttır", "fazlalaştır"]),
            ("{x.gen} değerini {k} ^{V}", "{x.gen} değeri {k} ^{V}", ["büyüt", "arttır", "fazlalaştır"]),
            ("{x.gen} üstüne {k} ^{V}", None, ["koy", "ekle"])],
    "sub": [("{x.acc} {k} ^{V}", "{x} {k} ^{V}", ["küçült", "indir"]),
            ("{x.gen} değerini {k} ^{V}", "{x.gen} değeri {k} ^{V}", ["küçült", "indir"]),
            ("{x.abl} {k} ^{V}", "{x.abl} {k} ^{V}", ["düş", "eksilt"])],
    "set": [("{x.acc} {k} olarak ^{V}", "{x} {k} olarak ^{V}", ["belirle"]),
            ("{x} için {k} ^{V}", "{x} için {k} ^{V}", ["seç", "belirle"]),
            ("{x.acc} {k} ^{V}", "{x} {k} ^{V}", ["kabul et"]),
            ("{x.dat} {k} ^{V}", "{x.dat} {k} ^{V}", ["ver"])],
    "copy": [("{y.gen} değerini {x.dat} ^{V}", "{y.gen} değeri {x.dat} ^{V}", ["aktar", "taşı"]),
             ("{x.dat} {y.gen} değerini ^{V}", "{x.dat} {y.gen} değeri ^{V}", ["aktar", "taşı"]),
             ("{x.acc} {y.dat} ^{V}", "{x} {y.dat} ^{V}", ["eşitle"])],
    "swap": [("{x} ile {y.gen} yerlerini ^{V}", "{x} ile {y.gen} yerleri ^{V}", ["değiştir"]),
             ("{x} ile {y.gen} değerlerini karşılıklı ^{V}", "{x} ile {y.gen} değerleri karşılıklı ^{V}", ["değiştir"]),
             ("{x.acc} ve {y.acc} karşı karşıya ^{V}", "{x} ve {y} karşı karşıya ^{V}", ["takas et"])],
}
# 3. tekil öznesi değişkenin kendisi olan (geçişsiz / öznesi hedef) kalıplar: istek kipi (-sın) ve geçmiş 3. tekil
INTR12 = {
    "add": ("{x} {k} ^{V}", ["büyüsün", "fazlalaşsın", "arttı", "yükseldi", "çoğaldı", "büyüdü", "fazlalaştı"]),
    "sub": ("{x} {k} ^{V}", ["küçülsün", "insin", "azaldı", "düştü", "eksildi", "küçüldü", "indi"]),
    "copy": ("{x} {y.gen} değerini ^{V}", ["alsın", "devralsın", "aldı", "devraldı", "kopyaladı", "edindi"]),
    "swap": ("{x} ile {y} ^{V}", ["karşılıklı yer değiştirsin", "yer değiştirdi", "takas edildi"]),
}
EXTRA12 = {   # önceki ailelerin (artık eğitimde) tek kalıpları
    "set": ["{x} {k} ile ^başlasın", "{x} başlangıçta ^{k}", "{x.gen} yeni değeri {k} ^olsun", "{x.dat} {k} ^verilsin",
            "{x} için {k} ^belirlensin", "{x.dat} {k} değeri ^belirlensin", "{x.gen} değeri {k} olarak ^belirlensin"],
    "copy": ["{y.gen} değeri {x.dat} ^aktarılsın", "{x} {y.abl} değeri ^devralsın", "{x.acc} {y.dat} ^eşitleyelim"],
    "swap": ["{x} ve {y} ^yer değiştirsin", "{x} ile {y.gen} değerlerini ^karşılıklı değiştir"],
    "add": ["{x.gen} üstüne {k} ^koy", "{x.acc} {k} ^büyüt", "{x.acc} {k} ^arttıralım", "{x.acc} {k} ^fazlalaştır",
            "{x} {k} ^fazlalaşsın", "{x.gen} değerini {k} ^fazlalaştıralım"],
    "sub": ["{x.abl} {k} ^düş", "{x.acc} {k} ^küçült", "{x.acc} {k} ^azaltalım", "{x.acc} {k} ^indir", "{x} {k} ^insin",
            "{x.gen} değerini {k} ^indirelim"],
}
HELD12 = ("ilerle", "gerile", "sabitle", "yansıt", "trampa")


CONV12: set = set()


def _patterns() -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {k: list(v) for k, v in FM.POOL.items() if k != "q"}
    for op, rows in list(NI.FRAMES.items()) + list(FRAMES12.items()):
        for act, pas, roots in rows:
            for kind in ALL_KINDS:
                if kind in NI.PASSIVE and pas is None:
                    continue
                frame = pas if kind in NI.PASSIVE else act
                pats = [frame.replace("{V}", I.inflect(r, kind)) for r in roots]
                out[op] += pats
                if kind in CONV_KINDS:
                    CONV12.update(pats)
            out[op] += [act.replace("{V}", r) for r in roots]          # emir kipi (yalın kök)
    for op, (frame, forms) in INTR12.items():
        out[op] += [frame.replace("{V}", f) for f in forms]
    for op, pats in EXTRA12.items():
        out[op] += pats
    return {k: sorted(set(v)) for k, v in out.items()}


POOL12 = _patterns()
Q12 = sorted(set(FM.POOL["q"] + [F["q"] for F in FR.FAMILIES.values()] + [F["q"] for F in FM.FAM10.values()]
                 + [F["q"] for F in NI.FAM11.values()]))
DECL12 = FM.DECL + [("{x} {k} ile ^başlasın", ["."]), ("{x} başlangıçta ^{k}", ["."]), ("{x} için {k} ^seçelim", ["."]),
                    ("{x.acc} {k} olarak ^belirleyelim", ["."]), ("{x} için {k} ^belirlensin", ["."]),
                    ("{x.gen} başta değeri ^{k}", ["."])]
_OLD = list(FR.FAMILIES.values()) + list(FM.FAM10.values()) + list(NI.FAM11.values())
DECL_PRE12 = sorted(set(FM.DECL_PRE + [F["decl_pre"] for F in _OLD if F["decl_pre"]]))
OP_SEP12 = sorted(set(FM.OP_SEP + [F["op_sep"] for F in _OLD]))
DECL_SEP12 = sorted(set(FM.DECL_SEP + [F["decl_sep"] for F in _OLD]))
DECL_LAST12 = sorted(set(FM.DECL_LAST + [F["decl_last"] for F in _OLD]))

# ---------------- yeni aileler (kalıplar ve bağlaçlar eğitimde yok) ----------------
FAM12 = {
    # doğrulama (seçim)
    "V5": FR.fam("{x} {k} ile ^başlasın", "{x.acc} {k} olarak ^belirledik", "{x.dat} {y.gen} değerini ^aktarıyoruz",
                 "{x} ile {y.gen} yerlerini ^değiştirdik", "{x.gen} değerini {k} ^büyütüyoruz", "{x.abl} {k} ^düştük",
                 " Bu adımlardan sonra {q} kaça eşit?", decl_pre="Başlangıç olarak ", op_sep=". Bunu takiben "),
    # test (yalnız son ölçüm)
    "T8": FR.fam("{x} başlangıçta ^{k}", "{x} için {k} ^seçiyoruz", "{y.gen} değerini {x.dat} ^taşıyıp",
                 "{x.acc} ve {y.acc} karşı karşıya ^takas ederek", "{x.acc} {k} ^fazlalaştırıp", "{x.acc} {k} ^küçültüp",
                 " Hesap bitince {q.gen} değeri kaç olur?", decl_pre="Elimizde şu değerler var: ", decl_last=" ve ",
                 op_sep=", peşinden ", op_post=" ve hesabı bitirelim."),
    "T9": FR.fam("{x.gen} başta değeri ^{k}", "{x.dat} {k} ^verilir", "{x} {y.gen} değerini ^devraldı",
                 "{x} ile {y} ^yer değiştirdi", "{x} {k} ^fazlalaştı", "{x} {k} ^indi",
                 " Sonuçta {q} hangi sayıya eşit?", decl_pre="Önce değerleri verelim: ", decl_sep="; ", decl_last="; ",
                 op_sep=". Hemen ardından "),
    # kontrol (test; yeni TUTULAN kökler — görülmemiş kök sınırı)
    "T10": FR.fam("{x} {k} ^olsun", "{x.acc} {k} olarak ^sabitle", "{y.gen} değerini {x.dat} ^yansıt",
                  "{x} ile {y.acc} ^trampa et", "{x.acc} {k} ^ilerlet", "{x.acc} {k} ^gerilet",
                  " Son olarak {q} kaç olur?", decl_pre="Önce ", op_sep=". Sonra "),
}
VAL12, TEST12, HELDF12 = ("V5",), ("T8", "T9"), ("T10",)
REGIMES12 = ("lx_val_iid", "lx_val_ood", "lx_new_iid", "lx_new_ood", "lx_held_iid", "lx_held_ood")
SEED12 = {"val": 8_690_000, "test": 8_790_000}
NEW_STRINGS = (" Bu adımlardan sonra {q} kaça eşit?", " Hesap bitince {q.gen} değeri kaç olur?", " Sonuçta {q} hangi sayıya eşit?",
               "Başlangıç olarak ", ". Bunu takiben ", "Elimizde şu değerler var: ", ", peşinden ", " ve hesabı bitirelim.",
               "Önce değerleri verelim: ", ". Hemen ardından ")


def sample_fam(rng: random.Random) -> dict:
    decl, posts = DECL12[rng.randrange(len(DECL12))]
    pre = DECL_PRE12[rng.randrange(len(DECL_PRE12))]
    return dict(decl=decl, decl_pre=pre or "Önce ", decl_sep=rng.choice(DECL_SEP12), decl_last=rng.choice(DECL_LAST12),
                decl_post=rng.choice(posts), op_pre=rng.choice(FM.OP_PRE), q=rng.choice(Q12))


def build_lex(rng: random.Random, vnames, init, ops, q):
    """nlvars_frames.build_frames ile aynı çıktı; kalıplar POOL12'den, bağlaçlar ve soru biçimleri genişletilmiş eğitim listelerinden."""
    from research.v5.v5a_execution.oracle import OP2ID
    from research.v5.v5g_bridge.bridge import Event
    fam = sample_fam(rng)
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
    conv = False
    for j, op in enumerate(ops):
        if j:
            t.s += (", " if pat.endswith(" sonra") else rng.choice(CONV_SEP)) if conv else rng.choice(OP_SEP12)
        na = len(t.anchor)
        kind = op[0] if op[0] != "mod" else ("add" if op[2] > 0 else "sub")
        pat = rng.choice(POOL12[kind])
        conv = pat in CONV12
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
    t.s += rng.choice(CONV_POST) if conv else "."
    t.put(fam["q"], q=q)
    return t.s, evs, decl_chars, reg[q], t.names


def train_items(tok, seed: int, st: int, B: int, name_rule=None, wordend: bool = True):
    """Eğitim (Ek 12): Ek 10/11 ile aynı (2–6 değişken, 2–5 işlem, eğitim adları, sözcük sonu çapası), sözlük POOL12."""
    rng = random.Random(SEED12["val"] - 555_555 + 100_003 * seed + st)
    out: List = []
    while len(out) < B:
        vnames, n = rng.sample(N.POOL, rng.choice(FM.TRAIN_NVARS)), rng.randint(2, 5)
        init, ops, q, ans = FR.gen_vars_nowrap(rng, n, vnames)
        try:
            r = FM._finish(tok, *build_lex(rng, vnames, init, ops, q), ans, wordend)
        except ValueError:
            continue
        if name_rule is None or FR.names_ok(r[0], name_rule):
            out.append(r)
    return out


def sample12(rng: random.Random, regime: str):
    _, grp, dist = regime.split("_")
    fams = {"val": VAL12, "new": TEST12, "held": HELDF12}[grp]
    base, n = (N.IID_NAMES, rng.randint(2, 5)) if dist == "iid" else (N.OOD_NAMES, rng.randint(8, 12))
    vnames = base[:rng.choice(FM.EVAL_NVARS)]
    fname = fams[rng.randrange(len(fams))]
    init, ops, q, ans = FR.gen_vars_nowrap(rng, n, vnames)
    return fname, vnames, init, ops, q, ans


def eval_items(tok, split: str, regime: str, n: int):
    """REGIMES12 buradan; diğer rejimler nlvars_infl'e (o da nlvars_frames / nlvars_free'ye) devredilir."""
    if regime not in REGIMES12:
        return NI.eval_items(tok, split, regime, n)
    rng = random.Random(SEED12[split] + 1000 * REGIMES12.index(regime))
    out, skipped = [], 0
    while len(out) < n:
        fname, *it = sample12(rng, regime)
        try:
            out.append(FM.render10(tok, FAM12[fname], *it))
        except ValueError:
            skipped += 1
    return out, skipped
