r"""V6-0 Ek 10 verisi: ARGÜMAN ÇERÇEVESİ dilbilgisi + değişken sayısı çeşitliliği + YENİ bağımsız doğrulama / test aileleri.

Gerekçe (yalnız doğrulama teşhisi; `research/v6/diag_roles.py`, `p8_integrated/ek9_roles_val_*.json`): Ek 8/9 köprüleri fiili
tanıdığında bile ROL atamasında yanılıyor. Ör. "p, q'nün değerini alsın" cümlesinde hedef p yerine q seçiliyor (Ek 9 s6: 264 olayın
207'si; Ek 8 s8: 151'in 135'i); havuzdaki hiçbir kopya kalıbında hedef cümle başındaki yalın özne değildi. Ayrıca bütün eğitim ve
test sorularında değişken sayısı hep 4'tü; el yazısı 2 değişkenli soru ("x 5 olsun, y 2 olsun...") çöküyor.

Tasarım:
  * Her işlem için argüman ÇERÇEVELERİ (kim hedef, kim kaynak; hangi hal ekiyle, hangi sırada) × fiil sözlüğü (açık çekimli biçimler,
    el ile yazıldı). Kopya için özellikle: yönelme hedefli ("y'nin değerini x'e ata"), yalın özne hedefli ("x, y'nin değerini
    kopyalasın"), belirtme hedefli ("x'i y yap"), iyelikli ("x'in değeri y'nin değerine eşit olsun"), edilgen ("x'e y atansın").
  * Eğitimde değişken sayısı 2–6 (yazmaç r0..r5; geçici r6; sembol tablosu K=6).
  * Tutulan sözcükler (eğitimde HİÇ yok; yalnız V2 / T3 / T4'te): artırma "fazlalaş-", azaltma "indir" / "insin", kopya "devral" /
    "taşı", atama "belirle". Eski tutulanlar (V1/T1/T2: başla, büyü, küçül, aktar, koy, seç, eşitle, kabul) de eğitimde yok, böylece
    T1/T2 ikincil karşılaştırma olarak kalır.
  * V2 (doğrulama, seçim) ve T3/T4 (test, yalnız son ölçüm) aynı tutulan sözcük sınıfından (standart "tutulan sınıf" bölmesi), ama
    kalıpları, bağlaçları ve soru biçimleri birbirinden ve eğitimden farklı. Değişken sayısı 2–4 (adlar a–d / p–s).
  * Çerçeve TÜRLERİ eğitimde kapsanır; test, kapsanan çerçevelerde görülmemiş fiil / bağlaç / soru / değişken sayısını ölçer
    (iddia kapsamı budur; görülmemiş çerçeve türü ölçülmez).
  * Çapa: sözcük sonu (Ek 9 kuralı; doğrulama teşhisinde fiil tanımayı açan kural). Derleme: nlvars_free ile aynı (taşmasız, rule 1).
"""
from __future__ import annotations

import random
from typing import Dict, List

from research.v5_2.p8_integrated import nlvars_data as N
from research.v6 import nlvars_free as FR
from research.v6 import nlvars_pool as PL


def _x(frames: List[str], verbs: List[str]) -> List[str]:
    return [f.replace("{V}", v) for f in frames for v in verbs]


# ---------------- fiil sözlüğü (eğitim) ----------------
ADD_TR = ["artır", "artıralım", "artırın", "yükselt", "yükseltelim", "çoğalt", "çoğaltalım"]
ADD_INTR = ["artsın", "yükselsin", "çoğalsın", "artırılsın", "yükseltilsin"]
ADD_DAT = ["ekle", "ekleyelim", "ekleyin", "ilave et", "ilave edelim", "kat", "katalım", "eklensin", "ilave edilsin"]
SUB_TR = ["azalt", "azaltın", "düşür", "düşürelim", "eksilt", "eksiltelim"]
SUB_INTR = ["azalsın", "düşsün", "eksilsin", "azaltılsın", "düşürülsün"]
SUB_ABL = ["çıkar", "çıkaralım", "çıkarın", "çıkarılsın", "eksilt", "düşür"]
SET_ACC = ["yap", "yapalım", "olarak ayarla", "olarak güncelle", "olarak değiştir", "olarak ayarlayalım"]
SET_DAT = ["ata", "atayalım", "yaz", "yazalım", "atansın", "yazılsın"]
CP_DAT = ["ata", "atayalım", "kopyala", "kopyalayalım", "yaz", "yazalım", "ver", "verelim"]
CP_DAT_PASS = ["atansın", "yazılsın", "kopyalansın", "verilsin"]
CP_NOM = ["kopyalasın", "edinsin", "üstlensin"]
SW_NOM = ["yer değiştirsin", "takas edilsin", "değişsin", "değiş tokuş edilsin"]
SW_ACT = ["değiştir", "değiştirelim", "takas et", "takas edelim", "değiş tokuş et"]

POOL: Dict[str, List[str]] = {
    "set": [FR.FAMILIES[f]["set"] for f in FR.TRAIN_FAM] + [
        "{x} {k} ^olsun", "{x} artık ^{k}", "{x} şimdi ^{k}", "{x} yeni değer olarak {k} ^alsın", "{x.gen} değeri ^{k} olsun"]
        + _x(["{x.acc} {k} ^{V}", "{x.gen} değerini {k} ^{V}"], SET_ACC) + _x(["{x.dat} {k} ^{V}"], SET_DAT),
    "copy": [FR.FAMILIES[f]["copy"] for f in FR.TRAIN_FAM]
        + _x(["{y.gen} değerini {x.dat} ^{V}", "{x.dat} {y.gen} değerini ^{V}", "{y.acc} {x.dat} ^{V}"], CP_DAT)
        + _x(["{x.dat} {y} ^{V}", "{y} {x.dat} ^{V}", "{x.dat} {y.gen} değeri ^{V}"], CP_DAT_PASS)
        + _x(["{x} {y.gen} değerini ^{V}", "{x} değerini {y.abl} ^{V}"], CP_NOM)
        + ["{x}, {y} ile ^aynı olsun", "{x} artık {y} ile ^aynı", "{x} {y.dat} ^eşit olsun", "{x} {y.gen} değerine ^eşit olsun",
           "{x} {y.gen} değerine ^sahip olsun", "{x.acc} {y} ^yap", "{x.acc} {y} ^yapalım", "{x.acc} {y} ile ^aynı yap",
           "{x.gen} değeri {y.gen} değerine ^eşit olsun", "{x.gen} değeri {y.gen} değeri ^olsun", "{x.gen} değerini {y.gen} değeri ^yap"],
    "swap": [FR.FAMILIES[f]["swap"] for f in FR.TRAIN_FAM]
        + _x(["{x} ile {y} ^{V}"], SW_NOM) + _x(["{x} ve {y} ^{V}"], [v for v in SW_NOM if v != "yer değiştirsin"])
        + _x(["{x} ile {y.gen} yerini ^{V}", "{x} ile {y.gen} değerlerini ^{V}", "{x.acc} ve {y.acc} ^{V}", "{x} ile {y.acc} ^{V}"],
             SW_ACT),
    "add": [FR.FAMILIES[f]["add"] for f in FR.TRAIN_FAM]
        + _x(["{x.acc} {k} ^{V}", "{x.gen} değerini {k} ^{V}"], ADD_TR) + _x(["{x} {k} ^{V}", "{x.gen} değeri {k} ^{V}"], ADD_INTR)
        + _x(["{x.dat} {k} ^{V}", "{x.gen} üstüne {k} ^{V}", "{x.dat} {k} daha ^{V}"], ADD_DAT),
    "sub": [FR.FAMILIES[f]["sub"] for f in FR.TRAIN_FAM]
        + _x(["{x.acc} {k} ^{V}", "{x.gen} değerini {k} ^{V}"], SUB_TR) + _x(["{x} {k} ^{V}", "{x.gen} değeri {k} ^{V}"], SUB_INTR)
        + _x(["{x.abl} {k} ^{V}"], SUB_ABL),
    "q": PL.POOL["q"] + [" Sonunda {q.gen} değeri kaç?", " {q} neye eşit oldu?", " Son durumda {q} kaçtır?"],
}
DECL = PL.DECL + [("{x.acc} {k} ^yapalım", ["."]), ("{x.dat} {k} ^atansın", ["."]), ("{x} {k} ^olsun", [".", " diyelim."]),
                  ("{x.gen} değeri {k} ^olsun", ["."]), ("{x} {k} ^diyelim", ["."])]
DECL_PRE = PL.DECL_PRE + ["Öncelikle "]   # not: "Şöyle başlayalım: " F5 eğitim ailesinin bağlacı (Ek 7'den beri eğitimde)
OP_PRE = PL.OP_PRE
OP_SEP = PL.OP_SEP + [". Bundan sonra ", ". Şimdi ", "; sonra "]
DECL_SEP, DECL_LAST = PL.DECL_SEP, PL.DECL_LAST
HELD_EK10 = ("fazlalaş", "indir", " insin", "devral", "taşı", "belirle")
HELD_ALL = PL.HELD_ROOTS + HELD_EK10

# ---------------- yeni bağımsız aileler (tutulan sözcükler; kalıplar eğitimde yok) ----------------
FAM10 = {
    # doğrulama (seçim)
    "V2": FR.fam("{x.acc} {k} olarak ^belirleyelim", "{x.gen} değerini {k} olarak ^belirle", "{x} {y.gen} değerini ^devralsın",
                 "{x} ile {y} karşılıklı ^yer değiştirsin", "{x.acc} {k} ^fazlalaştır", "{x.acc} {k} ^indir",
                 " Tüm adımlardan sonra {q} kaç olur?", decl_pre="Başlarken ", op_sep=". Akabinde "),
    # test (yalnız son ölçüm)
    "T3": FR.fam("{x} için {k} ^belirlensin", "{x.dat} {k} değeri ^belirlensin", "{y.gen} değerini {x.dat} ^taşı",
                 "{x} ile {y.gen} yerlerini ^takas edelim", "{x} {k} ^fazlalaşsın", "{x} {k} ^insin",
                 " Sonuç olarak {q} kaçtır?", decl_pre="Şunları bilelim: ", decl_last=" ve ", op_sep=", bunun ardından "),
    "T4": FR.fam("{x.gen} başta değeri ^{k}", "{x.gen} değeri {k} olarak ^belirlensin", "{x} {y.abl} değeri ^devralsın",
                 "{x.acc} ve {y.acc} karşı karşıya ^takas et", "{x.gen} değerini {k} ^fazlalaştıralım", "{x.gen} değerini {k} ^indirelim",
                 " Bütün işlemler bitince {q.gen} değeri ne olur?", decl_pre="Elimizdeki değerler şöyle: ", decl_sep="; ",
                 decl_last="; ", op_sep=". Sonrasında "),
}
VAL10, TEST10 = ("V2",), ("T3", "T4")
REGIMES10 = ("fr_val_iid", "fr_val_ood", "fr_new_iid", "fr_new_ood")
SEED10 = {"val": 8_650_000, "test": 8_750_000}
TRAIN_NVARS = (2, 3, 4, 5, 6)
EVAL_NVARS = (2, 3, 4)


def sample_fam(rng: random.Random) -> dict:
    decl, posts = DECL[rng.randrange(len(DECL))]
    pre = DECL_PRE[rng.randrange(len(DECL_PRE))]
    if pre == "":
        pre = "Önce "        # rule 1: metin adla başlamaz
    return dict(decl=decl, decl_pre=pre, decl_sep=rng.choice(DECL_SEP), decl_last=rng.choice(DECL_LAST),
                decl_post=rng.choice(posts), op_pre=rng.choice(OP_PRE), op_post=".", q=rng.choice(POOL["q"]))


def build_frames(rng: random.Random, vnames, init, ops, q):
    """nlvars_pool.build_pool ile aynı çıktı biçimi; kalıplar ÇERÇEVE havuzundan, her cümle ve bağlaç ayrı seçilir."""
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
    for j, op in enumerate(ops):
        if j:
            t.s += rng.choice(OP_SEP)
        na = len(t.anchor)
        kind = op[0] if op[0] != "mod" else ("add" if op[2] > 0 else "sub")
        pat = rng.choice(POOL[kind])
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


def _finish(tok, text, evs, decl_chars, qreg, name_chars, ans, wordend: bool):
    from research.v5.v5g_bridge.bridge import Rendered
    ids, owner = N.char_to_tok(tok, text)
    pos = []
    for where, _e in evs:
        if isinstance(where, tuple):
            pos.append(pos[where[1]] + 1)
        else:
            pos.append(1 + owner[PL.word_end_char(text, where) if wordend else where])
    if len(set(pos)) != len(pos) or pos != sorted(pos) or pos[-1] > len(ids):
        raise ValueError("olay token çakışması")
    r = Rendered(text=text, ids=[FR.SORU_TOK] + ids + [FR.CEVAP_TOK], ev_pos=pos, events=[e for _, e in evs],
                 target=ans, query_reg=qreg, n_regs=max(4, len(decl_chars)))
    r.decl_pos = [1 + owner[c] for c in decl_chars]
    r.name_pos = [1 + owner[c] for c in name_chars]
    return r, [int(i) for i in tok.kodla(str(ans))] + [FR.SON_TOK]


def train_items(tok, seed: int, st: int, B: int, name_rule=None, wordend: bool = True):
    """Eğitim (Ek 10): çerçeve havuzu, eğitim adları, 2–6 değişken, 2–5 işlem, sözcük sonu çapası."""
    rng = random.Random(SEED10["val"] - 333_333 + 100_003 * seed + st)
    out: List = []
    while len(out) < B:
        vnames, n = rng.sample(N.POOL, rng.choice(TRAIN_NVARS)), rng.randint(2, 5)
        init, ops, q, ans = FR.gen_vars_nowrap(rng, n, vnames)
        try:
            r = _finish(tok, *build_frames(rng, vnames, init, ops, q), ans, wordend)
        except ValueError:
            continue
        if name_rule is None or FR.names_ok(r[0], name_rule):
            out.append(r)
    return out


def sample10(rng: random.Random, regime: str):
    _, grp, dist = regime.split("_")
    fams = {"val": VAL10, "new": TEST10}[grp]
    base, n = (N.IID_NAMES, rng.randint(2, 5)) if dist == "iid" else (N.OOD_NAMES, rng.randint(8, 12))
    vnames = base[:rng.choice(EVAL_NVARS)]
    fname = fams[rng.randrange(len(fams))]
    init, ops, q, ans = FR.gen_vars_nowrap(rng, n, vnames)
    return fname, vnames, init, ops, q, ans


def render10(tok, F: dict, vnames, init, ops, q, ans):
    text, evs, decl_chars, qreg, name_chars = FR.build_free(F, vnames, init, ops, q)
    return _finish(tok, text, evs, decl_chars, qreg, name_chars, ans, wordend=False)


def eval_items(tok, split: str, regime: str, n: int):
    """nlvars_free.eval_items ile aynı imza; REGIMES10 rejimleri yeni ailelerden, diğerleri nlvars_free'ye devredilir.
    Olay konumları (yalnız bridge@oracle tavanı için) eski çapa kuralıyla; cevap doğruluğu çapadan bağımsız."""
    if regime not in REGIMES10:
        return FR.eval_items(tok, split, regime, n)
    rng = random.Random(SEED10[split] + 1000 * REGIMES10.index(regime))
    out, skipped = [], 0
    while len(out) < n:
        fname, *it = sample10(rng, regime)
        try:
            out.append(render10(tok, FAM10[fname], *it))
        except ValueError:
            skipped += 1
    return out, skipped
