r"""V6-0 Ek 7 verisi: `nl_vars` değişken sorularının SERBEST TÜRKÇE biçimleri (ifade aileleri) -> V5-A ISA olayları.

Anlam `nlvars_data` ile aynı: 4 değişken, atama / kopya / takas / ±1–2; yalnız (a) taşma YOK (değer hep 0..9; "x'e 2 ekle"
cümlesi mod 10 demeden doğru olsun diye ±d taşırmayacak biçimde seçilir) ve (b) metin aileden aileye değişir.
Etiketler (olay, tanım konumu) YALNIZ eğitim ve tanı içindir; çıkarımda kullanılmaz.

Aileler (her soru tek aileyle yazılır):
  eğitim  F1–F5    (5 aile; eğitimde görülür)
  doğrulama V1     (eğitimde GÖRÜLMEZ; köprü seçimi yalnız buradan)
  test    T1, T2   (eğitimde ve seçimde GÖRÜLMEZ; yalnız son ölçüm)
Aileler aynı kökleri paylaşabilir (artır / arttıralım), aynı tam kalıbı paylaşmaz.

Olay çapaları (token-senkron işlemci için):
  * Türkçe fiil sonda: işlem türü çoğu ailede ancak fiilde belli olur. Bu yüzden olay FİİL token'ına çapalanır; sabit (k),
    Horner okuyucunun mandalında (L) fiile kadar tutulur (HornerReader `tut` eylemi; öğrenilir).
  * Sayıdan önce işlemi söyleyen kalıplarda ("x artık 5", "x=5") olay rakama çapalanır (orijinal biçim gibi).
  * Azaltma iki olaydır: SET r6, d @ fiil ; SUB r_x, r_x, r6 @ fiilden SONRAKİ token.
  * Tanım (sembol tablosu yazma etiketi): tanım cümlesindeki ad token'ı (`decl_pos`).
Kalıp sözdizimi: {x} {y} {q} ad (ör. {x.acc} = belirtme hâli eki), {k} tek rakam, ^ = sonraki karakterin token'ı olay çapası.
"""
from __future__ import annotations

import random
import re
from typing import Dict, List, Tuple

from research.v5.v5a_execution.oracle import OP2ID
from research.v5.v5g_bridge.bridge import Event, Rendered
from research.v5_2.p8_integrated import nlvars_data as N

SORU_TOK, CEVAP_TOK, SON_TOK = N.SORU_TOK, N.CEVAP_TOK, N.SON_TOK
R_TMP = N.R_TMP
SEED = {"train": 8_500_000, "val": 8_600_000, "test": 8_700_000}

# Harf adlarının son ünlüsü (be, ce, ka, kü, iks ...): ek uyumu için. x = "iks" (ünsüzle biter).
_LV = {c: "e" for c in "bcdfghjlmnprstvwyz"}
_LV.update({"a": "a", "e": "e", "ı": "ı", "i": "i", "k": "a", "o": "o", "u": "u", "q": "ü", "ö": "ö", "ü": "ü"})
_H4 = {"a": "ı", "ı": "ı", "e": "i", "i": "i", "o": "u", "u": "u", "ö": "ü", "ü": "ü"}
_H2 = {"a": "a", "ı": "a", "o": "a", "u": "a", "e": "e", "i": "e", "ö": "e", "ü": "e"}


def suf(n: str, case: str) -> str:
    """Tek harfli değişken adına Türkçe hâl eki (kesmeyle): a'yı, b'ye, k'nın, x'ten ..."""
    if not case:
        return n
    if n == "x":
        return n + {"acc": "'i", "dat": "'e", "gen": "'in", "abl": "'ten"}[case]
    v = _LV[n]
    return n + {"acc": "'y" + _H4[v], "dat": "'y" + _H2[v], "gen": "'n" + _H4[v] + "n", "abl": "'d" + _H2[v] + "n"}[case]


def fam(decl, set_, copy, swap, add, sub, q, decl_pre="", decl_sep=", ", decl_last=", ", decl_post=".",
        op_pre=" ", op_sep="; ", op_post="."):
    return dict(decl=decl, set=set_, copy=copy, swap=swap, add=add, sub=sub, q=q, decl_pre=decl_pre, decl_sep=decl_sep,
                decl_last=decl_last, decl_post=decl_post, op_pre=op_pre, op_sep=op_sep, op_post=op_post)


FAMILIES: Dict[str, dict] = {
    # --- eğitim ---
    "F1": fam("{x} {k} ^olsun", "{x.acc} {k} ^yap", "{x.dat} {y.gen} değerini ^ver", "{x} ile {y.gen} yerini ^değiştir",
              "{x.acc} {k} ^artır", "{x.acc} {k} ^azalt", " Son olarak {q} kaç olur?", decl_pre="Önce "),
    "F2": fam("{x}=^{k}", "{x} değişkenine {k} ^ata", "{y.gen} değerini {x.dat} ^kopyala", "{x} ve {y} ^takas edilsin",
              "{x} {k} ^artsın", "{x} {k} ^azalsın", " Şimdi {q} kaçtır?", decl_pre="Başlangıçta ", decl_last=" ve ",
              op_sep=". "),
    "F3": fam("{x.gen} değeri ^{k}", "{x} artık ^{k}", "{x}, {y} ile ^aynı olsun", "{x} ile {y} ^yer değiştirsin",
              "{x.dat} {k} ^ekle", "{x.abl} {k} ^çıkar", " Sonuçta {q.gen} değeri nedir?", decl_pre="Başta ", decl_last=" ve ",
              op_pre=" Sonra ", op_sep=", ardından "),
    "F4": fam("{x} = ^{k}", "{x} yeni değer olarak {k} ^alsın", "{x.dat} {y} ^atansın",
              "{x} ile {y.gen} değerleri ^değiş tokuş edilsin", "{x.gen} değeri {k} ^artsın", "{x.gen} değeri {k} ^düşsün",
              " {q} en sonda kaç olur?", decl_pre="Elimizde ", decl_post=" var.", op_sep=". Sonra "),
    "F5": fam("{x} sayısı ^{k}", "{x.acc} {k} ^olarak değiştir", "{y.acc} {x.dat} ^yaz", "{x} ile {y.acc} ^değiştir",
              "{x.dat} {k} ^ilave et", "{x.acc} {k} ^eksilt", " İşlemlerden sonra {q} kaç?", decl_pre="Şöyle başlayalım: ", decl_last=" ve ",
              decl_post=" olsun."),
    # --- doğrulama (seçim) ---
    "V1": fam("{x} {k} ile ^başlasın", "{x.gen} yeni değeri {k} ^olsun", "{x} {y.gen} değerini ^alsın",
              "{x} ve {y} ^yer değiştirsin", "{x.acc} {k} ^büyüt", "{x.acc} {k} ^küçült",
              " Bütün bunlardan sonra {q} kaç eder?", decl_pre="İlk olarak ", op_sep=". Daha sonra "),
    # --- test (yalnız son ölçüm) ---
    "T1": fam("{x} başlangıçta ^{k}", "{x.dat} {k} ^verilsin", "{y.gen} değeri {x.dat} ^aktarılsın",
              "{x} ile {y.gen} değerlerini ^karşılıklı değiştir", "{x.gen} üstüne {k} ^koy", "{x.abl} {k} ^düş",
              " En sonunda {q} neye eşittir?", decl_pre="Diyelim ki ", decl_last=" ve ", op_sep=". Bundan sonra "),
    "T2": fam("{x} için {k} ^seçelim", "{x.acc} {k} ^kabul edelim", "{x.acc} {y.dat} ^eşitleyelim",
              "{x} ile {y.gen} yerlerini ^değiştirelim", "{x.acc} {k} ^arttıralım", "{x.acc} {k} ^azaltalım",
              " Peki {q} şu an kaç?", decl_pre="Hadi ", op_sep=", sonra da "),
}
TRAIN_FAM, VAL_FAM, TEST_FAM = ("F1", "F2", "F3", "F4", "F5"), ("V1",), ("T1", "T2")
REGIMES = ("free_seen_iid", "free_seen_ood", "free_val_iid", "free_val_ood", "free_new_iid", "free_new_ood")

_SLOT = re.compile(r"\{(x|y|q|k)(?:\.(acc|dat|gen|abl))?\}|\^")


def gen_vars_nowrap(rng: random.Random, n_steps: int, vnames: List[str]):
    """`nlvars_data.gen_vars` ile aynı işlem dağılımı; ±d değeri 0..9 dışına TAŞIRMAZ (uygun d'ler arasından seçilir)."""
    vals = {v: rng.randint(1, 9) for v in vnames}
    init = dict(vals)
    ops = []
    for _ in range(n_steps):
        r = rng.random()
        if r < 0.30:
            dst = rng.choice(vnames)
            nv = rng.randint(0, 9)
            vals[dst] = nv
            ops.append(("set", dst, nv))
        elif r < 0.60:
            dst, src = rng.sample(vnames, 2)
            vals[dst] = vals[src]
            ops.append(("copy", dst, src))
        elif r < 0.85:
            u, v = rng.sample(vnames, 2)
            vals[u], vals[v] = vals[v], vals[u]
            ops.append(("swap", u, v))
        else:
            dst = rng.choice(vnames)
            dlt = rng.choice([d for d in (-2, -1, 1, 2) if 0 <= vals[dst] + d <= 9])
            vals[dst] += dlt
            ops.append(("mod", dst, dlt))
    q = rng.choice(vnames)
    return init, ops, q, vals[q]


class _Txt:
    def __init__(self):
        self.s = ""
        self.anchor: List[int] = []     # ^ işaretlerinin karakter konumları (sırayla)
        self.names: List[int] = []      # ad yuvalarının karakter konumları (hepsi)

    def put(self, pat: str, x: str = "", y: str = "", k: int = 0, q: str = ""):
        i = 0
        for m in _SLOT.finditer(pat):
            self.s += pat[i:m.start()]
            i = m.end()
            if m.group(0) == "^":
                self.anchor.append(len(self.s))
                continue
            slot, case = m.group(1), m.group(2) or ""
            if slot == "k":
                self.s += str(k)
            else:
                self.names.append(len(self.s))
                self.s += suf({"x": x, "y": y, "q": q}[slot], case)
        self.s += pat[i:]


def build_free(F: dict, vnames, init, ops, q):
    """Metin + olaylar [(karakter konumu | ('sonraki', önceki olay sırası)), Event] + tanım adı karakter konumları."""
    reg = {v: i for i, v in enumerate(vnames)}
    t = _Txt()
    t.s = F["decl_pre"]
    evs, decl_chars = [], []
    for i, v in enumerate(vnames):
        if i:
            t.s += F["decl_last"] if i == len(vnames) - 1 else F["decl_sep"]
        na, nn = len(t.anchor), len(t.names)
        t.put(F["decl"], x=v, k=init[v])
        assert len(t.anchor) == na + 1 and len(t.names) == nn + 1
        decl_chars.append(t.names[-1])
        evs.append((t.anchor[-1], Event(OP2ID["SET"], dst=reg[v], imm=init[v])))
    t.s += F["decl_post"] + F["op_pre"]
    for j, op in enumerate(ops):
        if j:
            t.s += F["op_sep"]
        na = len(t.anchor)
        kind = op[0]
        if kind == "set":
            t.put(F["set"], x=op[1], k=op[2])
            evs.append((t.anchor[na], Event(OP2ID["SET"], dst=reg[op[1]], imm=op[2])))
        elif kind == "copy":
            t.put(F["copy"], x=op[1], y=op[2])
            evs.append((t.anchor[na], Event(OP2ID["COPY"], dst=reg[op[1]], src1=reg[op[2]])))
        elif kind == "swap":
            t.put(F["swap"], x=op[1], y=op[2])
            evs.append((t.anchor[na], Event(OP2ID["SWAP"], dst=reg[op[1]], src1=reg[op[2]])))
        elif op[2] > 0:
            t.put(F["add"], x=op[1], k=op[2])
            evs.append((t.anchor[na], Event(OP2ID["ADDI"], dst=reg[op[1]], src1=reg[op[1]], imm=op[2])))
        else:
            t.put(F["sub"], x=op[1], k=-op[2])
            evs.append((t.anchor[na], Event(OP2ID["SET"], dst=R_TMP, imm=-op[2])))
            evs.append((("next", len(evs) - 1), Event(OP2ID["SUB"], dst=reg[op[1]], src1=reg[op[1]], src2=R_TMP)))
        assert len(t.anchor) == na + 1, (kind, F)
    t.s += F["op_post"]
    t.put(F["q"], q=q)
    return t.s, evs, decl_chars, reg[q], t.names


def render_free(tok, F: dict, vnames, init, ops, q, ans) -> Tuple[Rendered, List[int]]:
    text, evs, decl_chars, qreg, name_chars = build_free(F, vnames, init, ops, q)
    ids, owner = N.char_to_tok(tok, text)
    pos = []
    for where, _e in evs:
        pos.append(pos[where[1]] + 1 if isinstance(where, tuple) else 1 + owner[where])   # +1: SORU_TOK
    if len(set(pos)) != len(pos) or pos != sorted(pos) or pos[-1] > len(ids):
        raise ValueError("olay token çakışması")
    r = Rendered(text=text, ids=[SORU_TOK] + ids + [CEVAP_TOK], ev_pos=pos, events=[e for _, e in evs],
                 target=ans, query_reg=qreg, n_regs=4)
    r.decl_pos = [1 + owner[c] for c in decl_chars]
    r.name_pos = [1 + owner[c] for c in name_chars]
    ans_ids = [int(i) for i in tok.kodla(str(ans))] + [SON_TOK]
    return r, ans_ids


def sample_free(rng: random.Random, regime: str):
    """regime: 'train' (F1–F5, eğitim adları, 2–5 işlem) veya REGIMES öğesi (aile kümesi × iid a–d 2–5 / ood p–s 8–12)."""
    if regime == "train":
        fams, vnames, n = TRAIN_FAM, rng.sample(N.POOL, 4), rng.randint(2, 5)
    else:
        _, grp, dist = regime.split("_")
        fams = {"seen": TRAIN_FAM, "val": VAL_FAM, "new": TEST_FAM}[grp]
        vnames, n = (N.IID_NAMES, rng.randint(2, 5)) if dist == "iid" else (N.OOD_NAMES, rng.randint(8, 12))
    fname = fams[rng.randrange(len(fams))]
    init, ops, q, ans = gen_vars_nowrap(rng, n, vnames)
    return fname, vnames, init, ops, q, ans


def eval_items(tok, split: str, regime: str, n: int):
    """`nlvars_data.eval_items` ile aynı imza (train_p8b.eval_nlvars `data=` ile kullanır)."""
    rng = random.Random(SEED[split] + 1000 * REGIMES.index(regime))
    out, skipped = [], 0
    while len(out) < n:
        fname, *it = sample_free(rng, regime)
        try:
            out.append(render_free(tok, FAMILIES[fname], *it))
        except ValueError:
            skipped += 1
    return out, skipped


def names_ok(r, rule: int = 1) -> bool:
    """Her ad yuvası ad önseline göre ad mı (ör. ' ve o' tek token olunca 'o' ad sayılmaz)."""
    from research.v5_2.p8_integrated.symtab import name_index_list
    ni = name_index_list(r.ids, rule)
    return all(ni[p] > 0 for p in r.name_pos)


def train_items(tok, seed: int, st: int, B: int, name_rule=None):
    """Eğitim: F1–F5. name_rule verilirse adı o ad önseline göre tanınmayan sorular ATLANIR (yalnız eğitimde; test süzülmez)."""
    rng = random.Random(SEED["train"] + 100_003 * seed + st)
    out = []
    while len(out) < B:
        fname, *it = sample_free(rng, "train")
        try:
            r = render_free(tok, FAMILIES[fname], *it)
        except ValueError:
            continue
        if name_rule is None or names_ok(r[0], name_rule):
            out.append(r)
    return out
