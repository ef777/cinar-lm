r"""V6-0 Ek 8 verisi: BİLEŞİMSEL ifade havuzu (eğitim). Her soruda her cümle parçası (giriş, tanım, işlem, bağlaç, soru)
havuzdan BAĞIMSIZ seçilir -> on binlerce yüzey biçimi. Doğrulama / test Ek 7 ile AYNI (nlvars_free V1 / T1–T2 aileleri; eval_items
nlvars_free'den), böylece Ek 7 (5 sabit aile) ile doğrudan karşılaştırılır.

Ek 7 teşhisi (`ek7_diag_val_ek7_s6.json`, yalnız doğrulama): 5 aileyle eğitilen ayrıştırıcı V1'de görülmemiş tanım biçiminde olay
bulamıyor (SET geri çağırma %10,6, tanım %0), görülmemiş fiilde (büyüt) ADDI %0 -> yüzey kalıbı ezberi. Hipotez: çeşitlilik.

Havuz kuralları (birim testi `tests/test_v6_ek7.py`): V1/T1/T2'nin hiçbir kalıbı havuzda YOK; havuz F1–F5 kalıplarını içerir.
Tutulan köklerden (V1: başla-, büyü-, küçül-; T1: aktar-, koy; T2: seç-, eşitle-, kabul) havuzda hiçbir kalıp YOK; ortak kökler
(artır, azalt, değiştir, ekle, çıkar, ata, ver...) paylaşılabilir. Çapa kuralı Ek 7 ile aynı (fiil ilk parçası / rakam).
"""
from __future__ import annotations

import random
from typing import List

from research.v5_2.p8_integrated import nlvars_data as N
from research.v6 import nlvars_free as FR

F = FR.FAMILIES
# tanım: (kalıp, izin verilen kapanış)
DECL = [(F["F1"]["decl"], ["."]), (F["F2"]["decl"], ["."]), (F["F3"]["decl"], ["."]), (F["F4"]["decl"], [".", " var."]),
        (F["F5"]["decl"], [".", " olsun."]),
        ("{x} ^{k}", [".", " olsun."]), ("{x} değişkeni {k} ^olsun", ["."]), ("{x} için değer ^{k}", ["."]),
        ("{x.gen} ilk değeri ^{k}", ["."]), ("{x} {k} ^değerinde", ["."]), ("{x} {k} ^olarak tanımlansın", ["."]),
        ("{x} değişkeninin değeri ^{k}", [".", " olsun."])]
POOL = {
    "set": [F[f]["set"] for f in FR.TRAIN_FAM] + [
        "{x} şimdi ^{k}", "{x.gen} değerini {k} ^yap", "{x.dat} {k} ^yaz", "{x} {k} ^olsun", "{x.acc} {k} ^olarak ayarla",
        "{x.acc} {k} ^olarak güncelle"],
    "copy": [F[f]["copy"] for f in FR.TRAIN_FAM] + [
        "{x.acc} {y} ^yap", "{y.gen} değerini {x.dat} ^ata", "{x} artık {y} ile ^aynı", "{x.dat} {y.acc} ^kopyala",
        "{y} {x.dat} ^kopyalansın", "{x.gen} değeri {y.gen} değerine ^eşit olsun"],
    "swap": [F[f]["swap"] for f in FR.TRAIN_FAM] + [
        "{x} ile {y.acc} ^takas et", "{x} ve {y.gen} değerlerini ^takas et", "{x.acc} ve {y.acc} ^değiş tokuş et",
        "{x} ile {y} ^değişsin", "{x} ile {y.gen} değerlerini ^değiştir"],
    "add": [F[f]["add"] for f in FR.TRAIN_FAM] + [
        "{x.acc} {k} ^yükselt", "{x.dat} {k} ^eklensin", "{x.acc} {k} ^çoğalt", "{x.gen} değerini {k} ^artır",
        "{x} {k} ^artırılsın"],
    "sub": [F[f]["sub"] for f in FR.TRAIN_FAM] + [
        "{x.abl} {k} ^eksilsin", "{x.acc} {k} ^düşür", "{x} {k} ^eksilsin", "{x.abl} {k} ^çıkarılsın",
        "{x.gen} değerini {k} ^azalt"],
    "q": [F[f]["q"] for f in FR.TRAIN_FAM] + [
        " {q} kaç oldu?", " Sonunda {q} kaçtır?", " {q.gen} son değeri nedir?", " Şu anda {q} kaç?", " En son {q} kaç?",
        " İşlemler bitince {q} kaç olur?"],
}
DECL_PRE = ["", "Önce ", "Başlangıçta ", "Başta ", "Elimizde ", "Şöyle başlayalım: ", "İlk durumda ", "Değerler: ",
            "Başlangıç değerleri: "]
DECL_SEP = [", ", "; "]
DECL_LAST = [", ", " ve "]
OP_PRE = [" ", " Sonra ", " Ardından "]
OP_SEP = ["; ", ". ", ", ardından ", ". Sonra ", ", sonra ", ". Ardından ", " ve sonra "]
HELD_ROOTS = ("başla", "büyü", "küçül", "aktar", " koy", "seç", "eşitle", "kabul")


def sample_fam(rng: random.Random) -> dict:
    """Her soru için karışık bir 'aile': tanım/işlemler/soru/bağlaçlar havuzdan bağımsız. İşlem kalıpları TEK kalıp değil, liste
    (her cümlede yeniden seçilir) -> build_pool kullanır."""
    decl, posts = DECL[rng.randrange(len(DECL))]
    pre = DECL_PRE[rng.randrange(len(DECL_PRE))]
    if pre == "":
        pre = "Önce "        # rule 1: metin adla başlamaz
    return dict(decl=decl, decl_pre=pre, decl_sep=rng.choice(DECL_SEP), decl_last=rng.choice(DECL_LAST),
                decl_post=rng.choice(posts), op_pre=rng.choice(OP_PRE), op_sep=None, op_post=".", q=rng.choice(POOL["q"]))


def build_pool(rng: random.Random, vnames, init, ops, q):
    """nlvars_free.build_free ile aynı çıktı; her işlem cümlesinin kalıbı ve her bağlaç ayrı seçilir."""
    fam = sample_fam(rng)
    # işlem başına kalıplar ve bağlaçlar önceden seçilir; sonra build_free'nin tek-kalıp arayüzüyle cümle cümle kurulur
    reg = {v: i for i, v in enumerate(vnames)}
    t = FR._Txt()
    t.s = fam["decl_pre"]
    evs, decl_chars = [], []
    from research.v5.v5a_execution.oracle import OP2ID
    from research.v5.v5g_bridge.bridge import Event
    for i, v in enumerate(vnames):
        if i:
            t.s += fam["decl_last"] if i == len(vnames) - 1 else fam["decl_sep"]
        na, nn = len(t.anchor), len(t.names)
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


def word_end_char(text: str, c: int) -> int:
    """Ek 9: çapa karakterinin içinde bulunduğu sözcüğün son karakteri (rakam dizisi ya da harf/kesme dizisi)."""
    if text[c].isdigit():
        while c + 1 < len(text) and text[c + 1].isdigit():
            c += 1
        return c
    while c + 1 < len(text) and (text[c + 1].isalpha() or text[c + 1] == "'"):
        c += 1
    return c


def render_pool(tok, rng: random.Random, vnames, init, ops, q, ans, wordend: bool = False):
    """nlvars_free.render_free'nin son adımıyla aynı (Ek 7 koşarken o modül değiştirilmesin diye burada yinelenir).
    wordend=True (Ek 9): olay, çapa sözcüğünün SON tokenına konur (nedensel ayrıştırıcı fiilin tamamını görmüş olur);
    azaltmanın SUB olayı yine bir sonraki tokenda. Varsayılan (False) Ek 8 ile bayt bayt aynı (parmak izi testi)."""
    from research.v5.v5g_bridge.bridge import Rendered
    text, evs, decl_chars, qreg, name_chars = build_pool(rng, vnames, init, ops, q)
    ids, owner = N.char_to_tok(tok, text)
    pos = []
    for where, _e in evs:
        if isinstance(where, tuple):
            pos.append(pos[where[1]] + 1)
        else:
            pos.append(1 + owner[word_end_char(text, where) if wordend else where])
    if len(set(pos)) != len(pos) or pos != sorted(pos) or pos[-1] > len(ids):
        raise ValueError("olay token çakışması")
    r = Rendered(text=text, ids=[FR.SORU_TOK] + ids + [FR.CEVAP_TOK], ev_pos=pos, events=[e for _, e in evs],
                 target=ans, query_reg=qreg, n_regs=4)
    r.decl_pos = [1 + owner[c] for c in decl_chars]
    r.name_pos = [1 + owner[c] for c in name_chars]
    return r, [int(i) for i in tok.kodla(str(ans))] + [FR.SON_TOK]


def train_items(tok, seed: int, st: int, B: int, name_rule=None, wordend: bool = False):
    """Eğitim (Ek 8): havuzdan karışık biçim, eğitim adları, 2–5 işlem. nlvars_free.train_items ile aynı imza.
    wordend=True: Ek 9 (sözcük sonu çapası)."""
    rng = random.Random(FR.SEED["train"] + 7_777_777 + 100_003 * seed + st)
    out: List = []
    while len(out) < B:
        vnames, n = rng.sample(N.POOL, 4), rng.randint(2, 5)
        init, ops, q, ans = FR.gen_vars_nowrap(rng, n, vnames)
        try:
            r = render_pool(tok, rng, vnames, init, ops, q, ans, wordend=wordend)
        except ValueError:
            continue
        if name_rule is None or FR.names_ok(r[0], name_rule):
            out.append(r)
    return out


eval_items = FR.eval_items          # doğrulama / test: Ek 7 ile aynı (V1 / T1–T2 aileleri)
