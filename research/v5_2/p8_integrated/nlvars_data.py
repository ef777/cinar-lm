r"""P8b verisi: V4 `nl_vars` doğal-dil değişken soruları -> V5-A ISA olayları (YALNIZ eğitim etiketi / tanı).

Metin biçimi V4 `gen_nl_vars` ile BİREBİR (değerlendirme düz ekintok tokenlaması: `greedy_answer` ile aynı):
  "Değişkenler: a=2, b=5, c=2, d=8. İşlemler: takas(d, c); b = a; d = (d + 1) mod 10. Son durumda d kaçtır?"
Derleme (eğitim etiketi): değişken -> yazmaç BİLDİRİM SIRASIYLA (r0..r3); r6 geçici.
  bildirim  v=k        -> SET r_v, k            @ k rakamı
  atama     x = k      -> SET r_x, k            @ k rakamı
  kopya     x = y      -> COPY r_x, r_y         @ y adı
  takas     takas(u,v) -> SWAP r_u, r_v         @ ')'
  artış     x = (x + d) mod 10 -> ADDI r_x, r_x, d            @ d rakamı
  azalış    x = (x - d) mod 10 -> SET r6, d @ d rakamı ; SUB r_x, r_x, r6 @ ')'
İşlemci değeri MODSUZ izler (y; 6-bit, işaretli); SET/COPY/SWAP/±d mod-10 denkliğini korur -> cevap = y mod 10. Mod 10
indirgemesini cevabı yazan ÖĞRENİLMİŞ okuma katmanı yapar (ondalık kodlayıcının onlar/birler basamağından). Gerekçe: Horner okuyucu
tek token " 10"u okuyamaz (bir token = bir rakam adımı); bu yüzden 10 sabiti kullanılmaz.
"""
from __future__ import annotations

import random
from typing import List, Tuple

from research.v5.v5a_execution.oracle import OP2ID
from research.v5.v5g_bridge.bridge import Event, Rendered

SORU_TOK, CEVAP_TOK, SON_TOK = 64020, 64021, 64022
POOL = [c for c in "abcdefghijklmnotuvwxyz" if c not in "pqrs"]   # eğitim adları; p, q, r, s YALNIZ OOD testte
OOD_NAMES = ["p", "q", "r", "s"]
IID_NAMES = ["a", "b", "c", "d"]
R_TMP = 6
SEED_TRAIN, SEED_VAL, SEED_TEST = 8_100_000, 8_200_000, 8_300_000


def gen_vars(rng: random.Random, n_steps: int, vnames: List[str]):
    """`nl_tasks.gen_nl_vars` ile aynı RNG çağrı sırası (vnames = [p,q,r,s] / [a,b,c,d] iken metin birebir aynı)."""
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
            dlt = rng.choice([-2, -1, 1, 2])
            vals[dst] = (vals[dst] + dlt) % 10
            ops.append(("mod", dst, dlt))
    q = rng.choice(vnames)
    return init, ops, q, vals[q]


def build_text(vnames, init, ops, q):
    """Metin + (karakter konumu, Event) çapaları."""
    reg = {v: i for i, v in enumerate(vnames)}
    anchors = []
    s = "Değişkenler: "
    for i, v in enumerate(vnames):
        if i:
            s += ", "
        s += f"{v}="
        anchors.append((len(s), Event(OP2ID["SET"], dst=reg[v], imm=init[v])))
        s += str(init[v])
    s += ". İşlemler: "
    for j, op in enumerate(ops):
        if j:
            s += "; "
        if op[0] == "set":
            s += f"{op[1]} = "
            anchors.append((len(s), Event(OP2ID["SET"], dst=reg[op[1]], imm=op[2])))
            s += str(op[2])
        elif op[0] == "copy":
            s += f"{op[1]} = "
            anchors.append((len(s), Event(OP2ID["COPY"], dst=reg[op[1]], src1=reg[op[2]])))
            s += op[2]
        elif op[0] == "swap":
            s += f"takas({op[1]}, {op[2]}"
            anchors.append((len(s), Event(OP2ID["SWAP"], dst=reg[op[1]], src1=reg[op[2]])))
            s += ")"
        else:
            x, d = op[1], op[2]
            sign = "+" if d > 0 else "-"
            s += f"{x} = ({x} {sign} "
            if d > 0:
                anchors.append((len(s), Event(OP2ID["ADDI"], dst=reg[x], src1=reg[x], imm=d)))
            else:
                anchors.append((len(s), Event(OP2ID["SET"], dst=R_TMP, imm=-d)))
            s += str(abs(d))
            if d < 0:
                anchors.append((len(s), Event(OP2ID["SUB"], dst=reg[x], src1=reg[x], src2=R_TMP)))
            s += ") mod 10"
    s += f". Son durumda {q} kaçtır?"
    return s, anchors, reg[q]


def char_to_tok(tok, text: str) -> Tuple[List[int], List[int]]:
    ids = [int(i) for i in tok.kodla(text)]
    lens = [len(tok.coz([i])) for i in ids]
    if sum(lens) != len(text) or tok.coz(ids) != text:
        raise ValueError("ekintok ofset uyumsuzluğu")
    owner = []
    for k, ln in enumerate(lens):
        owner += [k] * ln
    return ids, owner


def render_vars(tok, vnames, init, ops, q, ans) -> Tuple[Rendered, List[int]]:
    text, anchors, qreg = build_text(vnames, init, ops, q)
    ids, owner = char_to_tok(tok, text)
    pos = [1 + owner[c] for c, _ in anchors]                 # +1: SORU_TOK
    if len(set(pos)) != len(pos) or pos != sorted(pos):
        raise ValueError("olay token çakışması")
    r = Rendered(text=text, ids=[SORU_TOK] + ids + [CEVAP_TOK], ev_pos=pos, events=[e for _, e in anchors],
                 target=ans, query_reg=qreg, n_regs=4)
    ans_ids = [int(i) for i in tok.kodla(str(ans))] + [SON_TOK]
    return r, ans_ids


def execute_events(events, n_regs: int = 8) -> List[int]:
    """Olay programını Z_64'te yürüt (tanı/derleyici sınaması)."""
    R = [0] * n_regs
    for e in events:
        if e.op == OP2ID["SET"]:
            R[e.dst] = e.imm % 64
        elif e.op == OP2ID["COPY"]:
            R[e.dst] = R[e.src1]
        elif e.op == OP2ID["SWAP"]:
            R[e.dst], R[e.src1] = R[e.src1], R[e.dst]
        elif e.op == OP2ID["ADDI"]:
            R[e.dst] = (R[e.src1] + e.imm) % 64
        elif e.op == OP2ID["SUB"]:
            R[e.dst] = (R[e.src1] - R[e.src2]) % 64
        else:
            raise ValueError(e.op)
    return R


def signed6(v: int) -> int:
    return v - 64 if v >= 32 else v


def sample(rng: random.Random, regime: str):
    """train: rastgele 4 ad (POOL), 2–5 adım · iid: a–d, 2–5 · ood: p–s, 8–12 (resmî OOD) · ood_len: a–d, 8–12 · ood_name: p–s, 2–5."""
    if regime == "train":
        vnames = rng.sample(POOL, 4)
        n = rng.randint(2, 5)
    elif regime == "iid":
        vnames, n = IID_NAMES, rng.randint(2, 5)
    elif regime == "ood":
        vnames, n = OOD_NAMES, rng.randint(8, 12)
    elif regime == "ood_len":
        vnames, n = IID_NAMES, rng.randint(8, 12)
    elif regime == "ood_name":
        vnames, n = OOD_NAMES, rng.randint(2, 5)
    else:
        raise ValueError(regime)
    init, ops, q, ans = gen_vars(rng, n, vnames)
    return vnames, init, ops, q, ans


REGIMES = ("iid", "ood", "ood_len", "ood_name")


def eval_items(tok, split: str, regime: str, n: int):
    base = SEED_TEST if split == "test" else SEED_VAL
    rng = random.Random(base + 1000 * REGIMES.index(regime))
    out, skipped = [], 0
    while len(out) < n:
        it = sample(rng, regime)
        try:
            out.append(render_vars(tok, *it))
        except ValueError:
            skipped += 1
    return out, skipped


def train_items(tok, seed: int, st: int, B: int):
    rng = random.Random(SEED_TRAIN + 100_003 * seed + st)
    out = []
    while len(out) < B:
        try:
            out.append(render_vars(tok, *sample(rng, "train")))
        except ValueError:
            pass
    return out
