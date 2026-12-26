r"""P3c-b veri: V4 code_exec metni -> token'lar + token başına E=4 mikro-işlem yuvası etiketi (YALNIZ eğitim/değerlendirme).

Eğitim üreticisi V4 `gen_code_exec`'in IID aralıklarını birebir kullanır; tek fark ADLAR: V4 OOD adları (t, res, k, p, q, r) HARİÇ
tutulan bir havuzdan rastgele seçilir (eşit bütçeli kontrol de aynı veriyi görür). Sayı okuryazarlığı (lit) ayrı: `v = N; print(v)`,
N ∈ [−128, 127] (aritmetik genelleme verisinden ayrı; DESIGN §3).
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch

from research.v5.v5g_bridge.bridge import CEVAP_TOK, PAD_TOK, SORU_TOK
from research.v5_2 import v52_data as D
from research.v5_2.p3c import isa8 as I
from research.v5_2.p3c.p3c_text import char_to_tok, tokenize_code

E_SLOTS = 4
OOD_NAMES = {"t", "res", "k", "p", "q", "r"}
NAME_POOL = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "m", "n", "s", "u", "v", "w", "x", "y", "z",
             "acc", "tot", "cnt", "val", "num", "idx", "foo", "bar", "toplam", "sayi", "deger", "sonuc", "adim", "z1", "a2"]
LIST_POOL = [("xs", "x"), ("ys", "y"), ("vals", "v"), ("nums", "n"), ("arr", "a"), ("ls", "e")]
assert not (set(NAME_POOL) & OOD_NAMES)
IMM_LIT, IMM_NEG, IMM_CONST = 0, 1, 2


def gen_train_code(rng: random.Random) -> str:
    """V4 gen_code_exec(ood=False) ile aynı yapı ve aralıklar; adlar havuzdan."""
    kind = rng.randrange(4)
    if kind == 0:
        n_lim = rng.randint(4, 7)
        mod_k = rng.choice([2, 3, 4])
        add_v = rng.randint(2, 5)
        sub_v = rng.randint(1, 3)
        acc, iv = rng.sample(NAME_POOL, 2)
        return (f"{acc} = 0\nfor {iv} in range(1, {n_lim + 1}):\n    if {iv} % {mod_k} == 0:\n        {acc} += {add_v}\n"
                f"    else:\n        {acc} -= {sub_v}\nprint({acc})")
    if kind == 1:
        vn = rng.sample(NAME_POOL, 3)
        vals = [rng.randint(1, 9) for _ in range(3)]
        n_ops = rng.randint(3, 4)
        lines = [f"{vn[0]}, {vn[1]}, {vn[2]} = {vals[0]}, {vals[1]}, {vals[2]}"]
        for _ in range(n_ops):
            op = rng.randrange(4)
            i, j = rng.sample(range(3), 2)
            if op == 0:
                lines.append(f"{vn[i]}, {vn[j]} = {vn[j]}, {vn[i]}")
            elif op == 1:
                lines.append(f"{vn[i]} += {rng.randint(1, 6)}")
            elif op == 2:
                lines.append(f"{vn[i]} = {vn[i]} + {vn[j]}")
            else:
                thr, c = rng.randint(4, 12), rng.randint(2, 5)
                lines.append(f"if {vn[i]} > {thr}: {vn[j]} -= {c}\nelse: {vn[j]} += {c}")
        lines.append(f"print({vn[rng.randrange(3)]})")
        return "\n".join(lines)
    if kind == 2:
        n_el = rng.randint(4, 6)
        arr = [rng.randint(-5, 12) for _ in range(n_el)]
        thr = rng.randint(1, 6)
        ln, en = rng.choice(LIST_POOL)
        k = rng.choice(["sum_gt", "cnt_even", "max_val"])
        if k == "sum_gt":
            return f"{ln} = {arr}\nprint(sum({en} for {en} in {ln} if {en} > {thr}))"
        if k == "cnt_even":
            return f"{ln} = {arr}\nprint(sum(1 for {en} in {ln} if {en} % 2 == 0))"
        return f"{ln} = {arr}\nprint(max({ln}) - min({ln}))"
    x = rng.randint(6, 15)
    step = rng.randint(2, 4)
    xv, cv = rng.sample(NAME_POOL, 2)
    return f"{xv} = {x}\n{cv} = 0\nwhile {xv} > 0:\n    {xv} -= {step}\n    {cv} += 1\nprint({cv})"


def lit_code(rng: random.Random) -> str:
    v = rng.choice(NAME_POOL)
    return f"{v} = {rng.randint(-128, 127)}\nprint({v})"


@dataclass
class Item:
    code: str
    ids: List[int]            # SORU + baş + kod + CEVAP
    ans: List[int]            # cevap token'ları + SON
    slots: List[List[I.Ins]]  # token başına mikro-işlemler (program sırası)
    prog: List[I.Ins]
    query: int
    target: int
    fam: int
    imm_src: List[List[int]]


def _imm_source(ins: I.Ins, code: str) -> int:
    """imm kaynağı etiketi: çapa karakterinde biten sabit (LIT), onun negatifi (NEG) ya da sabit tablo (CONST)."""
    if ins.op not in I.USES_IMM:
        return -100
    if ins.op in (I.OP["LOAD"], I.OP["STORE"]):
        return IMM_CONST                        # liste tabanı (8) her zaman sabit
    a = ins.anchor
    if code[a].isdigit():
        k = a
        while k > 0 and code[k - 1].isdigit():
            k -= 1
        v = int(code[k:a + 1])
        im = ins.imm % I.MOD
        pre = code[:k].rstrip()
        if ins.op == I.OP["ADDI"]:
            # x += c -> LIT; x -= c -> NEG; for başlığındaki v-1 / L-1 / v+1 sabitleri -> CONST
            if pre.endswith("+=") and im == v % I.MOD:
                return IMM_LIT
            if pre.endswith("-=") and im == (-v) % I.MOD:
                return IMM_NEG
            return IMM_CONST
        if pre.endswith("-") and im == (-v) % I.MOD:
            return IMM_NEG                      # negatif sabit (-2)
        if im == v % I.MOD:
            return IMM_LIT
    return IMM_CONST


def make_item(code: str, tk) -> Item:
    c = I.compile_code(code)
    ids, st, en = tokenize_code(code, tk)
    T0 = 1                                      # SORU
    slots: List[List[I.Ins]] = [[] for _ in range(len(ids) + 2)]
    srcs: List[List[int]] = [[] for _ in range(len(ids) + 2)]
    for ins in c.prog:
        t = char_to_tok(st, en, ins.anchor) + T0
        slots[t].append(ins)
        srcs[t].append(_imm_source(ins, code))
    assert max(len(s) for s in slots) <= E_SLOTS
    ans = tk.encode(str(c.answer))[0] + [D.SON_TOK]
    return Item(code, [SORU_TOK] + ids + [CEVAP_TOK], ans, slots, c.prog, c.query, c.answer, I.family(code), srcs)


def pack_c(items: List[Item]) -> Dict[str, torch.Tensor]:
    B = len(items)
    T = max(len(it.ids) + len(it.ans) for it in items)
    E = E_SLOTS
    ids = torch.full((B, T), PAD_TOK, dtype=torch.long)
    valid = torch.zeros(B, T)
    op = torch.full((B, T, E), -100, dtype=torch.long)
    dst, s1, s2, lp, imm, isrc = (torch.full((B, T, E), -100, dtype=torch.long) for _ in range(6))
    q_pos = torch.full((B, T), -100, dtype=torch.long)
    y = torch.full((B, T), -100, dtype=torch.long)
    gate_t = torch.full((B, T), -1.0)
    query = torch.zeros(B, dtype=torch.long)
    target = torch.zeros(B, dtype=torch.long)
    cevap = torch.zeros(B, dtype=torch.long)
    for b, it in enumerate(items):
        seq = it.ids + it.ans
        n = len(seq)
        ids[b, :n] = torch.tensor(seq)
        valid[b, :n] = 1.0
        n_in = len(it.ids)
        op[b, :n_in] = 0
        gate_t[b, :n] = 0.0
        for t in range(n_in):
            for e, (ins, src) in enumerate(zip(it.slots[t], it.imm_src[t])):
                o = ins.op
                op[b, t, e] = o
                dst[b, t, e] = ins.dst if o in I.USES_DST else 0
                s1[b, t, e] = ins.src1 if o in I.USES_S1 else 0
                s2[b, t, e] = ins.src2 if o in I.USES_S2 else 0
                if o in I.IF_OPS:
                    lp[b, t, e] = ins.loop
                if o in I.USES_IMM:
                    imm[b, t, e] = ins.imm % I.MOD
                    isrc[b, t, e] = src
        c = n_in - 1
        for j, tid in enumerate(it.ans):
            y[b, c + j] = tid
            q_pos[b, c + j] = it.query
            gate_t[b, c + j] = 1.0
        query[b] = it.query
        target[b] = it.target
        cevap[b] = c
    return {"ids": ids, "valid": valid, "op": op, "dst": dst, "src1": s1, "src2": s2, "loop": lp, "imm": imm, "imm_src": isrc,
            "q_pos": q_pos, "y": y, "gate_t": gate_t, "query": query, "target": target, "cevap": cevap}


def pack_neg_c(seqs: List[List[int]]) -> Dict[str, torch.Tensor]:
    """Negatif metin (Türkçe / NL soru-cevap): tüm yuvalar NOP, kapı kapalı."""
    nb = D.pack_negatives(seqs, False)
    B, T = nb["ids"].shape
    v = nb["valid"] > 0
    op = torch.where(v.unsqueeze(-1).expand(B, T, E_SLOTS), torch.zeros(B, T, E_SLOTS, dtype=torch.long),
                     torch.full((B, T, E_SLOTS), -100, dtype=torch.long))
    out = {"ids": nb["ids"], "valid": nb["valid"], "op": op, "gate_t": nb["gate_t"]}
    for k in ("dst", "src1", "src2", "loop", "imm", "imm_src"):
        out[k] = torch.full((B, T, E_SLOTS), -100, dtype=torch.long)
    out["q_pos"] = torch.full((B, T), -100, dtype=torch.long)
    return out


SEEDS_B = {"train": 9_300_000, "val": 9_200_000, "test": 9_700_000}


def train_batch_c(seed: int, st: int, B: int, tk, lit_frac: float = 0.25) -> List[Item]:
    rng = random.Random(SEEDS_B["train"] + 1_000_003 * seed + 7 * st)
    out = []
    for _ in range(B):
        code = lit_code(rng) if rng.random() < lit_frac else gen_train_code(rng)
        out.append(make_item(code, tk))
    return out


def eval_items_c(split: str, ood: bool, fam: int, n: int, tk) -> List[Item]:
    """V4 üreticisinin KENDİSİ (adlar V4'teki gibi; OOD'de t/res/k/p/q/r); P3c-a ile aynı örnekler."""
    return [make_item(s.code, tk) for s in I.v4_set(split, ood, fam, n)]
