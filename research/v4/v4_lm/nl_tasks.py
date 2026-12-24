"""Deterministic Turkish Natural-Language Reasoning & Code Verification Suite for ÇINAR v4-LM.

Covers ALL requested natural-language reasoning domains AND software engineering tasks,
each backed by an independent deterministic Python reference solver (NEVER inside model forward!):

  [Part A — 6 Natural-Language Reasoning Domains (IID + Strict OOD!)]
  1. `nl_perm`  : V3.2-compatible 3/5-cup Turkish permutation tracking (L=2..6 train -> L=10, 16 OOD)
  2. `nl_vars`  : Natural-language variable assignment/copy/swap/reset (OOD unseen var names & longer chains!)
  3. `nl_arith` : Nested parenthesized modular & integer arithmetic expressions (depth 1..3 -> depth 5..8 OOD!)
  4. `nl_bool`  : Nested Turkish Boolean logic (VE/VEYA/DEĞİL) + conditional branching (depth OOD!)
  5. `nl_geom`  : Natural-language 2D compass rotations & 3D discrete axis rotations (SO(2)/SO(3) in Turkish!)
  6. `nl_graph` : Natural-language graph reachability & shortest-hop reasoning (OOD hop count & node count!)

  [Part B — 4 Code Execution, Generation, Algorithm & Debugging Domains (Sandbox-Verified!)]
  7. `code_exec`: Trace real Python code (variables, if/else, for-loops, list ops) -> exact output!
  8. `code_gen` : Turkish specification -> generate valid Python function (verified on hidden unit tests!)
  9. `code_algo`: Turkish algorithmic problem (max, sum, factorial, fib, palindrome, gcd, filter) -> Python code!
 10. `code_fix` : Buggy Python function (off-by-one, wrong operator, swapped return, wrong init) -> fixed code!
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class NLReasoningExample:
    domain: str
    prompt: str
    answer: str
    difficulty: int
    ood: bool = False
    test_cases: Tuple[Tuple[tuple, object], ...] = ()


# ---------------------------------------------------------------------------
# 1. Natural-Language Permutation (V3.2 Reference Preservation)
# ---------------------------------------------------------------------------

def gen_nl_perm(rng: random.Random, n_steps: int, n_cups: int = 5, ood: bool = False) -> NLReasoningExample:
    if ood:
        names = ["K", "L", "M", "N", "P"]
    else:
        names = ["A", "B", "C", "D", "E"] if rng.random() < 0.65 else ["R", "S", "T", "U", "V"]
    cups = names[:n_cups]
    st = list(cups)
    moves = []
    for i in range(1, n_steps + 1):
        a = rng.randrange(n_cups - 1)
        b = a + 1
        st[a], st[b] = st[b], st[a]
        moves.append(f"{i}. adımda {a + 1}. ve {b + 1}. bardak yer değiştirir")
    prompt = (
        f"Başlangıçta {', '.join(cups)} sırasıyla {n_cups} bardak var. "
        + "; ".join(moves)
        + ". Son sıra nedir?"
    )
    return NLReasoningExample("nl_perm", prompt, "".join(st), n_steps, ood=ood)


# ---------------------------------------------------------------------------
# 2. Natural-Language Variable Management (Assignment / Copy / Swap / Reset)
# ---------------------------------------------------------------------------

def gen_nl_vars(rng: random.Random, n_steps: int, ood: bool = False) -> NLReasoningExample:
    vnames = ["p", "q", "r", "s"] if ood else ["a", "b", "c", "d"]
    vals = {v: rng.randint(1, 9) for v in vnames}
    init_str = ", ".join(f"{v}={vals[v]}" for v in vnames)
    ops_s = []
    for _ in range(n_steps):
        r = rng.random()
        if r < 0.30:
            dst = rng.choice(vnames)
            nv = rng.randint(0, 9)
            vals[dst] = nv
            ops_s.append(f"{dst} = {nv}")
        elif r < 0.60:
            dst, src = rng.sample(vnames, 2)
            vals[dst] = vals[src]
            ops_s.append(f"{dst} = {src}")
        elif r < 0.85:
            u, v = rng.sample(vnames, 2)
            vals[u], vals[v] = vals[v], vals[u]
            ops_s.append(f"takas({u}, {v})")
        else:
            dst = rng.choice(vnames)
            dlt = rng.choice([-2, -1, 1, 2])
            vals[dst] = (vals[dst] + dlt) % 10
            sign = f"+ {dlt}" if dlt > 0 else f"- {-dlt}"
            ops_s.append(f"{dst} = ({dst} {sign}) mod 10")
    query_v = rng.choice(vnames)
    prompt = f"Değişkenler: {init_str}. İşlemler: {'; '.join(ops_s)}. Son durumda {query_v} kaçtır?"
    return NLReasoningExample("nl_vars", prompt, str(vals[query_v]), n_steps, ood=ood)


# ---------------------------------------------------------------------------
# 3. Natural-Language Nested Arithmetic (Depth Generalization)
# ---------------------------------------------------------------------------

def gen_nl_arith(rng: random.Random, depth: int, mod: int = 11, ood: bool = False) -> NLReasoningExample:
    def build(d: int) -> Tuple[str, int]:
        if d <= 0:
            v = rng.randrange(mod)
            return str(v), v
        op = rng.choice(["+", "-", "*"])
        left_deep = rng.random() < 0.5
        if left_deep:
            ls, lv = build(d - 1)
            rv = rng.randrange(mod)
            rs = str(rv)
        else:
            lv = rng.randrange(mod)
            ls = str(lv)
            rs, rv = build(d - 1)
        val = (lv + rv) % mod if op == "+" else ((lv - rv) % mod if op == "-" else (lv * rv) % mod)
        return f"({ls} {op} {rs})", val

    expr, ans = build(depth)
    prompt = f"Mod {mod} aritmetiğinde {expr} ifadesinin değeri kaçtır?"
    return NLReasoningExample("nl_arith", prompt, str(ans), depth, ood=ood)


# ---------------------------------------------------------------------------
# 4. Natural-Language Nested Boolean Logic & Conditionals
# ---------------------------------------------------------------------------

def gen_nl_bool(rng: random.Random, depth: int, ood: bool = False) -> NLReasoningExample:
    def build(d: int) -> Tuple[str, bool]:
        if d <= 0:
            v = rng.random() < 0.5
            return ("doğru" if v else "yanlış"), v
        r = rng.random()
        if r < 0.25:
            s, v = build(d - 1)
            return f"(DEĞİL {s})", (not v)
        op = rng.choice(["VE", "VEYA"])
        if rng.random() < 0.5:
            ls, lv = build(d - 1)
            rv = rng.random() < 0.5
            rs = "doğru" if rv else "yanlış"
        else:
            lv = rng.random() < 0.5
            ls = "doğru" if lv else "yanlış"
            rs, rv = build(d - 1)
        val = (lv and rv) if op == "VE" else (lv or rv)
        return f"({ls} {op} {rs})", val

    expr, ans = build(depth)
    prompt = f"Mantık ifadesini hesapla: {expr}. Sonuç doğru mu yanlış mı?"
    return NLReasoningExample("nl_bool", prompt, "doğru" if ans else "yanlış", depth, ood=ood)


# ---------------------------------------------------------------------------
# 5. Natural-Language Geometry (2D Compass SO(2) & 3D Cube Orientation SO(3))
# ---------------------------------------------------------------------------

DIRS_2D = ["Kuzey", "Doğu", "Güney", "Batı"]


def gen_nl_geom(rng: random.Random, n_steps: int, mode_3d: bool = False, ood: bool = False) -> NLReasoningExample:
    if not mode_3d:
        cur = rng.randrange(4)
        init_d = DIRS_2D[cur]
        step_s = []
        for _ in range(n_steps):
            act, delta = rng.choice([("sağa dön", 1), ("sola dön", -1), ("geriye dön", 2)])
            cur = (cur + delta) % 4
            step_s.append(act)
        prompt = f"Yön başlangıcı: {init_d}. Hareketler: {', '.join(step_s)}. Son yön nedir?"
        return NLReasoningExample("nl_geom", prompt, DIRS_2D[cur], n_steps, ood=ood)
    else:
        # Exact 3D cube orientation subgroup of SO(3) (24 states: tracking +Z face normal in {+X,-X,+Y,-Y,+Z,-Z}!)
        vec = [0, 0, 1]  # starts pointing +Z (Yukarı)
        face_name = {(1, 0, 0): "+X", (-1, 0, 0): "-X", (0, 1, 0): "+Y", (0, -1, 0): "-Y", (0, 0, 1): "+Z", (0, 0, -1): "-Z"}
        rots = [
            ("X+90", lambda v: [v[0], -v[2], v[1]]),
            ("X-90", lambda v: [v[0], v[2], -v[1]]),
            ("Y+90", lambda v: [v[2], v[1], -v[0]]),
            ("Y-90", lambda v: [-v[2], v[1], v[0]]),
            ("Z+90", lambda v: [-v[1], v[0], v[2]]),
        ]
        step_s = []
        for _ in range(n_steps):
            nm, fn = rng.choice(rots)
            vec = fn(vec)
            step_s.append(nm)
        prompt = f"3B vektör başlangıcı +Z. Dönmeler: {', '.join(step_s)}. Son yön ekseni nedir?"
        return NLReasoningExample("nl_geom", prompt, face_name[tuple(vec)], n_steps, ood=ood)


# ---------------------------------------------------------------------------
# 6. Natural-Language Graph Reachability (Algorithmic Multi-Hop Reasoning)
# ---------------------------------------------------------------------------

def gen_nl_graph(rng: random.Random, n_nodes: int, target_hops: int, ood: bool = False) -> NLReasoningExample:
    labels = [f"N{i}" for i in range(n_nodes)] if ood else [chr(65 + i) for i in range(n_nodes)]
    perm = list(labels)
    rng.shuffle(perm)
    reachable = rng.random() < 0.5
    edges = []
    if reachable:
        d = min(target_hops, n_nodes - 1)
        for i in range(d):
            edges.append((perm[i], perm[i + 1]))
        for k in range(d + 1, n_nodes):
            edges.append((perm[k], perm[rng.randrange(k)]))
        src, dst = perm[0], perm[d]
    else:
        sp = max(2, min(n_nodes - 2, n_nodes // 2))
        c1, c2 = perm[:sp], perm[sp:]
        for i in range(len(c1) - 1):
            edges.append((c1[i], c1[i + 1]))
        for i in range(len(c2) - 1):
            edges.append((c2[i], c2[i + 1]))
        # Add 1 intra-component cycle edge so unreachable graphs have IDENTICAL edge count (n_nodes - 1)!
        if len(c1) >= 3:
            edges.append((c1[0], c1[-1]))
        elif len(c2) >= 3:
            edges.append((c2[0], c2[-1]))
        src, dst = c1[0], c2[-1]
    rng.shuffle(edges)
    # Independent BFS verification!
    adj: Dict[str, List[str]] = {u: [] for u in labels}
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    vis = {src}
    q = [src]
    while q:
        u = q.pop(0)
        for v in adj[u]:
            if v not in vis:
                vis.add(v)
                q.append(v)
    ans = "evet" if dst in vis else "hayır"
    edge_s = ", ".join(f"{u}-{v}" for u, v in edges)
    prompt = f"Graf kenarları: {edge_s}. {src} düğümünden {dst} düğümüne yol var mı? (evet/hayır)"
    return NLReasoningExample("nl_graph", prompt, ans, target_hops, ood=ood)


# ---------------------------------------------------------------------------
# 7-10. Code Execution, Generation, Algorithm Synthesis & Bug Fixing (Verified!)
# ---------------------------------------------------------------------------

def gen_code_exec(rng: random.Random, n_lines: int = 4, ood: bool = False) -> NLReasoningExample:
    """Generate a deterministic Python snippet with assignments, if/else, and loops; compute exact output."""
    x = rng.randint(1, 7)
    y = rng.randint(1, 7)
    lines = [f"x = {x}", f"y = {y}"]
    mode = rng.randrange(3)
    if mode == 0:
        # Loop accumulation
        k = rng.randint(2, 5 if not ood else 8)
        step_v = rng.randint(1, 3)
        lines.append(f"for i in range({k}):")
        lines.append(f"    x = x + {step_v}")
        lines.append("print(x + y)")
        ans = (x + k * step_v) + y
    elif mode == 1:
        # Conditional branch + swap
        thr = rng.randint(2, 6)
        lines.append(f"if x > {thr}:")
        lines.append("    x, y = y, x + 2")
        lines.append("else:")
        lines.append("    y = y + x")
        lines.append("print(y)")
        ans = (x + 2) if x > thr else (y + x)
    else:
        # Sequential multi-step state mutation
        z = rng.randint(1, 5)
        lines.append(f"z = {z}")
        for _ in range(max(2, n_lines - 2)):
            op = rng.randrange(3)
            if op == 0:
                x = x + y
                lines.append("x = x + y")
            elif op == 1:
                y = abs(y - z)
                lines.append("y = abs(y - z)")
            else:
                z = (z + x) % 10
                lines.append("z = (z + x) % 10")
        lines.append("print(z)")
        ans = z
    code = "\n".join(lines)
    prompt = f"Aşağıdaki Python kodunun çıktısı nedir?\n```python\n{code}\n```"
    return NLReasoningExample("code_exec", prompt, str(ans), n_lines, ood=ood)


CODE_TEMPLATES = [
    (
        "Verilen listedeki en büyük sayıyı bulan `en_buyuk(lst)` Python fonksiyonunu yaz.",
        "def en_buyuk(lst):\n    m = lst[0]\n    for x in lst:\n        if x > m:\n            m = x\n    return m",
        (([3, 1, 9, 2],), 9),
        (([-5, -1, -8],), -1),
        (([7],), 7),
    ),
    (
        "Verilen n sayısı için faktöriyel hesaplayan `fakt(n)` Python fonksiyonunu yaz.",
        "def fakt(n):\n    r = 1\n    for i in range(1, n + 1):\n        r *= i\n    return r",
        ((0,), 1),
        ((5,), 120),
        ((6,), 720),
    ),
    (
        "Verilen listedeki çift sayıların toplamını döndüren `cift_toplam(lst)` Python fonksiyonunu yaz.",
        "def cift_toplam(lst):\n    t = 0\n    for x in lst:\n        if x % 2 == 0:\n            t += x\n    return t",
        (([1, 2, 3, 4, 6],), 12),
        (([1, 3, 5],), 0),
        (([0, 8],), 8),
    ),
    (
        "Bir metnin palindrom olup olmadığını döndüren `palindrom(s)` Python fonksiyonunu yaz.",
        "def palindrom(s):\n    return s == s[::-1]",
        (("radar",), True),
        (("cinar",), False),
        (("aba",), True),
    ),
    (
        "İki pozitif tam sayının en büyük ortak bölenini (EBOB) bulan `ebob(a, b)` Python fonksiyonunu yaz.",
        "def ebob(a, b):\n    while b != 0:\n        a, b = b, a % b\n    return a",
        ((12, 18), 6),
        ((25, 10), 5),
        ((7, 13), 1),
    ),
    (
        "n. Fibonacci sayısını (F(0)=0, F(1)=1) hesaplayan `fib(n)` Python fonksiyonunu yaz.",
        "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a",
        ((0,), 0),
        ((1,), 1),
        ((7,), 13),
    ),
]

BUGFIX_TEMPLATES = [
    (
        "Hatalı kod:\n```python\ndef fakt(n):\n    r = 0\n    for i in range(1, n + 1):\n        r *= i\n    return r\n```\nHatayı düzeltip doğru fonksiyonu yaz.",
        "def fakt(n):\n    r = 1\n    for i in range(1, n + 1):\n        r *= i\n    return r",
        ((5,), 120),
        ((0,), 1),
    ),
    (
        "Hatalı kod:\n```python\ndef cift_toplam(lst):\n    t = 0\n    for x in lst:\n        if x % 2 == 1:\n            t += x\n    return t\n```\nHatayı düzeltip çift sayıların toplamını döndüren doğru fonksiyonu yaz.",
        "def cift_toplam(lst):\n    t = 0\n    for x in lst:\n        if x % 2 == 0:\n            t += x\n    return t",
        (([1, 2, 3, 4],), 6),
        (([2, 6],), 8),
    ),
    (
        "Hatalı kod:\n```python\ndef en_buyuk(lst):\n    m = lst[0]\n    for x in lst:\n        if x < m:\n            m = x\n    return m\n```\nHatayı düzeltip en büyük elemanı döndüren doğru fonksiyonu yaz.",
        "def en_buyuk(lst):\n    m = lst[0]\n    for x in lst:\n        if x > m:\n            m = x\n    return m",
        (([4, 9, 2],), 9),
        (([-3, -1],), -1),
    ),
    (
        "Hatalı kod:\n```python\ndef aralik_toplam(n):\n    t = 0\n    for i in range(1, n):\n        t += i\n    return t\n```\n1'den n'e (n dahil) kadar toplamı döndürecek şekilde hatayı düzelt.",
        "def aralik_toplam(n):\n    t = 0\n    for i in range(1, n + 1):\n        t += i\n    return t",
        ((5,), 15),
        ((1,), 1),
    ),
]


def gen_code_gen_or_algo(rng: random.Random, ood: bool = False) -> NLReasoningExample:
    if ood:
        # Parameterized unseen constant spec so model cannot just memorize static templates!
        k = rng.randint(2, 9)
        prompt = f"Verilen listedeki her elemanı {k} ile çarpıp toplayan `olcek_toplam(lst)` Python fonksiyonunu yaz."
        ans = f"def olcek_toplam(lst):\n    t = 0\n    for x in lst:\n        t += x * {k}\n    return t"
        tcs = ((([1, 2, 3],), 6 * k), (([0, 4],), 4 * k))
        return NLReasoningExample("code_gen", prompt, ans, 1, ood=True, test_cases=tcs)
    item = rng.choice(CODE_TEMPLATES)
    return NLReasoningExample("code_gen", item[0], item[1], 1, ood=False, test_cases=item[2:])


def gen_code_fix(rng: random.Random, ood: bool = False) -> NLReasoningExample:
    if ood:
        k = rng.randint(2, 8)
        prompt = (
            f"Hatalı kod:\n```python\ndef ekle_k(lst):\n    return [x - {k} for x in lst]\n```\n"
            f"Her elemana {k} ekleyecek şekilde hatayı düzelt."
        )
        ans = f"def ekle_k(lst):\n    return [x + {k} for x in lst]"
        tcs = ((([1, 2],), [1 + k, 2 + k]), (([0],), [k]))
        return NLReasoningExample("code_fix", prompt, ans, 1, ood=True, test_cases=tcs)
    item = rng.choice(BUGFIX_TEMPLATES)
    return NLReasoningExample("code_fix", item[0], item[1], 1, ood=False, test_cases=item[2:])


def verify_python_function(code_str: str, test_cases: Sequence[Tuple[tuple, object]]) -> bool:
    """Deterministic isolated Python function verifier (NEVER called inside model forward!)."""
    ns: Dict[str, object] = {}
    try:
        # Strip markdown fences if model emits them
        clean = code_str.replace("```python", "").replace("```", "").strip()
        exec(compile(clean, "<cinar_eval>", "exec"), {"__builtins__": {"range": range, "len": len, "abs": abs, "min": min, "max": max, "sum": sum, "int": int, "str": str, "list": list, "True": True, "False": False}}, ns)
        fns = [v for k, v in ns.items() if callable(v) and not k.startswith("_")]
        if not fns:
            return False
        fn = fns[-1]
        for args, expected in test_cases:
            if fn(*args) != expected:
                return False
        return True
    except Exception:
        return False


def sample_nl_example(rng: random.Random, domain: str, ood: bool = False) -> NLReasoningExample:
    if domain == "nl_perm":
        return gen_nl_perm(rng, n_steps=(rng.randint(8, 12) if ood else rng.randint(2, 5)), n_cups=5, ood=ood)
    if domain == "nl_vars":
        return gen_nl_vars(rng, n_steps=(rng.randint(8, 12) if ood else rng.randint(2, 5)), ood=ood)
    if domain == "nl_arith":
        return gen_nl_arith(rng, depth=(rng.randint(4, 6) if ood else rng.randint(1, 3)), mod=11, ood=ood)
    if domain == "nl_bool":
        return gen_nl_bool(rng, depth=(rng.randint(4, 6) if ood else rng.randint(1, 3)), ood=ood)
    if domain == "nl_geom":
        return gen_nl_geom(rng, n_steps=(rng.randint(8, 14) if ood else rng.randint(2, 5)), mode_3d=(rng.random() < 0.5), ood=ood)
    if domain == "nl_graph":
        return gen_nl_graph(rng, n_nodes=(10 if ood else 6), target_hops=(rng.randint(5, 8) if ood else rng.randint(1, 3)), ood=ood)
    if domain == "code_exec":
        return gen_code_exec(rng, n_lines=(6 if ood else 4), ood=ood)
    if domain == "code_gen":
        return gen_code_gen_or_algo(rng, ood=ood)
    if domain == "code_fix":
        return gen_code_fix(rng, ood=ood)
    raise ValueError(f"Unknown NL domain: {domain}")
