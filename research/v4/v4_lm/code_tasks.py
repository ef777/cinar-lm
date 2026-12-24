"""Step 6: Comprehensive Python Code Execution, Generation, Algorithm Development & Bug-Fixing Suite.

All 4 domains are expressed in natural Turkish + Python, with strictly verified ground-truth targets
and an isolated deterministic Python execution verifier (used STRICTLY for dataset validation and
evaluation — NEVER as an external tool for the model!).

Domains:
  1. `code_exec` : Trace multi-line Python code (loops, branches, swaps, lists, modulo) -> exact output.
  2. `code_gen`  : Natural-language Turkish spec -> synthesize complete runnable Python function `def f(...)`.
  3. `code_algo` : Algorithmic Turkish problem -> implement genuine algorithm (two-pointer, prefix sum,
                   frequency count, GCD, binary search, bracket balance, running max, deduplication, etc.).
  4. `code_fix`  : Buggy Python function + symptom -> produce corrected Python function (verified that
                   buggy version FAILS unit tests and fixed version PASSES 100% of unit tests!).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass
class CodeExample:
    domain: str
    prompt: str
    answer: str
    fn_name: Optional[str] = None
    test_cases: List[Tuple[Tuple[Any, ...], Any]] = field(default_factory=list)
    buggy_code: Optional[str] = None
    ood: bool = False


SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "enumerate": enumerate, "float": float, "int": int, "len": len,
    "list": list, "max": max, "min": min, "range": range,
    "reversed": reversed, "set": set, "sorted": sorted, "str": str,
    "sum": sum, "tuple": tuple, "zip": zip, "True": True, "False": False,
}


def extract_python_def(text: str, fn_name: Optional[str] = None) -> str:
    """Extract clean Python function definition from model generation (handles trailing chatter)."""
    lines = text.strip().splitlines()
    start = -1
    for i, ln in enumerate(lines):
        s = ln.lstrip()
        if s.startswith("def "):
            if fn_name is None or s.startswith(f"def {fn_name}("):
                start = i
                break
    if start < 0:
        return text.strip()
    out = [lines[start]]
    for ln in lines[start + 1:]:
        if ln.strip() == "":
            continue
        if not (ln.startswith(" ") or ln.startswith("\t")):
            break
        out.append(ln)
    return "\n".join(out)


def verify_python_function(
    code_str: str,
    fn_name: str,
    test_cases: List[Tuple[Tuple[Any, ...], Any]],
) -> Tuple[bool, str]:
    """Isolated deterministic verifier for generated/fixed Python functions (evaluation ONLY!)."""
    cleaned = extract_python_def(code_str, fn_name=fn_name)
    for forbidden in ("import ", "__", "open(", "exec(", "eval(", "compile(", "globals", "locals"):
        if forbidden in cleaned:
            return False, f"forbidden:{forbidden}"
    ns: Dict[str, Any] = {}
    try:
        exec(cleaned, {"__builtins__": SAFE_BUILTINS}, ns)
    except Exception as e:
        return False, f"syntax/exec:{type(e).__name__}"
    fn = ns.get(fn_name)
    if not callable(fn):
        # Fallback: accept any single defined callable if name was slightly altered? NO — strict exact name!
        return False, "missing_fn"
    for args, expected in test_cases:
        try:
            # Copy list args so mutations don't leak across tests
            safe_args = tuple(list(a) if isinstance(a, list) else a for a in args)
            got = fn(*safe_args)
            if got != expected:
                return False, f"wrong:{args}->{got}!={expected}"
        except Exception as e:
            return False, f"runtime:{type(e).__name__}"
    return True, "ok"


# ---------------------------------------------------------------------------
# 1. Code Execution (`code_exec`)
# ---------------------------------------------------------------------------

def gen_code_exec(rng: random.Random, ood: bool = False) -> CodeExample:
    kind = rng.randrange(4)
    if kind == 0:
        # Loop + conditional accumulation
        n_lim = rng.randint(7, 11) if ood else rng.randint(4, 7)
        mod_k = rng.choice([2, 3, 4])
        add_v = rng.randint(2, 5)
        sub_v = rng.randint(1, 3)
        v_acc = rng.choice(["t", "res"]) if ood else "s"
        v_i = "k" if ood else "i"
        s = 0
        for i in range(1, n_lim + 1):
            if i % mod_k == 0:
                s += add_v
            else:
                s -= sub_v
        code = (
            f"{v_acc} = 0\n"
            f"for {v_i} in range(1, {n_lim + 1}):\n"
            f"    if {v_i} % {mod_k} == 0:\n"
            f"        {v_acc} += {add_v}\n"
            f"    else:\n"
            f"        {v_acc} -= {sub_v}\n"
            f"print({v_acc})"
        )
        ans = str(s)
    elif kind == 1:
        # Sequential state updates + swap + branch
        vnames = ["p", "q", "r"] if ood else ["a", "b", "c"]
        vals = [rng.randint(1, 9) for _ in range(3)]
        n_ops = rng.randint(5, 7) if ood else rng.randint(3, 4)
        lines = [f"{vnames[0]}, {vnames[1]}, {vnames[2]} = {vals[0]}, {vals[1]}, {vals[2]}"]
        for _ in range(n_ops):
            op = rng.randrange(4)
            i, j = rng.sample(range(3), 2)
            if op == 0:
                vals[i], vals[j] = vals[j], vals[i]
                lines.append(f"{vnames[i]}, {vnames[j]} = {vnames[j]}, {vnames[i]}")
            elif op == 1:
                c = rng.randint(1, 6)
                vals[i] += c
                lines.append(f"{vnames[i]} += {c}")
            elif op == 2:
                vals[i] = vals[i] + vals[j]
                lines.append(f"{vnames[i]} = {vnames[i]} + {vnames[j]}")
            else:
                thr = rng.randint(4, 12)
                c = rng.randint(2, 5)
                if vals[i] > thr:
                    vals[j] -= c
                else:
                    vals[j] += c
                lines.append(f"if {vnames[i]} > {thr}: {vnames[j]} -= {c}\nelse: {vnames[j]} += {c}")
        qi = rng.randrange(3)
        lines.append(f"print({vnames[qi]})")
        code = "\n".join(lines)
        ans = str(vals[qi])
    elif kind == 2:
        # List filtering & aggregation
        n_el = rng.randint(6, 8) if ood else rng.randint(4, 6)
        arr = [rng.randint(-5, 12) for _ in range(n_el)]
        thr = rng.randint(1, 6)
        op_kind = rng.choice(["sum_gt", "cnt_even", "max_val"])
        if op_kind == "sum_gt":
            out = sum(x for x in arr if x > thr)
            code = f"xs = {arr}\nprint(sum(x for x in xs if x > {thr}))"
        elif op_kind == "cnt_even":
            out = sum(1 for x in arr if x % 2 == 0)
            code = f"xs = {arr}\nprint(sum(1 for x in xs if x % 2 == 0))"
        else:
            out = max(arr) - min(arr)
            code = f"xs = {arr}\nprint(max(xs) - min(xs))"
        ans = str(out)
    else:
        # While loop counter
        x = rng.randint(12, 25) if ood else rng.randint(6, 15)
        step = rng.randint(2, 4)
        cnt = 0
        tmp = x
        while tmp > 0:
            tmp -= step
            cnt += 1
        code = f"x = {x}\nc = 0\nwhile x > 0:\n    x -= {step}\n    c += 1\nprint(c)"
        ans = str(cnt)

    prompt = f"Aşağıdaki Python kodunun çıktısı nedir? Sadece çıktı değerini yaz.\n{code}"
    return CodeExample("code_exec", prompt, ans, ood=ood)


# ---------------------------------------------------------------------------
# 2. Code Generation (`code_gen`) — Parameterized Specs + Unit Tests
# ---------------------------------------------------------------------------

def gen_code_gen(rng: random.Random, ood: bool = False) -> CodeExample:
    fn = rng.choice(["hesapla", "islem", "coz"]) if ood else "f"
    kind = rng.randrange(8)
    if kind == 0:
        # Linear transform with threshold clamp
        a = rng.randint(3, 7) if ood else rng.randint(2, 5)
        b = rng.randint(1, 9)
        lim = rng.randint(15, 30) if ood else rng.randint(8, 20)
        prompt = f"Python'da `def {fn}(x):` fonksiyonunu yaz: {a}*x + {b} değerini hesaplasın ama sonuç {lim}'den büyükse {lim} döndürsün."
        code = f"def {fn}(x):\n    v = {a} * x + {b}\n    return {lim} if v > {lim} else v"
        tests = [((v,), min(lim, a * v + b)) for v in (-2, 0, 1, 3, 5, 10)]
    elif kind == 1:
        # Filtered sum of list elements > thr
        thr = rng.randint(4, 12) if ood else rng.randint(0, 6)
        prompt = f"Python'da `def {fn}(xs):` fonksiyonunu yaz: `xs` listesindeki {thr}'den büyük sayıların toplamını döndürsün."
        code = f"def {fn}(xs):\n    return sum(x for x in xs if x > {thr})"
        tests = [
            (([thr - 2, thr, thr + 1, thr + 5],), (thr + 1) + (thr + 5)),
            (([],), 0),
            (([thr + 10, -5, thr + 2],), 2 * thr + 12),
            (([thr - 1, thr],), 0),
        ]
    elif kind == 2:
        # Count elements divisible by k
        k = rng.choice([4, 6, 7]) if ood else rng.choice([2, 3, 5])
        prompt = f"Python'da `def {fn}(xs):` fonksiyonunu yaz: `xs` listesinde {k} ile tam bölünen eleman sayısını döndürsün."
        code = f"def {fn}(xs):\n    return sum(1 for x in xs if x % {k} == 0)"
        tests = [
            (([0, k, k + 1, 2 * k, 3 * k - 1],), 3),
            (([],), 0),
            (([1, 2, 3, 4, 5, 6, 7, 12],), sum(1 for x in [1, 2, 3, 4, 5, 6, 7, 12] if x % k == 0)),
        ]
    elif kind == 3:
        # Piecewise sign / parity rule
        m1 = rng.randint(2, 5)
        m2 = rng.randint(1, 6)
        prompt = f"Python'da `def {fn}(n):` fonksiyonunu yaz: `n` çift ise `n // 2`, tek ise `{m1} * n + {m2}` döndürsün."
        code = f"def {fn}(n):\n    return n // 2 if n % 2 == 0 else {m1} * n + {m2}"
        tests = [((v,), v // 2 if v % 2 == 0 else m1 * v + m2) for v in (0, 1, 2, 3, 8, 9, -3)]
    elif kind == 4:
        # Scale all positive numbers by k, replace negatives with 0
        k = rng.randint(3, 6) if ood else rng.randint(2, 4)
        prompt = f"Python'da `def {fn}(xs):` fonksiyonunu yaz: `xs` listesindeki pozitif sayıları {k} ile çarpıp negatifleri 0 yapan yeni liste döndürsün."
        code = f"def {fn}(xs):\n    return [x * {k} if x > 0 else 0 for x in xs]"
        tests = [
            (([-3, 0, 2, 5],), [0, 0, 2 * k, 5 * k]),
            (([],), []),
            (([-1, -5],), [0, 0]),
            (([1, 4],), [k, 4 * k]),
        ]
    elif kind == 5:
        # Median of 3 numbers
        prompt = f"Python'da `def {fn}(a, b, c):` fonksiyonunu yaz: verilen üç sayının ortancasını (medyanını) döndürsün."
        code = f"def {fn}(a, b, c):\n    return sorted([a, b, c])[1]"
        tests = [((1, 5, 3), 3), ((9, 2, 2), 2), ((-4, 0, 7), 0), ((5, 5, 5), 5), ((10, 1, 8), 8)]
    elif kind == 6:
        # Sum of squares of odd numbers up to n (inclusive)
        prompt = f"Python'da `def {fn}(n):` fonksiyonunu yaz: 1'den `n`'e kadar (dahil) tek sayıların kareleri toplamını döndürsün."
        code = f"def {fn}(n):\n    return sum(i * i for i in range(1, n + 1) if i % 2 == 1)"
        tests = [((v,), sum(i * i for i in range(1, v + 1) if i % 2 == 1)) for v in (0, 1, 3, 5, 6, 9)]
    else:
        # Difference between max and min (0 if empty)
        prompt = f"Python'da `def {fn}(xs):` fonksiyonunu yaz: liste boşsa 0, değilse en büyük eleman ile en küçük elemanın farkını döndürsün."
        code = f"def {fn}(xs):\n    return 0 if not xs else max(xs) - min(xs)"
        tests = [(([],), 0), (([5],), 0), (([-3, 10, 2],), 13), (([4, 4, 4],), 0)]

    return CodeExample("code_gen", prompt, code, fn_name=fn, test_cases=tests, ood=ood)


# ---------------------------------------------------------------------------
# 3. Algorithm Development (`code_algo`)
# ---------------------------------------------------------------------------

def gen_code_algo(rng: random.Random, ood: bool = False) -> CodeExample:
    fn = rng.choice(["algo", "cozum", "bul"]) if ood else "coz"
    kind = rng.randrange(8)
    if kind == 0:
        # Prefix sums (cumulative sum)
        prompt = f"Algoritma yaz: Python'da `def {fn}(xs):` fonksiyonu `xs` listesinin kümülatif (ön-ek) toplamlar listesini döndürsün."
        code = (
            f"def {fn}(xs):\n"
            f"    out = []\n"
            f"    s = 0\n"
            f"    for x in xs:\n"
            f"        s += x\n"
            f"        out.append(s)\n"
            f"    return out"
        )
        tests = [(([1, 2, 3, 4],), [1, 3, 6, 10]), (([],), []), (([5, -2, 7],), [5, 3, 10])]
    elif kind == 1:
        # Euclidean GCD
        prompt = f"Algoritma yaz: Python'da `def {fn}(a, b):` fonksiyonu Öklid algoritmasıyla iki pozitif tam sayının EBOB'unu (en büyük ortak bölen) döndürsün."
        code = (
            f"def {fn}(a, b):\n"
            f"    while b != 0:\n"
            f"        a, b = b, a % b\n"
            f"    return a"
        )
        tests = [((12, 18), 6), ((17, 13), 1), ((100, 25), 25), ((48, 18), 6), ((7, 7), 7)]
    elif kind == 2:
        # Balanced brackets checker ((), [], {})
        prompt = f"Algoritma yaz: Python'da `def {fn}(s):` fonksiyonu `s` metnindeki `()`, `[]`, `{{}}` parantezlerinin dengeli olup olmadığını (True/False) yığın kullanarak döndürsün."
        code = (
            f"def {fn}(s):\n"
            f"    es = {{')': '(', ']': '[', '}}': '{{'}}\n"
            f"    st = []\n"
            f"    for c in s:\n"
            f"        if c in '([{{':\n"
            f"            st.append(c)\n"
            f"        elif c in es:\n"
            f"            if not st or st.pop() != es[c]:\n"
            f"                return False\n"
            f"    return len(st) == 0"
        )
        tests = [(("([]){}",), True), (("([)]",), False), (("",), True), (("(((",), False), (("{[()]}",), True)]
    elif kind == 3:
        # Order-preserving deduplication
        prompt = f"Algoritma yaz: Python'da `def {fn}(xs):` fonksiyonu `xs` listesindeki tekrar eden elemanları ilk görülme sırasını koruyarak kaldırsın."
        code = (
            f"def {fn}(xs):\n"
            f"    gor = set()\n"
            f"    out = []\n"
            f"    for x in xs:\n"
            f"        if x not in gor:\n"
            f"            gor.add(x)\n"
            f"            out.append(x)\n"
            f"    return out"
        )
        tests = [(([3, 1, 3, 2, 1, 4],), [3, 1, 2, 4]), (([],), []), (([5, 5, 5],), [5])]
    elif kind == 4:
        # Binary search returning index or -1
        prompt = f"Algoritma yaz: Python'da `def {fn}(xs, hedef):` fonksiyonu sıralı `xs` listesinde `hedef` elemanını ikili arama ile bulup indeksini, yoksa -1 döndürsün."
        code = (
            f"def {fn}(xs, hedef):\n"
            f"    lo, hi = 0, len(xs) - 1\n"
            f"    while lo <= hi:\n"
            f"        mid = (lo + hi) // 2\n"
            f"        if xs[mid] == hedef:\n"
            f"            return mid\n"
            f"        elif xs[mid] < hedef:\n"
            f"            lo = mid + 1\n"
            f"        else:\n"
            f"            hi = mid - 1\n"
            f"    return -1"
        )
        tests = [(([1, 3, 5, 7, 9], 7), 3), (([1, 3, 5, 7, 9], 2), -1), (([], 4), -1), (([4], 4), 0)]
    elif kind == 5:
        # Check strictly increasing list
        prompt = f"Algoritma yaz: Python'da `def {fn}(xs):` fonksiyonu `xs` listesinin kesin olarak artan (her eleman bir öncekinden büyük) olup olmadığını True/False döndürsün."
        code = (
            f"def {fn}(xs):\n"
            f"    for i in range(1, len(xs)):\n"
            f"        if xs[i] <= xs[i - 1]:\n"
            f"            return False\n"
            f"    return True"
        )
        tests = [(([1, 2, 5, 9],), True), (([1, 2, 2, 3],), False), (([],), True), (([7],), True), (([3, 1],), False)]
    elif kind == 6:
        # Kadane's algorithm (max subarray sum for non-empty list)
        prompt = f"Algoritma yaz: Python'da `def {fn}(xs):` fonksiyonu boş olmayan `xs` listesinde en büyük bitişik alt-dizi toplamını (Kadane algoritması) döndürsün."
        code = (
            f"def {fn}(xs):\n"
            f"    cur = best = xs[0]\n"
            f"    for x in xs[1:]:\n"
            f"        cur = max(x, cur + x)\n"
            f"        best = max(best, cur)\n"
            f"    return best"
        )
        tests = [(([-2, 1, -3, 4, -1, 2, 1, -5, 4],), 6), (([-5, -2, -8],), -2), (([3, 4, 5],), 12), (([7],), 7)]
    else:
        # Second largest unique value (or None)
        prompt = f"Algoritma yaz: Python'da `def {fn}(xs):` fonksiyonu `xs` listesindeki en büyük ikinci benzersiz sayıyı, 2'den az benzersiz eleman varsa None döndürsün."
        code = (
            f"def {fn}(xs):\n"
            f"    u = sorted(set(xs))\n"
            f"    return None if len(u) < 2 else u[-2]"
        )
        tests = [(([4, 1, 7, 7, 3],), 4), (([5, 5],), None), (([],), None), (([-10, -2, -5],), -5)]

    return CodeExample("code_algo", prompt, code, fn_name=fn, test_cases=tests, ood=ood)


# ---------------------------------------------------------------------------
# 4. Bug Fixing (`code_fix`) — Verified Buggy->Fixed Pairs
# ---------------------------------------------------------------------------

def gen_code_fix(rng: random.Random, ood: bool = False) -> CodeExample:
    fn = rng.choice(["duzelt", "tamir", "fix"]) if ood else "f"
    kind = rng.randrange(7)
    if kind == 0:
        # Off-by-one loop bound (misses last element)
        buggy = (
            f"def {fn}(xs):\n"
            f"    s = 0\n"
            f"    for i in range(len(xs) - 1):\n"
            f"        s += xs[i]\n"
            f"    return s"
        )
        fixed = (
            f"def {fn}(xs):\n"
            f"    s = 0\n"
            f"    for i in range(len(xs)):\n"
            f"        s += xs[i]\n"
            f"    return s"
        )
        desc = "listenin tüm elemanlarını toplamalı ama son elemanı atlıyor"
        tests = [(([1, 2, 3, 4],), 10), (([5],), 5), (([],), 0)]
    elif kind == 1:
        # Wrong max initialization (0 fails on all-negative lists!)
        buggy = (
            f"def {fn}(xs):\n"
            f"    m = 0\n"
            f"    for x in xs:\n"
            f"        if x > m:\n"
            f"            m = x\n"
            f"    return m"
        )
        fixed = (
            f"def {fn}(xs):\n"
            f"    m = xs[0]\n"
            f"    for x in xs[1:]:\n"
            f"        if x > m:\n"
            f"            m = x\n"
            f"    return m"
        )
        desc = "boş olmayan listenin en büyük elemanını döndürmeli ama negatif sayılarda 0 döndürüyor"
        tests = [(([-5, -2, -9],), -2), (([3, 7, 1],), 7), (([-1],), -1)]
    elif kind == 2:
        # Wrong accumulator init for product (0 instead of 1)
        buggy = (
            f"def {fn}(xs):\n"
            f"    p = 0\n"
            f"    for x in xs:\n"
            f"        p *= x\n"
            f"    return p"
        )
        fixed = (
            f"def {fn}(xs):\n"
            f"    p = 1\n"
            f"    for x in xs:\n"
            f"        p *= x\n"
            f"    return p"
        )
        desc = "listedeki sayıların çarpımını döndürmeli ama her zaman 0 döndürüyor"
        tests = [(([2, 3, 4],), 24), (([5],), 5), (([],), 1)]
    elif kind == 3:
        # Wrong comparison operator in factorial loop (range(1, n) misses n!)
        buggy = (
            f"def {fn}(n):\n"
            f"    r = 1\n"
            f"    for i in range(1, n):\n"
            f"        r *= i\n"
            f"    return r"
        )
        fixed = (
            f"def {fn}(n):\n"
            f"    r = 1\n"
            f"    for i in range(1, n + 1):\n"
            f"        r *= i\n"
            f"    return r"
        )
        desc = "n faktöriyel (n!) hesaplamalı ama bir eksik çarpıyor"
        tests = [((0,), 1), ((1,), 1), ((4,), 24), ((5,), 120)]
    elif kind == 4:
        # Swapped condition in threshold count
        thr = rng.randint(4, 15) if ood else rng.randint(1, 6)
        buggy = (
            f"def {fn}(xs):\n"
            f"    c = 0\n"
            f"    for x in xs:\n"
            f"        if x < {thr}:\n"
            f"            c += 1\n"
            f"    return c"
        )
        fixed = (
            f"def {fn}(xs):\n"
            f"    c = 0\n"
            f"    for x in xs:\n"
            f"        if x >= {thr}:\n"
            f"            c += 1\n"
            f"    return c"
        )
        desc = f"{thr} ve daha büyük elemanların sayısını bulmalı ama yanlış karşılaştırma yapıyor"
        tests = [(([thr - 2, thr, thr + 3, thr - 1],), 2), (([],), 0), (([thr + 1, thr + 2],), 2)]
    elif kind == 5:
        # Palindrome bug (missing reverse)
        buggy = (
            f"def {fn}(s):\n"
            f"    return s == s[1:]"
        )
        fixed = (
            f"def {fn}(s):\n"
            f"    return s == s[::-1]"
        )
        desc = "metnin palindrom olup olmadığını döndürmeli ama yanlış dilimleme yapıyor"
        tests = [(("kayak",), True), (("aba",), True), (("abc",), False), (("",), True), (("a",), True)]
    else:
        # Even-number filter bug (returns odd instead of even)
        buggy = (
            f"def {fn}(xs):\n"
            f"    return [x for x in xs if x % 2 == 1]"
        )
        fixed = (
            f"def {fn}(xs):\n"
            f"    return [x for x in xs if x % 2 == 0]"
        )
        desc = "yalnızca çift sayıları döndürmeli ama tek sayıları döndürüyor"
        tests = [(([1, 2, 3, 4, 6],), [2, 4, 6]), (([],), []), (([1, 3, 5],), [])]

    prompt = f"Aşağıdaki Python fonksiyonundaki hatayı düzelt ({desc}). Sadece düzeltilmiş fonksiyonu yaz:\n{buggy}"
    return CodeExample("code_fix", prompt, fixed, fn_name=fn, test_cases=tests, buggy_code=buggy, ood=ood)


CODE_GENERATORS: Dict[str, Callable[[random.Random, bool], CodeExample]] = {
    "code_exec": gen_code_exec,
    "code_gen": gen_code_gen,
    "code_algo": gen_code_algo,
    "code_fix": gen_code_fix,
}


def sample_code_example(rng: random.Random, domain: Optional[str] = None, ood: bool = False) -> CodeExample:
    if domain is None:
        domain = rng.choice(list(CODE_GENERATORS.keys()))
    return CODE_GENERATORS[domain](rng, ood=ood)
