"""P3c-b: test ∩ eğitim kod metni, TAM 2.000 adım (train_p3c.py yalnız her 3. adımı örnekliyordu). CPU, LM gerekmez (~5 s)."""
import sys, os, json, random, time
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path[:0] = [REPO, r"E:\code\turkce_llm\tok"]
from research.v5_2.p3c import isa8 as I
from research.v5_2.p3c import p3c_data as C
t0 = time.time()
out = {}
for seed in (0, 1, 2):
    tr = set()
    for st in range(1, 2001):
        rng = random.Random(C.SEEDS_B["train"] + 1_000_003 * seed + 7 * st)
        for _ in range(24):
            code = C.lit_code(rng) if rng.random() < 0.25 else C.gen_train_code(rng)
            tr.add(code)
    d = {}
    for o in (False, True):
        for f in I.FAMS:
            S = I.v4_set("test", o, f, 256)
            idx = [i for i, s in enumerate(S) if s.code in tr]
            d[f"{'ood' if o else 'iid'}_f{f}"] = idx
    out[seed] = d
    print(seed, {k: len(v) for k, v in d.items()}, f"{time.time()-t0:.0f}s", flush=True)
json.dump({"note": "P3c-b test ∩ eğitim (TAM 2.000 adım, örneklemesiz) — test örnek indeksleri", "overlap_idx": out},
          open(os.path.join(REPO, "results", "v5_2", "p3c", "p3c_b", "p3c_b_test_train_overlap_full.json"), "w", encoding="utf-8"), indent=1)
