"""V6-0 sızıntı denetimi: doğrulama kümelerinin (değerlendirilen dilimler) 13-gramlarının ne kadarı eğitim parçalarında geçiyor?
data_v6.py ile aynı 13-gram özeti (belge ayracını aşan 13-gramlar hariç). Parça başına ve toplam; ayrıca belge düzeyi:
13-gramlarının >= %50'si eğitimde geçen doğrulama belgelerinin oranı (neredeyse-kopya göstergesi).
  python research/v6/leak_check_v6_0.py -> results/v6/v6_0/leak_check.json
"""
import glob
import json
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)
from research.v6.data_v6 import DOC_SEP, NG, ngram_hashes, ref_hashes_from_tokens  # noqa: E402

VALS = {"temiz_val_1M": (r"E:\cinar_veri\temiz_tr_val.u16", 1_000_001),
        "v6_val_2M": (r"E:\cinar_veri\v6_0\v6_val.u16", 2_000_001)}
CHUNK = 20_000_000


def docs(arr):
    cuts = np.flatnonzero(arr == DOC_SEP)
    b = [0] + [int(c) for c in cuts] + [len(arr)]
    for s, e in zip(b[:-1], b[1:]):
        d = arr[s + 1 if arr[s] == DOC_SEP else s:e]
        if len(d) > NG:
            yield d


def main():
    vals = {k: np.fromfile(p, dtype=np.uint16)[:n] for k, (p, n) in VALS.items()}
    vh = {k: ref_hashes_from_tokens(v) for k, v in vals.items()}
    hit_any = {k: np.zeros(len(h), bool) for k, h in vh.items()}
    per_shard = {}
    for f in sorted(glob.glob(r"E:\cinar_veri\v6_0\train_*.u16")):
        a = np.memmap(f, dtype=np.uint16, mode="r")
        seen = {k: np.zeros(len(h), bool) for k, h in vh.items()}
        for s in range(0, len(a), CHUNK):
            ch = np.asarray(a[s:min(len(a), s + CHUNK + NG - 1)])
            u = ref_hashes_from_tokens(ch)
            for k, h in vh.items():
                seen[k] |= np.isin(h, u, assume_unique=True)
        per_shard[os.path.basename(f)] = {k: round(100.0 * seen[k].mean(), 3) for k in vh}
        for k in vh:
            hit_any[k] |= seen[k]
        print(os.path.basename(f), per_shard[os.path.basename(f)], flush=True)
    out = {"ngram": NG, "per_shard_pct_val_13grams_seen": per_shard,
           "total_pct": {k: round(100.0 * hit_any[k].mean(), 3) for k in vh}, "val_13grams": {k: int(len(h)) for k, h in vh.items()}}
    # belge düzeyi: eğitimde geçen 13-gram oranı >= %50 olan doğrulama belgeleri
    for k, v in vals.items():
        hs = vh[k][hit_any[k]]
        n_doc, n_near, toks_near = 0, 0, 0
        for d in docs(v):
            h = ngram_hashes(d)
            if len(h) == 0:
                continue
            n_doc += 1
            idx = np.minimum(np.searchsorted(hs, h), max(0, len(hs) - 1))
            frac = float((hs[idx] == h).mean()) if len(hs) else 0.0
            if frac >= 0.5:
                n_near += 1
                toks_near += len(d)
        out.setdefault("doc_level", {})[k] = {"docs": n_doc, "near_copy_docs_ge50pct": n_near,
                                             "near_copy_token_pct": round(100.0 * toks_near / max(1, len(v)), 3)}
    json.dump(out, open(os.path.join(REPO, "results", "v6", "v6_0", "leak_check.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
