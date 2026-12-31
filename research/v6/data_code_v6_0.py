"""V6-0 Python kod parçası: codeparrot/github-code-clean (veri kartı lisansı apache-2.0; her dosyanın kendi lisansı
`license` sütununda) içinden YALNIZ izin verici lisanslı (MIT, Apache-2.0, BSD-2/3, ISC, Unlicense, CC0) Python
dosyaları. Akış halinde okunur (ham veri diske yazılmaz), tam tekrar ayıklanır, ekintok ile tokenlanır, her belgenin
başına 0 belirteci konur (data_v6.py ile aynı kural) -> <out>/train_code.u16 + code_manifest.json.

  python research/v6/data_code_v6_0.py --out E:/cinar_veri/v6_0 --tok .../a8b.ekt --ekintok_dir ... --target_tokens 2e7
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

REPO_DS = "codeparrot/github-code-clean"
PERMISSIVE = {"mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc", "unlicense", "cc0-1.0"}
MIN_CHARS, MAX_CHARS = 200, 100_000
DOC_SEP = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--ekintok_dir", default="")
    ap.add_argument("--target_tokens", default="2e7")
    a = ap.parse_args()
    sys.path.insert(0, a.ekintok_dir or os.path.dirname(os.path.abspath(a.tok)))
    from ekintok import Tokenizer
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    tok = Tokenizer(a.tok)
    target = int(float(a.target_tokens))
    fs = HfFileSystem()
    files = sorted(fs.glob(f"datasets/{REPO_DS}/data/*.parquet"))
    seen, parts, n_tok = set(), [], 0
    st = dict(files=[], docs=0, python_rows=0, lic_skip=0, short=0, dup=0)
    t0 = time.time()
    for path in files:
        if n_tok >= target:
            break
        st["files"].append(path.split("/")[-1])
        with fs.open(path, "rb", block_size=16 * 2 ** 20) as fh:
            pf = pq.ParquetFile(fh)
            for rg in range(pf.num_row_groups):
                tb = pf.read_row_group(rg, columns=["code", "language", "license"])
                lang, lic, code = (tb.column(c).to_pylist() for c in ("language", "license", "code"))
                keep = []
                for l_, li, c in zip(lang, lic, code):
                    if l_ != "Python":
                        continue
                    st["python_rows"] += 1
                    if (li or "").lower() not in PERMISSIVE:
                        st["lic_skip"] += 1
                        continue
                    if not c or not (MIN_CHARS <= len(c) <= MAX_CHARS):
                        st["short"] += 1
                        continue
                    h = hashlib.blake2b(c.encode("utf-8", "ignore"), digest_size=8).digest()
                    if h in seen:
                        st["dup"] += 1
                        continue
                    seen.add(h)
                    keep.append(c)
                for ids in tok.toplu(keep, cok=True):
                    parts.append(np.concatenate([[DOC_SEP], ids]).astype(np.uint16))
                    n_tok += len(ids) + 1
                    st["docs"] += 1
                print(f"  {path.split('/')[-1]} rg{rg}: {n_tok / 1e6:.1f}M token | {st['docs']} belge | "
                      f"{(time.time() - t0) / 60:.1f} dk", flush=True)
                if n_tok >= target:
                    break
    arr = np.concatenate(parts)
    os.makedirs(a.out, exist_ok=True)
    dst = os.path.join(a.out, "train_code.u16")
    arr.tofile(dst + ".part")
    os.replace(dst + ".part", dst)
    sha = hashlib.sha256(open(dst, "rb").read()).hexdigest()
    man = dict(source=REPO_DS, licenses_kept=sorted(PERMISSIVE), tokens=int(len(arr)), sha256=sha, **st,
               minutes=round((time.time() - t0) / 60, 1))
    json.dump(man, open(os.path.join(a.out, "code_manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"bitti: {len(arr):,} token -> {dst}", flush=True)


if __name__ == "__main__":
    main()
