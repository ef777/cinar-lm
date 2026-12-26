"""ÇINAR V6 veri hattı (Colab CPU çalışma zamanında koşar; yerel PC'ye veri indirilmez).

Kaynaklar (lisanslar HF kartlarından 2026-12-26'da doğrulandı; hepsi giriş gerektirmiyor):
  fw2hq : epfml/FineWeb2-HQ  tur_Latn           ODC-By 1.0 (+ Common Crawl kullanım şartları)
  wiki  : wikimedia/wikipedia 20231101.tr       CC BY-SA 3.0 / GFDL
  edu   : HuggingFaceFW/fineweb-edu sample/10BT  ODC-By 1.0 (İngilizce)
  math  : HuggingFaceTB/finemath finemath-4plus  ODC-By 1.0 (İngilizce matematik)
  durum : SENTETİK — V3.2'nin eğitildiği muhakeme üreteci (`cinar_150m_akil_v2.v2_muhakeme_cifti`: 3/5 bardak durum
          takibi, yazmaç, sıralama, kıyas, aritmetik), [SORU] s [CEVAP] c [SON] biçiminde. V3.2 sınav sorularının
          (muhakeme_150m_test: 3/5 nesne, yazmaç) birebir aynısı eğitimden ÇIKARILIR. (12-27 ön kayıt eki, DESIGN §3.1)

Yalnız `text` sütunu okunur (parquet sütun izdüşümü; FineWeb2-HQ'nun gömme sütunları indirilmez).
Adımlar: kısa belge filtresi (<200 karakter) -> tam tekrar (blake2b) -> 13-gram kirlilik filtresi
(temiz_tr_val + V6 doğrulama belgelerine karşı; belge, >=20 isabet VEYA 13-gramlarının >=%5'i isabetse atılır)
-> ekintok (a8b.ekt) -> her belgenin başına 0 belirteci (temiz_tr_* ile aynı kural) -> uint16 parçalar + manifest.

Kullanım (Colab):
  python research/v6/data_v6.py --out /content/drive/MyDrive/CINAR_V6/veri --tok .../a8b.ekt \
      --val_ref .../temiz_tr_val.u16 --target_tokens 3e9
  --smoke : her kaynaktan yalnız 1 satır grubu (hattı doğrulamak için, ~dakikalar)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import time
from typing import Dict, Iterator, List, Optional

import numpy as np

SOURCES: Dict[str, Dict] = {
    "fw2hq": dict(repo="epfml/FineWeb2-HQ", pattern="tur_Latn/*.parquet", lang="tr",
                  license="ODC-By 1.0 (+Common Crawl ToU)"),
    "wiki": dict(repo="wikimedia/wikipedia", pattern="20231101.tr/*.parquet", lang="tr",
                 license="CC BY-SA 3.0 / GFDL"),
    "edu": dict(repo="HuggingFaceFW/fineweb-edu", pattern="sample/10BT/*.parquet", lang="en", license="ODC-By 1.0"),
    "math": dict(repo="HuggingFaceTB/finemath", pattern="finemath-4plus/*.parquet", lang="en", license="ODC-By 1.0"),
    "durum": dict(repo="sentetik:cinar_150m_akil_v2.v2_muhakeme_cifti", pattern=None, lang="tr",
                  license="ÇINAR projesi (sentetik üreteç)"),
}
DEFAULT_MIX = "fw2hq=0.86,wiki=0.06,edu=0.04,math=0.03,durum=0.01"
ORDER = ("durum", "wiki", "math", "edu", "fw2hq")   # küçük/kaliteli kaynaklar önce; fw2hq kalan kotayı doldurur
DURUM_SEED = 606_000                            # V3.2 eğitim (910000+) ve sınav (3001/5001/7001) tohumlarından ayrı
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
NG = 13
_P = np.uint64(1000003)
MIN_CHARS = 200
CONTAM_HITS, CONTAM_FRAC = 20, 0.05
DOC_SEP = 0                                     # temiz_tr_* belgeleri 0 ile başlar


# ----------------------------------------------------------------------------- yardımcılar
def ngram_hashes(a: np.ndarray) -> np.ndarray:
    """a: token dizisi -> her 13-gram için uint64 polinom özeti (taşma = mod 2^64, kasıtlı)."""
    a = np.asarray(a, dtype=np.uint64)
    n = len(a) - NG + 1
    if n <= 0:
        return np.empty(0, np.uint64)
    h = np.zeros(n, np.uint64)
    with np.errstate(over="ignore"):
        for j in range(NG):
            h = h * _P + a[j:j + n]
    return h


def ref_hashes_from_tokens(tokens: np.ndarray) -> np.ndarray:
    """Belge ayracı (0) üzerinden geçen 13-gramlar hariç, sıralı benzersiz özet kümesi."""
    tokens = np.asarray(tokens)
    cuts = np.flatnonzero(tokens == DOC_SEP)
    bounds = [0] + [int(c) for c in cuts] + [len(tokens)]
    out = [ngram_hashes(tokens[s + (1 if tokens[s:s + 1].tolist() == [DOC_SEP] else 0):e])
           for s, e in zip(bounds[:-1], bounds[1:]) if e - s > NG]
    return np.unique(np.concatenate(out)) if out else np.empty(0, np.uint64)


def contaminated(doc_tokens: np.ndarray, ref_sorted: np.ndarray) -> bool:
    if len(ref_sorted) == 0:
        return False
    h = ngram_hashes(doc_tokens)
    if len(h) == 0:
        return False
    idx = np.minimum(np.searchsorted(ref_sorted, h), len(ref_sorted) - 1)
    hits = int((ref_sorted[idx] == h).sum())
    return hits >= CONTAM_HITS or hits >= CONTAM_FRAC * len(h)


def doc_hash(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8", "ignore"), digest_size=8).digest(), "little")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def parse_mix(s: str) -> Dict[str, float]:
    mix = {k: float(v) for k, v in (x.split("=") for x in s.split(","))}
    assert set(mix) <= set(SOURCES), mix
    tot = sum(mix.values())
    return {k: v / tot for k, v in mix.items()}


# ----------------------------------------------------------------------------- okuma
def list_files(src: str, local_dir: Optional[str]) -> List[str]:
    if local_dir:                                # test / çevrimdışı: <local_dir>/<src>/*.parquet
        d = os.path.join(local_dir, src)
        return sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".parquet")) if os.path.isdir(d) else []
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    return sorted(fs.glob(f"datasets/{SOURCES[src]['repo']}/{SOURCES[src]['pattern']}"))


def iter_text_batches(path: str, local: bool, max_row_groups: Optional[int] = None) -> Iterator[List[str]]:
    import pyarrow.parquet as pq
    if local:
        fh = open(path, "rb")
    else:
        from huggingface_hub import HfFileSystem
        fh = HfFileSystem().open(path, "rb", block_size=16 * 2 ** 20)
    with fh:
        pf = pq.ParquetFile(fh)
        n = pf.num_row_groups if max_row_groups is None else min(pf.num_row_groups, max_row_groups)
        for rg in range(n):
            for attempt in range(4):
                try:
                    col = pf.read_row_group(rg, columns=["text"]).column("text").to_pylist()
                    break
                except Exception as e:                       # ağ hıçkırığı: tekrar dene
                    if attempt == 3:
                        raise
                    print(f"    [tekrar {attempt + 1}] {path} rg{rg}: {e}", flush=True)
                    time.sleep(5 * (attempt + 1))
            yield [t for t in col if t]


# ----------------------------------------------------------------------------- sentetik durum takibi (V3.2 üreteci)
def v32_test_questions() -> set:
    """V3.2 gerileme sınavının (run_v32_regression_check: 3 nesne, 5 nesne, yazmaç) TAM soru metinleri.
    Sınavın kendi kodu çalıştırılır; yalnız puanlama/üretim çağrıları kaydediciyle değiştirilir (rng tüketimi aynı)."""
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    import muhakeme_150m_test as MT
    qs: set = set()
    o_ap, o_cu = MT.aday_puanla, MT.cevap_uret
    MT.aday_puanla = lambda M, tok, soru, on_ek, adaylar, dev: (qs.add(soru), (0, [0.0] * len(adaylar)))[1]
    MT.cevap_uret = lambda *a, **k: ""
    try:
        for fn in (MT.test_3_nesne, MT.test_5_nesne, MT.test_yazmac_guncelleme):
            fn(None, None, None)
    finally:
        MT.aday_puanla, MT.cevap_uret = o_ap, o_cu
    return qs


def build_durum(tok, quota: int, writer, st: Dict, seed: int = DURUM_SEED, chunk: int = 4096) -> None:
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    from cinar_150m_akil_v2 import v2_muhakeme_cifti
    from cinar_sohbet import CEVAP_TOK, SON_TOK, SORU_TOK
    test_qs = v32_test_questions()
    st.update(seed=seed, excluded_test=0, n_test_questions=len(test_qs), format="[0][SORU] s [CEVAP] c [SON]")
    rng = random.Random(seed)
    while st["tokens"] < quota:
        pairs = []
        while len(pairs) < chunk:
            s_, c_ = v2_muhakeme_cifti(rng)
            if s_ in test_qs:
                st["excluded_test"] += 1
                continue
            pairs.append((s_, c_))
        s_ids = tokenize_docs(tok, [p[0] for p in pairs])
        c_ids = tokenize_docs(tok, [p[1] for p in pairs])
        for a, b in zip(s_ids, c_ids):
            arr = np.concatenate([[DOC_SEP, SORU_TOK], a, [CEVAP_TOK], b, [SON_TOK]])
            writer.add(arr)
            st["tokens"] += len(arr)
            st["docs"] += 1
            if st["tokens"] >= quota:
                break
    print(f"  durum: {st['tokens']/1e6:,.1f}M token, {st['docs']:,} soru-cevap; sınavla birebir aynı olduğu için atılan "
          f"{st['excluded_test']}", flush=True)


# ----------------------------------------------------------------------------- yazma
class ShardWriter:
    def __init__(self, out_dir: str, tmp_dir: str, shard_tokens: int, prefix: str = "train"):
        self.out_dir, self.tmp_dir, self.shard_tokens, self.prefix = out_dir, tmp_dir, int(shard_tokens), prefix
        self.buf: List[np.ndarray] = []
        self.n_buf = 0
        self.shards: List[Dict] = []
        os.makedirs(out_dir, exist_ok=True)
        os.makedirs(tmp_dir, exist_ok=True)

    def add(self, arr: np.ndarray):
        self.buf.append(arr.astype(np.uint16))
        self.n_buf += len(arr)
        if self.n_buf >= self.shard_tokens:
            self.flush()

    def flush(self):
        if not self.n_buf:
            return
        arr = np.concatenate(self.buf)
        name = f"{self.prefix}_{len(self.shards):03d}.u16"
        tmp = os.path.join(self.tmp_dir, name)
        arr.tofile(tmp)
        digest = sha256_file(tmp)
        dst = os.path.join(self.out_dir, name)
        shutil.copyfile(tmp, dst + ".part")
        os.replace(dst + ".part", dst)
        os.remove(tmp)
        self.shards.append({"file": name, "tokens": int(len(arr)), "sha256": digest})
        print(f"  [parça] {name}: {len(arr):,} token -> {dst}", flush=True)
        self.buf, self.n_buf = [], 0


def tokenize_docs(tok, texts: List[str]) -> List[np.ndarray]:
    return tok.toplu(texts, cok=True)


# ----------------------------------------------------------------------------- ana akış
def build(args) -> Dict:
    sys.path.insert(0, os.path.dirname(os.path.abspath(args.tok)))
    if args.ekintok_dir:
        sys.path.insert(0, args.ekintok_dir)
    from ekintok import Tokenizer
    tok = Tokenizer(args.tok)
    local = bool(args.local_dir)
    mix = parse_mix(args.mix)
    target = int(float(args.target_tokens))
    quota = {k: int(target * v) for k, v in mix.items()}
    max_rg = 1 if args.smoke else None
    t0 = time.time()

    ref = np.fromfile(args.val_ref, dtype=np.uint16) if args.val_ref else np.empty(0, np.uint16)
    ref_h = ref_hashes_from_tokens(ref)
    print(f"[kirlilik] temiz_tr_val 13-gram: {len(ref_h):,}", flush=True)

    # --- V6 doğrulama kümesi: fw2hq'nun SON dosyası (eğitimde hiç kullanılmaz)
    fw_files = list_files("fw2hq", args.local_dir)
    assert fw_files, "fw2hq dosyası bulunamadı"
    val_file = fw_files[-1]
    val_parts, n_val, val_docs = [], 0, 0
    for texts in iter_text_batches(val_file, local, max_rg):
        for t_, ids in zip(texts, tokenize_docs(tok, texts)):
            if len(t_) < MIN_CHARS or contaminated(ids, ref_h):
                continue
            val_parts.append(np.concatenate([[DOC_SEP], ids]).astype(np.uint16))
            n_val += len(ids) + 1
            val_docs += 1
            if n_val >= args.val_tokens:
                break
        if n_val >= args.val_tokens:
            break
    val_arr = np.concatenate(val_parts) if val_parts else np.empty(0, np.uint16)
    os.makedirs(args.out, exist_ok=True)
    val_path = os.path.join(args.out, "v6_val.u16")
    val_arr.tofile(val_path + ".part")
    os.replace(val_path + ".part", val_path)
    ref_h = np.unique(np.concatenate([ref_h, ref_hashes_from_tokens(val_arr)]))
    print(f"[val] {val_docs} belge, {len(val_arr):,} token ({os.path.basename(val_file)}); ref 13-gram {len(ref_h):,}",
          flush=True)

    writer = ShardWriter(args.out, args.tmp, args.shard_tokens)
    seen: set = set()
    stats: Dict[str, Dict] = {}
    for src in ORDER:
        if src not in quota:
            continue
        st = stats[src] = dict(repo=SOURCES[src]["repo"], license=SOURCES[src]["license"], lang=SOURCES[src]["lang"],
                               quota=quota[src], tokens=0, docs=0, short=0, dup=0, contam=0, files=[])
        if src == "durum":
            build_durum(tok, quota[src], writer, st)
            continue
        files = [f for f in list_files(src, args.local_dir) if f != val_file]
        for path in files:
            if st["tokens"] >= quota[src]:
                break
            st["files"].append(path.split("/")[-1] if not local else os.path.basename(path))
            for texts in iter_text_batches(path, local, max_rg):
                keep = []
                for t_ in texts:
                    if len(t_) < MIN_CHARS:
                        st["short"] += 1
                        continue
                    h = doc_hash(t_)
                    if h in seen:
                        st["dup"] += 1
                        continue
                    seen.add(h)
                    keep.append(t_)
                for ids in tokenize_docs(tok, keep):
                    if contaminated(ids, ref_h):
                        st["contam"] += 1
                        continue
                    writer.add(np.concatenate([[DOC_SEP], ids]))
                    st["tokens"] += len(ids) + 1
                    st["docs"] += 1
                    if st["tokens"] >= quota[src]:
                        break
                el = time.time() - t0
                tot = sum(s["tokens"] for s in stats.values())
                print(f"  {src} {st['files'][-1]}: {st['tokens']/1e6:,.1f}M/{quota[src]/1e6:,.0f}M token | toplam "
                      f"{tot/1e6:,.1f}M | {el/60:.1f} dk | atılan kısa {st['short']} tekrar {st['dup']} kirli {st['contam']}",
                      flush=True)
                if st["tokens"] >= quota[src]:
                    break
            if args.smoke:
                break
    writer.flush()

    total = sum(s["tokens"] for s in stats.values())
    manifest = dict(
        created=time.strftime("%Y-%m-%d %H:%M:%S"), smoke=bool(args.smoke), target_tokens=target, total_tokens=total,
        mix_requested=mix, mix_actual={k: round(v["tokens"] / max(1, total), 4) for k, v in stats.items()},
        sources=stats, shards=writer.shards,
        val=dict(file="v6_val.u16", tokens=int(len(val_arr)), docs=val_docs, source_file=os.path.basename(val_file),
                 sha256=sha256_file(val_path)),
        tokenizer=dict(file=os.path.basename(args.tok), sha256=sha256_file(args.tok)),
        val_ref=dict(file=os.path.basename(args.val_ref), sha256=sha256_file(args.val_ref)) if args.val_ref else None,
        rules=dict(min_chars=MIN_CHARS, ngram=NG, contam_hits=CONTAM_HITS, contam_frac=CONTAM_FRAC, doc_sep=DOC_SEP,
                   dedup="blake2b-64 tam metin"),
        elapsed_min=round((time.time() - t0) / 60, 1),
    )
    with open(os.path.join(args.out, "manifest.json.part"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    os.replace(os.path.join(args.out, "manifest.json.part"), os.path.join(args.out, "manifest.json"))
    print(f"[bitti] {total:,} token, {len(writer.shards)} parça, {manifest['elapsed_min']} dk -> {args.out}", flush=True)
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tmp", default="/content/v6_tmp" if os.path.isdir("/content") else "v6_tmp")
    ap.add_argument("--tok", required=True, help="a8b.ekt")
    ap.add_argument("--ekintok_dir", default="", help="ekintok.py klasörü (varsayılan: --tok ile aynı)")
    ap.add_argument("--val_ref", default="", help="temiz_tr_val.u16 (kirlilik referansı)")
    ap.add_argument("--target_tokens", default="3e9")
    ap.add_argument("--val_tokens", type=int, default=5_000_000)
    ap.add_argument("--shard_tokens", type=float, default=2.5e8)
    ap.add_argument("--mix", default=DEFAULT_MIX)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--local_dir", default="", help="test: <dir>/<kaynak>/*.parquet")
    return build(ap.parse_args(argv))


if __name__ == "__main__":
    main()
