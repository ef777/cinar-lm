r"""P9 tanı (CPU, fp32): V5-F akış motoru (stream_forward) tam ileri geçişle eşdeğer mi? 161M LM, Türkçe val, L=512 (T_max).
Ölçülen: konum başına NLL -> BPB (aynı bayt tablosu), tam vs akış C=256 vs C=64 vs adım adım (C=1, son 128 token).
Bulgu sorusu: Hipokamp/Lie (S3 hafıza blokları), monoid-yuva, SoftStack akışta parçalar arası durum taşımıyor."""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")), r"E:\code\turkce_llm\tok"]
from research.v5_2.train_v52a import load_lm  # noqa: E402


def main():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    n_seq, L, n_dec = int(sys.argv[1]) if len(sys.argv) > 1 else 4, 512, 128
    cfg, M = load_lm(torch.device("cpu"))
    M.eval()
    arr = np.memmap(r"E:\cinar_veri\temiz_tr_val.u16", dtype=np.uint16, mode="r")
    bayt = np.load(r"E:\code\dusun\veri\dusun_veri.npz")["bayt"]
    rng = np.random.default_rng(912)
    starts = rng.integers(0, len(arr) - L - 2, n_seq)
    res = {"n_seq": n_seq, "L": L, "n_dec": n_dec, "cfg": {k: cfg[k] for k in ("d", "n", "hp_katmanlar", "use_monoid", "use_slot", "use_stack", "use_think", "use_v5_exec", "T_max")}}
    acc_seg = {k: [0.0, 0.0] for k in ("full_0_255", "C256_0_255", "full_256_511", "C256_256_511", "C64_256_511", "full_last", "C1_last")}
    maxdiff = {}
    t0 = time.time()
    with torch.no_grad():
        for i, s in enumerate(starts):
            seq = torch.tensor(arr[s:s + L + 1].astype(np.int64)).view(1, -1)
            x, y = seq[:, :L], seq[0, 1:]
            nb = torch.tensor(bayt[y.numpy()].astype(np.float64))
            lg_full = M(x)[0].float()
            nll_full = F.cross_entropy(lg_full, y, reduction="none").double()
            outs = {}
            for C in (256, 64):
                cache = M.init_stream_cache(1, dtype=torch.float32)
                nll = []
                for c0 in range(0, L, C):
                    # stream_forward yalnız parça sonu logitini döndürür -> parça sonu konumlarında karşılaştırılır
                    lg, cache = M.stream_forward(x[:, c0:c0 + C], cache)
                    nll.append((c0 + C - 1, float(F.cross_entropy(lg[0, -1:].float(), y[c0 + C - 1:c0 + C]))))
                outs[C] = nll
            # adım adım (C=1): ilk L-n_dec token C=256 ile önceden doldurulur, kalan n_dec token tek tek
            pre = L - n_dec
            # lg şimdi konum L-1'in logiti; C=1 NLL konum pre..L-1 için: her adımda beslenen token t'nin çıktısı y[t]'yi tahmin eder
            cache = M.init_stream_cache(1, dtype=torch.float32)
            for c0 in range(0, pre, 256):
                lg, cache = M.stream_forward(x[:, c0:min(c0 + 256, pre)], cache)
            c1 = []
            for t in range(pre, L):
                lg, cache = M.stream_forward(x[:, t:t + 1], cache)
                c1.append(float(F.cross_entropy(lg[0, -1:].float(), y[t:t + 1])))
            c1 = torch.tensor(c1, dtype=torch.float64)
            def add(key, nll, idx):
                acc_seg[key][0] += float(nll[idx].sum()) / math.log(2)
                acc_seg[key][1] += float(nb[idx].sum())
            add("full_0_255", nll_full, slice(0, 256))
            add("full_256_511", nll_full, slice(256, 512))
            add("full_last", nll_full, slice(pre, L))
            acc_seg["C1_last"][0] += float(c1.sum()) / math.log(2)
            acc_seg["C1_last"][1] += float(nb[pre:L].sum())
            for C in (256, 64):
                for pos, v in outs[C]:
                    key = f"C{C}_endpos"
                    maxdiff.setdefault(key, []).append(abs(v - float(nll_full[pos])))
            maxdiff.setdefault("C1_vs_full_last_mean_abs", []).append(float((c1 - nll_full[pre:L]).abs().mean()))
            print(f"  seq {i}: {time.time() - t0:.0f}s", flush=True)
    res["bpb"] = {k: round(v[0] / v[1], 4) for k, v in acc_seg.items() if v[1] > 0}
    res["chunk_end_nll_absdiff"] = {k: {"mean": round(float(np.mean(v)), 4), "max": round(float(np.max(v)), 4)} for k, v in maxdiff.items()}
    res["elapsed_s"] = round(time.time() - t0, 1)
    out = os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "v5_2", "p9_stream")
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, "p9_equiv_probe.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
