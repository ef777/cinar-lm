"""V6-0 hız çalışması (A770 XPU): 161M CinarV5LM, T=1024, bf16 autocast, ileri+geri süresi ve bellek.

Her değişken ayrı alt süreçte koşar (XPU UR hatası sonraki ölçümleri bozmasın).
  python research/v6/bench_xpu.py --variants "mb=2" "mb=3" "mb=4,ch=128" --out bench.jsonl
  python research/v6/bench_xpu.py --one "mb=3" --locate     # çökme yerini bul (modül başına eşitleme + yazdırma)
Değişken anahtarları: mb (mikro-parti), ch (delta parça boyu), fd (hızlı delta 0/1), amp (bf16 0/1), T.
Ölçüm: 2 ısınma + n ölçülen mikro-adım (ileri + kayıp + geri), torch.xpu.synchronize ile; optimizer adımı birikimle
(262K token/adım) önemsiz olduğundan dahil değil.
"""
import argparse
import functools
import json
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [REPO]


def parse(s):
    d = dict(mb=2, ch=64, fd=1, amp=1, T=1024, ce=0, sw=0)
    for kv in filter(None, s.split(",")):
        k, v = kv.split("=")
        d[k.strip()] = int(v)
    return d


def run_one(spec, n, locate):
    import torch
    import torch.nn.functional as F
    import katmanlar
    from research.v5.v5f_lm.cinar_v5_lm import CinarV5LM
    from research.v5_2.v52_model import LM_CKPT_161M, load_lm_cfg_and_weights
    v = parse(spec)
    dev = torch.device("xpu")
    if v["fd"]:
        from research.v6 import fast_delta as FD
        FD.enable(dev)
    if v["sw"]:                                         # bloklu kayan pencereli dikkat (aynı matematik)
        from research.v6 import fast_swa as FS
        FS.enable()
    if v["ch"] != 64:                                   # parça boyu: matematik aynı (tam parçalı çözüm), işlem sayısı değişir
        base = katmanlar.delta_parcali
        katmanlar.delta_parcali = functools.partial(base, CH=v["ch"])
    cfg, sd = load_lm_cfg_and_weights(LM_CKPT_161M)
    M = CinarV5LM(**dict(cfg, T_max=max(v["T"], 2048)))
    M.load_state_dict(sd, strict=True)
    M = M.to(dev).train()
    del sd
    if locate:
        def hook(name):
            def f(mod, inp, out):
                torch.xpu.synchronize()
                print(f"  ileri tamam: {name}", flush=True)
            return f
        for name, mod in M.named_modules():
            if name and name.count(".") <= 2:
                mod.register_forward_hook(hook(name))
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, 64064, (v["mb"], v["T"] + 1), generator=g).to(dev)
    times = []
    for i in range(2 + n):
        torch.xpu.synchronize()
        t0 = time.perf_counter()
        if v["ce"]:                                     # parçalı çıkış + kayıp (aynı matematik, tam logit tutulmaz)
            from research.v6.train_v6 import chunked_lm_loss
            with torch.autocast("xpu", dtype=torch.bfloat16, enabled=bool(v["amp"])):
                loss = chunked_lm_loss(M, x[:, :-1], x[:, 1:], v["ce"])
            lg = None
        else:
            with torch.autocast("xpu", dtype=torch.bfloat16, enabled=bool(v["amp"])):
                lg = M(x[:, :-1])
            loss = F.cross_entropy(lg.float().flatten(0, 1), x[:, 1:].flatten())
        if locate:
            torch.xpu.synchronize()
            print(f"  ileri bitti, kayıp {float(loss):.4f}; geri başlıyor", flush=True)
        loss.backward()
        torch.xpu.synchronize()
        dt = time.perf_counter() - t0
        if i >= 2:
            times.append(dt)
        M.zero_grad(set_to_none=True)
        del lg, loss          # NOT: torch.xpu.empty_cache() burada bir sonraki ileri geçişi çökertiyor (torch 2.15 XPU, 2027-01-01)
    times.sort()
    med = times[len(times) // 2]
    return dict(spec=spec, **v, s_per_micro=round(med, 4), tok_s=round(v["mb"] * v["T"] / med),
                peak_alloc_gb=round(torch.xpu.max_memory_allocated() / 2 ** 30, 2),
                peak_reserved_gb=round(torch.xpu.max_memory_reserved() / 2 ** 30, 2),
                times=[round(t, 3) for t in times])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*", default=[])
    ap.add_argument("--one", default="")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--locate", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.one:
        r = run_one(a.one, a.n, a.locate)
        print("SONUC " + json.dumps(r), flush=True)
        return
    for spec in a.variants:
        t0 = time.time()
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "--one", spec, "--n", str(a.n)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        lines = [ln for ln in p.stdout.splitlines() if ln.startswith("SONUC ")]
        if p.returncode == 0 and lines:
            r = json.loads(lines[-1][6:])
        else:
            err = [ln for ln in (p.stderr or "").splitlines() if "Warn" not in ln][-4:]
            r = dict(spec=spec, **parse(spec), error=f"rc={p.returncode}: " + " | ".join(err)[-400:])
        r["wall_s"] = round(time.time() - t0)
        print(json.dumps(r, ensure_ascii=False), flush=True)
        if a.out:
            with open(a.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
