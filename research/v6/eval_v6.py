r"""V6 değerlendirmesi: ön kayıtlı kapılar K1–K4, K6 (research/v6/DESIGN.md §5–6). Colab'dan dönen dosyalarla YEREL koşulur.

Girdi (Colab Drive'dan indirilir):
  --result  CINAR_V6/ckpt/v6_result.json          -> K1 (temiz_kanonik), K6 (V3.2 sınavı), V6'nın v6_val256 değeri
  --v6_val  CINAR_V6/data/v6_val.u16              -> K2 için 161M başvurusu aynı metinde, aynı kodla (bpb_windows T=256 B=16)
  --ckpt    CINAR_V6/ckpt/cinar_v6_S161_final.pt  -> K3 (kesin akış 4K–16K, CPU fp32, P9 protokolü), K4 (1K→65K tepe VRAM, XPU)

Protokoller önceki ölçümlerle birebir:
  K1: train_v6.bpb_windows kanonik (B=8, T=256, 24 parti) = cinar_sohbet.val_bpb_olc ile aynı pencereler; 161M için yerelde
      yeniden ölçüldü: 1,6034 (2026-12-30).
  K3: research/v5_2/p9_stream/p9_long.py ile aynı (L=16384, 2 dizi, tohum 1000+L, C=256, son 64 token adım adım, CPU fp32);
      161M başvurusu results/v5_2/p9_stream/p9_long_cpu.json: kesin 1,5007 / eski 1,4908 (FAIL).
  K4: research/v5_2/p9_stream/p9_xpu.py bench() (bf16 ağırlık + autocast, C=256, kesin motor, köprüsüz).
Çıktı: results/v6/V6_EVAL.json + V6_EVAL.md (ham sayılar + kapı kararları). Kapı eşikleri burada sabittir; değiştirilmez.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, Optional

import numpy as np
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [REPO, r"E:\code\turkce_llm\tok"]

VAL_TEMIZ = r"E:\cinar_veri\temiz_tr_val.u16"
BAYT_NPZ = r"E:\code\dusun\veri\dusun_veri.npz"
OUT_DIR = os.path.join(REPO, "results", "v6")

# Ön kayıt (DESIGN.md §6) — sabit
K1_MAX = 1.570
K2_MARGIN = 0.10
K6_MIN = {"5_nesne_k4_mc": 95.8, "3_nesne_k16_mc": 30.0, "yazmac_mc": 40.0}
K4_MAX_MB = 1.0
BASE_161M = {"temiz_kanonik": 1.6034, "temiz_tam256": 1.5867,
             "p9_4096_16384": {"exact": 1.5007, "old": 1.4908}}
K3_PROTO = dict(L=16384, n_seq=2, C=256, n_dec=64, bucket=(4096, 16384))
P8B_161M_DIR = os.path.join(REPO, "results", "v5_2", "p8_integrated")   # K5 başvurusu: 161M P8b Ek 2 ham sonuçları
# B2 (V6-0'dan devam; DESIGN.md Ek 6) — sabit, eğitimden önce
B2 = {"v6_val1024_max": 1.100, "temiz_kanonik_max": 1.1775,
      "v32_min": {"5_nesne_k4_mc": 70.83, "5_nesne_k4_parite": 91.67, "yazmac_mc": 15.0},
      "vram_max_mb": 5.0, "bridge_min": 95.0}
V60 = {"v6_val1024": 1.135, "temiz_kanonik": 1.1775}


# ----------------------------------------------------------------------------- K5 (V6-B; run_v6b.sh sonrası)
def k5_values(d: str, seeds=(0, 1, 2)) -> Optional[Dict]:
    """p8b_test_nlvars_st2_s{s}.json (eval_p8b.py --part nlvars --n 512 --tag _st2) -> tohum başına nl_vars test OOD."""
    rows = {}
    for s in seeds:
        f = os.path.join(d, f"p8b_test_nlvars_st2_s{s}.json")
        if not os.path.exists(f):
            return None
        r = json.load(open(f, encoding="utf-8"))["results"]
        rows[s] = {k: r[k]["ood"] for k in ("bridge", "randproc", "noproc_e2e", "lm_only") if k in r}
    mean = {k: round(sum(v[k] for v in rows.values()) / len(rows), 2) for k in rows[seeds[0]]}
    return {"per_seed": rows, "mean": mean, "dir": d}


# ----------------------------------------------------------------------------- kapı kararları (saf işlev, test edilir)
def gates(result: Dict, base_v6val256: Optional[float] = None, k3: Optional[Dict] = None,
          k4: Optional[Dict] = None, k5: Optional[Dict] = None, k5_base: Optional[Dict] = None) -> Dict:
    fe = result.get("final_eval", {}) or {}
    out: Dict[str, Dict] = {}
    k1 = (fe.get("temiz_kanonik") or {}).get("bpb")
    out["K1"] = {"olcut": f"temiz_kanonik <= {K1_MAX}", "deger": k1, "161M": BASE_161M["temiz_kanonik"],
                 "karar": None if k1 is None else ("PASS" if k1 <= K1_MAX else "FAIL")}
    v = (fe.get("v6_val256") or {}).get("bpb")
    if v is None or base_v6val256 is None:
        out["K2"] = {"olcut": f"v6_val256 <= 161M - {K2_MARGIN}", "deger": v, "161M": base_v6val256, "karar": None}
    else:
        out["K2"] = {"olcut": f"v6_val256 <= 161M - {K2_MARGIN}", "deger": v, "161M": base_v6val256,
                     "fark": round(v - base_v6val256, 4), "karar": "PASS" if v <= base_v6val256 - K2_MARGIN else "FAIL"}
    if k3 is None:
        out["K3"] = {"olcut": "kesin akış 4K-16K BPB <= parça-sıfırlamalı", "karar": None}
    else:
        out["K3"] = {"olcut": "kesin akış 4K-16K BPB <= parça-sıfırlamalı", "kesin": k3["exact"], "eski": k3["old"],
                     "161M (P9)": BASE_161M["p9_4096_16384"], "karar": "PASS" if k3["exact"] <= k3["old"] else "FAIL"}
    if k4 is None:
        out["K4"] = {"olcut": f"1K->65K tepe VRAM farkı <= {K4_MAX_MB} MB", "karar": None}
    else:
        d = round(k4["65536"]["peak_vram_mb"] - k4["1024"]["peak_vram_mb"], 2)
        out["K4"] = {"olcut": f"1K->65K tepe VRAM farkı <= {K4_MAX_MB} MB", "fark_mb": d,
                     "tepe_1k_mb": k4["1024"]["peak_vram_mb"], "tepe_65k_mb": k4["65536"]["peak_vram_mb"],
                     "karar": "PASS" if d <= K4_MAX_MB else "FAIL"}
    if k5 is None or k5_base is None:
        out["K5"] = {"olcut": "V6-B nl_vars test OOD (3 tohum ort.) >= 161M P8b Ek 2 ort.", "karar": None}
    else:
        out["K5"] = {"olcut": "V6-B nl_vars test OOD (3 tohum ort.) >= 161M P8b Ek 2 ort.", "deger": k5["mean"].get("bridge"),
                     "161M": k5_base["mean"].get("bridge"), "kontroller (V6)": k5["mean"],
                     "karar": "PASS" if k5["mean"]["bridge"] >= k5_base["mean"]["bridge"] else "FAIL"}
    v32 = result.get("final_v32")
    if not isinstance(v32, dict) or "error" in v32 or not all(k in v32 for k in K6_MIN):
        out["K6"] = {"olcut": K6_MIN, "deger": v32, "karar": None}
    else:
        ok = {k: v32[k] >= thr for k, thr in K6_MIN.items()}
        out["K6"] = {"olcut": K6_MIN, "deger": {k: v32[k] for k in K6_MIN}, "alt": ok,
                     "ek (kapı değil)": {k: v32[k] for k in v32 if k not in K6_MIN},
                     "karar": "PASS" if all(ok.values()) else "FAIL"}
    out["hüküm"] = {
        "dil kalitesi (K1)": out["K1"]["karar"],
        "V3.2 korunumu (K6)": out["K6"]["karar"],
        "not": "K2–K4 ayrıca raporlanır; ön-eğitim tek tohum (bütçe) — sınırlama.",
    }
    return out


# ----------------------------------------------------------------------------- ölçümler
def load_v6(ckpt: str, dev, T_max: int = 2048):
    from research.v5.v5f_lm.cinar_v5_lm import CinarV5LM
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = dict(ck["cfg"])
    cfg["T_max"] = max(int(cfg.get("T_max", 0)), T_max)
    M = CinarV5LM(**cfg)
    M.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()}, strict=True)
    return ck, M.to(dev).eval()


def base_161m_v6val256(v6_val: str, dev) -> Dict:
    # 161M açık yoldan ve SHA denetimiyle (CINAR_LM_CKPT ortam değişkeni V6'yı gösterse bile 161M yüklenir)
    from research.v5.v5f_lm.cinar_v5_lm import CinarV5LM
    from research.v5_2.v52_model import LM_CKPT_161M, LM_SHA256_161M, load_lm_cfg_and_weights
    from research.v6.train_v6 import bpb_windows, sha256_file
    assert sha256_file(LM_CKPT_161M) == LM_SHA256_161M, "161M ağırlığı değişmiş"
    arr = np.fromfile(v6_val, dtype=np.uint16)
    pb = np.load(BAYT_NPZ)["bayt"].astype(np.int64)
    cfg, sd = load_lm_cfg_and_weights(LM_CKPT_161M)
    M = CinarV5LM(**dict(cfg, T_max=2048))
    M.load_state_dict(sd, strict=True)
    M = M.to(dev).eval()
    r = bpb_windows(M, arr[:2_000_001], pb, dev, T=256, B=16)
    kan = bpb_windows(M, np.fromfile(VAL_TEMIZ, dtype=np.uint16), pb, dev, T=256, B=8, canonical_batches=24)
    del M
    return {"v6_val256": r["bpb"], "tokens": r["tokens"], "temiz_kanonik_kontrol": kan["bpb"]}


def k3_long(M) -> Dict:
    """p9_long.py ile aynı protokol (CPU fp32)."""
    from research.v5_2.p9_stream.p9_long import nll_stream
    L, n_seq, C, n_dec = K3_PROTO["L"], K3_PROTO["n_seq"], K3_PROTO["C"], K3_PROTO["n_dec"]
    b0, b1 = K3_PROTO["bucket"]
    dev = torch.device("cpu")
    arr = np.memmap(VAL_TEMIZ, dtype=np.uint16, mode="r")
    bayt = np.load(BAYT_NPZ)["bayt"]
    starts = np.random.default_rng(1000 + L).integers(0, len(arr) - L - 2, n_seq)
    acc = {e: [0.0, 0.0] for e in ("old", "exact")}
    tail = {e: [0.0, 0.0] for e in ("old", "exact")}
    for s in starts:
        seq = torch.tensor(arr[s:s + L + 1].astype(np.int64)).view(1, -1)
        x, y = seq[:, :L], seq[0, 1:]
        nb = bayt[y.numpy()].astype(np.float64)
        for e in ("old", "exact"):
            nll = nll_stream(M, x, y, e, C, n_dec, dev, False).numpy()
            acc[e][0] += nll[b0:b1].sum() / math.log(2)
            acc[e][1] += nb[b0:b1].sum()
            tail[e][0] += nll[L - n_dec:].sum() / math.log(2)
            tail[e][1] += nb[L - n_dec:].sum()
    return {**{e: round(float(v[0] / v[1]), 4) for e, v in acc.items()},
            "decode_tail_C1": {e: round(float(v[0] / v[1]), 4) for e, v in tail.items()},
            "proto": {**K3_PROTO, "bucket": list(K3_PROTO["bucket"])}}


def b2_bridge_values(d: str, tag: str, seeds=(0, 1, 2)) -> Optional[Dict]:
    """B2-5: p8b_test_nlvars{tag}_s{s}.json -> tohum başına köprü nl_vars test OOD."""
    rows = {}
    for s in seeds:
        f = os.path.join(d, f"p8b_test_nlvars{tag}_s{s}.json")
        if not os.path.exists(f):
            return None
        rows[s] = json.load(open(f, encoding="utf-8"))["results"]["bridge"]["ood"]
    return {"per_seed": rows, "mean": round(sum(rows.values()) / len(rows), 2), "dir": d, "tag": tag}


def gates_b2(result: Dict, k4: Optional[Dict] = None, bridge: Optional[Dict] = None) -> Dict:
    """DESIGN.md Ek 6 kapıları (B2-1..B2-5). Eşik dahil PASS; eksik veri = ölçülmedi (None)."""
    fe = result.get("final_eval", {}) or {}
    out: Dict[str, Dict] = {}
    v = (fe.get("v6_val1024") or {}).get("bpb")
    out["B2-1"] = {"olcut": f"v6_val1024 <= {B2['v6_val1024_max']}", "deger": v, "V6-0": V60["v6_val1024"],
                   "karar": None if v is None else ("PASS" if v <= B2["v6_val1024_max"] else "FAIL")}
    c = (fe.get("temiz_kanonik") or {}).get("bpb")
    out["B2-2"] = {"olcut": f"temiz_kanonik <= {B2['temiz_kanonik_max']}", "deger": c, "V6-0": V60["temiz_kanonik"],
                   "karar": None if c is None else ("PASS" if c <= B2["temiz_kanonik_max"] else "FAIL")}
    v32 = result.get("final_v32")
    if not isinstance(v32, dict) or "error" in v32 or not all(k in v32 for k in B2["v32_min"]):
        out["B2-3"] = {"olcut": B2["v32_min"], "deger": v32, "karar": None}
    else:
        ok = {k: v32[k] >= t for k, t in B2["v32_min"].items()}
        out["B2-3"] = {"olcut": B2["v32_min"], "deger": {k: v32[k] for k in B2["v32_min"]}, "alt": ok,
                       "karar": "PASS" if all(ok.values()) else "FAIL"}
    if k4 is None:
        out["B2-4"] = {"olcut": f"1K->65K tepe VRAM farkı <= {B2['vram_max_mb']} MB", "karar": None}
    else:
        d = round(k4["65536"]["peak_vram_mb"] - k4["1024"]["peak_vram_mb"], 2)
        out["B2-4"] = {"olcut": f"1K->65K tepe VRAM farkı <= {B2['vram_max_mb']} MB", "deger": d,
                       "karar": "PASS" if d <= B2["vram_max_mb"] else "FAIL"}
    if bridge is None:
        out["B2-5"] = {"olcut": f"köprü nl_vars test OOD 3 tohum ort. >= {B2['bridge_min']}", "karar": None}
    else:
        out["B2-5"] = {"olcut": f"köprü nl_vars test OOD 3 tohum ort. >= {B2['bridge_min']}", "deger": bridge["mean"],
                       "tohum": bridge["per_seed"], "karar": "PASS" if bridge["mean"] >= B2["bridge_min"] else "FAIL"}
    return out


def k4_vram(M) -> Dict:
    from research.v5_2.p9_stream.p9_xpu import bench
    M = M.to(torch.device("xpu")).to(torch.bfloat16).eval()
    arr = np.memmap(VAL_TEMIZ, dtype=np.uint16, mode="r")
    if len(arr) < 65536:
        raise RuntimeError("temiz_tr_val 65.536 tokendan kısa")
    out = {str(L): bench(M, arr, L, "exact") for L in (1024, 65536)}
    out["old_1024"] = bench(M, arr, 1024, "old")
    return out


def write_md(rec: Dict, path: str, json_name: str = "V6_EVAL.json") -> None:
    g = rec["gates"]
    lines = ["# V6 değerlendirmesi (ön kayıtlı kapılar, DESIGN.md §6)", "",
             f"_Üretildi: {rec['t']} · sonuç dosyası SHA-256 `{rec.get('result_sha256', '?')}` · "
             f"ağırlık SHA-256 `{rec.get('weights_sha256', '?')}`_", "",
             "| Kapı | Ölçüt | Değer | 161M | Karar |", "|---|---|---|---|---|"]
    def fmt(v):
        return "—" if v is None else (json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else str(v))
    for k in ("K1", "K2", "K3", "K4", "K5", "K6"):
        d = g[k]
        val = d.get("deger", d.get("kesin", d.get("fark_mb")))
        base = d.get("161M", d.get("161M (P9)"))
        lines.append(f"| {k} | {fmt(d.get('olcut'))} | {fmt(val)} | {fmt(base)} | **{d.get('karar') or 'ölçülmedi'}** |")
    if rec.get("gates_b2"):
        lines += ["", "**B2 (V6-0'dan devam; DESIGN.md Ek 6):**", "", "| Kapı | Ölçüt | Değer | V6-0 | Karar |", "|---|---|---|---|---|"]
        for k, d in rec["gates_b2"].items():
            lines.append(f"| {k} | {fmt(d.get('olcut'))} | {fmt(d.get('deger'))} | {fmt(d.get('V6-0'))} | "
                         f"**{d.get('karar') or 'ölçülmedi'}** |")
    lines += ["", f"**Hüküm:** dil kalitesi (K1) = {g['hüküm']['dil kalitesi (K1)'] or '—'}; "
                  f"V3.2 korunumu (K6) = {g['hüküm']['V3.2 korunumu (K6)'] or '—'}. {g['hüküm']['not']}", "",
              f"Ham ölçümler `{json_name}` içinde. Eğitim: " + fmt(rec.get("train")) + "."]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", required=True)
    ap.add_argument("--v6_val", default="")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--k3", type=int, default=1)
    ap.add_argument("--k4", type=int, default=1)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--tag", default="")
    ap.add_argument("--k5_dir", default="", help="V6-B sonuçları (run_v6b.sh: results/v6/v6b/p8_integrated)")
    ap.add_argument("--b2_bridge_dir", default="", help="B2-5: köprü uyarlama sonuçları (p8b_test_nlvars{tag}_s*.json)")
    ap.add_argument("--b2_bridge_tag", default="_ws0")
    ap.add_argument("--b2_bridge_seeds", default="3,4,5")
    a = ap.parse_args(argv)
    from research.v6.train_v6 import sha256_file
    result = json.load(open(a.result, encoding="utf-8"))
    rec: Dict = {"t": time.strftime("%F %T"), "result_file": os.path.abspath(a.result),
                 "result_sha256": sha256_file(a.result),
                 "train": {k: result.get(k) for k in ("tokens", "step", "elapsed_h", "micro", "accum", "fast_delta",
                                                      "weights_sha256")}}
    dev = torch.device(a.device)
    base = None
    if a.v6_val:
        t0 = time.time()
        rec["base_161m"] = base_161m_v6val256(a.v6_val, dev)
        base = rec["base_161m"]["v6_val256"]
        print(f"161M v6_val256 {base} ({time.time() - t0:.0f} s); kanonik kontrol {rec['base_161m']['temiz_kanonik_kontrol']}",
              flush=True)
    k3 = k4 = None
    if a.ckpt:
        rec["weights_sha256"] = sha256_file(a.ckpt)
        if result.get("weights_sha256") and result["weights_sha256"] != rec["weights_sha256"]:
            raise SystemExit(f"ağırlık SHA-256 sonuç dosyasıyla uyuşmuyor: {rec['weights_sha256']}")
        if a.k3:
            t0 = time.time()
            torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
            _, M = load_v6(a.ckpt, torch.device("cpu"))
            k3 = rec["K3_raw"] = k3_long(M)
            print(f"K3 {k3} ({time.time() - t0:.0f} s)", flush=True)
            del M
        if a.k4:
            t0 = time.time()
            _, M = load_v6(a.ckpt, torch.device("cpu"))
            k4 = rec["K4_raw"] = k4_vram(M)
            print(f"K4 {k4} ({time.time() - t0:.0f} s)", flush=True)
            del M
    k5 = k5b = None
    if a.k5_dir:
        k5, k5b = rec["K5_raw"], rec["K5_base_161M"] = k5_values(a.k5_dir), k5_values(P8B_161M_DIR)
        if k5 is None:
            raise SystemExit(f"K5: {a.k5_dir} içinde 3 tohumun nl_vars test dosyası yok")
    rec["gates"] = gates(result, base, k3, k4, k5, k5b)
    if (result.get("args") or {}).get("init"):                 # devam koşusu (B2): Ek 6 kapıları da
        br = None
        if a.b2_bridge_dir:
            br = b2_bridge_values(a.b2_bridge_dir, a.b2_bridge_tag, tuple(int(x) for x in a.b2_bridge_seeds.split(",")))
            if br is None:
                raise SystemExit(f"B2-5: {a.b2_bridge_dir} içinde tohumların nl_vars test dosyası yok")
        rec["gates_b2"] = gates_b2(result, k4, br)
    os.makedirs(a.out, exist_ok=True)
    jp = os.path.join(a.out, f"V6_EVAL{a.tag}.json")
    json.dump(rec, open(jp, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    write_md(rec, os.path.join(a.out, f"V6_EVAL{a.tag}.md"), os.path.basename(jp))
    print(json.dumps(rec["gates"], ensure_ascii=False, indent=1), flush=True)
    print(f">>> {jp}", flush=True)
    return rec


if __name__ == "__main__":
    main()
