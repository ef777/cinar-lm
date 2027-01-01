"""ÇINAR V6 — sıfırdan ön-eğitim (Colab A100, zaman bütçeli, kaldığı yerden devam edebilir).

Mimari: research/v5/v5f_lm/cinar_v5_lm.CinarV5LM — 161M ile AYNI ayarlar (SWA W=64 + Lie HP-SO + seyrek delta hipokamp +
monoid/yuva/yığın + V5 exec + uyarlamalı düşünme; V5-B yönlendirici KAPALI). Değişen: sıfırdan, T=1024, ~30-50x veri.

Zamanlama (WSD): ısınma -> sabit lr -> oturumun son %18'inde zamana bağlı doğrusal düşüş (lr x0.1'e).
Toplam adım sayısı önceden bilinmek zorunda değil; durdurma/devam güvenli.

Kayıt: her --ckpt_min dakikada yerel diske kaydet, arka planda Drive'a kopyala (atomik .part -> os.replace), son 2 tutulur.
Bitişte: son değerlendirme + yalnız-model bf16 ağırlık + SHA-256 + (isteğe bağlı) Colab çalışma zamanını kapat.

Değerlendirme (her --eval_min dakikada ve sonda):
  temiz_kanonik : val_bpb_olc ile birebir aynı protokol (B=8, T=256, 24 parti) -> 161M: 1,6034
  temiz_tam256  : temiz_tr_val'in tamamı, T=256 pencereler
  temiz_tam1024 : temiz_tr_val'in tamamı, T=1024 pencereler
  v6_val1024    : FineWeb2-HQ ayrılmış dosyası (ilk 2M token), T=1024
Sonda ayrıca (--tok verilirse) V3.2 gerileme sınavı (3/5 nesne durum takibi + yazmaç; run_v32_regression_check ile aynı
hesap) -> K6 kapısı (DESIGN §6, 12-27 eki).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import random
import shutil
import sys
import threading
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [REPO]
from research.v5.v5f_lm.cinar_v5_lm import CinarV5LM  # noqa: E402
from katmanlar import Muon  # noqa: E402

CFGS = {
    "S161": dict(d=832, n=12, h=13),
    "M251": dict(d=1024, n=14, h=16),
    "L337": dict(d=1152, n=16, h=18),
    "tiny": dict(d=128, n=6, h=4),
}
BASE = dict(V=64064, hg=8, w_pencere=64, hp_katmanlar=[2, 4], hp_m=6, backbone="cinar_v4", use_monoid=True,
            use_slot=True, use_stack=True, use_think=True, stack_cap=12, k_think=2, v4_gate_bias=-2.5,
            use_v5_exec=True, use_v5_router=False, use_v5_act=True)


def log(msg: str, fh=None):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if fh is not None:
        fh.write(line + "\n")
        fh.flush()


# ----------------------------------------------------------------------------- parçalı çıkış katmanı + kayıp (V6-0 Ek)
def _ce_chunk(h, y, w, b):
    return F.cross_entropy(F.linear(h, w, b).float(), y, reduction="sum")


def chunked_lm_loss(M, x, y, n_chunks: int) -> torch.Tensor:
    """F.cross_entropy(M(x).float(), y) ile AYNI ortalama kayıp; 64K'lık logit tablosu hiçbir an tam tutulmaz.
    Gövde normal koşar (çıkış katmanı geçici olarak birim işlem), sonra token parçaları başına çıkış + kayıp
    yeniden hesaplamalı (checkpoint) yapılır: bellek ~mb*T*V*10 bayttan parça başına ~T*V*10/n bayta iner."""
    import torch.utils.checkpoint as ckpt
    cik = M.cik
    M.cik = torch.nn.Identity()
    try:
        h = M(x)
    finally:
        M.cik = cik
    h, y = h.flatten(0, 1), y.flatten()
    tot = None
    for hc, yc in zip(h.chunk(n_chunks), y.chunk(n_chunks)):
        part = ckpt.checkpoint(_ce_chunk, hc, yc, cik.weight, cik.bias, use_reentrant=False)
        tot = part if tot is None else tot + part
    return tot / y.numel()


# ----------------------------------------------------------------------------- veri
def parse_shard_w(spec: str) -> Dict[str, float]:
    """'train_code=0.02,train_temiz=0.05' -> {'train_code.u16': 0.02, 'train_temiz.u16': 0.05}."""
    out = {}
    for part in filter(None, (x.strip() for x in spec.split(","))):
        k, v = part.split("=")
        k = k.strip()
        out[k if k.endswith(".u16") else k + ".u16"] = float(v)
    return out


class Shards:
    def __init__(self, data_dir: str, shard_w: str = ""):
        files = sorted(glob.glob(os.path.join(data_dir, "train_*.u16")))
        assert files, f"eğitim parçası yok: {data_dir}"
        self.arrs = [np.memmap(f, dtype=np.uint16, mode="r") for f in files]
        self.lens = np.array([len(a) for a in self.arrs], dtype=np.int64)
        self.files = [os.path.basename(f) for f in files]
        self.p = self.lens / self.lens.sum()                # varsayılan: token sayısıyla orantılı
        fixed = parse_shard_w(shard_w)
        if fixed:                                           # sabit paylı parçalar; kalan pay diğerlerine orantılı
            miss = sorted(set(fixed) - set(self.files))
            assert not miss, f"--shard_w parçası yok: {miss}"
            rest = 1.0 - sum(fixed.values())
            free = np.array([f not in fixed for f in self.files])
            assert 0.0 < rest <= 1.0 and free.any(), "--shard_w payları toplamı < 1 olmalı ve sabitlenmemiş parça kalmalı"
            p = np.where(free, self.lens / self.lens[free].sum() * rest, 0.0)
            for i, f in enumerate(self.files):
                if f in fixed:
                    p[i] = fixed[f]
            self.p = p / p.sum()
        self.total = int(self.lens.sum())

    def batch(self, seed: int, step: int, micro: int, B: int, T: int) -> torch.Tensor:
        """Adım ve mikro-parti indeksine göre deterministik rastgele pencereler (devam etmede aynı sıra)."""
        rng = np.random.default_rng([seed, step, micro])
        sh = rng.choice(len(self.arrs), size=B, p=self.p)
        out = np.empty((B, T + 1), dtype=np.int64)
        for i, s in enumerate(sh):
            o = int(rng.integers(0, self.lens[s] - T - 1))
            out[i] = self.arrs[s][o:o + T + 1]
        return torch.from_numpy(out)


# ----------------------------------------------------------------------------- değerlendirme
@torch.no_grad()
def bpb_windows(M, arr: np.ndarray, pb: np.ndarray, dev, T: int, B: int, max_windows: Optional[int] = None,
                canonical_batches: Optional[int] = None, amp: bool = True, mb: Optional[int] = None) -> Dict:
    """Ardışık pencereler (val_bpb_olc ile aynı dizin kuralı: pencere j = arr[jT : (j+1)T + 1]). Pencere kümesi B'ye
    bağlıdır (kanonik: canonical_batches x B pencere); mb yalnız bir seferde işlenen pencere sayısıdır (toplam aynı)."""
    M.eval()
    nw = (len(arr) - 1) // T
    if canonical_batches is not None:
        nw = min(nw, canonical_batches * B)
    if max_windows is not None:
        nw = min(nw, max_windows)
    nt, nb, ntok = 0.0, 0, 0
    step_b = mb or B
    for s in range(0, nw, step_b):
        js = range(s, min(nw, s + step_b))
        xb = torch.tensor(np.stack([arr[j * T:(j + 1) * T + 1].astype(np.int64) for j in js]), device=dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
            lg = M(xb[:, :-1])
        nt += float(F.cross_entropy(lg.float().flatten(0, 1), xb[:, 1:].flatten(), reduction="sum"))
        y = np.clip(xb[:, 1:].cpu().numpy(), 0, len(pb) - 1)
        nb += int(pb[y].sum())
        ntok += y.size
    M.train()
    return {"bpb": round(nt / max(1, nb) / math.log(2.0), 4), "tokens": ntok}


def run_eval(M, evals: Dict, pb, dev, amp=True) -> Dict:
    """Modelin RoPE tablosundan (T_max) uzun pencereli protokoller atlanır (yalnız küçük testlerde olur)."""
    tmax = int(M.co.shape[0])
    plan = []
    if "temiz" in evals:
        plan += [("temiz_kanonik", "temiz", 256, 8, 24), ("temiz_tam256", "temiz", 256, 16, None),
                 ("temiz_tam1024", "temiz", 1024, 8, None)]
    if "v6" in evals:
        plan += [("v6_val256", "v6", 256, 16, None), ("v6_val1024", "v6", 1024, 8, None)]
    out = {}
    for name, key, T, B, cb in plan:
        if T <= tmax:
            # XPU: eğitimden sonra aynı süreçte fp32 değerlendirme; büyük logit tamponu (B x T x V) VRAM'i taşırıp paylaşılan
            # belleğe yayıyordu (2027-01-01 deneme: 14,4 GB + 4 GB paylaşılan). Küçük dilimler: aynı pencereler, aynı toplam.
            mb = (2 if T >= 1024 else 8) if dev.type == "xpu" else None
            out[name] = bpb_windows(M, evals[key][:2_000_001] if key == "v6" else evals[key], pb, dev, T=T, B=B,
                                    canonical_batches=cb, amp=amp, mb=mb)
    if not out and evals:                                   # test: en azından T_max ile ölç
        key = sorted(evals)[0]
        out[f"{key}_val{tmax}"] = bpb_windows(M, evals[key][:2_000_001], pb, dev, T=tmax, B=8, amp=amp)
    return out


def v32_suite(M, tok, dev) -> Dict:
    """V3.2 gerileme sınavı: research/v4/v4_lm/train_150m_v4.run_v32_regression_check ile AYNI hesap ve aynı 9 sayı
    (muhakeme_150m_test: 3 nesne tohum 3001, 5 nesne 5001, yazmaç 7001; zorunlu seçim log-olasılık)."""
    import muhakeme_150m_test as MT
    was = M.training
    M.eval()
    try:
        r3 = MT.test_3_nesne(M, tok, dev)
        r5 = MT.test_5_nesne(M, tok, dev)
        ry = MT.test_yazmac_guncelleme(M, tok, dev)
    finally:
        M.train(was)
    u3, u5 = r3["uzunluklar"], r5["uzunluklar"]
    return {
        "3_nesne_k4_mc": round(100.0 * u3["4"]["zorunlu_oran"], 2),
        "3_nesne_k8_mc": round(100.0 * u3["8"]["zorunlu_oran"], 2),
        "3_nesne_k16_mc": round(100.0 * u3["16"]["zorunlu_oran"], 2),
        "5_nesne_k4_mc": round(100.0 * u5["4"]["zorunlu_oran"], 2),
        "5_nesne_k4_parite": round(100.0 * u5["4"]["parite_oran"], 2),
        "5_nesne_k8_mc": round(100.0 * u5["8"]["zorunlu_oran"], 2),
        "5_nesne_k8_parite": round(100.0 * u5["8"]["parite_oran"], 2),
        "yazmac_mc": round(100.0 * ry["zorunlu_oran"], 2),
        "yazmac_serbest": round(100.0 * ry["serbest_oran"], 2),
    }


def load_tok(path: str, ekintok_dir: str = ""):
    for d in (ekintok_dir, os.path.dirname(os.path.abspath(path))):
        if d and d not in sys.path:
            sys.path.insert(0, d)
    from ekintok import Tokenizer
    return Tokenizer(path)


# ----------------------------------------------------------------------------- optimizasyon
def build_opts(M, lr_muon: float, lr_adam: float, lr_lie: float, wd: float):
    """opt_kur_v2 ile aynı gruplama (ÇINAR 150M/161M soyunun reçetesi): 2B gizli matrisler Muon; Lie/kapı AdamW (wd=0);
    kalan (gömme, normlar, vektörler) AdamW."""
    gv = [p for nm, p in M.named_parameters()
          if p.ndim == 2 and "gom" not in nm and ".lie." not in nm and "durum_ek" not in nm and "kapi" not in nm]
    gv_ids = {id(p) for p in gv}
    lie = [p for nm, p in M.named_parameters()
           if id(p) not in gv_ids and (".lie." in nm or "durum_ek" in nm or "kapi" in nm)]
    lie_ids = {id(p) for p in lie}
    ad = [p for p in M.parameters() if id(p) not in gv_ids and id(p) not in lie_ids]
    muon = Muon(gv, lr_muon)
    muon.param_groups[0]["lr0"] = lr_muon
    adam = torch.optim.AdamW([{"params": ad, "lr": lr_adam, "lr0": lr_adam, "weight_decay": wd},
                              {"params": lie, "lr": lr_lie, "lr0": lr_lie, "weight_decay": 0.0}], betas=(0.9, 0.95),
                             fused=torch.cuda.is_available())
    return [muon, adam], {"muon": sum(p.numel() for p in gv), "adam": sum(p.numel() for p in ad),
                          "lie": sum(p.numel() for p in lie)}


def lr_factor(step: int, warmup: int, remaining_s: float, decay_s: float, floor: float = 0.1) -> float:
    """WSD: doğrusal ısınma; kalan eğitim süresi decay_s'nin altına inince zamanla doğrusal düşüş (floor'a)."""
    w = min(1.0, (step + 1) / max(1, warmup))
    if remaining_s >= decay_s:
        return w
    return w * (floor + (1.0 - floor) * max(0.0, remaining_s) / max(1e-9, decay_s))


# ----------------------------------------------------------------------------- kayıt
class Saver:
    def __init__(self, out_dir: str, local_dir: str):
        self.out_dir, self.local_dir = out_dir, local_dir
        os.makedirs(out_dir, exist_ok=True)
        os.makedirs(local_dir, exist_ok=True)
        self.th: Optional[threading.Thread] = None

    def _copy(self, src: str, name: str):
        dst = os.path.join(self.out_dir, name)
        if os.path.abspath(src) == os.path.abspath(dst):
            return
        shutil.copyfile(src, dst + ".part")
        if os.path.exists(dst) and name == "ckpt_last.pt":
            os.replace(dst, os.path.join(self.out_dir, "ckpt_prev.pt"))
        os.replace(dst + ".part", dst)

    def save(self, obj: Dict, name: str, background: bool = True):
        self.wait()
        loc = os.path.join(self.local_dir, name)
        torch.save(obj, loc + ".part")
        os.replace(loc + ".part", loc)
        if background:
            self.th = threading.Thread(target=self._copy, args=(loc, name), daemon=True)
            self.th.start()
        else:
            self._copy(loc, name)

    def wait(self):
        if self.th is not None:
            self.th.join()
            self.th = None


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------- ana döngü
def maybe_compile(M, opts, shards, dev, micro, args, amp, events, step, fh):
    """Yalnız CUDA: torch.compile (çok sayıda küçük işlemi birleştirir; model ~82K işlem/adım). Deneme adımı (ileri+geri,
    iki kez) başarısız olursa eager. Ağırlıklar ve optimizer aynı nesne (M); değerlendirme ve kayıt eager M ile."""
    if not args.compile or dev.type != "cuda":
        return M
    t_c = time.time()
    try:
        Mc = torch.compile(M)
        xb = shards.batch(54321, 0, 0, micro, args.T).to(dev)
        for _ in range(2):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                lg = Mc(xb[:, :-1])
            F.cross_entropy(lg.float().flatten(0, 1), xb[:, 1:].flatten()).backward()
            for o in opts:
                o.zero_grad(set_to_none=True)
        del lg, xb
        torch.cuda.synchronize()
        events.append({"step": step, "t": time.strftime("%F %T"), "event": "compile", "s": round(time.time() - t_c)})
        log(f"torch.compile etkin ({time.time() - t_c:.0f} s)", fh)
        return Mc
    except Exception as e:                                 # noqa: BLE001
        for o in opts:
            o.zero_grad(set_to_none=True)
        torch._dynamo.reset()
        torch.cuda.empty_cache()
        events.append({"step": step, "t": time.strftime("%F %T"), "event": "compile_fail", "err": repr(e)[:300]})
        log(f"torch.compile başarısız ({time.time() - t_c:.0f} s), eager devam: {e!r}", fh)
        return M


def pick_micro(M, opts, shards, dev, T, cands, amp, fh) -> int:
    """Belleğe sığan en büyük mikro-parti (%88 tavan)."""
    if dev.type != "cuda":
        return cands[-1]
    total = torch.cuda.get_device_properties(dev).total_memory
    for mb in cands:
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            xb = shards.batch(12345, 0, 0, mb, T).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                lg = M(xb[:, :-1])
            loss = F.cross_entropy(lg.float().flatten(0, 1), xb[:, 1:].flatten())
            loss.backward()
            peak = torch.cuda.max_memory_allocated(dev)
            for o in opts:
                o.zero_grad(set_to_none=True)
            del lg, loss, xb
            log(f"mikro-parti {mb}: tepe {peak / 2**30:.1f} GB / {total / 2**30:.1f} GB", fh)
            if peak < 0.88 * total:
                return mb
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            for o in opts:
                o.zero_grad(set_to_none=True)
            log(f"mikro-parti {mb}: olmadı ({type(e).__name__})", fh)
        torch.cuda.empty_cache()
    raise RuntimeError("hiçbir mikro-parti sığmadı")


def read_budget(out: str) -> Dict:
    p = os.path.join(out, "butce.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return {"used_h": 0.0, "sessions": []}


def write_budget(out: str, b: Dict):
    p = os.path.join(out, "butce.json")
    with open(p + ".part", "w", encoding="utf-8") as f:
        json.dump(b, f, ensure_ascii=False, indent=1)
    os.replace(p + ".part", p)


def train(args) -> Dict:
    t_start = time.time()
    os.makedirs(args.out, exist_ok=True)
    fh = open(os.path.join(args.out, "train_log.txt"), "a", encoding="utf-8")
    budget = read_budget(args.out)
    used0 = float(budget["used_h"])
    hours = args.hours
    if args.budget_total_h > 0:
        hours = min(hours, args.budget_total_h - used0 - args.session_margin_h)
        log(f"bütçe: toplam {args.budget_total_h} sa, kullanılan {used0:.2f} sa -> bu oturum {hours:.2f} sa", fh)
        if hours < 0.5:
            log("bütçe bitti (<0,5 sa kaldı); eğitim başlatılmıyor", fh)
            raise SystemExit(0)
    budget["sessions"].append({"start": time.strftime("%F %T"), "hours_allowed": round(hours, 3)})
    deadline = t_start + hours * 3600.0
    train_end = deadline - args.reserve_min * 60.0

    def charge():
        budget["used_h"] = round(used0 + (time.time() - t_start) / 3600.0, 4)
        budget["sessions"][-1]["elapsed_h"] = round((time.time() - t_start) / 3600.0, 4)
        write_budget(args.out, budget)
    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    amp = dev.type in ("cuda", "xpu") and not args.no_amp
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        log(f"GPU: {torch.cuda.get_device_name(dev)}", fh)
    torch.manual_seed(args.seed)

    shards = Shards(args.data, args.shard_w)
    pb = np.load(args.bayt).astype(np.int64)
    evals = {}
    if args.val_ref and os.path.exists(args.val_ref):
        evals["temiz"] = np.fromfile(args.val_ref, dtype=np.uint16)
    v6p = os.path.join(args.data, "v6_val.u16")
    if os.path.exists(v6p):
        evals["v6"] = np.fromfile(v6p, dtype=np.uint16)
    log(f"veri: {len(shards.files)} parça, {shards.total / 1e9:.2f} milyar token; değerlendirme: {list(evals)}", fh)
    if args.shard_w:
        log("parça payları (--shard_w): " + ", ".join(f"{f} {p:.4f}" for f, p in zip(shards.files, shards.p)), fh)

    cfg = dict(BASE, **CFGS[args.cfg], T_max=args.T)
    fast_delta = None
    if args.fast_delta:                                     # matematiksel olarak aynı, daha az işlem (Ek 3)
        try:
            from research.v6 import fast_delta as FD
            fast_delta = FD.enable(dev)
            log(f"hızlı delta etkin (başvuruyla göreli fark {fast_delta:.1e})", fh)
        except Exception as e:                             # noqa: BLE001
            log(f"hızlı delta KAPALI (öz-denetim geçmedi, başvuru sürümü): {e!r}", fh)
    fast_swa = None
    if args.fast_swa:                                       # bloklu kayan pencereli dikkat: aynı matematik, ~%14 az bellek
        try:
            from research.v6 import fast_swa as FS
            fast_swa = FS.enable()
            log(f"bloklu dikkat etkin (başvuruyla göreli fark {fast_swa:.1e})", fh)
        except Exception as e:                             # noqa: BLE001
            log(f"bloklu dikkat KAPALI (öz-denetim geçmedi, başvuru sürümü): {e!r}", fh)
    M = CinarV5LM(**cfg).to(dev)
    n_par = sum(p.numel() for p in M.parameters())
    opts, groups = build_opts(M, args.lr_muon, args.lr_adam, args.lr_lie, args.wd)
    log(f"model {args.cfg}: {n_par / 1e6:.1f}M param {groups} | T={args.T}", fh)

    step, tokens, lr_scale, events, hist = 0, 0, 1.0, [], []
    ck_path = os.path.join(args.out, "ckpt_last.pt")
    first_session = True
    if args.resume and os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        assert ck["cfg"] == cfg, "kayıttaki model ayarı farklı"
        M.load_state_dict(ck["model"])
        for o, s in zip(opts, ck["opts"]):
            o.load_state_dict(s)
        step, tokens, lr_scale = ck["step"], ck["tokens"], ck.get("lr_scale", 1.0)
        events, hist = ck.get("events", []), ck.get("hist", [])
        torch.set_rng_state(ck["torch_rng"])
        first_session = False
        events.append({"step": step, "t": time.strftime("%F %T"), "event": "devam", "tokens": tokens})
        log(f"DEVAM: adım {step}, {tokens / 1e9:.3f} milyar token, lr_scale {lr_scale}", fh)
    if args.init and first_session:                         # devam eğitimi: 161M (veya V6) ağırlığından başla
        from research.v5_2.v52_model import load_lm_cfg_and_weights
        init_sha = sha256_file(args.init)
        if args.init_sha:
            assert init_sha == args.init_sha, f"başlangıç ağırlığı SHA-256 uyuşmuyor: {init_sha}"
        icfg, isd = load_lm_cfg_and_weights(args.init)
        diff = {k: (icfg.get(k), cfg.get(k)) for k in set(icfg) | set(cfg) if k != "T_max" and icfg.get(k) != cfg.get(k)}
        assert not diff, f"başlangıç ağırlığının mimari ayarı farklı: {diff}"
        M.load_state_dict(isd, strict=True)
        del isd
        events.append({"step": 0, "t": time.strftime("%F %T"), "event": "init", "path": args.init, "sha256": init_sha})
        log(f"başlangıç ağırlığı: {args.init} (sha256 {init_sha[:12]}…), katı yükleme", fh)
    for o in opts:
        for g in o.param_groups:
            g.setdefault("lr0", g["lr"])

    replay = None
    if args.replay_w > 0:                                   # 161M eğitim karışımı: %25 Türkçe + %25 V3.2/NL + %50 kod soru-cevap
        from research.v5.v5f_lm.train_v5f_160m import sample_v5_160m_batch
        replay = (sample_v5_160m_batch, load_tok(args.tok, args.ekintok_dir),
                  np.memmap(args.replay_lm, dtype=np.uint16, mode="r"))
        log(f"tekrar partisi: ağırlık {args.replay_w}, {args.replay_bs}x{args.replay_T}, k_think ~ U{{1..4}}, "
            f"Türkçe satırlar {os.path.basename(args.replay_lm)}", fh)

    micro = args.micro_bs or pick_micro(M, opts, shards, dev, args.T, [16, 12, 8, 6, 4, 2], amp, fh)
    fwd = maybe_compile(M, opts, shards, dev, micro, args, amp, events, step, fh)
    seqs_per_step = max(micro, args.batch_tokens // args.T)
    accum = max(1, seqs_per_step // micro)
    tok_per_step = accum * micro * args.T
    decay_s = args.decay_frac * max(1.0, train_end - time.time())
    log(f"mikro {micro} x birikim {accum} x T {args.T} = {tok_per_step:,} token/adım | düşüş penceresi "
        f"{decay_s / 60:.0f} dk | eğitim bitişi {time.strftime('%H:%M', time.localtime(train_end))}", fh)

    saver = Saver(args.out, args.local_ckpt)

    def snapshot():
        return {"model": M.state_dict(), "opts": [o.state_dict() for o in opts], "cfg": cfg, "cfg_name": args.cfg,
                "step": step, "tokens": tokens, "lr_scale": lr_scale, "events": events, "hist": hist,
                "torch_rng": torch.get_rng_state(), "args": vars(args)}

    if first_session and dev.type == "cuda":
        ev0 = run_eval(M, {k: v[:300_000] for k, v in evals.items()}, pb, dev, amp)
        log(f"başlangıç değerlendirmesi (kısa): {ev0}", fh)

    last_ck, last_ev = time.time(), time.time()
    last_charge = time.time()
    tps_ema, t_prev = None, time.time()
    M.train()
    while time.time() < train_end and (args.max_steps <= 0 or step < args.max_steps):
        lf = lr_factor(step, args.warmup, train_end - time.time(), decay_s) * lr_scale
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["lr0"] * lf
        tot_loss, rep_loss = 0.0, 0.0
        try:
            for mi in range(accum):
                xb = shards.batch(args.seed, step, mi, micro, args.T).to(dev, non_blocking=True)
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                    lg = fwd(xb[:, :-1])
                loss = F.cross_entropy(lg.float().flatten(0, 1), xb[:, 1:].flatten()) / accum
                tot_loss += float(loss.detach())
                if args.aux_v5:
                    loss = loss + M.aux_v5_loss() / accum
                loss.backward()
                del lg, loss
            if replay is not None:                          # adım başına deterministik (devam etmede aynı parti)
                fn, rtok, rarr = replay
                rr = random.Random(args.seed * 1_000_003 + step)
                X, Y, n_tr = fn(rtok, rarr, args.replay_bs, args.replay_T, rr)
                k_tr = rr.choice([1, 2, 3, 4])
                X, Y = X.to(dev), Y.to(dev)
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                    lg = M(X, k_think=k_tr, adaptive_think=False)
                ce_lm = F.cross_entropy(lg[:n_tr].float().flatten(0, 1), Y[:n_tr].flatten(), ignore_index=-100)
                ce_qa = F.cross_entropy(lg[n_tr:].float().flatten(0, 1), Y[n_tr:].flatten(), ignore_index=-100)
                rl = 0.25 * ce_lm + 0.75 * ce_qa
                rep_loss = float(rl.detach())
                if args.aux_v5:
                    rl = rl + M.aux_v5_loss()
                (args.replay_w * rl).backward()
                del lg, rl
        except Exception as e:                             # noqa: BLE001  derlenmiş yol bozulursa eager'a dön
            if fwd is M:
                raise
            for o in opts:
                o.zero_grad(set_to_none=True)
            fwd = M
            torch._dynamo.reset()
            events.append({"step": step, "t": time.strftime("%F %T"), "event": "compile_runtime_fail", "err": repr(e)[:300]})
            log(f"!! derlenmiş adım hata verdi, eager ile devam (adım yeniden): {e!r}", fh)
            continue
        if not (math.isfinite(tot_loss) and math.isfinite(rep_loss)):
            for o in opts:
                o.zero_grad(set_to_none=True)
            events.append({"step": step, "t": time.strftime("%F %T"), "event": "nan", "lr_scale": lr_scale})
            log(f"!! adım {step}: kayıp sonlu değil -> son kayda dön, lr x0.5", fh)
            saver.wait()
            src = os.path.join(args.local_ckpt, "ckpt_last.pt")
            if not os.path.exists(src):
                src = ck_path
            if not os.path.exists(src):
                raise RuntimeError("NaN ve dönülecek kayıt yok")
            ck = torch.load(src, map_location="cpu", weights_only=False)
            M.load_state_dict(ck["model"])
            for o, s in zip(opts, ck["opts"]):
                o.load_state_dict(s)
            step, tokens = ck["step"], ck["tokens"]
            lr_scale *= 0.5
            if lr_scale < 0.05:
                raise RuntimeError("lr çok küçüldü; eğitim kararsız")
            continue
        gn = torch.nn.utils.clip_grad_norm_(M.parameters(), args.clip)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        step += 1
        tokens += tok_per_step
        now = time.time()
        tps = tok_per_step / max(1e-6, now - t_prev)
        t_prev = now
        tps_ema = tps if tps_ema is None else 0.95 * tps_ema + 0.05 * tps
        if step % args.log_every == 0 or step <= 3:
            mfu = 6 * n_par * tps_ema / 312e12 if dev.type == "cuda" else 0.0
            rem = train_end - now
            vram = (torch.xpu.max_memory_reserved() if dev.type == "xpu" else
                    torch.cuda.max_memory_reserved() if dev.type == "cuda" else 0) / 2 ** 30
            log(f"adım {step} | kayıp {tot_loss:.4f} | tekrar {rep_loss:.4f} | gnorm {float(gn):.2f} | lr x{lf:.3f} | {tps_ema:,.0f} tok/s "
                f"(MFU~%{100 * mfu:.0f}) | {tokens / 1e9:.3f} milyar token | VRAM tepe {vram:.1f} GB | kalan {rem / 3600:.2f} sa", fh)
            hist.append({"step": step, "loss": round(tot_loss, 4), "rep": round(rep_loss, 4), "tokens": tokens, "lr_f": round(lf, 4),
                         "tps": round(tps_ema), "t": round(now - t_start)})
        if now - last_ev >= args.eval_min * 60 and dev.type != "cpu":
            ev = run_eval(M, {k: v[:args.eval_sub] for k, v in evals.items()} if args.eval_sub else evals, pb, dev, amp)
            hist.append({"step": step, "tokens": tokens, "eval": ev})
            log(f"DEĞERLENDİRME adım {step}: {ev}", fh)
            last_ev = time.time()
        if now - last_charge >= 60.0:                    # bütçe dakikada bir yazılır: kopmada en çok ~1 dk kayıp
            charge()
            last_charge = now
        if now - last_ck >= args.ckpt_min * 60:
            saver.save(snapshot(), "ckpt_last.pt")
            charge()
            log(f"kayıt: adım {step} (Drive'a arka planda kopyalanıyor); kullanılan bütçe {budget['used_h']:.2f} sa", fh)
            last_ck = time.time()

    # --- bitiş
    log(f"eğitim döngüsü bitti: adım {step}, {tokens / 1e9:.3f} milyar token", fh)
    saver.save(snapshot(), "ckpt_last.pt", background=False)
    final = run_eval(M, evals, pb, dev, amp) if evals else {}
    log(f"SON DEĞERLENDİRME: {final}", fh)
    model_bf16 = {k: (v.to(torch.bfloat16) if v.is_floating_point() and not args.final_fp32 else v)
                  for k, v in M.state_dict().items()}
    name = f"cinar_v6_{args.cfg}_final.pt"
    result = {"cfg": cfg, "cfg_name": args.cfg, "params": n_par, "step": step, "tokens": tokens, "final_eval": final,
              "events": events, "tok_per_step": tok_per_step, "micro": micro, "accum": accum, "fast_delta": fast_delta,
              "fast_swa": fast_swa, "elapsed_h": round((time.time() - t_start) / 3600, 3), "args": vars(args),
              "shard_p": {f: round(float(p), 6) for f, p in zip(shards.files, shards.p)},
              "data_manifest_sha256": sha256_file(os.path.join(args.data, "manifest.json"))
              if os.path.exists(os.path.join(args.data, "manifest.json")) else None}
    saver.save({"model": model_bf16, **result}, name, background=False)
    sha = sha256_file(os.path.join(args.local_ckpt, name))
    result["weights_sha256"] = sha
    if args.tok:                                           # ağırlık kaydedildikten SONRA (hata ağırlığı kaybettirmez)
        t_v = time.time()
        try:
            result["final_v32"] = v32_suite(M, load_tok(args.tok, args.ekintok_dir), dev)
            log(f"V3.2 SINAVI ({time.time() - t_v:.0f} s): {result['final_v32']}", fh)
        except Exception as e:                             # noqa: BLE001
            result["final_v32"] = {"error": repr(e)}
            log(f"V3.2 sınavı hata verdi: {e!r}", fh)
    with open(os.path.join(args.out, "v6_result.json"), "w", encoding="utf-8") as f:
        json.dump({**result, "hist": hist}, f, ensure_ascii=False, indent=1)
    charge()
    log(f"ağırlık: {name} sha256={sha} | toplam kullanılan bütçe {budget['used_h']:.2f} sa", fh)
    fh.close()
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="train_*.u16 + v6_val.u16 + manifest.json klasörü")
    ap.add_argument("--out", required=True, help="Drive kayıt klasörü")
    ap.add_argument("--local_ckpt", default="/content/v6_ckpt" if os.path.isdir("/content") else "v6_ckpt_local")
    ap.add_argument("--val_ref", default="", help="temiz_tr_val.u16")
    ap.add_argument("--bayt", required=True, help="bayt.npy (token başına bayt; BPB için)")
    ap.add_argument("--tok", default="", help="a8b.ekt (verilirse sonda V3.2 gerileme sınavı koşulur, K6)")
    ap.add_argument("--ekintok_dir", default="", help="ekintok.py klasörü (varsayılan: --tok ile aynı)")
    ap.add_argument("--cfg", default="S161", choices=sorted(CFGS))
    ap.add_argument("--T", type=int, default=1024)
    ap.add_argument("--batch_tokens", type=int, default=262_144)
    ap.add_argument("--micro_bs", type=int, default=0, help="0 = otomatik")
    ap.add_argument("--hours", type=float, default=8.0, help="BU oturumun azami süresi (değerlendirme + kayıt dahil)")
    ap.add_argument("--budget_total_h", type=float, default=0.0,
                    help=">0 ise tüm oturumların toplam üst sınırı (out/butce.json'da tutulur; kopma sonrası devam güvenli)")
    ap.add_argument("--session_margin_h", type=float, default=0.1, help="oturum başı kurulum payı (bütçeden düşülür)")
    ap.add_argument("--reserve_min", type=float, default=30.0,
                    help="son değerlendirme + kayıt + V3.2 sınavı için ayrılan dakika")
    ap.add_argument("--decay_frac", type=float, default=0.18)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--lr_muon", type=float, default=0.02)
    ap.add_argument("--lr_adam", type=float, default=1.2e-3)
    ap.add_argument("--lr_lie", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--ckpt_min", type=float, default=20.0)
    ap.add_argument("--eval_min", type=float, default=60.0)
    ap.add_argument("--log_every", type=int, default=20)
    ap.add_argument("--max_steps", type=int, default=0, help="test için; 0 = zaman sınırı")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--fast_delta", type=int, default=1, help="1 = hızlı parçalı delta (aynı matematik; öz-denetimli)")
    ap.add_argument("--compile", type=int, default=0,
                    help="1 = CUDA'da torch.compile (hata verirse eager). Varsayılan kapalı: derleme süresi doğrulanamadı (Ek 2)")
    ap.add_argument("--resume", type=int, default=1)
    ap.add_argument("--init", default="", help="devam eğitimi: başlangıç ağırlığı (161M v5_cfg veya V6 cfg biçimi)")
    ap.add_argument("--init_sha", default="", help="başlangıç ağırlığının beklenen SHA-256'sı")
    ap.add_argument("--fast_swa", type=int, default=0, help="1 = bloklu kayan pencereli dikkat (aynı matematik; öz-denetimli)")
    ap.add_argument("--aux_v5", type=int, default=0, help="1 = 161M reçetesindeki yardımcı kayıp (aux_v5_loss)")
    ap.add_argument("--replay_w", type=float, default=0.0,
                    help=">0: her adımda 161M eğitim karışımından bir parti (Türkçe + V3.2/NL + kod soru-cevap), bu ağırlıkla")
    ap.add_argument("--replay_bs", type=int, default=16)
    ap.add_argument("--replay_T", type=int, default=256)
    ap.add_argument("--replay_lm", default="", help="tekrar partisinin Türkçe satırları (temiz_tr_egitim.u16)")
    ap.add_argument("--shard_w", default="", help="sabit örnekleme payları, ör. 'train_code=0.02,train_temiz=0.05' "
                                                  "(kalan pay diğer parçalara token sayısıyla orantılı; boş = hepsi orantılı)")
    ap.add_argument("--eval_sub", type=int, default=0, help="ara değerlendirmede dizi başına azami token (0 = tamamı)")
    ap.add_argument("--final_fp32", type=int, default=0, help="1 = son ağırlık fp32 (varsayılan bf16)")
    ap.add_argument("--unassign", type=int, default=0, help="1 = bitince Colab çalışma zamanını kapat (kredi korunur)")
    args = ap.parse_args(argv)
    res = train(args)
    if args.unassign:
        try:
            from google.colab import runtime  # type: ignore
            print("Colab çalışma zamanı kapatılıyor (kredi korunur)...", flush=True)
            runtime.unassign()
        except Exception as e:  # yerelde ya da hata
            print("unassign atlandı:", e, flush=True)
    return res


if __name__ == "__main__":
    main()
