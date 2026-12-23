"""ÇINAR-Sohbet (Milestone C): Sabit O(1) Bellekli ~55M Türkçe Sohbet & Soru-Cevap Modeli.

İki aşamalı temiz eğitim hattı (tek Intel Arc A770 16GB):
  1) Temiz Ön-Eğitim (--asama on_egitim):
       55M temiz Wikipedia/Türkçe derlem (%92) + temiz Türkçe Q&A (%8 orta-eğitim karışımı),
       ~24.6M-32.8M token, Muon + AdamW, tutulan temiz_tr_val.u16 BPB ölçümü.
       -> E:/cinar_cikti/cinar_sohbet_base.pt
  2) Türkçe Soru-Cevap SFT (--asama sft):
       Yalnız <|cevap|> ... <|son|> tokenları üzerinde maskeli çapraz entropi (soru maskeli),
       Turkish-Alpaca + Wikipedia-TR-QA + Turkish-Instructions + 3-bardak doğal dil mantık.
       -> E:/cinar_cikti/cinar_sohbet_sft.pt
  3) Canlı Sohbet & Soru-Cevap Doğrulaması (--asama test):
       12 gerçek Türkçe tarih/coğrafya/bilim/yapay zeka/sohbet/3-bardak sorusuna canlı cevap
       üretir ve düzenlenmemiş çıktıları kos/cinar_sohbet_ornekler.json'a kaydeder.
"""
import argparse
import json
import math
import os
import random
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CINAR_DIR = os.path.dirname(os.path.abspath(__file__))
CIKTI_DIR = r"E:\cinar_cikti"
VERI_DIR = r"E:\cinar_veri"
TOK_YOL = r"E:\code\turkce_llm\tok\t4\a8b.ekt"
sys.path[:0] = [CINAR_DIR, r"E:\code\turkce_llm\tok"]

from katmanlar import Muon, Norm, KademeliDikkatBlok  # noqa: E402
from sinav_v24_kesin import CinarV24HafizaBlok  # noqa: E402

V_SOHBET = 64064
SORU_TOK = 64020
CEVAP_TOK = 64021
SON_TOK = 64022
PAD_TOK = SON_TOK


class CinarSohbetModel(nn.Module):
    """Sabit O(1) bellekli hibrit Türkçe sohbet modeli (SO(5)/Anchored HP-SO(m) + İkili Kapı + Hipokamp + SWAX W=64)."""
    def __init__(self, V=V_SOHBET, d=512, n=8, h=8, hg=8, T_max=512, w_pencere=64, hp_katmanlar=None, hp_m=6):
        super().__init__()
        self.V, self.d, self.n, self.h, self.hg, self.w_pencere = V, d, n, h, hg, w_pencere
        self.hp_katmanlar = list(hp_katmanlar) if hp_katmanlar else []
        self.hp_m = int(hp_m)
        self.gom = nn.Embedding(V, d)
        nn.init.normal_(self.gom.weight, std=0.02)
        dh = d // h
        f = torch.outer(torch.arange(T_max).float(), 10000.0 ** (-torch.arange(0, dh, 2).float() / dh))
        self.register_buffer("co", f.cos(), persistent=False)
        self.register_buffer("si", f.sin(), persistent=False)

        hp_set = set(self.hp_katmanlar)
        if hp_set:
            from sinav_s5_s6_geometri import LieTaramaGenel
        bl = []
        for i in range(n):
            if i % 2 == 0:
                blk = CinarV24HafizaBlok(d, hg=hg, kapi_kipi="ikili", kapi_bias=-3.0, aci_olcek=1.0)
                if i in hp_set:
                    blk.lie = LieTaramaGenel(d, m=self.hp_m, hg=hg, param_kipi="hp_eksen", k_cift=1, reset_kapisi=True)
                    blk.durum_ek = nn.Linear(hg * self.hp_m * self.hp_m, d, bias=False)
                    nn.init.zeros_(blk.durum_ek.weight)
                bl.append(blk)
            else:
                bl.append(KademeliDikkatBlok(d, h=h, tam=False, w_varsayilan=w_pencere))
        self.b = nn.ModuleList(bl)
        self.s = Norm(d)
        self.cik = nn.Linear(d, V, bias=False)
        self.cik.weight = self.gom.weight

    def durum_sayisi(self):
        top = 0
        for b in self.b:
            if isinstance(b, CinarV24HafizaBlok):
                top += b.durum_boyutu()
            else:
                top += 2 * self.w_pencere * self.d
        return top

    def forward(self, x):
        L = x.shape[1]
        z = self.gom(x) * math.sqrt(self.d) * 0.5
        for b in self.b:
            if isinstance(b, CinarV24HafizaBlok):
                z = b(z)
            else:
                z = b(z, self.co[:L], self.si[:L], w_dinamik=self.w_pencere, tumu_ayni=True)
        return self.cik(self.s(z))


def sft_yukle(yol):
    z = np.load(yol)
    return z["duz"], z["ofset"], z["cevap_bas"]


def sft_yigini(duz, ofset, cevap_bas, B, T, rng):
    """SFT yığını üretir: X (B, T), Y (B, T) (soru + dolgu = -100, yalnız cevap..son aktif)."""
    N = len(cevap_bas)
    X = np.full((B, T), PAD_TOK, dtype=np.int64)
    Y = np.full((B, T), -100, dtype=np.int64)
    for b in range(B):
        idx = rng.randrange(N)
        a, e = int(ofset[idx]), int(ofset[idx + 1])
        seq = duz[a:e]
        L = min(len(seq) - 1, T)
        if L <= 1:
            continue
        X[b, :L] = seq[:L]
        cb = int(cevap_bas[idx])
        # CEVAP_TOK (konum cb) çıktısı ilk cevap tokenıdır -> cb..L-1 arası kayıp aktif!
        if cb < L:
            Y[b, cb:L] = seq[cb + 1:L + 1]
    return torch.from_numpy(X), torch.from_numpy(Y)


def sft_duz_paket(duz, ofset, B, T, rng):
    """Ön-eğitim orta-karışımı için Q&A dizilerini kesintisiz T+1 satırlara paketler."""
    N = len(ofset) - 1
    out = np.zeros((B, T + 1), dtype=np.int64)
    for b in range(B):
        satir = []
        while len(satir) < T + 1:
            idx = rng.randrange(N)
            a, e = int(ofset[idx]), int(ofset[idx + 1])
            satir.extend(duz[a:e].tolist())
        out[b] = satir[:T + 1]
    return torch.from_numpy(out)


def opt_kur(M, lr_adam=1.5e-3, lr_muon=0.015, wd=0.01):
    gv = [p for nm, p in M.named_parameters() if p.ndim == 2 and "gom" not in nm and ".lie." not in nm and "durum_ek" not in nm]
    gv_ids = {id(p) for p in gv}
    ad_p = [p for p in M.parameters() if id(p) not in gv_ids]
    opts = [
        Muon(gv, lr_muon),
        torch.optim.AdamW(ad_p, lr=lr_adam, betas=(0.9, 0.95), weight_decay=wd),
    ]
    opts[0].param_groups[0]["lr0"] = lr_muon
    opts[1].param_groups[0]["lr0"] = lr_adam
    return opts


@torch.no_grad()
def val_bpb_olc(M, val_arr, pb, dev, B=8, T=256, n_batch=24, bf16=True):
    M.eval()
    nt, nb = 0.0, 0
    for i in range(n_batch):
        s0 = i * B * T
        if s0 + B * T + 1 >= len(val_arr):
            break
        xs = [val_arr[s0 + j * T:s0 + (j + 1) * T + 1].astype(np.int64) for j in range(B)]
        xb = torch.tensor(np.stack(xs), dtype=torch.long, device=dev)
        with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=(bf16 and dev.type == "xpu")):
            lg = M(xb[:, :-1])
        nll = F.cross_entropy(lg.float().flatten(0, 1), xb[:, 1:].flatten(), reduction="sum")
        nt += float(nll.item())
        y_np = xb[:, 1:].cpu().numpy()
        y_cl = np.clip(y_np, 0, len(pb) - 1)
        nb += int(pb[y_cl].sum())
    M.train()
    return round((nt / max(1, nb)) / math.log(2.0), 4)


@torch.no_grad()
def sft_val_olc(M, duz, ofset, cevap_bas, dev, B=16, T=256, n_batch=20, bf16=True):
    M.eval()
    rng = random.Random(12345)
    top_loss, top_tok = 0.0, 0
    for _ in range(n_batch):
        X, Y = sft_yigini(duz, ofset, cevap_bas, B, T, rng)
        X, Y = X.to(dev), Y.to(dev)
        with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=(bf16 and dev.type == "xpu")):
            lg = M(X)
        loss = F.cross_entropy(lg.float().flatten(0, 1), Y.flatten(), ignore_index=-100, reduction="sum")
        n_ok = int((Y != -100).sum().item())
        top_loss += float(loss.item())
        top_tok += n_ok
    M.train()
    return round(top_loss / max(1, top_tok), 4)


def on_egitim(ad="cinar_sohbet", adim=2800, B=12, T=256, grad_accum=2, d=512, n=8, h=8, hg=8, lr_adam=1.2e-3, lr_muon=0.012, cihaz="xpu", tohum=0):
    dev = torch.device(cihaz)
    torch.manual_seed(tohum)
    rng = random.Random(tohum)

    eg_arr = np.memmap(os.path.join(VERI_DIR, "temiz_tr_egitim.u16"), dtype=np.uint16, mode="r")
    val_arr = np.memmap(os.path.join(VERI_DIR, "temiz_tr_val.u16"), dtype=np.uint16, mode="r")
    sft_duz, sft_of, _ = sft_yukle(os.path.join(VERI_DIR, "sohbet_sft_egitim.npz"))
    with np.load(r"E:\code\dusun\veri\dusun_veri.npz") as z:
        pb = z["bayt"].astype(np.int64)

    M = CinarSohbetModel(V=V_SOHBET, d=d, n=n, h=h, hg=hg, T_max=512, w_pencere=64).to(dev)
    n_par = sum(p.numel() for p in M.parameters())
    opts = opt_kur(M, lr_adam=lr_adam, lr_muon=lr_muon)
    bf16 = (dev.type == "xpu")

    print(f"\n=== {ad.upper()} AŞAMA 1: TEMİZ ÖN-EĞİTİM ===", flush=True)
    print(f"  param={n_par/1e6:.2f}M (d={d}, n={n}, h={h}, hg={hg}) | O(1) durum={M.durum_sayisi():,} | adim={adim} B={B}x{grad_accum} T={T} ({adim*B*grad_accum*T/1e6:.1f}M tok)", flush=True)

    t0 = time.time()
    gecmis = []
    for st in range(1, adim + 1):
        lr_s = min(1.0, st / 150.0) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * st / adim)))
        for o in opts:
            o.param_groups[0]["lr"] = o.param_groups[0]["lr0"] * lr_s
            o.zero_grad(set_to_none=True)

        loss_acc = 0.0
        for ga in range(grad_accum):
            # %90 temiz Wikipedia/Türkçe + %10 Q&A orta-eğitim karışımı:
            b_qa = 1 if (ga == 0) else 0
            b_tr = B - b_qa
            starts = [rng.randrange(0, len(eg_arr) - T - 2) for _ in range(b_tr)]
            x_tr = torch.tensor(np.stack([eg_arr[s:s + T + 1].astype(np.int64) for s in starts]), dtype=torch.long)
            if b_qa > 0:
                x_qa = sft_duz_paket(sft_duz, sft_of, b_qa, T, rng)
                xb = torch.cat([x_tr, x_qa], dim=0).to(dev)
            else:
                xb = x_tr.to(dev)

            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
                lg = M(xb[:, :-1])
                loss = F.cross_entropy(lg.float().flatten(0, 1), xb[:, 1:].flatten()) / grad_accum
            loss.backward()
            loss_acc += float(loss.item())

        torch.nn.utils.clip_grad_norm_(M.parameters(), 1.0)
        for o in opts:
            o.step()

        if st % 400 == 0 or st == adim:
            vbpb = val_bpb_olc(M, val_arr, pb, dev, B=8, T=256, n_batch=24, bf16=bf16)
            sn = round(time.time() - t0, 1)
            tok_s = round((st * B * grad_accum * T) / max(1.0, sn), 0)
            rec = {"adim": st, "sn": sn, "tok_sn": tok_s, "train_nll": round(loss_acc, 4), "val_bpb": vbpb}
            gecmis.append(rec)
            print(f"  st={st:4d}/{adim} ({sn:6.1f}s | {tok_s:6.0f} tok/s) train_nll={loss_acc:.4f} | temiz_val_BPB={vbpb:.4f}", flush=True)

    os.makedirs(CIKTI_DIR, exist_ok=True)
    pt_yol = os.path.join(CIKTI_DIR, f"{ad}_base.pt")
    torch.save({
        "ad": ad,
        "cfg": {"V": V_SOHBET, "d": d, "n": n, "h": h, "hg": hg, "T_max": 512, "w_pencere": 64},
        "param": n_par, "durum_O1": M.durum_sayisi(),
        "model": {k: v.cpu() for k, v in M.state_dict().items()},
        "gecmis": gecmis,
    }, pt_yol)
    print(f"  Base ağırlık kaydedildi: {pt_yol}", flush=True)
    return pt_yol, gecmis


def sft_egitim(ad="cinar_sohbet", base_yol=None, adim=1400, B=16, grad_accum=1, T=256, lr_adam=1.5e-4, lr_muon=0.0015, cihaz="xpu", tohum=1):
    dev = torch.device(cihaz)
    torch.manual_seed(tohum)
    rng = random.Random(tohum)
    if base_yol is None:
        base_yol = os.path.join(CIKTI_DIR, f"{ad}_base.pt")

    ck = torch.load(base_yol, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    M = CinarSohbetModel(**cfg).to(dev)
    M.load_state_dict(ck["model"])

    eg_duz, eg_of, eg_cb = sft_yukle(os.path.join(VERI_DIR, "sohbet_sft_egitim.npz"))
    va_duz, va_of, va_cb = sft_yukle(os.path.join(VERI_DIR, "sohbet_sft_val.npz"))
    opts = opt_kur(M, lr_adam=lr_adam, lr_muon=lr_muon, wd=0.0)
    bf16 = (dev.type == "xpu")

    print(f"\n=== {ad.upper()} AŞAMA 2: TÜRKÇE SORU-CEVAP SFT ===", flush=True)
    print(f"  egitim={len(eg_cb)} örnek, val={len(va_cb)} örnek, adim={adim}, B={B}x{grad_accum}", flush=True)
    v0 = sft_val_olc(M, va_duz, va_of, va_cb, dev, B=min(8, B), T=T, n_batch=20, bf16=bf16)
    print(f"  Başlangıç (SFT öncesi) val_loss={v0:.4f}", flush=True)

    t0 = time.time()
    gecmis = [{"adim": 0, "sn": 0.0, "val_loss": v0}]
    for st in range(1, adim + 1):
        lr_s = min(1.0, st / 80.0) * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * st / adim)))
        for o in opts:
            o.param_groups[0]["lr"] = o.param_groups[0]["lr0"] * lr_s
            o.zero_grad(set_to_none=True)

        loss_acc = 0.0
        for _ in range(grad_accum):
            X, Y = sft_yigini(eg_duz, eg_of, eg_cb, B, T, rng)
            X, Y = X.to(dev), Y.to(dev)
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
                lg = M(X)
                loss = F.cross_entropy(lg.float().flatten(0, 1), Y.flatten(), ignore_index=-100) / grad_accum
            loss.backward()
            loss_acc += float(loss.item())
        torch.nn.utils.clip_grad_norm_(M.parameters(), 1.0)
        for o in opts:
            o.step()

        if st % 350 == 0 or st == adim:
            vl = sft_val_olc(M, va_duz, va_of, va_cb, dev, B=min(8, B), T=T, n_batch=20, bf16=bf16)
            sn = round(time.time() - t0, 1)
            rec = {"adim": st, "sn": sn, "train_loss": round(loss_acc, 4), "val_loss": vl}
            gecmis.append(rec)
            print(f"  SFT st={st:4d}/{adim} ({sn:5.1f}s) train_loss={rec['train_loss']:.4f} | val_loss={vl:.4f}", flush=True)

    pt_yol = os.path.join(CIKTI_DIR, f"{ad}_sft.pt")
    torch.save({
        "ad": ad, "cfg": cfg, "param": ck["param"], "durum_O1": ck["durum_O1"],
        "model": {k: v.cpu() for k, v in M.state_dict().items()},
        "base_gecmis": ck.get("gecmis", []),
        "sft_gecmis": gecmis,
    }, pt_yol)
    print(f"  SFT ağırlık kaydedildi: {pt_yol}", flush=True)
    return pt_yol, gecmis


@torch.no_grad()
def cevap_uret(M, tok, soru, dev, max_yeni=110, sicaklik=0.35, top_p=0.88, rep_pen=1.12):
    ids = [SORU_TOK] + list(tok.kodla(soru.strip())) + [CEVAP_TOK]
    uretilen = []
    for _ in range(max_yeni):
        xb = torch.tensor([ids[-480:]], dtype=torch.long, device=dev)
        lg = M(xb)[0, -1].float().cpu()
        son_val = float(lg[SON_TOK])
        lg[64000:] = -1e9
        lg[0] = -1e9
        lg[SON_TOK] = son_val
        # Hafif tekrar cezası + 3-gram tekrar engeli (standart çıkarım düzenleyicisi):
        if uretilen and rep_pen > 1.0:
            for tid in set(uretilen[-40:]):
                if lg[tid] > 0:
                    lg[tid] /= rep_pen
                else:
                    lg[tid] *= rep_pen
        if len(uretilen) >= 2:
            b2 = (uretilen[-2], uretilen[-1])
            for k in range(len(uretilen) - 2):
                if uretilen[k] == b2[0] and uretilen[k + 1] == b2[1]:
                    lg[uretilen[k + 2]] = -1e9
        if sicaklik <= 1e-4:
            nxt = int(lg.argmax().item())
        else:
            p = F.softmax(lg / sicaklik, dim=-1)
            sp, si = torch.sort(p, descending=True)
            cdf = torch.cumsum(sp, dim=-1)
            mask = cdf - sp > top_p
            sp[mask] = 0.0
            sp = sp / sp.sum().clamp_min(1e-8)
            nxt = int(si[torch.multinomial(sp, 1).item()].item())
        if nxt == SON_TOK:
            break
        ids.append(nxt)
        uretilen.append(nxt)
    return tok.coz(uretilen).strip()


def canli_test(ad="cinar_sohbet", sft_yol=None, cihaz="cpu"):
    from ekintok import Tokenizer
    tok = Tokenizer(TOK_YOL)
    dev = torch.device(cihaz)
    if sft_yol is None:
        sft_yol = os.path.join(CIKTI_DIR, f"{ad}_sft.pt")
    ck = torch.load(sft_yol, map_location="cpu", weights_only=False)
    M = CinarSohbetModel(**ck["cfg"]).to(dev)
    M.load_state_dict(ck["model"])
    M.eval()

    sorular = [
        "Merhaba, nasılsın?",
        "Kendini tanıtır mısın?",
        "Türkiye'nin başkenti neresidir?",
        "İstanbul'un fethi hangi yılda gerçekleşti ve önemi nedir?",
        "Yapay zeka nedir ve nasıl çalışır?",
        "Fotosentez nedir?",
        "Güneş sistemindeki en büyük gezegen hangisidir?",
        "Türkiye'nin en büyük gölü hangisidir?",
        "Mevlana Celaleddin Rumi kimdir?",
        "Python programlama dili ne için kullanılır?",
        "Başlangıçta A, B, C sırasıyla dizilmiş üç bardak var. 1. adımda sol ve orta bardak yer değiştirir; 2. adımda orta ve sağ bardak yer değiştirir. Son durumda bardakların sırası ne olur?",
        "Sağlıklı bir uyku için üç öneri verir misin?",
    ]
    torch.manual_seed(42)
    sonuclar = []
    print(f"\n=== {ad.upper()} CANLI TÜRKÇE SORU-CEVAP DOĞRULAMASI ===", flush=True)
    for s in sorular:
        c_greedy = cevap_uret(M, tok, s, dev, max_yeni=110, sicaklik=0.0, rep_pen=1.10)
        c_samp = cevap_uret(M, tok, s, dev, max_yeni=110, sicaklik=0.35, top_p=0.88, rep_pen=1.12)
        sonuclar.append({"soru": s, "cevap_greedy": c_greedy, "cevap_ornekleme": c_samp})
        print(f"\nSoru  : {s}", flush=True)
        print(f"Cevap : {c_greedy}", flush=True)
        if c_samp != c_greedy:
            print(f"Alt   : {c_samp}", flush=True)

    rapor = {
        "model": f"{ad}_sft",
        "cfg": ck["cfg"],
        "param": ck["param"],
        "durum_O1": ck["durum_O1"],
        "base_gecmis": ck.get("base_gecmis", []),
        "sft_gecmis": ck.get("sft_gecmis", []),
        "ornekler": sonuclar,
    }
    os.makedirs(os.path.join(CINAR_DIR, "kos"), exist_ok=True)
    jp = os.path.join(CINAR_DIR, "kos", f"{ad}_ornekler.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(rapor, f, indent=2, ensure_ascii=False)
    print(f"\n  Canlı sohbet raporu kaydedildi: {jp}", flush=True)
    return rapor


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ad", default="cinar_sohbet")
    p.add_argument("--asama", choices=["on_egitim", "sft", "test", "hepsi"], default="hepsi")
    p.add_argument("--d", type=int, default=512)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--h", type=int, default=8)
    p.add_argument("--hg", type=int, default=8)
    p.add_argument("--B", type=int, default=12)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--B_sft", type=int, default=16)
    p.add_argument("--ga_sft", type=int, default=1)
    p.add_argument("--lr_adam", type=float, default=1.2e-3)
    p.add_argument("--lr_muon", type=float, default=0.012)
    p.add_argument("--adim_base", type=int, default=2800)
    p.add_argument("--adim_sft", type=int, default=1400)
    p.add_argument("--vram", type=float, default=0.55)
    p.add_argument("--cihaz", default="xpu")
    a = p.parse_args()

    if a.cihaz == "xpu" and torch.xpu.is_available():
        torch.xpu.set_per_process_memory_fraction(a.vram)

    if a.asama in ("on_egitim", "hepsi"):
        on_egitim(ad=a.ad, adim=a.adim_base, B=a.B, grad_accum=a.grad_accum, d=a.d, n=a.n, h=a.h, hg=a.hg, lr_adam=a.lr_adam, lr_muon=a.lr_muon, cihaz=a.cihaz)
    if a.asama in ("sft", "hepsi"):
        sft_egitim(ad=a.ad, adim=a.adim_sft, B=a.B_sft, grad_accum=a.ga_sft, cihaz=a.cihaz)
    if a.asama in ("test", "hepsi"):
        canli_test(ad=a.ad, cihaz="cpu")
