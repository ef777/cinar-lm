"""ÇINAR-150M-Akıl v3.2: Anchored HP-SO(6) + Kafa-Başına (Per-Head) SSL-ProtoCE ile 150M Türkçe Model.

v3.2 Sentezi (v3.1 6-Model + v3.2 S5/S6 Atılımının Birleşimi):
  1) cinar_150m_base.pt (14.75M temiz Türkçe ön-eğitim, val_BPB=1.4403) üzerinden sıcak başlangıç.
  2) Post-Attention b[2].lie ve b[4].lie katmanları cerrahi olarak Cartan-Dieudonne Anchored HP-SO(6) k=1
     çekirdeğine yükseltilir (sv = 1.000000 kesin izometri, ||r_h + dv_s|| >= 0.50 NaN-güvenli, O(log2 T) paralel).
  3) Kafa-Başına (Per-Head) Entropi-Kapılı SSL-ProtoCE (H < 1.95, 0 görev işareti) YALNIZ b[2].lie üzerinde
     uygulanır (ssl_w=0.20, tau=0.03):
       - b[2].lie: 5-Nesne / 3-Nesne permütasyon ve grup takibi (v3.2 S5'te 4.096h %100 veren çekirdek!)
       - b[4..10] 4-Kafalı Seyrek Hipokamp: SSL-ProtoCE baskısı OLMADAN Yazmaç (%90!) ve Aritmetik için serbest!
  4) Eşit 34.41M toplam token bütçesi (14.75M baz + 3.200 adım = 19.66M orta-eğitim) + 1.600 adım SFT
     (ÇINAR v2, Transformer-150M ve DeltaProduct-150M ile birebir eşit bütçe!).
"""
import argparse
import math
import os
import random
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

CINAR_DIR = os.path.dirname(os.path.abspath(__file__))
CIKTI_DIR = r"E:\cinar_cikti"
VERI_DIR = r"E:\cinar_veri"
TOK_YOL = r"E:\code\turkce_llm\tok\t4\a8b.ekt"
sys.path[:0] = [CINAR_DIR, r"E:\code\turkce_llm\tok"]

from ekintok import Tokenizer  # noqa: E402
from cinar_sohbet import (  # noqa: E402
    CinarSohbetModel, sft_yukle, sft_duz_paket, val_bpb_olc, sft_val_olc,
)
from cinar_150m_akil_v2 import v2_satir_paket, v2_sft_yigini, opt_kur_v2  # noqa: E402
from sinav_ssl_proto import ssl_nexttok_proto_ce  # noqa: E402


def per_head_ssl_proto_ce(s_duz, xb, hg, m, tau=0.03, max_k=96, max_cnt=48, pos_mask=None):
    """Kafa-Başına (Per-Head) %100 Etiketsiz Entropi-Kapılı LOO SSL-ProtoCE."""
    B, L, _ = s_duz.shape
    heads = s_duz.float().view(B, L, hg, m * m)
    # Her adımda 4 rastgele kafa örneklemek yerine tüm kafalar (hg=13, 36B -> çok hızlı!)
    pce_top = 0.0
    for h_i in range(hg):
        pce_h, _, _, _ = ssl_nexttok_proto_ce(
            heads[:, :, h_i, :], xb, tau=tau, max_k=max_k, max_cnt=max_cnt, pos_mask=pos_mask,
        )
        pce_top = pce_top + pce_h
    return pce_top / hg


def orta_egitim_v32(ad="cinar_150m_akil_v32", adim=3200, B=8, grad_accum=3, T=256, ssl_w=0.20, ent_esik=1.95, cihaz="xpu", tohum=32):
    dev = torch.device(cihaz)
    torch.manual_seed(tohum)
    rng = random.Random(932000 + tohum * 1009)
    tok = Tokenizer(TOK_YOL)

    eg_arr = np.memmap(os.path.join(VERI_DIR, "temiz_tr_egitim.u16"), dtype=np.uint16, mode="r")
    val_arr = np.memmap(os.path.join(VERI_DIR, "temiz_tr_val.u16"), dtype=np.uint16, mode="r")
    sft_duz, sft_of, _ = sft_yukle(os.path.join(VERI_DIR, "sohbet_sft_egitim.npz"))
    with np.load(r"E:\code\dusun\veri\dusun_veri.npz") as z:
        pb = z["bayt"].astype(np.int64)

    bas_yol = os.path.join(CIKTI_DIR, "cinar_150m_base.pt")
    ck = torch.load(bas_yol, map_location="cpu", weights_only=False)
    cfg = dict(ck["cfg"])
    cfg["hp_katmanlar"] = [2, 4]
    cfg["hp_m"] = 6
    M = CinarSohbetModel(**cfg).to(dev)

    # b[2] ve b[4] dışındaki tüm ön-eğitimli ağırlıkları 1'e-1 aktar (14.75M temiz Türkçe korunur!):
    sd_old = ck["model"]
    sd_new = M.state_dict()
    uyumlu = {k: v for k, v in sd_old.items() if k in sd_new and v.shape == sd_new[k].shape}
    M.load_state_dict(uyumlu, strict=False)
    n_par = sum(p.numel() for p in M.parameters())

    # b[2] ve b[4] kapı dürtüsü (-1.5 -> doğal metinde %82 kapalı, muhakemede 4x güçlü gradyan):
    with torch.no_grad():
        for li in (2, 4):
            M.b[li].cik_kapi_b.fill_(-1.5)
            M.b[li].hipo_kapi_b.fill_(-1.5)

    opts = opt_kur_v2(M, lr_adam=6e-4, lr_lie=2.5e-3, lr_muon=0.006, wd=0.01)
    bf16 = (dev.type == "xpu")
    hg, m = cfg["hg"], cfg["hp_m"]

    # YALNIZ b[2].lie üzerinde Kafa-Başına SSL-ProtoCE (b[4..10] Hipokamp Yazmaç/Aritmetik için serbest!):
    s_box = [None]
    hook = M.b[2].lie.register_forward_hook(
        lambda mod, inp, out: s_box.__setitem__(0, out[1]) if (torch.is_grad_enabled() and M.training) else None
    )

    print(f"\n=== {ad.upper()} ORTA-EĞİTİM (ANCHORED HP-SO(6) b[2]+b[4] · PER-HEAD SSL YALNIZ b[2]) ===", flush=True)
    print(f"  aktarılan={len(uyumlu)}/{len(sd_new)} tensör | param={n_par/1e6:.2f}M | durum_O1={M.durum_sayisi():,} | adim={adim}", flush=True)
    v0 = val_bpb_olc(M, val_arr, pb, dev, B=8, T=256, n_batch=24, bf16=bf16)
    print(f"  Başlangıç temiz_val_BPB={v0:.4f}", flush=True)

    t0 = time.time()
    gecmis = [{"adim": 0, "sn": 0.0, "val_bpb": v0}]
    tr_bas, tr_son = 15_000_000, len(eg_arr) - T - 2

    for st in range(1, adim + 1):
        lr_s = min(1.0, st / 150.0) * (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * st / adim)))
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["lr0"] * lr_s
            o.zero_grad(set_to_none=True)

        nll_acc, pce2_acc = 0.0, 0.0
        for _ in range(grad_accum):
            starts = [rng.randrange(tr_bas, tr_son) for _ in range(3)]
            x_tr = torch.tensor(np.stack([eg_arr[s:s + T + 1].astype(np.int64) for s in starts]), dtype=torch.long)
            x_qa = sft_duz_paket(sft_duz, sft_of, 1, T, rng)
            x_mu = v2_satir_paket(tok, 4, T, rng)
            xb = torch.cat([x_tr, x_qa, x_mu], dim=0).to(dev)

            s_box[0] = None
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
                lg = M(xb[:, :-1])
                nll = F.cross_entropy(lg.float().flatten(0, 1), xb[:, 1:].flatten())

            if ssl_w > 0.0 and s_box[0] is not None:
                with torch.no_grad():
                    lp = F.log_softmax(lg.detach().float(), dim=-1)
                    ent = -(lp.exp() * lp).sum(-1)
                    pm = ent < ent_esik
                pce2 = per_head_ssl_proto_ce(s_box[0], xb, hg=hg, m=m, tau=0.03, max_k=96, max_cnt=48, pos_mask=pm)
                loss = (nll + ssl_w * pce2) / grad_accum
                pce2_acc += float(pce2.item()) / grad_accum
            else:
                loss = nll / grad_accum

            if torch.isfinite(loss):
                loss.backward()
            nll_acc += float(nll.item()) / grad_accum

        gn = torch.nn.utils.clip_grad_norm_(M.parameters(), 0.8)
        if torch.isfinite(gn):
            for o in opts:
                o.step()

        if st % 400 == 0 or st == adim:
            vbpb = val_bpb_olc(M, val_arr, pb, dev, B=8, T=256, n_batch=24, bf16=bf16)
            sn = round(time.time() - t0, 1)
            tok_s = round((st * B * grad_accum * T) / max(1.0, sn), 0)
            c2 = float(torch.sigmoid(M.b[2].cik_kapi_b).mean().item())
            c4 = float(torch.sigmoid(M.b[4].cik_kapi_b).mean().item())
            rec = {"adim": st, "sn": sn, "tok_sn": tok_s, "nll": round(nll_acc, 4), "pce2": round(pce2_acc, 4), "val_bpb": vbpb, "kapi2": round(c2, 4), "kapi4": round(c4, 4)}
            gecmis.append(rec)
            print(f"  st={st:4d}/{adim} ({sn:6.1f}s | {tok_s:5.0f} tok/s) nll={nll_acc:.3f} pce2={pce2_acc:.3f} k2={c2:.3f} k4={c4:.3f} | val_BPB={vbpb:.4f}", flush=True)

        if st % 1600 == 0 or st == adim:
            pt_yol = os.path.join(CIKTI_DIR, f"{ad}_base.pt")
            torch.save({
                "ad": ad, "cfg": cfg, "param": n_par, "durum_O1": M.durum_sayisi(),
                "model": {k: v.cpu() for k, v in M.state_dict().items()},
                "gecmis": gecmis,
            }, pt_yol)
            print(f"  Ara kayıt kaydedildi: {pt_yol}", flush=True)

    hook.remove()
    return os.path.join(CIKTI_DIR, f"{ad}_base.pt"), gecmis


def akil_sft_v32(ad="cinar_150m_akil_v32", adim=1600, B=8, grad_accum=2, T=256, ssl_w=0.15, ent_esik=1.95, cihaz="xpu", tohum=33):
    dev = torch.device(cihaz)
    torch.manual_seed(tohum)
    rng = random.Random(963000 + tohum * 733)
    tok = Tokenizer(TOK_YOL)

    base_yol = os.path.join(CIKTI_DIR, f"{ad}_base.pt")
    ck = torch.load(base_yol, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    M = CinarSohbetModel(**cfg).to(dev)
    M.load_state_dict(ck["model"])

    eg_duz, eg_of, eg_cb = sft_yukle(os.path.join(VERI_DIR, "sohbet_sft_egitim.npz"))
    va_duz, va_of, va_cb = sft_yukle(os.path.join(VERI_DIR, "sohbet_sft_val.npz"))
    opts = opt_kur_v2(M, lr_adam=1.5e-4, lr_lie=8.0e-4, lr_muon=0.0015, wd=0.0)
    bf16 = (dev.type == "xpu")
    hg, m = cfg["hg"], cfg["hp_m"]

    s_box = [None]
    hook = M.b[2].lie.register_forward_hook(
        lambda mod, inp, out: s_box.__setitem__(0, out[1]) if (torch.is_grad_enabled() and M.training) else None
    )

    print(f"\n=== {ad.upper()} SFT: ANCHORED HP-SO(6) + DENGELİ MUHAKEME + TÜRKÇE SOHBET ===", flush=True)
    v0 = sft_val_olc(M, va_duz, va_of, va_cb, dev, B=8, T=T, n_batch=20, bf16=bf16)
    print(f"  Başlangıç SFT val_loss={v0:.4f}", flush=True)

    t0 = time.time()
    gecmis = [{"adim": 0, "sn": 0.0, "val_loss": v0}]
    for st in range(1, adim + 1):
        lr_s = min(1.0, st / 80.0) * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * st / adim)))
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["lr0"] * lr_s
            o.zero_grad(set_to_none=True)

        ce_acc = 0.0
        for _ in range(grad_accum):
            X, Y = v2_sft_yigini(tok, eg_duz, eg_of, eg_cb, B, T, rng, muhakeme_oran=0.65)
            X, Y = X.to(dev), Y.to(dev)
            s_box[0] = None
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
                lg = M(X)
                ce = F.cross_entropy(lg.float().flatten(0, 1), Y.flatten(), ignore_index=-100)
            if ssl_w > 0.0 and s_box[0] is not None:
                with torch.no_grad():
                    lp = F.log_softmax(lg.detach().float(), dim=-1)
                    ent = -(lp.exp() * lp).sum(-1)
                    pm = (ent < ent_esik) & (Y != -100)
                tok_pad = torch.cat([X[:, :1], torch.where(Y >= 0, Y, torch.zeros_like(Y))], dim=1)
                pce2 = per_head_ssl_proto_ce(s_box[0], tok_pad, hg=hg, m=m, tau=0.03, max_k=64, max_cnt=48, pos_mask=pm)
                loss = (ce + ssl_w * pce2) / grad_accum
            else:
                loss = ce / grad_accum
            if torch.isfinite(loss):
                loss.backward()
            ce_acc += float(ce.item()) / grad_accum

        gn = torch.nn.utils.clip_grad_norm_(M.parameters(), 0.8)
        if torch.isfinite(gn):
            for o in opts:
                o.step()

        if st % 400 == 0 or st == adim:
            vl = sft_val_olc(M, va_duz, va_of, va_cb, dev, B=8, T=T, n_batch=20, bf16=bf16)
            sn = round(time.time() - t0, 1)
            gecmis.append({"adim": st, "sn": sn, "train_ce": round(ce_acc, 4), "val_loss": vl})
            print(f"  SFT st={st:4d}/{adim} ({sn:5.1f}s) train_ce={ce_acc:.4f} | val_loss={vl:.4f}", flush=True)

    hook.remove()
    pt_yol = os.path.join(CIKTI_DIR, f"{ad}_sft.pt")
    torch.save({
        "ad": ad, "cfg": cfg, "param": ck["param"], "durum_O1": ck["durum_O1"],
        "model": {k: v.cpu() for k, v in M.state_dict().items()},
        "base_gecmis": ck.get("gecmis", []),
        "sft_gecmis": gecmis,
    }, pt_yol)
    print(f"  SFT ağırlık kaydedildi: {pt_yol}", flush=True)
    return pt_yol, gecmis


def duman_testi():
    M = CinarSohbetModel(V=1024, d=64, n=6, h=4, hg=4, T_max=64, w_pencere=16, hp_katmanlar=[2, 4], hp_m=6)
    x = torch.randint(0, 1024, (2, 33))
    s_box = [None]
    h = M.b[2].lie.register_forward_hook(lambda mod, inp, out: s_box.__setitem__(0, out[1]))
    lg = M(x[:, :-1])
    h.remove()
    pce = per_head_ssl_proto_ce(s_box[0], x, hg=4, m=6, tau=0.03)
    loss = F.cross_entropy(lg.flatten(0, 1), x[:, 1:].flatten()) + 0.2 * pce
    loss.backward()
    assert torch.isfinite(loss) and M.b[2].lie.eksen.grad is not None
    print(f"CINAR-150M-AKIL v3.2 DUMAN TESTI GECTI! loss={loss.item():.4f} durum={M.durum_sayisi()} |eksen.grad|={M.b[2].lie.eksen.grad.norm():.3e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ad", default="cinar_150m_akil_v32")
    ap.add_argument("--adim_orta", type=int, default=3200)
    ap.add_argument("--adim_sft", type=int, default=1600)
    ap.add_argument("--ssl_w", type=float, default=0.20)
    ap.add_argument("--vram", type=float, default=0.65)
    ap.add_argument("--cihaz", default="xpu")
    ap.add_argument("--duman", action="store_true")
    a = ap.parse_args()
    if a.duman:
        duman_testi()
        sys.exit(0)
    if a.cihaz == "xpu" and torch.xpu.is_available():
        torch.xpu.set_per_process_memory_fraction(a.vram)
    orta_egitim_v32(ad=a.ad, adim=a.adim_orta, ssl_w=a.ssl_w, cihaz=a.cihaz)
    akil_sft_v32(ad=a.ad, adim=a.adim_sft, ssl_w=0.15, cihaz=a.cihaz)
