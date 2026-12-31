"""V6-0 hız yamaları (A770, 2027-01-01): MATEMATİKSEL OLARAK AYNI, daha az bellek / daha az eşitleme.

1) Bloklu kayan pencereli dikkat (KademeliDikkatBlok): başvuru sürüm, pencere 64 iken bile (L, L) tam skor tablosu
   kurar (T=1024'te mb=4 için ~5 GB). Pencere <= Wb (64) ise her sorgu bloğu yalnız kendi bloğu + bir önceki bloğun
   anahtarlarını görür: skor (B, h, L/Wb, Wb, 2Wb). Maske aynı (-1e4 toplamalı; fp32'de exp(-1e4) = 0, yani maskeli
   girdiler başvuruda da tam sıfır katkı verir), sıralama/ölçek/autocast davranışı aynı. Maske önbelleğe alınır
   (başvuru her ileri geçişte listeden aygıta tensör kopyalıyordu).
2) ACT (AdaptiveLatentRefiner) eğitim dalındaki `float(ponder.mean().item())` yalnız günlük içindi ve her ileri
   geçişte CPU-GPU eşitlemesi yapıyordu: burada tensör olarak (tembel) saklanır; hesap ve kayıp aynı.

Kullanım: enable(device) -> öz-denetim (CPU fp32) geçerse yamalar etkin; disable() geri alır.
"""
import math
import types

import torch
import torch.nn.functional as F

import katmanlar
from research.v5.v5f_lm import cinar_v5_lm as V5

WB = 64
_REF_ATT = katmanlar.KademeliDikkatBlok.forward
_REF_ACT = V5.AdaptiveLatentRefiner.forward
_MASKS = {}


def _block_mask(L, windows, device):
    key = (L, tuple(windows), str(device))
    m = _MASKS.get(key)
    if m is None:
        nb = L // WB
        i = torch.arange(WB, device=device)[:, None]                  # sorgu bloğu içi konum
        j = torch.arange(2 * WB, device=device)[None, :]              # [önceki blok | bu blok]
        fark = i + WB - j                                             # q - k
        blk = torch.arange(nb, device=device)[:, None, None]
        k_abs = (blk - 1) * WB + j[None]                              # anahtarın mutlak konumu (blok 0'da <0 = yok)
        w = torch.tensor(windows, device=device)[:, None, None, None]
        ok = (fark[None, None] >= 0) & (fark[None, None] < w) & (k_abs[None] >= 0)
        m = torch.where(ok, 0.0, -1e4)[None]                          # (1, h, nb, WB, 2WB)
        _MASKS[key] = m
    return m


def _att_forward(self, x, co, si, w_dinamik=None, tumu_ayni=False):
    B, L, d = x.shape
    windows = self.pencere_listesi(w_dinamik, tumu_ayni)
    if self.tam or L % WB or max(windows) > WB or min(windows) < 1:
        return _REF_ATT(self, x, co, si, w_dinamik=w_dinamik, tumu_ayni=tumu_ayni)
    q, k, v = self.qkv(self.n1(x)).view(B, L, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
    q = katmanlar.rope_uygula(self.qn(q), co, si)
    k = katmanlar.rope_uygula(self.kn(k), co, si)
    nb = L // WB
    kf, vf = k.float(), v

    def two_blocks(t):
        prev = torch.cat([t.new_zeros(B, self.h, WB, self.dh), t[:, :, :-WB]], dim=2)
        return torch.cat([prev.view(B, self.h, nb, WB, self.dh), t.view(B, self.h, nb, WB, self.dh)], dim=3)

    kb, vb = two_blocks(kf), two_blocks(vf)
    skor = (q.float().view(B, self.h, nb, WB, self.dh) @ kb.transpose(-1, -2)) * self.olcek + _block_mask(L, windows, x.device)
    cik = (skor.softmax(dim=-1).to(v.dtype) @ vb).view(B, self.h, L, self.dh).transpose(1, 2).reshape(B, L, d)
    x = x + self.o(cik)
    g, u = self.w13(self.n2(x)).chunk(2, dim=-1)
    return x + self.w2(F.silu(g) * u)


def _patch_act_source():
    """AdaptiveLatentRefiner.forward kaynağını alıp yalnız `.item()` satırını tembel tensöre çevirir (aynı işlev)."""
    import inspect
    import textwrap
    src = textwrap.dedent(inspect.getsource(_REF_ACT))
    old = "self._last_avg_k = float(ponder.mean().item())"
    assert src.count(old) == 1, "AdaptiveLatentRefiner kaynağı değişmiş; ACT yaması uygulanmadı"
    src = src.replace(old, "self._last_avg_k = ponder.mean().detach()")
    src = src.replace("super().", "super(AdaptiveLatentRefiner, self).")     # exec'te sıfır argümanlı super çalışmaz
    ns = dict(vars(V5))
    exec(compile(src, "<fast_swa:act>", "exec"), ns)
    return ns["forward"]


def enable(device="cpu", tol=1e-5):
    err = self_check(tol)
    katmanlar.KademeliDikkatBlok.forward = _att_forward
    V5.AdaptiveLatentRefiner.forward = _patch_act_source()
    return err


def disable():
    katmanlar.KademeliDikkatBlok.forward = _REF_ATT
    V5.AdaptiveLatentRefiner.forward = _REF_ACT


def self_check(tol=1e-5):
    """CPU fp32: rastgele blok + 3 pencere düzeni + uzunluk 256; ileri çıktı ve gradyanlar başvuruyla göreli fark."""
    g = torch.Generator().manual_seed(0)
    worst = 0.0
    for wdin, ayni in ((64, True), (16, False), (4, True)):
        torch.manual_seed(1)
        blk = katmanlar.KademeliDikkatBlok(96, h=4)
        for p in blk.parameters():
            with torch.no_grad():
                p.copy_(torch.randn(p.shape, generator=g) * 0.2)
        L = 256
        x = torch.randn(2, L, 96, generator=g, requires_grad=True)
        dh = 96 // 4
        inv = 1.0 / (10000 ** (torch.arange(0, dh, 2).float() / dh))
        ang = torch.arange(L).float()[:, None] * inv[None]
        co, si = ang.cos(), ang.sin()
        outs = []
        for fn in (_REF_ATT, _att_forward):
            x.grad = None
            blk.zero_grad()
            y = fn(blk, x, co, si, w_dinamik=wdin, tumu_ayni=ayni)
            (y.square().mean()).backward()
            outs.append((y.detach(), x.grad.clone(), [p.grad.clone() for p in blk.parameters()]))
        (y0, gx0, gp0), (y1, gx1, gp1) = outs
        rel = lambda a, b: float((a - b).norm() / (a.norm() + 1e-12))
        worst = max(worst, rel(y0, y1), rel(gx0, gx1), *[rel(a, b) for a, b in zip(gp0, gp1)])
    if not worst < tol:
        raise RuntimeError(f"bloklu dikkat başvurudan sapıyor: {worst:.2e}")
    return worst
