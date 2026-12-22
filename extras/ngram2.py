"""KÖK lookup backend used by the optional ÇINAR integration."""
import os
import numpy as np
P = np.uint64(0x9E3779B97F4A7C15)
M = np.uint64(0xD6E8FEB86659FD93)                               # tek sayı: karıştırma birebir
NB = 6                                                           # 2^6 = 64 kova
SAG = np.uint64(64 - NB)
UST = np.uint64(((1 << NB) - 1) << (64 - NB))
ALT = np.uint64((1 << (64 - NB)) - 1)
BUDA = 3


def anahtar(Hc, Hk):
    with np.errstate(over="ignore"):
        G = Hc * M
    return (G & UST) | (Hk & ALT), G


NGB = os.path.join(os.path.dirname(__file__), "veri", "ngb")

class Hafiza:
    """ngram.Hafiza ile aynı arayüz; tablolar memmap (süreçler arası paylaşılan sayfa önbelleği)."""

    def __init__(s, K=None, yol=NGB):
        s.N, Kmax = np.load(os.path.join(yol, "N.npy"))
        s.K = int(K or Kmax)

        def oku(ad, k):
            a = np.memmap(os.path.join(yol, f"{ad}{k}_a.u64"), np.uint64, "r")
            v = np.memmap(os.path.join(yol, f"{ad}{k}_s.u32"), np.uint32, "r")
            return a, v
        s.k = [None] + [oku("k", n) for n in range(1, s.K + 1)]
        s.b = [None, None] + [oku("b", n) for n in range(2, s.K + 1)]
        s.V = len(s.k[1][0])

    @staticmethod
    def _bul(tablo, q, bos=0):
        a, v = tablo
        if len(a) == 0:
            return np.full(q.shape, bos, np.int64)
        o = np.argsort(q)                                            # sıralı sorgu: memmap'te yerellik
        i = np.searchsorted(a, q[o])
        i = np.minimum(i, len(a) - 1)
        r = np.empty(len(q), np.int64)
        r[o] = np.where(a[i] == q[o], v[i].astype(np.int64), bos)
        return r

    def sorgu(s, X, bdb):
        B, L1 = X.shape
        L = L1 - 1
        x1 = X.astype(np.uint64) + np.uint64(1)
        chw = np.zeros((s.K, B, L), np.int64)
        ch = np.zeros((s.K, B, L), np.int64)
        ay = np.zeros((s.K, B, L), np.int64)
        pos = np.arange(L)
        Hs = [np.zeros((B, L1), np.uint64)]                          # Hs[k] = H_k, tüm konumlar
        for k in range(1, s.K + 1):
            Hk = np.empty((B, L1), np.uint64)
            Hk[:, 0] = x1[:, 0]
            with np.errstate(over="ignore"):
                Hk[:, 1:] = Hs[k - 1][:, :-1] * P + x1[:, 1:]
            Hs.append(Hk)
            ok = (pos + 1 - (k - 1)) >= 0
            Hc = Hs[k - 1][:, :-1]                                   # hedef j=1..L için bağlam H_{k-1}[j-1]
            an, G = anahtar(Hc, Hk[:, 1:])
            c = s._bul(s.k[k], an.ravel()).reshape(B, L)
            if k == 1:
                h = np.full((B, L), s.N, np.int64)
                a = np.full((B, L), s.V, np.int64)
            else:
                Hcc = np.zeros((B, L), np.uint64)                    # bağlamın kendi bağlamı H_{k-2}[j-2]
                Hcc[:, 1:] = Hs[k - 2][:, :-2]
                anh, _ = anahtar(Hcc, Hc)
                h = s._bul(s.k[k - 1], anh.ravel()).reshape(B, L)
                a = s._bul(s.b[k], G.ravel(), -1).reshape(B, L)
                if k - 1 >= BUDA:
                    h = np.where(h == 0, 1 if bdb else 0, h)
                a = np.where(a == -1, np.minimum(h, 1), a)
            if k >= BUDA:
                c = np.where(c == 0, 1 if bdb else 0, c)
            if bdb:
                a = a - (c == 1)
                c, h = c - 1, h - 1
            c, h, a = np.maximum(c, 0), np.maximum(h, 0), np.maximum(a, 0)
            c[:, ~ok], h[:, ~ok], a[:, ~ok] = 0, 0, 0
            chw[k - 1], ch[k - 1], ay[k - 1] = c, h, a
        return chw, ch, ay
