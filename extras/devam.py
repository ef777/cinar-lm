"""KÖK lookup backend used by the optional ÇINAR integration."""
import os
import numpy as np
P = np.uint64(0x9E3779B97F4A7C15)
M = np.uint64(0xD6E8FEB86659FD93)
UST48 = np.uint64(0xFFFFFFFFFFFF0000)
KA = 4                                                           # bağlam başına aday
ESIK = 3
NBK = 16                                                         # kova sayısı (G'nin üst 4 biti)
KSAG = np.uint64(60)


DV = os.path.join(os.path.dirname(__file__), "veri", "dv")

class Devam:
    """sorgu(X, bdb) -> tok (J,B,L,KA) int64, p (J,B,L,KA) float32 (BDB'li, geçersiz = 0), n (J,B,L) float32 (etkin toplam)"""

    def __init__(s, J=None, yol=DV):
        Jm, s.KA, s.ESIK = (int(v) for v in np.load(os.path.join(yol, "J.npy")))
        s.J = int(J or Jm)
        s.t = []
        for j in range(1, s.J + 1):
            a = np.memmap(os.path.join(yol, f"j{j}_a.u64"), np.uint64, "r")
            n = len(a)
            s.t.append((a, np.memmap(os.path.join(yol, f"j{j}_t.u16"), np.uint16, "r", shape=(n, s.KA)),
                        np.memmap(os.path.join(yol, f"j{j}_q.u16"), np.uint16, "r", shape=(n, s.KA)),
                        np.memmap(os.path.join(yol, f"j{j}_n.u32"), np.uint32, "r")))

    def sorgu(s, X, bdb):
        B, L1 = X.shape
        L = L1 - 1
        x1 = X.astype(np.uint64) + np.uint64(1)
        Y = X[:, 1:]
        TOK = np.zeros((s.J, B, L, s.KA), np.int64)
        PR = np.zeros((s.J, B, L, s.KA), np.float32)
        NN = np.zeros((s.J, B, L), np.float32)
        H = np.zeros((B, L1), np.uint64)
        for j in range(1, s.J + 1):
            Hn = np.empty_like(H)
            Hn[:, 0] = x1[:, 0]
            with np.errstate(over="ignore"):
                Hn[:, 1:] = H[:, :-1] * P + x1[:, 1:]
            H = Hn
            with np.errstate(over="ignore"):
                q = ((H[:, :-1] * M) & UST48).ravel()           # hedef t+1 için bağlam H_j[t]
            a, T_, Q_, N_ = s.t[j - 1]
            o = np.argsort(q)
            i = np.minimum(np.searchsorted(a, q[o]), len(a) - 1)
            var = np.zeros(len(q), bool)
            var[o] = a[i] == q[o]
            idx = np.zeros(len(q), np.int64)
            idx[o] = i
            idx = np.where(var, idx, 0)
            tok = np.asarray(T_[idx]).astype(np.int64).reshape(B, L, s.KA)
            tot = np.asarray(N_[idx]).astype(np.float64).reshape(B, L)
            say = np.round(np.asarray(Q_[idx]).astype(np.float64).reshape(B, L, s.KA) / 65535 * tot[..., None])
            if bdb:                                              # eğitim konumu: kendi katkısını çıkar
                es = (tok == Y[..., None]) & (say > 0)
                say = say - es
                tot = tot - 1
            gec = var.reshape(B, L) & (tot >= s.ESIK) & (np.arange(L) >= j - 1)[None]
            p = np.where(gec[..., None], say / np.maximum(tot, 1)[..., None], 0.0)
            TOK[j - 1], PR[j - 1], NN[j - 1] = tok, p, np.where(gec, tot, 0)
        return TOK, PR, NN
