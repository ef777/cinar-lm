"""ÇINAR — Nitelik 1a & 1b: EKİN F3 Morfo-İskelet Önbelleği ve Nedensel Sürpriz Hesabı.

1) EKİN N8b_F3.npz tablosundan her parça v in [0..V-1] için:
   - Önce 'düz:...' (normalize/deasciified kök: 'İstanbul' ve 'istanbulda' aynı sınıfta!),
   - Yoksa 'kök:...' (morfolojik kök),
   - İkisi de yoksa parçanın kendi tekil sınıfı atanır.
   Böylece [0..V-1] sözlüğü ayrık (disjoint) kök sınıflarına bölünür.

2) Her kök sınıfı r içinde derlem tekli sayımlarından (ngb/k1) tam normalleşmiş sınıf-içi öncül
   q(v | r) hesaplanır: her r için sum_{v in R(r)} q(v | r) == 1.0 (tam olasılık dağılımı!).

3) MorfoOnbellek: belge içinde önceki konumlarda (t < p, aynı belge) kök bağlamı eşleşen
   konumların devam köklerini sayar ve q(hedef | stem(hedef)) ile çarparak TAM GEÇERLİ
   (sum_{y=0}^{V-1} p(y) == 1.0) ve %100 NEDENSEL (geçerlilik yalnız bağlamdan) uzman olasılıkları üretir.
"""
import os
import numpy as np

KOK_VERI = os.path.join(os.environ.get("CINAR_KOK", os.path.join(os.path.dirname(os.path.abspath(__file__)), "extras")), "veri")


class MorfoHarita:
    """EKİN F3 tablosundan ayrık kök sınıfları ve sınıf-içi tam normalleşmiş q(v | stem(v)) dağılımı."""

    def __init__(self, veri_dir=KOK_VERI):
        f3 = np.load(os.path.join(veri_dir, "N8b_F3.npz"), allow_pickle=False)
        tab = f3["tablo"]                                        # (V, 30) int32, 1-tabanlı özellik indeksleri
        ad = [str(s) for s in f3["ad"]]
        V = tab.shape[0]
        self.V = V

        # Özellik türü haritası (1-tabanlı)
        tur = np.zeros(len(ad) + 1, np.int8)                     # 2: düz (öncelikli), 1: kök
        for idx, isim in enumerate(ad, start=1):
            if isim.startswith("düz:"):
                tur[idx] = 2
            elif isim.startswith("kök:"):
                tur[idx] = 1

        # Her parça için tek bir kök sınıfı seç (belge ayırıcı 0 kendi tekil sınıfında kalır)
        ham_sinif = np.full(V, -1, np.int64)
        ham_sinif[0] = -10                                       # ayırıcı 0 hiçbir kelimeyle birleşmez
        for v in range(1, V):
            satir = tab[v]
            t_satir = tur[satir]
            if np.any(t_satir == 2):
                ham_sinif[v] = int(satir[np.argmax(t_satir == 2)])
            elif np.any(t_satir == 1):
                ham_sinif[v] = 100_000 + int(satir[np.argmax(t_satir == 1)])
            else:
                ham_sinif[v] = 200_000 + v

        # Sınıfları 0..S-1 aralığına sıkıştır
        _, stem_id = np.unique(ham_sinif, return_inverse=True)
        self.stem_id = stem_id.astype(np.int32)                  # (V,)
        self.S = int(self.stem_id.max()) + 1

        # Sınıf-içi öncül q(v | stem(v)): ngb 1-gram sayımlarından (+1 Laplace yumuşatmalı)
        c1 = np.ones(V, np.float64)
        k1_a = os.path.join(veri_dir, "ngb", "k1_a.u64")
        k1_s = os.path.join(veri_dir, "ngb", "k1_s.u32")
        if os.path.exists(k1_a) and os.path.exists(k1_s):
            a = np.fromfile(k1_a, dtype=np.uint64).astype(np.int64) - 1
            s = np.fromfile(k1_s, dtype=np.uint32).astype(np.float64)
            gecerli = (a >= 0) & (a < V)
            c1[a[gecerli]] += s[gecerli]

        sinif_top = np.bincount(self.stem_id, weights=c1, minlength=self.S)
        self.q_ici = (c1 / sinif_top[self.stem_id]).astype(np.float64)       # sum_{v in R(r)} q_ici[v] == 1.0
        self.log_q_ici = np.log(np.maximum(self.q_ici, 1e-30)).astype(np.float32)

        # Sınıf büyüklüğü (kaç farklı çekim aynı kökü paylaşıyor)
        self.sinif_boy = np.bincount(self.stem_id, minlength=self.S).astype(np.int32)

    def tok_to_stem(self, X):
        """X (...,) int64 (-1 dolgulu olabilir) -> stem (...,) int32 (-1 dolgular -1 kalır)."""
        out = np.full(X.shape, -1, np.int32)
        m = X >= 0
        out[m] = self.stem_id[X[m]]
        return out


def morfo_onbellek(Xh, L, harita: MorfoHarita, derece=3):
    """Belge içi morfolojik kök-transfer önbelleği (derece c = 0 .. derece-1).
    Xh: (B, G + L + 1) int64 = [geçmiş G | pencere L + 1]; hedefler son L konum.
    Döndürür:
      lp_morfo: (derece, B, L) float32 — log p_morfo(Y | X_{<p}), geçersiz yerlerde -inf
      oz_morfo: (2 * derece, B, L) float32 — [log1p(say_c), say_c > 0] (YALNIZ BAĞLAMDAN)
      ge_morfo: (derece, B, L) bool — say_c > 0 (YALNIZ BAĞLAMDAN, hedefe bakmaz!)
    """
    B = Xh.shape[0]
    pad = np.full((B, derece), -1, Xh.dtype)
    S = np.concatenate([pad, Xh], axis=1)                        # (B, N1)
    St = harita.tok_to_stem(S)                                   # (B, N1) int32, -1 dolgulu
    N1 = S.shape[1]
    G = N1 - L - 1

    P_tok = S[:, G + 1:]                                         # (B, L) hedef parçalar (>= 0)
    P_stem = St[:, G + 1:]                                       # (B, L) hedef kökleri
    Tt_tok = S[:, 1:]                                            # (B, N1-1) aday devam parçaları
    Tt_stem = St[:, 1:]                                          # (B, N1-1) aday devam kökleri

    alt = np.arange(N1 - 1)[None, :] < (G + np.arange(L))[:, None]   # (L, N1-1): t < p (nedensel)
    dk = np.cumsum(S == 0, axis=1)                                   # belge kimliği
    # DİKKAT: bağlam belge kimliği dk[:, G:-1] (şu anki girdi konumu), hedef S[:, G+1:]'e ASLA bakmaz (y=0 olsa bile)!
    Mc = alt[None] & (dk[:, G:-1, None] == dk[:, None, :-1]) & (S[:, None, :-1] >= 0) & (Tt_tok >= 0)[:, None, :]

    # Aday konumun devam kökü == hedefin kökü
    E_stem = P_stem[:, :, None] == Tt_stem[:, None, :]           # (B, L, N1-1)
    q_hedef = harita.q_ici[P_tok]                                # (B, L) float64

    lps, ozl, ges = [], [], []
    for c in range(derece):
        if c > 0:
            Ad = np.full((B, N1 - 1), -1, np.int32)
            Ad[:, c - 1:] = St[:, :N1 - c]
            Hd = St[:, G + 1 - c:G + 1 - c + L]
            Mc = Mc & (Hd[:, :, None] == Ad[:, None, :]) & (Hd >= 0)[:, :, None] & (Ad >= 0)[:, None, :]
        say = Mc.sum(-1).astype(np.float64)                      # (B, L) yalnız bağlamdan
        isa = (Mc & E_stem).sum(-1).astype(np.float64)           # (B, L) kök eşleşme sayısı
        with np.errstate(divide="ignore", invalid="ignore"):
            p_stem = np.where(say > 0, (isa / np.maximum(say, 1.0)) * q_hedef, 0.0)
            lp = np.log(p_stem).astype(np.float32)
        lps.append(lp)
        ozl.append(np.log1p(say).astype(np.float32))
        ozl.append((say > 0).astype(np.float32))
        ges.append(say > 0)

    return np.stack(lps, 0), np.stack(ozl, 0), np.stack(ges, 0)
