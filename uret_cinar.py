"""ÇINAR Metin Üretici — Belge-Dışı Ezber Kopyalama Sönümlemeli (Anti-Copy) Türkçe Üretim.

KÖK'ün uret.py'deki 'derlemden uzun 8-gram zinciri birebir kopyalama' sorununu çözer:
- Belge içinde (kullanıcının verdiği istemde veya kendi ürettiği yakın bağlamda) geçen tekrarlar serbesttir.
- Ancak derlemde çok yüksek dereceli (6..8-gram) tam eşleşme baskınsa ve belge içinde hiç geçmemişse,
  hakem kapısının üst-derece sayım uzmanlarına verdiği ağırlık yumuşakça sönümlenip ÇINAR sinir gövdesine devredilir.
"""
import argparse
import os
import sys
import numpy as np
import torch

CINAR_DIR = os.path.dirname(os.path.abspath(__file__))
KOK_DIR = os.environ.get("CINAR_KOK", os.path.join(CINAR_DIR, "extras"))
CIKTI_DIR = os.environ.get("CINAR_OUTPUT", os.path.join(CINAR_DIR, "checkpoints"))
EKIN_DIR = os.environ.get("CINAR_EKIN", os.path.join(KOK_DIR, "tok"))
sys.path[:0] = [CINAR_DIR, KOK_DIR, EKIN_DIR]

from hizli_bellek import yukle  # noqa: E402


@torch.no_grad()
def uret(model_ad, istem, adet=120, sicaklik=0.8, top_p=0.9, kopya_sonum=0.6, tekrar_cezasi=1.18, cihaz="cpu"):
    from ekintok import Tokenizer
    tok = Tokenizer(os.path.join(EKIN_DIR, "t4", "a8b.ekt"))
    A, sis, m = yukle(model_ad, cihaz=cihaz)
    dev = torch.device(A.cihaz)
    W = m.W()

    ids = [0] + list(tok.kodla(istem))
    for _ in range(adet):
        pencere = ids[-A.T:]
        L = len(pencere)
        X_in = torch.tensor([pencere], dtype=torch.long, device=dev)

        # Bağlam özellikleri ve nedensel sürpriz için sahte son hedef 1 ekle (yalnız son konumun bağlamı okunacak)
        g0 = max(0, len(ids) - A.gecmis - L)
        gecmis_ids = ids[g0:len(ids) - L]
        Xh = np.full((1, A.gecmis + L + 1), -1, np.int64)
        if gecmis_ids:
            Xh[0, A.gecmis - len(gecmis_ids):A.gecmis] = gecmis_ids
        Xh[0, A.gecmis:A.gecmis + L] = pencere
        Xh[0, A.gecmis + L] = 1
        X_np = np.where(Xh[:, A.gecmis:] < 0, 0, Xh[:, A.gecmis:])
        Xh[:, A.gecmis:] = X_np

        _, oz, ge, gt, gp, mc, tt, surpriz = [None if e is None else torch.from_numpy(e).to(dev)
                                              for e in sis.sayim_hesap(X_np, False, Xh)]
        oz_n = ((oz - m.on) * m.oo * 0.3) if m.sayim else None
        ad = m.aday_ve_surpriz_vektoru(X_in, W, gt, gp, mc, tt) if (m.sayim and m.nk > 0) else None
        z = m.govde_gecis(X_in, W, oz_n=oz_n, ad=ad, surpriz=surpriz)[:, -1, :]   # (1, d)

        # Sinir gövdesi tam dağılımı
        p_sinir = ((z.float() @ W.float().T) / max(1e-3, sicaklik)).softmax(dim=-1)[0].cpu().numpy()

        # KÖK top-4 aday katkısı (kopya sönümlemeli)
        if m.sayim and gt is not None:
            kapi_gir = [oz_n[:, -1, :], z]
            if A.surpriz and surpriz is not None:
                kapi_gir.append(surpriz[:, -1:])
            gl = m.kapi(torch.cat(kapi_gir, dim=-1))[0]               # (NUZ+1,)
            ge_son = torch.cat([ge[:, 0, -1], torch.ones(1, dtype=torch.bool, device=dev)])
            w_uz = gl.masked_fill(~ge_son, -1e9).softmax(dim=0).cpu().numpy()

            p_top = p_sinir * float(w_uz[-1])
            gt_np = gt[:, 0, -1, :].cpu().numpy()                     # (J, KA)
            gp_np = gp[:, 0, -1, :].cpu().numpy()                     # (J, KA)
            for j in range(min(A.gor, sis.K - 1)):
                uz_idx = j + 1                                        # (j+2)-gram ML uzmanı
                ag = float(w_uz[uz_idx])
                if j >= 4:                                            # 6..8-gram derlem kopya sönümlemesi
                    ag *= (1.0 - kopya_sonum)
                for a_i in range(gt_np.shape[1]):
                    if gp_np[j, a_i] > 0:
                        p_top[gt_np[j, a_i]] += ag * float(gp_np[j, a_i])
            p_top[0] = 0.0                                            # belge sonu üretme
            p_top = p_top / max(1e-12, p_top.sum())
        else:
            p_top = p_sinir
            p_top[0] = 0.0
            p_top = p_top / p_top.sum()

        # Top-p (çekirdek) örnekleme + sıklık tabanlı tekrar cezası (son 64 parça)
        if tekrar_cezasi > 1.0 and len(ids) > 1:
            say = {}
            for tid in ids[-64:]:
                if 0 < tid < len(p_top):
                    say[tid] = say.get(tid, 0) + 1
            for tid, c in say.items():
                p_top[tid] /= (tekrar_cezasi ** c)
            p_top = p_top / max(1e-12, p_top.sum())
        sirali = np.argsort(-p_top)
        kum = np.cumsum(p_top[sirali])
        kes = max(1, int(np.searchsorted(kum, top_p)) + 1)
        secilen_idx = sirali[:kes]
        olasilik = p_top[secilen_idx]
        olasilik = olasilik / olasilik.sum()
        yeni_id = int(np.random.choice(secilen_idx, p=olasilik))
        ids.append(yeni_id)

    return tok.coz_bayt(ids[1:]).decode("utf-8", "replace")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model_ad")
    ap.add_argument("--istem", default="Türkiye'de yapay zeka ve dil modelleri üzerine yapılan yeni araştırmalar")
    ap.add_argument("--adet", type=int, default=100)
    ap.add_argument("--tekrar_cezasi", type=float, default=1.18)
    ap.add_argument("--cihaz", default="cpu")
    args = ap.parse_args()
    print(uret(args.model_ad, args.istem, adet=args.adet, tekrar_cezasi=args.tekrar_cezasi, cihaz=args.cihaz), flush=True)
