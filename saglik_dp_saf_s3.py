"""DeltaProduct sağlık testi: Türkçe metin OLMADAN saf S3 (yalnız son cevap, ara etiket yok).
Aynı CinarS3Model(omurga='melez_dp') kodu; beta_c = 2*sigmoid(.) in (0,2) (katmanlar.py:216).
Token kimlikleri -63000 kaydırılır (V=1064) -> CPU'da hızlı, matematik birebir aynı.
Karşılaştırma için aynı protokolde ÇINAR (ikili kapı, ProtoCE yok) da çalıştırılabilir.
"""
import argparse, json, os, random, sys, time
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s3_model import CinarS3Model, s3_yigini, s3_dizi

KAY = 63000

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--omurga", default="melez_dp")
    ap.add_argument("--adim", type=int, default=800)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--yogun", type=int, default=0, help="1: her hamlede ara durum etiketi (Tur 1 protokolü)")
    a = ap.parse_args()

    torch.set_num_threads(6)
    torch.manual_seed(a.tohum)
    rng = random.Random(a.tohum)
    m = CinarS3Model(V=1064, d=a.d, n=4, h=4, T_max=256, hg=8, omurga=a.omurga, kapi_kipi="yok")
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, betas=(0.9, 0.98))

    # beta aralığı denetimi (gerçek ileri geçişten):
    b0 = m.b[0]
    if hasattr(b0, "beta_c"):
        with torch.no_grad():
            y = torch.randn(4, 32, a.d) * 3
            bc = 2.0 * torch.sigmoid(b0.beta_c(y))
        print(f"beta_c aralığı (rastgele girdi): [{bc.min():.3f}, {bc.max():.3f}] -> (0,2) olmalı", flush=True)


    @torch.no_grad()
    def olc(u, adet=60):
        m.eval()
        r = random.Random(f"saglik_{u}")
        ok = 0
        for _ in range(adet):
            x, (k, hid) = s3_dizi(u, r)
            if a.yogun:
                x = x[:k]              # [BAS, e1..en] ; '=' yok, son hamle konumunda oku
                k = k - 1
                xt = torch.tensor([[t - KAY for t in x]])
                ok += int(int(m(xt)[0, k].argmax(-1)) == hid - KAY)
                continue
            xt = torch.tensor([[t - KAY for t in x[:-1]]])
            ok += int(int(m(xt)[0, k].argmax(-1)) == hid - KAY)
        m.train()
        return round(100.0 * ok / adet, 1)


    t0 = time.time()
    sonuc = {}
    for i in range(a.adim):
        lr = 2e-3 * min(1.0, (i + 1) / 50)
        for g in opt.param_groups:
            g["lr"] = lr
        if a.yogun:
            # Ara etiketli: girdi [BAS, e1..en], hedef her ei konumunda o ana kadarki durum tokeni
            from s3_model import S3_CARP, BAS, S3_GIR_OFSET, S3_CIK_OFSET
            n = rng.randint(4, 16)
            xs, ys = [], []
            for _ in range(16):
                e = [rng.randrange(6) for _ in range(n)]
                s, yy = 0, []
                for el in e:
                    s = S3_CARP[s][el]
                    yy.append(S3_CIK_OFSET + s - KAY)
                xs.append([BAS - KAY] + [S3_GIR_OFSET + el - KAY for el in e])
                ys.append(yy)
            xt = torch.tensor(xs)
            yt = torch.tensor(ys)
            loss = F.cross_entropy(m(xt, adim_tohum=i)[:, 1:].flatten(0, 1), yt.flatten())
        else:
            X = s3_yigini(8, rng, T=128, uz=8) - KAY
            X = X.clamp_min(0)
            loss = F.cross_entropy(m(X[:, :-1], adim_tohum=i).flatten(0, 1), X[:, 1:].flatten())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if (i + 1) % 200 == 0:
            acc = {u: olc(u) for u in (4, 8, 16, 32, 64)}
            sonuc[i + 1] = acc
            print(f"[{a.omurga} saf-S3 adım {i+1}] loss={loss.item():.4f} | S3={acc} | {time.time()-t0:.0f}s", flush=True)

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kos", f"saglik_saf_s3_{a.omurga}{'_yogun' if a.yogun else ''}_t{a.tohum}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"omurga": a.omurga, "d": a.d, "adim": a.adim, "sonuc": sonuc}, f, ensure_ascii=False, indent=2)
    print("KAYIT:", out)


if __name__ == "__main__":
    main()
