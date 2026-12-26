r"""P3c-a C1: REM kalan otomatı (öğrenilen, rastgele başlatma). Ön kayıt research/v5_2/p3c/DESIGN.md §3-4."""
import argparse, json, os, random, sys, time
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from research.v5_2.p3c import isa8 as I
from research.v5_2.p3c.core8 import RemAutomaton, bits_table, kron_decode, B8

RES = os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "v5_2", "p3c")
OUT = r"E:\cinar_cikti\v5_2\p3c"


def pairs():
    P = [(x, m) for x in range(-128, 128) for m in range(2, 9)]
    rng = random.Random(9_000_001)
    rng.shuffle(P)
    k = int(0.6 * len(P))
    return P[:k], P[k:]


def prefix_targets(P):
    """Önek değeri P_k (MSB'den k. bite kadar; MSB ağırlığı negatif) mod m, MSB adımından LSB adımına."""
    out = []
    for x, m in P:
        u = x % 256
        b = [(u >> k) & 1 for k in range(B8)]
        v = -b[B8 - 1]
        row = [v % m]
        for k in range(B8 - 2, -1, -1):
            v = 2 * v + b[k]
            row.append(v % m)
        assert v == x
        out.append(row)
    return torch.tensor(out)


def tensors(P):
    xb = bits_table(256, B8)[torch.tensor([x % 256 for x, _ in P])]
    mb = bits_table(256, B8)[torch.tensor([m for _, m in P])]
    y = torch.tensor([x % m for x, m in P])
    return xb, kron_decode(mb, 4), y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=3e-2)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--tag", default="")
    ap.add_argument("--sup", default="final", choices=("final", "prefix"), help="v3: önek-kalanı ara gözetimi (yalnız eğitim)")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    tr, ho = pairs()
    Xt, Mt, Yt = tensors(tr)
    Pt = prefix_targets(tr)
    Xa, Ma, Ya = tensors(tr + ho)
    nh = len(ho)
    rem = RemAutomaton(a.seed)
    opt = torch.optim.Adam(rem.parameters(), lr=a.lr)
    t0 = time.time()
    hist = []
    for st in range(1, a.steps + 1):
        it = 1.0 + 11.0 * min(1.0, st / (0.6 * a.steps))           # sıcaklık tavlaması 1 -> 12
        idx = torch.randint(0, len(Yt), (a.batch,)) if a.batch > 0 else torch.arange(len(Yt))
        if a.sup == "prefix":
            rs = rem(Xt[idx], Mt[idx], it, all_steps=True)
            loss = F.nll_loss(rs.clamp_min(1e-9).log().reshape(-1, rs.shape[-1]), Pt[idx].reshape(-1))
        else:
            rho = rem(Xt[idx], Mt[idx], it)
            loss = F.nll_loss(rho.clamp_min(1e-9).log(), Yt[idx])
        opt.zero_grad(); loss.backward(); opt.step()
        for g_ in opt.param_groups:
            g_["lr"] = a.lr * (0.1 + 0.9 * 0.5 * (1 + __import__("math").cos(3.14159 * st / a.steps)))
        if st % 500 == 0 or st == a.steps:
            with torch.no_grad():
                pa = rem(Xa, Ma).argmax(-1)
            acc_all = (pa == Ya).float().mean().item() * 100
            acc_ho = (pa[-nh:] == Ya[-nh:]).float().mean().item() * 100
            hist.append({"step": st, "loss": float(loss), "acc_all": acc_all, "acc_heldout": acc_ho})
            print(f"st={st} it={it:.1f} loss={loss.item():.4f} all={acc_all:.2f} heldout={acc_ho:.2f}", flush=True)
    with torch.no_grad():
        pa = rem(Xa, Ma).argmax(-1)
    per_m = {m: round(100 * sum(int(p == y) for p, y, (x, mm) in zip(pa.tolist(), Ya.tolist(), tr + ho) if mm == m) / 256, 2) for m in range(2, 9)}
    out = {"seed": a.seed, "steps": a.steps, "params": sum(p.numel() for p in rem.parameters()), "elapsed_s": round(time.time() - t0, 1),
           "acc_all": hist[-1]["acc_all"], "acc_heldout": hist[-1]["acc_heldout"], "per_m": per_m, "n_train": len(tr), "n_heldout": nh,
           "history": hist}
    os.makedirs(RES, exist_ok=True); os.makedirs(OUT, exist_ok=True)
    torch.save({"state_dict": rem.state_dict(), "args": vars(a)}, os.path.join(OUT, f"rem{a.tag}_s{a.seed}.pt"))
    json.dump(out, open(os.path.join(RES, f"rem{a.tag}_s{a.seed}.json"), "w", encoding="utf-8"), indent=1)
    print("FINAL", json.dumps({k: out[k] for k in ("acc_all", "acc_heldout", "per_m", "params")}))


if __name__ == "__main__":
    main()
