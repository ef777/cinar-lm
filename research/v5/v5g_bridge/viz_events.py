r"""V5-G token düzeyinde olay görselleştirme: [etiket|tahmin] (eşitse [op]). Python struct aileleri için.
Kullanım: python research/v5/v5g_bridge/viz_events.py <ckpt.pt> [--families heldout_running_max,...]
"""
import argparse, os, sys, random, torch
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from research.v5.v5g_bridge.bridge import *
from research.v5.v5a_execution.oracle import sample_heldout_structural_program
dev = torch.device("xpu"); tk = DigitTokenizer()
ap = argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--families", default="heldout_countdown_swap,heldout_nested_clamp"); a = ap.parse_args()
ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
m = BridgeModel().to(dev); m.load_state_dict(ck["model"]); m.eval(); m.fe_t = 6.0
rng = random.Random(a.seed)
want = set(a.families.split(","))
seen = set()
while seen != want:
    s = sample_heldout_structural_program(rng, n_regs=4, length=24, val_lo=0, val_hi=15, include_mul_mod=False)
    if s.family in seen or s.family not in want: continue
    seen.add(s.family)
    r = render_sample(s, "python", tk)
    b = to_dev(pack([r]), dev)
    with torch.no_grad(): out = m(b)
    pop = out["parse"]["op"].argmax(-1)[0].cpu()
    lab = b["op"][0].cpu()
    pred_rows = set(out["ev_rows"][0])
    print("=====", s.family)
    line = ""
    for t in range(b["ids"].shape[1]):
        tok = tk.decode([int(b["ids"][0, t])]) if int(b["ids"][0,t]) < 64000 else "<S>"
        L = OP_NAMES[int(lab[t])] if int(lab[t]) >= 0 and int(lab[t]) != NOP else ""
        P = OP_NAMES[int(pop[t])] if t in pred_rows else ""
        mark = ""
        if L or P:
            mark = f"[{L or '-'}|{P or '-'}]" if L != P else f"[{L}]"
        line += tok.replace("\n", "⏎") + mark
        if "\n" in tok: print("  " + line); line = ""
    print("  " + line)
