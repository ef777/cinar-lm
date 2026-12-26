r"""V5.2a+/V5.2b teşhis: çekirdeklerin oracle paketlerle yapısal (struct) aile bazında doğruluğu (yalnız doğrulama kümesi)."""
import sys, torch
from collections import defaultdict
sys.path[:0] = [r"C:\Users\efe\cinar-lm", r"E:\code\turkce_llm\tok"]
from research.v5_2 import v52_data as D
from research.v5_2.v52_model import BackEnd, R_MAX, NUM_BITS
from research.v5_2.train_core_v52 import direct_packets
for name, path, prod in [("v2_s0", r"E:\cinar_cikti\v5_2\core_v2_cf_s0.pt", 0), ("v2_s2r1", r"E:\cinar_cikti\v5_2\core_v2_cf_r1_s2.pt", 0),
                         ("v52b_prod_s0", r"E:\cinar_cikti\v5_2\core_v2_v52b_prod_s0.pt", 1)]:
    core = BackEnd("bridge").core.eval(); core.product_exec = bool(prod)
    core.load_state_dict(torch.load(path, weights_only=False)["state_dict"])
    acc = defaultdict(lambda: [0, 0])
    for fmt in D.FMTS:
        for s in D.eval_set("val", "struct", fmt, 128):
            ins = [i for i in s.instrs if i.op != 0]
            P, vc = direct_packets([ins]); tr, _ = core.run(P, vc)
            v = (tr[0, -1].view(R_MAX, NUM_BITS, 2).argmax(-1)[s.query_reg] * (2 ** torch.arange(NUM_BITS))).sum()
            acc[s.family][0] += int(int(v) == s.target); acc[s.family][1] += 1
    print(name, {k.replace("heldout_", ""): f"{100*a/b:.1f}" for k, (a, b) in sorted(acc.items())})
