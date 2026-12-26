r"""V5.2a+ teşhis: çekirdeğin öğrenilmiş karşılaştırıcı (W_cmp) ve kontrol yığını tablolarını argmax olarak döker. Arg: [core_v2.pt]"""
import sys, torch
sys.path[:0] = [r"C:\Users\efe\cinar-lm", r"E:\code\turkce_llm\tok"]
from research.v5_2.v52_model import BackEnd
from research.v5.v5a_execution.oracle import OP2ID
c = BackEnd("bridge").core
if len(sys.argv) > 1:
    c.load_state_dict(torch.load(sys.argv[1], weights_only=False)["state_dict"])
it = c.inv_t
torch.set_printoptions(precision=2, sci_mode=False)
for opn in ["IF_GT", "IF_EQ"]:
    o = OP2ID[opn]
    print("==", opn)
    W = c.W_cmp[o]  # (3,12)
    for a in (0, 1):
        for b in (0, 1):
            row = []
            for cs in range(3):
                col = W[:, a * 6 + b * 3 + cs]
                p = torch.softmax(it * col, 0)
                row.append(f"c{cs}->{int(p.argmax())}({p.max():.2f})")
            print(f"  a={a} b={b}: ", "  ".join(row))
    Wp = c.cf_stack.W_push[o]  # (4,12)
    Wa = c.cf_stack.W_act[o]
    for s in range(4):
        act = torch.softmax(it * Wa[:, s], 0)
        pushes = []
        for cs in range(3):
            p = torch.softmax(it * Wp[:, cs * 4 + s], 0)
            pushes.append(f"c{cs}->push s{int(p.argmax())}({p.max():.2f})")
        print(f"  top s{s}: act={int(act.argmax())}({act.max():.2f}) ", "  ".join(pushes))
for s in range(4):
    e = torch.sigmoid(it * c.cf_stack.exec_head(torch.nn.functional.one_hot(torch.tensor(s), 4).float()))
    print(f"exec(s{s}) = {float(e):.3f}")
for opn in ["ELSE", "ENDIF"]:
    o = OP2ID[opn]
    for s in range(4):
        act = torch.softmax(it * c.cf_stack.W_act[o][:, s], 0)
        up = torch.softmax(it * c.cf_stack.W_upd[o][:, s], 0)
        print(f"{opn} top s{s}: act={int(act.argmax())}({act.max():.2f}) upd->s{int(up.argmax())}({up.max():.2f})")
