r"""ÇINAR V5.2 etkileşimli demo: 161M Türkçe LM + öğrenilmiş sinirsel işlemci köprüsü.

Her soru için: (1) köprü KAPALI (yalnız LM) cevabı, (2) köprü AÇIK cevabı, (3) işlemcinin ham metinde bulduğu komutlar (token,
komut, hedef/kaynak yazmaç, sabit) ve cevap konumunda sorgulanan yazmacın değeri. Cevap her iki durumda da LM'nin kendi çıkış
başından açgözlü üretilir; çıkarımda Python yürütücü / ayrıştırıcı / oracle YOKTUR (komutlar modelin kendi kararlarıdır).

Kullanım (CPU yeter):
  python research/v5_2/demo/demo_cinar.py --model PN:p8b_bridge_s0
  python research/v5_2/demo/demo_cinar.py --model P:0 --soru "Değişkenler: a=2, b=5. İşlemler: takas(a, b). Son durumda a kaçtır?"
Program biçimi (V5.2a+): --digits 1 ile rakam bölmeli tokenlama (ör. "r1 = 5\nr2 = r1 + 3\nprint(r2)").

Doğrulanmış örnek (2026-12-26, CPU, P8b Ek 1 sembol tablolu köprü; eğitimde görülmemiş adlar p–s, 9 işlem — eğitim 2–5):
  python research/v5_2/demo/demo_cinar.py --model PN:p8b_bridge_st_s0 --soru "Değişkenler: p=3, q=7, r=1, s=9. İşlemler:
    takas(p, s); r = q; q = (q + 2) mod 10; s = r; takas(q, r); p = 4; s = (s - 1) mod 10; takas(p, q); r = p. Son durumda s kaçtır?"
  → LM tek başına '3' (yanlış), LM + işlemci '6' (doğru); 14 komutun hepsi doğru (SET×5, SWAP×3, COPY×3, ADDI, SET tmp + SUB).
"""
from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")), r"E:\code\turkce_llm\tok"]
from research.v4.v4_lm.train_small_lm import CEVAP_TOK, SON_TOK, SORU_TOK  # noqa: E402
from research.v5.v5a_execution.oracle import OP_NAMES  # noqa: E402
from research.v5.v5g_bridge.bridge import DigitTokenizer  # noqa: E402
from research.v5_2.p8_integrated.diag_false_activation import load_model  # noqa: E402
from research.v5_2.v52_model import NOP, PACKET_T, lm_features  # noqa: E402


@torch.no_grad()
def greedy(M, ids, dev, bridge_on: bool, max_new: int = 8):
    M.bridge_on = bridge_on
    seq = list(ids)
    out = []
    for _ in range(max_new):
        x = torch.tensor([seq], dtype=torch.long, device=dev)
        nxt = int(M(x)[0, -1].float().argmax())
        if nxt == SON_TOK:
            break
        out.append(nxt)
        seq.append(nxt)
    return out


@torch.no_grad()
def trace(M, ids, dev, tok):
    x = torch.tensor([ids], dtype=torch.long, device=dev)
    z, feats = lm_features(M, x)
    valid = torch.ones(x.shape, device=dev)
    a, lg = M.parser(feats, valid, ids=x) if hasattr(M.parser, "symtab") else M.parser(feats, valid)
    inj, aux = M.backend(a, lg, valid)
    P = {k: torch.softmax(PACKET_T * lg[k].float(), dim=-1)[0] for k in ("op", "dst", "src1", "src2", "q")}
    imm = lg["imm_L"][0].float().argmax(-1) if "imm_L" in lg else None
    rows = []
    for t in range(len(ids)):
        if float(P["op"][t, NOP]) < 0.5:
            op = int(P["op"][t].argmax())
            piece = tok.coz([ids[t]]) if ids[t] < 64000 else f"<{ids[t]}>"
            rows.append((t, piece, OP_NAMES[op], int(P["dst"][t].argmax()), int(P["src1"][t].argmax()),
                         int(P["src2"][t].argmax()), int(imm[t]) if imm is not None else -1))
    g = torch.sigmoid(aux["gate_logit"].float())[0, -1].item()
    val = None
    if "p_val" in aux:
        v = int(aux["p_val"][0, -1].argmax())
        val = (v, v - 64 if v >= 32 else v)
    return rows, int(P["q"][-1].argmax()), val, g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="P:0")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--digits", type=int, default=0, help="1: rakam bölmeli tokenlama (program biçimi)")
    ap.add_argument("--min_events", type=int, default=1, help="P8a kanıt kapısı (0: kapalı)")
    ap.add_argument("--soru", default="")
    a = ap.parse_args()
    dev = torch.device(a.device)
    tk = DigitTokenizer()
    M = load_model(a.model, dev).eval()
    M.backend.min_events = a.min_events
    print(f"Model: {a.model} | kanıt kapısı k={a.min_events} | tokenlama: {'rakam bölmeli' if a.digits else 'düz ekintok'}")
    qs = [a.soru] if a.soru else None
    while True:
        if qs is not None:
            if not qs:
                break
            q = qs.pop(0)
        else:
            try:
                q = input("\nSoru (boş = çık; satır sonu için \\n yazın): ").strip()
            except EOFError:
                break
            if not q:
                break
        q = q.replace("\\n", "\n")
        body = tk.encode(q)[0] if a.digits else [int(i) for i in tk.tok.kodla(q)]
        ids = [SORU_TOK] + body + [CEVAP_TOK]
        off = tk.tok.coz(greedy(M, ids, dev, False))
        on = tk.tok.coz(greedy(M, ids, dev, True))
        M.bridge_on = True
        rows, qreg, val, g = trace(M, ids, dev, tk.tok)
        print(f"  LM tek başına : {off!r}")
        print(f"  LM + işlemci  : {on!r}")
        print(f"  işlemci komutları ({len(rows)}):")
        for t, piece, op, d, s1, s2, im in rows:
            extra = f" sabit={im}" if op in ("SET", "ADDI") else ""
            print(f"    @{t:3d} {piece!r:10s} {op:6s} dst=r{d} src1=r{s1} src2=r{s2}{extra}")
        if val is not None:
            print(f"  cevap konumunda sorgulanan yazmaç r{qreg} = {val[1]} (Z_64: {val[0]}), kapı {g:.3f}")


if __name__ == "__main__":
    main()
