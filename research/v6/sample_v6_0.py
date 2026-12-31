"""V6-0 nitel karşılaştırma: aynı Türkçe başlangıçlarla 161M ve V6-0 gövdelerinin devam metni (köprü yok, yalnız dil modeli).
Başlangıçlar ve örnekleme ayarları eğitim bitmeden SABİTLENDİ (seçme yok): her başlangıç için açgözlü + 2 sabit tohumlu
örnekleme (sıcaklık 0,8, top-k 40). Bu yalnız nitel bir vitrindir; nicel ölçüt G1-G5'tir.

  python research/v6/sample_v6_0.py --out results/v6/v6_0/samples.json
"""
import argparse
import json
import os
import sys

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [REPO, r"E:\code\turkce_llm\tok"]
from ekintok import Tokenizer  # noqa: E402
from research.v5.v5f_lm.cinar_v5_lm import CinarV5LM  # noqa: E402
from research.v5_2.v52_model import load_lm_cfg_and_weights  # noqa: E402

MODELS = {"161M": r"E:\cinar_cikti\v5\cinar_160m_v5.pt", "V6-0": r"E:\cinar_cikti\v6\v6_0\cinar_v6_S161_final.pt"}
PROMPTS = [
    "Türkiye'nin en uzun nehri",
    "Bugün hava çok güzel olduğu için",
    "Fotosentez, bitkilerin",
    "Osmanlı İmparatorluğu'nun kuruluşu",
    "Bir üçgenin iç açılarının toplamı",
    "Yapay zekâ, günümüzde",
    "Ankara'dan İstanbul'a giden tren",
    "def faktoriyel(n):\n    ",
    "Annem bana mutfakta yardım etmemi söyledi, çünkü",
    "Depremlere karşı alınabilecek önlemler",
]
N_NEW, TEMP, TOPK, SEEDS = 60, 0.8, 40, (0, 1)


@torch.no_grad()
def generate(M, ids, dev, seed=None):
    seq = list(ids)
    g = torch.Generator(device="cpu").manual_seed(seed) if seed is not None else None
    for _ in range(N_NEW):
        x = torch.tensor([seq[-1024:]], dtype=torch.long, device=dev)
        lg = M(x)[0, -1].float().cpu()
        if g is None:
            nxt = int(lg.argmax())
        else:
            v, i = lg.topk(TOPK)
            nxt = int(i[torch.multinomial(torch.softmax(v / TEMP, -1), 1, generator=g)])
        seq.append(nxt)
    return seq[len(ids):]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "results", "v6", "v6_0", "samples.json"))
    ap.add_argument("--device", default="xpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    tok = Tokenizer(r"E:\code\turkce_llm\tok\t4\a8b.ekt")
    out = {"ayar": {"n_new": N_NEW, "temp": TEMP, "top_k": TOPK, "seeds": SEEDS}, "metinler": {}}
    for name, path in MODELS.items():
        cfg, sd = load_lm_cfg_and_weights(path)
        M = CinarV5LM(**dict(cfg, T_max=1024))
        M.load_state_dict(sd, strict=True)
        M = M.to(dev).eval()
        for p in PROMPTS:
            ids = list(tok.kodla(p))
            row = out["metinler"].setdefault(p, {})
            row[name] = {"acgozlu": tok.coz(generate(M, ids, dev))}
            for s in SEEDS:
                row[name][f"ornek_t{s}"] = tok.coz(generate(M, ids, dev, seed=s))
            print(f"[{name}] {p!r} -> {row[name]['acgozlu'][:120]!r}", flush=True)
        del M
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    md = ["# V6-0 nitel karşılaştırma (başlangıçlar eğitimden önce sabitlendi; seçme yok)", "",
          f"Açgözlü + örnekleme (sıcaklık {TEMP}, top-k {TOPK}, tohum {SEEDS}), {N_NEW} token, köprü yok.", ""]
    for p, row in out["metinler"].items():
        md += [f"## «{p.strip()}»", ""]
        for name in MODELS:
            if name in row:
                md += [f"**{name}** (açgözlü): {p}{row[name]['acgozlu']}", "",
                       f"**{name}** (örnek, tohum 0): {p}{row[name]['ornek_t0']}", ""]
    open(a.out.replace(".json", ".md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print(">>>", a.out)


if __name__ == "__main__":
    main()
