"""A small CPU demonstration. No corpus, checkpoints or downloads required."""
import argparse
import itertools
import random

import torch
import torch.nn.functional as F

from sinav_v24_kesin import CinarV24Model, s3_dizi


def main(steps):
    torch.set_num_threads(min(3, torch.get_num_threads()))
    torch.manual_seed(7)
    rng = random.Random(7)
    model = CinarV24Model(V=16, d=64, n=2, hg=4, kapi_bias=-1.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    # Compress the 16 reserved symbols into a tiny standalone vocabulary.
    for step in range(steps):
        n = rng.randint(1, 8)
        rows = [s3_dizi(n, rng) for _ in range(16)]
        x = torch.tensor([r[:pos+1] for r, (pos, _) in rows]) - 64000
        y = torch.tensor([label for _, (_, label) in rows]) - 64000
        logits = model(x, adim_tohum=step)[:, -1]
        loss = F.cross_entropy(logits, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        if step in (0, steps - 1):
            print(f"Step {step+1}   loss {loss.item():.4f}")
    model.eval()
    ops = list(itertools.permutations("ABC"))
    seq, (pos, label) = s3_dizi(8, rng)
    x = torch.tensor([seq[:pos+1]]) - 64000
    with torch.no_grad():
        pred = model(x)[0, -1, 10:16].argmax().item()
    print("Moves    ", " ".join("".join(ops[v-64004]) for v in seq[1:pos]))
    print("Expected ", "".join(ops[label-64010]))
    print("Predicted", "".join(ops[pred]))
    print("Tiny training demo only. Six-way decoding differs from the published full-vocabulary test.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=12)
    main(p.parse_args().steps)
