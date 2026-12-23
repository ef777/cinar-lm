"""Evaluate a v2.7 checkpoint on CPU without presenting the answer token."""
import argparse
import json
import random
from pathlib import Path

import torch
from s3_model import CinarS3Model, s3_dizi


@torch.inference_mode()
def evaluate(path, count=120, split="v27_test_s3"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    cfg = checkpoint["ayar"]
    model = CinarS3Model(V=cfg["V"], omurga=cfg["omurga"], kapi_kipi=cfg["kapi_kipi"])
    model.load_state_dict(checkpoint["m"])
    model.eval()
    # Project only the last position to the full vocabulary to save CPU memory.
    model.cik.register_forward_pre_hook(lambda layer, inputs: (inputs[0][:, -1:, :],))
    scores = {}
    for n in (8, 16, 32, 64, 128, 256):
        rng = random.Random(f"{split}_{n}")
        rows = [s3_dizi(n, rng) for _ in range(count)]
        x = torch.tensor([row[:pos+1] for row, (pos, _) in rows])
        y = torch.tensor([label for _, (_, label) in rows])
        pred = torch.cat([model(batch)[:, -1].argmax(-1) for batch in x.split(8)])
        correct = int((pred == y).sum())
        scores[str(n)] = {"correct": correct, "accuracy_pct": round(100 * correct / count, 2)}
    return {"model": cfg["ad"], "seed": cfg["tohum"], "split": split, "n_per_length": count,
            "parameters": sum(p.numel() for p in model.parameters()), "s3": scores}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--split", default="v27_test_s3", help="Use another label for a fresh sample")
    parser.add_argument("--count", type=int, default=120)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    print(json.dumps(evaluate(args.checkpoint, args.count, args.split), indent=2))
