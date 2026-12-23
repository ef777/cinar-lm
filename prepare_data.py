"""Create an alternative byte-level corpus for the v2.7 runner."""
import argparse
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path, help="UTF-8 training text")
    parser.add_argument("validation", type=Path, help="Separate UTF-8 evaluation text")
    parser.add_argument("--out", type=Path, default=Path("data/dusun_veri.npz"))
    args = parser.parse_args()
    streams = []
    for path, minimum in ((args.train, 258), (args.validation, 40961)):
        raw = path.read_bytes()
        raw.decode("utf-8")
        if len(raw) < minimum:
            parser.error(f"{path} needs at least {minimum} UTF-8 bytes")
        streams.append(np.frombuffer(raw, dtype=np.uint8))
    if args.train.samefile(args.validation) or np.array_equal(*streams):
        parser.error("Use distinct training and evaluation files")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as f:
        np.savez(f, egitim=streams[0], web=streams[1], bayt=np.ones(64000, dtype=np.uint8))
    print(f"Created {args.out}. The byte tokenizer differs from the historical experiment.")


if __name__ == "__main__":
    main()
