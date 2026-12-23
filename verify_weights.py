"""Check release digests against the repository manifest and optional local files."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "results" / "weights_sha256.txt"
ENDPOINT = "https://api.github.com/repos/ef777/cinar-lm/releases/tags/v2.7-final"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check(assets, directory=None):
    records = {}
    for line in MANIFEST.read_text(encoding="utf-8-sig").splitlines():
        name, mib, digest = line.split("|")
        if name in records or Path(name).name != name or not name.endswith(".pt"):
            raise ValueError(name)
        records[name] = (float(mib), digest)
    errors = 0
    for name, (mib, digest) in records.items():
        a = assets.get(name)
        if not a or a["state"] != "uploaded":
            reason = "missing or incomplete"
        elif a.get("digest") != "sha256:" + digest or round(a["size"] / 2**20, 1) != mib:
            reason = "remote digest or size mismatch"
        elif directory and not (directory / name).is_file():
            reason = "local file missing"
        elif directory and ((directory / name).stat().st_size != a["size"] or sha256(directory / name) != digest):
            reason = "local bytes mismatch"
        else:
            reason = "OK"
        print(reason, name)
        errors += reason != "OK"
    print(f"{len(records) - errors}/{len(records)} checkpoints verified")
    for path in [MANIFEST, *sorted((ROOT / "docs").glob("CINAR_*.pdf"))]:
        a = assets.get(path.name, {})
        ok = (a.get("state") == "uploaded" and a.get("digest") == "sha256:" + sha256(path)
              and a.get("size") == path.stat().st_size)
        print("OK" if ok else "missing or different", path.name)
        errors += not ok
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, help="Also verify all local .pt files")
    args = parser.parse_args()
    request = Request(ENDPOINT, headers={"Accept": "application/vnd.github+json", "User-Agent": "cinar-lm"})
    with urlopen(request, timeout=45) as r:
        assets = json.load(r)["assets"]
    raise SystemExit(int(check({a["name"]: a for a in assets}, args.directory) > 0))
