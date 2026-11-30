"""Rebuild the three pinned capacity experiment sources from Git and preserved patches.

No GPU or network is needed. The destination must not exist; datasets, weights and
the Python environment are separate inputs described in the experiment README.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

BASE = "c7a1947ec1505d41db4ead4bdea0eaaf5e03757a"
EXPECTED = {
    "after-mixed": "0a16d4332a36422288a75c4237be2c240c359041db6a5e0375df1cfedbc19662",
    "after-dirb": "9d04fd40995c665207d5dbcd430bf3616a34446114e31c87a8967f1757666354",
    "after-cadence": "44fa8d791680439696b67308ddc25ee5e5c5a7b6fc0741d58a62ffa564c1a8df",
}


def engine_hash(root):
    digest = hashlib.sha256()
    for path in sorted((root / "engine").rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            digest.update(str(path.relative_to(root)).encode() + b"\0")
            digest.update(path.read_bytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    repo = subprocess.check_output(["git", "-C", str(here), "rev-parse", "--show-toplevel"], text=True).strip()
    out = args.destination.resolve()
    out.mkdir(parents=True, exist_ok=False)
    stages = [
        ("after-mixed", [here.parent / "mixed/baseline.patch", here.parent / "mixed/mixed-chunk.patch"]),
        ("after-dirb", [here.parent / "mixed/decode-host-staging.patch"]),
        ("after-cadence", [here / "cadence-fix.patch"]),
    ]
    archive = subprocess.check_output(["git", "-C", repo, "archive", BASE])
    patches = {}
    previous = None
    actual = {}
    for name, paths in stages:
        target = out / name
        if previous is None:
            target.mkdir()
            with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as source:
                source.extractall(target, filter="data")
        else:
            shutil.copytree(previous, target)
        for patch in paths:
            subprocess.run(["git", "-C", str(target), "apply", str(patch)], check=True)
            patches[str(patch.relative_to(here.parent))] = hashlib.sha256(patch.read_bytes()).hexdigest()
        actual[name] = engine_hash(target)
        if actual[name] != EXPECTED[name]:
            raise ValueError(f"{name}: {actual[name]} differs from measured source {EXPECTED[name]}")
        previous = target
    manifest = dict(base_commit=BASE, source_hashes=actual, patch_hashes=patches)
    (out / "sources-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
