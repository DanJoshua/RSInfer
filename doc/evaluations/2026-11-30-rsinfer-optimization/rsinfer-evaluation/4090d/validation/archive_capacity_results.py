"""Archive completed capacity evidence and legacy process logs with per-file SHA-256.

Run after all drivers have completed. Snapshot source copies, model weights,
virtual environments and compile caches are omitted; sources rebuild from Git.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile

GROUPS = (
    "capacity-scout-20261130", "cadence-scout-20261130", "cadence-scout2-20261130",
    "cadence-confirmation-20261130", "cadence-resources160-20261130",
    "staging-fixedplan-20261130",
)
DRIVERS = ("cadence-confirmation-20261130", "cadence-resources160-20261130", "staging-fixedplan-20261130")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--allow-failed", action="store_true", help="preserve terminal failed drivers for diagnosis")
    args = parser.parse_args()
    root, archive = args.root.resolve(), args.archive.resolve()
    if archive.exists():
        raise FileExistsError(archive)
    exits = {}
    for name in DRIVERS:
        marker = root / "validation" / name / "exit-code.txt"
        if not marker.exists():
            raise ValueError(f"driver has not reached a terminal marker: {marker}")
        exits[name] = int(marker.read_text().strip())
        if exits[name] != 0 and not args.allow_failed:
            raise ValueError(f"driver has not completed successfully: {marker}")
    files = set()
    for name in GROUPS:
        base = root / "validation" / name
        if not base.is_dir():
            raise FileNotFoundError(base)
        files.update(p for p in base.rglob("*") if p.is_file()
                     and "__pycache__" not in p.parts
                     and ("snapshots" not in p.parts and p.suffix in {".json", ".log", ".txt", ".py"}
                          or "snapshots" in p.parts and p.name == "log" and ".run" in p.parts))
    for pattern in ("cadence-*.log", "cadence-*.patch", "cadence-loop-original.py",
                    "run_capacity.py", "analyze_capacity.py", "capacity_latency_diagnostics.py",
                    "run_cadence_*.sh", "check_cadence_hotapply*.py", "run_staging_fixedplans.sh",
                    "probe_staging_fixedplans.py"):
        files.update((root / "validation").glob(pattern))
    for name in ("cadence-hotapply-20261130", "cadence-hotapply-controlled-20261130"):
        files.add(root / "validation" / name / "hotapply.json")
    manifest = {}
    for path in sorted(files):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest[str(path.relative_to(root))] = dict(bytes=path.stat().st_size, sha256=digest)
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "w:xz", preset=6) as out:
        for path in sorted(files):
            out.add(path, arcname=str(path.relative_to(root)), recursive=False)
        data = (json.dumps(manifest, indent=2) + "\n").encode()
        info = tarfile.TarInfo("artifacts-manifest.json")
        info.size = len(data)
        info.mode = 0o644
        out.addfile(info, io.BytesIO(data))
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    receipt = dict(files=len(manifest), bytes=archive.stat().st_size, sha256=digest,
                   payload_bytes=sum(item["bytes"] for item in manifest.values()), driver_exit_codes=exits)
    archive.with_suffix(archive.suffix + ".receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
