"""Register OptimizerStudy source checkpoints for one size (A = adamw_<size>_4, M = muon_<size>_4): recompute the
snapshot file manifest used by the trainer and the raw safetensors SHA256 (must equal the Hub LFS oid recorded at
download). Refuses to overwrite."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reuse.fantastic_loader import snapshot_file_manifest  # noqa: E402


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", required=True)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    sources = {}
    for label, name in (("A", f"adamw_{a.size}_4"), ("M", f"muon_{a.size}_4")):
        path = a.models / name
        weight = sha(path / "model.safetensors")
        recorded = (path / "SHA256SUMS").read_text().split()[0]
        if weight != recorded:
            raise ValueError(f"{name}: safetensors SHA differs from the download record")
        sources[label] = {"path": str(path), "file_manifest": snapshot_file_manifest(path),
                          "repo": f"OptimizerStudy/{name}", "revision": (path / "REVISION").read_text().strip(),
                          "weight_file_sha256": weight}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"schema": "rr-surface-v1-expected-source-manifest", "status": "pass",
                                 "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                 "verification": "snapshot manifest and raw weight SHA recomputed before freeze",
                                 "sources": sources}, indent=2) + "\n")
    print(json.dumps({k: v["file_manifest"]["weights_sha256"][:16] for k, v in sources.items()}))


if __name__ == "__main__":
    main()
