"""Download the two pinned base models and verify the files used in training."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from urllib.request import urlopen

from sources import MODELS


def verify(path, item):
    size = path.stat().st_size
    if size != item["size"]:
        raise ValueError(f"Size mismatch in {path}")
    if item.get("lfs"):
        digest = hashlib.sha256()
        expected = item["lfs"]["sha256"]
    else:
        digest = hashlib.sha1(f"blob {size}\0".encode())
        expected = item["blobId"]
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"Hash mismatch in {path}")


def prepare(root, key, verify_only, curl=False):
    repo, rev = MODELS[key]
    dest = root / repo.split("/")[1]
    if verify_only:
        if (dest / "REVISION").read_text().strip() != rev:
            raise ValueError(f"Wrong revision at {dest}")
        files = json.loads((dest / "files.json").read_bytes())
    else:
        with urlopen(f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true",
                     timeout=30) as response:
            meta = json.load(response)
        if meta["sha"] != rev:
            raise ValueError("Revision mismatch")
        files = meta["siblings"]
    required = {i["rfilename"]: i for i in files
                if "/" not in i["rfilename"] and i["rfilename"].endswith((".json", ".safetensors", ".tiktoken", ".model"))}
    if not verify_only and curl:
        dest.mkdir(exist_ok=True, parents=True)
        for name, item in required.items():
            path = dest / name
            if path.exists():
                verify(path, item)
                continue
            tmp = path.with_suffix(path.suffix + ".partial")
            subprocess.run(["curl", "-fsSL", "--retry", "4", "--connect-timeout", "15", "--speed-time",
                            "60", "--speed-limit", "20000", "-C", "-", "-o", str(tmp),
                            f"https://huggingface.co/{repo}/resolve/{rev}/{name}"], check=True)
            verify(tmp, item)
            tmp.replace(path)
    elif not verify_only:
        from huggingface_hub import snapshot_download
        snapshot_download(repo, revision=rev, local_dir=dest, allow_patterns=list(required), token=False)
    if "model.safetensors" not in required:
        index = json.loads((dest / "model.safetensors.index.json").read_bytes())
        if not set(index["weight_map"].values()) <= required.keys():
            raise ValueError("Missing weight files")
    for file, item in required.items():
        verify(dest / file, item)
    if not verify_only:
        (dest / "files.json").write_text(json.dumps(files))
        (dest / "REVISION").write_text(rev)
    print(repo, rev, len(required), "files verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--curl", action="store_true", help="Download public files with resumable curl requests")
    args = parser.parse_args()
    prepare(args.root, args.model, args.verify_only, args.curl)
