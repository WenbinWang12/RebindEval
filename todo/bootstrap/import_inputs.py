"""Verify a private bootstrap archive and unpack into a NEW directory only.

This does not install path aliases, register campaigns or start experiments.
The output has project/ and INPUT_MANIFEST.json; use project/ as the frozen root.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tarfile


def digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(8 << 20), b""):
        h.update(block)
    return h.hexdigest()


def unpack(archive, out, expected_sha):
    with archive.open("rb") as stream:
        if digest(stream) != expected_sha.lower():
            raise ValueError("Archive SHA256 differs; nothing extracted")
    if out.exists() or out.is_symlink():
        raise FileExistsError("Destination must be new; never overlay a live experiment root")
    with tarfile.open(archive, "r:gz") as tf:
        members = tf.getmembers()
        names = [m.name for m in members]
        if len(set(names)) != len(names):
            raise ValueError("Duplicate archive members")
        for member in members:
            path = PurePosixPath(member.name)
            if (not member.isfile() or path.is_absolute() or ".." in path.parts
                    or "\\" in member.name or ":" in member.name
                    or str(path) != member.name):
                raise ValueError(f"Unsafe archive member: {member.name}")
        manifest = json.load(tf.extractfile("INPUT_MANIFEST.json"))
        rows = manifest["files"]
        expected = {"project/" + row["path"]: row for row in rows}
        if len(expected) != len(rows) or set(names) != {"INPUT_MANIFEST.json", *expected}:
            raise ValueError("Manifest does not describe exactly the archive payload")
        out.mkdir(parents=True, exist_ok=False)
        for member in members:
            dest = out / member.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(member) as src, dest.open("xb") as dst:
                for block in iter(lambda: src.read(8 << 20), b""):
                    dst.write(block)
                dst.flush()
                os.fsync(dst.fileno())
            # Do not carry setuid/setgid or world-write permission from source hosts.
            dest.chmod(0o700 if member.mode & 0o111 else 0o600)
            if member.name in expected:
                row = expected[member.name]
                with dest.open("rb") as stream:
                    if dest.stat().st_size != row["bytes"] or digest(stream) != row["sha256"]:
                        raise ValueError(f"Disk readback mismatch: {member.name}")
    receipt = {"archive_sha256": expected_sha.lower(), "files_verified": len(rows),
               "project_root": str(out.resolve() / "project"), "status": "PASS",
               "bootstrap_passed": False, "scope": "Transfer integrity only; no campaign gate or smoke"}
    (out / "IMPORT_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sha256", required=True, help="Expected SHA256 from the sender's receipt")
    args = ap.parse_args()
    unpack(args.archive, args.out, args.sha256)
