"""Relay a transfer bundle to a PUBLIC Hugging Face dataset repository.

Written 2026-11-27 to carry `osu-complete.tar.gz` from OSU to the 8xH100 host, which can reach
hf-mirror.com but not OSU, the A100, or Hugging Face directly.

Revised 2026-12-05: every upload goes to a PUBLIC repository. The private account is full, and the
rule is now that nothing new is created private. The bundle still carries real absolute paths, so
pick a repo name that says what it is; anyone can read it.

This is deliberately a separate tool from `scripts/rr_hf_upload_tools_20261122/hfx_upload_hf.py`,
which publishes PUBLIC model repositories and states that "an existing private repository is never
written to". Neither tool is changed by the other's existence.

  HF_TOKEN=... python3 -I relay_to_hf.py --file osu-complete.tar.gz \
      --sha256 <expected> --repo <owner>/<name> [--chunk-mb 400] [--dry-run]

The token is read from the environment, never written to disk and never logged.

What it guarantees:
  * the local file's SHA256 is checked against --sha256 before anything is sent;
  * the repository is created PUBLIC, and if it already exists and is private, the upload is
    refused (an existing private repo is never silently republished);
  * large files go up in chunks, because a single large transfer over these links gets reset;
  * a RECEIPT.json goes up beside the parts, naming the whole-file hash and each part's hash, so
    the receiving host can verify without trusting the transport.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


ap = argparse.ArgumentParser()
ap.add_argument("--file", type=Path, required=True)
ap.add_argument("--sha256", required=True, help="expected SHA256 of --file, checked before sending")
ap.add_argument("--repo", required=True, help="owner/name of the PRIVATE dataset repo to write")
ap.add_argument("--chunk-mb", type=int, default=400)
ap.add_argument("--prefix", default="", help="path inside the repo")
ap.add_argument("--dry-run", action="store_true", help="check and split only; needs no token")
ap.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "").strip() or None,
                help="e.g. https://hf-mirror.com when huggingface.co is unreachable")
A = ap.parse_args()

if not A.file.is_file():
    sys.exit("no such file: %s" % A.file)

print("hashing %s (%.1f MB)" % (A.file.name, A.file.stat().st_size / 1e6), flush=True)
got = sha256(A.file)
if got != A.sha256:
    sys.exit("REFUSING: local file sha256 %s != expected %s" % (got, A.sha256))
print("  sha256 matches the expected value", flush=True)

size = A.file.stat().st_size
chunk = A.chunk_mb * 1000 * 1000
nparts = (size + chunk - 1) // chunk
parts_dir = A.file.parent / (A.file.name + ".parts")
parts_dir.mkdir(exist_ok=True)

part_hashes = {}
with open(A.file, "rb") as f:
    for i in range(nparts):
        name = "%s.part%02d" % (A.file.name, i)
        p = parts_dir / name
        if not p.exists() or p.stat().st_size == 0:
            p.write_bytes(f.read(chunk))
        else:
            f.seek((i + 1) * chunk)
        part_hashes[name] = sha256(p)
        print("  part %d/%d  %s  %.1f MB" % (i + 1, nparts, part_hashes[name][:16],
                                             p.stat().st_size / 1e6), flush=True)

receipt = {"archive": A.file.name, "sha256": A.sha256, "bytes": size,
           "parts": nparts, "part_sha256": part_hashes,
           "join": "cat %s.part?? > %s   # then check sha256" % (A.file.name, A.file.name)}
(parts_dir / "RECEIPT.json").write_text(json.dumps(receipt, indent=1) + "\n")
print("receipt written to %s" % (parts_dir / "RECEIPT.json"), flush=True)

if A.dry_run:
    print("dry run: nothing uploaded")
    sys.exit(0)

token = os.environ.get("HF_TOKEN", "").strip()
if not token:
    sys.exit("HF_TOKEN is not set in the environment")

from huggingface_hub import HfApi                                             # noqa: E402

api = HfApi(token=token, endpoint=A.endpoint) if A.endpoint else HfApi(token=token)
who = api.whoami()["name"]
print("authenticated as %s%s" % (who, " via " + A.endpoint if A.endpoint else ""), flush=True)

try:
    info = api.repo_info(A.repo, repo_type="dataset")
    if info.private:
        sys.exit("REFUSING: %s exists and is PRIVATE. Every upload goes to a public repository now "
                 "(the private account is full); pick a new, public repo name rather than "
                 "republishing this one." % A.repo)
    print("repository exists and is public", flush=True)
except SystemExit:
    raise
except Exception:
    api.create_repo(A.repo, repo_type="dataset", private=False, exist_ok=True)
    print("created public dataset repository %s" % A.repo, flush=True)
    info = api.repo_info(A.repo, repo_type="dataset")
    if info.private:
        sys.exit("REFUSING: %s did not come back public after creation." % A.repo)

for name in sorted(part_hashes) + ["RECEIPT.json"]:
    src = parts_dir / name
    dst = (A.prefix.rstrip("/") + "/" + name).lstrip("/")
    print("uploading %s -> %s" % (name, dst), flush=True)
    api.upload_file(path_or_fileobj=str(src), path_in_repo=dst,
                    repo_id=A.repo, repo_type="dataset")

# a mirror can accept a write and not persist it, so list the repo back and check the sizes
print("", flush=True)
print("verifying what the repository actually holds", flush=True)
want = {}
for name in sorted(part_hashes):
    want[(A.prefix.rstrip("/") + "/" + name).lstrip("/")] = (parts_dir / name).stat().st_size
info = api.repo_info(A.repo, repo_type="dataset", files_metadata=True)
have = {f.rfilename: (f.size or 0) for f in info.siblings}
bad = [(k, v, have.get(k)) for k, v in want.items() if have.get(k) != v]
if bad:
    for k, v, g in bad:
        print("  MISMATCH %s: expected %s, repo has %s" % (k, v, g))
    sys.exit("the repository does not hold what was uploaded; do not rely on this transfer")
if info.private:
    sys.exit("the repository is private; every upload must land in a public one")
print("  all %d parts present with the right size; repo private=%s" % (len(want), info.private))

print("\ndone. On the receiving host:")
print("  huggingface-cli download %s --repo-type dataset --local-dir ./in" % A.repo)
print("  cd in && cat %s.part?? > %s" % (A.file.name, A.file.name))
print("  sha256sum %s   # must be %s" % (A.file.name, A.sha256))
