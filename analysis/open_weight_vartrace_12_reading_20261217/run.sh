#!/bin/sh
# Run from the repository root with Python 3.10+, NumPy and curl.
set -eu
dir=analysis/open_weight_vartrace_12_reading_20261217
out=${1:-$dir/rerun}
mkdir -p "$out"
name=OPEN_WEIGHT_VARTRACE_12_20261217
if [ ! -f "$out/$name.zip" ]; then
    curl -fL --retry 3 -o "$out/$name.zip.part" \
        "https://huggingface.co/datasets/WUrbane/rebindeval-results/resolve/main/$name.zip"
    mv "$out/$name.zip.part" "$out/$name.zip"
fi
python -IB - "$dir" "$out" <<'PY'
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import zipfile

here, out = map(Path, sys.argv[1:])
meta = json.loads((here / "INPUTS.json").read_bytes())
archive = out / meta["package"]["file"]
if hashlib.sha256(archive.read_bytes()).hexdigest() != meta["package"]["sha256"]:
    raise SystemExit(f"SHA256 mismatch for {archive}")
with zipfile.ZipFile(archive) as z:
    z.extractall(out)
root = out / archive.stem
subprocess.run([sys.executable, "-IB", str(root / "verify.py")], check=True)
for member in meta["tables"]:
    path = root / member
    # The GitHub CSVs use UTF-8 without a BOM and LF line endings.
    if path.read_text(encoding="utf-8-sig") != (here / path.name).read_text(encoding="utf-8"):
        raise SystemExit(f"Table mismatch for {member}")
print("All eight tables and JSON files match.")
PY
