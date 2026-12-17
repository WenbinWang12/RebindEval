#!/bin/sh
# Recompute the open-weight VarTrace reading from its Hugging Face package. Run from the repository root.
# Needs Python 3.10 or later, NumPy and curl; no GPU.
set -e
O=analysis/open_weight_vartrace_reading_20261217
OUT=${1:-$O/rerun}; mkdir -p "$OUT"
Z="$OUT/OPEN_WEIGHT_VARTRACE_20261217.zip"
[ -f "$Z" ] || curl -L --fail -o "$Z" https://huggingface.co/datasets/WUrbane/rebindeval-results/resolve/main/OPEN_WEIGHT_VARTRACE_20261217.zip
python -I -c "import hashlib,sys; h=hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest(); sys.exit(0 if h==sys.argv[2] else 'SHA256 mismatch: '+h)" "$Z" 26facde9633e71412875ed96708d60c3d4b38bb13141d6c24a45a2cb48399bab
python -I -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$Z" "$OUT"
python -I -B "$OUT/OPEN_WEIGHT_VARTRACE_20261217/audit/verify.py"
cmp "$OUT/OPEN_WEIGHT_VARTRACE_20261217/results/scan.json" "$O/scan.json" && echo "scan.json identical to the published reading."
