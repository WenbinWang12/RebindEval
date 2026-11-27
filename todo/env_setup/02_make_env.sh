#!/bin/bash
# Creates the conda environment for the E4F runs, matching the A100 server's versions.
# Installs nothing outside the environment and touches no project data.
#
#   bash 02_make_env.sh [env_name]        default name: rebind
#
# Why the versions are pinned: a different transformers or tokenizers changes how a prompt is
# tokenised, and a different torch or cuDNN can select different kernels and sum tf32 products in a
# different order, which over 682 steps diverges. The existing results came from
# python 3.12.3 / torch 2.5.1+cu121 / cuDNN 9.1.0; matching that is what keeps new runs comparable.
set -euo pipefail
NAME=${1:-rebind}
HERE=$(cd "$(dirname "$0")" && pwd)

command -v conda >/dev/null || { echo "conda not on PATH. Try: source ~/miniconda3/etc/profile.d/conda.sh"; exit 1; }
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"

if conda env list | awk '{print $1}' | grep -qx "$NAME"; then
  echo "environment '$NAME' already exists; activating it and installing into it"
else
  conda create -y -n "$NAME" python=3.12
fi
conda activate "$NAME"

python -V
python -m pip install --upgrade pip

# torch first, from the cu121 index: the plain PyPI wheel is a different build.
# cu121 covers H100 (sm_90).
python -m pip install "torch==2.5.1" --index-url https://download.pytorch.org/whl/cu121

# everything else, pinned
python -m pip install -r "$HERE/requirements.txt"

echo
echo "== verifying"
python - <<'PY'
import torch, transformers, numpy, tokenizers
print("python      ", __import__("sys").version.split()[0])
print("torch       ", torch.__version__)
print("torch.cuda  ", torch.version.cuda)
print("cudnn       ", torch.backends.cudnn.version())
print("transformers", transformers.__version__)
print("tokenizers  ", tokenizers.__version__)
print("numpy       ", numpy.__version__)
print("cuda avail  ", torch.cuda.is_available(), "| devices", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print("  gpu%d %s  %.0f GB  sm_%d%d" % (i, p.name, p.total_memory/1e9, p.major, p.minor))
PY

cat <<'EOF'

Expected, to match the A100 that produced the existing results:
  torch 2.5.1+cu121, torch.cuda 12.1, cudnn 90100, transformers 4.46.3,
  tokenizers 0.20.3, numpy 2.2.6, cuda avail True, 8 devices, sm_90

If cudnn or torch differ, that is not fatal but it IS a fact about the data: record it in
todo/HOST_FACTS.md and say so in the amendment, because it is the one thing the "same hardware"
argument does not cover.
EOF
