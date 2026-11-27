#!/bin/bash
# Read-only survey of a new host. Changes nothing, starts nothing, needs no credentials.
# Its output answers the questions todo/HOST_FACTS.md asks and decides how the rest of the
# bootstrap goes -- above all whether this machine can see OSU's storage, because the 1.2B
# template campaigns that tasks 01 and 02 need exist only there.
#
#   bash 01_survey.sh 2>&1 | tee survey.txt
set -u
line() { printf '\n== %s\n' "$1"; }

line "identity"
hostname
hostname -f 2>/dev/null
whoami
date '+%F %T %Z'
uname -srm

line "GPUs"
nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv,noheader 2>/dev/null \
  || echo "nvidia-smi not found"
echo "driver/CUDA:"
nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1
nvidia-smi | grep -i "CUDA Version" 2>/dev/null

line "who else is on the GPUs"
# anything here that is not ours must not be displaced
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader 2>/dev/null || true
ps -eo user,pid,etime,comm --sort=-etime 2>/dev/null | grep -iE "python|train" | head -10 || true

line "CPU and memory"
nproc
free -g 2>/dev/null | head -2

line "disk: where can run directories live"
df -h / /tmp /dev/shm /local /scratch "$HOME" 2>/dev/null | sort -u

line "does this machine share OSU's storage?"
if [ -d /research/nfs_liu_1736/wang.21020/Muon_reasoning ]; then
  echo "SHARED -- OSU NFS is visible. This is the easy path."
  df -h /research/nfs_liu_1736 2>/dev/null | tail -1
  ls -d /research/nfs_liu_1736/wang.21020/Muon_reasoning/reports/RR_E4F_20261121 2>/dev/null \
    && echo "  and the E4F report tree is there"
  ls /research/nfs_liu_1736/wang.21020/Muon_reasoning/reports/RR_SURFACE_V5_SCALE_20261024/1.2b/e1/CAMPAIGN.json 2>/dev/null \
    && echo "  and the iGSM 1.2B template is there"
  ls /research/nfs_liu_1736/wang.21020/Muon_reasoning/reports/RR_VARTRACE_V1_20261024/1.2b/e1/CAMPAIGN.json 2>/dev/null \
    && echo "  and the VarTrace 1.2B template is there"
else
  echo "NOT SHARED -- everything has to be pulled from a server that has it."
fi

line "can this machine reach the servers it would pull from?"
for hp in "8.130.9.139 22" "ece-cnc197130s.coeit.osu.edu 22" "ece-drf95318s.coeit.osu.edu 22"; do
  set -- $hp
  if timeout 8 bash -c "</dev/tcp/$1/$2" 2>/dev/null; then echo "  reachable: $1:$2"; else echo "  NOT reachable: $1:$2"; fi
done
echo "(8.130.9.139 = A100, has every model and the 300M/520M templates but NOT the 1.2B ones;"
echo " the two OSU hosts have the 1.2B templates that tasks 01 and 02 need.)"

line "internet, for conda and pip"
if timeout 8 bash -c "</dev/tcp/pypi.org/443" 2>/dev/null; then echo "  pypi.org reachable"; else echo "  pypi.org NOT reachable -- say so, the env has to come another way"; fi
if timeout 8 bash -c "</dev/tcp/huggingface.co/443" 2>/dev/null; then echo "  huggingface.co reachable"; else echo "  huggingface.co not reachable (usually fine: the runs are offline)"; fi

line "conda"
conda --version 2>/dev/null || echo "conda not on PATH -- try: source ~/miniconda3/etc/profile.d/conda.sh"
conda env list 2>/dev/null | head -10

line "existing python, if any"
python3 -V 2>/dev/null
git --version 2>/dev/null

printf '\n== survey done. Paste all of the above back.\n'
