#!/bin/bash
# newsrv (a100 server), 2026-11-20: VarTrace re-scoring ("valid derivation") for 300m and 520m, whose evaluation outputs
# are on this server. Same script (vt_rescore.py, byte-identical to the OSU copy) and the same options as
# vt_rescore_run.sh, which produced 130m and 1.2B on OSU. Reads saved generations only; writes only under $O and
# refuses to overwrite.
# usage: mkdir -p $O && bash vt_rescore_run_newsrv_20261120.sh > $O/run_newsrv_20261120.out 2>&1
R=/home/wenbin/Muon_reasoning
PY=$R/venv/bin/python
S=$R/scripts/rr_vartrace_rescore_20261025/vt_rescore.py
O=$R/reports/RR_VARTRACE_RESCORE_20261025
hostname; date "+%F %T %Z"
sha256sum $S
md5sum $R/scripts/rr_vartrace_v1_20261024/vt_task.py $R/scripts/rr_vartrace_v1_20261024/vt_generate.py \
  $R/data/rr_vartrace_v1_E1/probe_M.jsonl $R/data/rr_vartrace_v1_E1/probe_G1.jsonl \
  $R/data/rr_vartrace_v1_E1/probe_G2.jsonl $R/data/rr_vartrace_v1_E1/probe_CF.jsonl
$PY -I -c 'import sys, numpy; print("python", sys.version.split()[0], "numpy", numpy.__version__)'
[ ! -e $O/300m ] && [ ! -e $O/520m ] && [ ! -e $O/300m.log ] && [ ! -e $O/520m.log ] || { echo "output exists; nothing run"; exit 1; }
cd /tmp
T=$R/reports/RR_VARTRACE_V1_20261024/300m
nice $PY -I $S --scripts $R/scripts/rr_vartrace_v1_20261024 --data $R/data/rr_vartrace_v1_E1 \
  --lr-campaign $T/lr/CAMPAIGN.json --e1-campaign $T/e1/CAMPAIGN.json \
  --decision $T/decision/LR_DECISION.json --label 300m --out $O/300m > $O/300m.log 2>&1; echo "300m rc $?"
T=$R/reports/RR_VARTRACE_V1_20261024/520m
nice $PY -I $S --scripts $R/scripts/rr_vartrace_v1_20261024 --data $R/data/rr_vartrace_v1_E1 \
  --lr-campaign $T/lr/CAMPAIGN.json --lr-campaign $T/lr_ext/CAMPAIGN.json --e1-campaign $T/e1/CAMPAIGN.json \
  --decision $T/decision/LR_DECISION.json --label 520m --out $O/520m > $O/520m.log 2>&1; echo "520m rc $?"
date "+%F %T %Z"
