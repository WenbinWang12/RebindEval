#!/bin/bash
# Merge and read source M's six worlds -- but ONLY at a clean 24/24.
#
# WHY IT IS GATED. The reading is pre-registered, so a peek at a partial grid is the one thing that
# must not happen: 15 of 24 cells gives unbalanced worlds and incomplete Muon/AdamW pairs, and a
# number produced from that could be mistaken for the result. merge_vt3_campaigns.py would also
# need --allow-incomplete to build the view at all, which is exactly the flag not to reach for here.
#
# It also refuses if the driver has failed, because then the missing cells are not merely late and
# someone has to look at why before anything is read.
#
# All paths are absolute. A relative campaign path is handed through to a worker whose cwd is the
# code directory, where it does not resolve -- that mistake cost a cycle earlier today.
set -u
R=/research/nfs_liu_1736/wang.21020/Muon_reasoning
PY=/local/scratch/wang.21020/Muon_reasoning/venv/bin/python
D=$R/scripts/rr_vartrace_v3_coverage_20261026
RS=$R/scripts/rr_vartrace_rescore_20261025/vt_rescore.py
OLD=$R/reports/RR_VARTRACE_V3_COV_20261026/main/CAMPAIGN.json
NEW=$R/reports/RR_VT3W_130M_20261203/main_130m_M/CAMPAIGN.json
C=$R/reports/RR_VT3W_130M_20261203/main_130m_M
VIEW=/local/scratch/wang.21020/Muon_reasoning/_vt3w_merge_M_20261203
LOG=$C/merge_read_M.log

exec >>"$LOG" 2>&1
echo "=== armed $(date -u +%FT%TZ) ==="

for i in $(seq 1 240); do
  n=$($PY -I -c "
import json,os
c=json.load(open('$NEW'))
print(sum(1 for x in c['cells']
          if os.path.exists('$C/workers/%s/STATUS.json'%x['id'])
          and json.load(open('$C/workers/%s/STATUS.json'%x['id'])).get('status')=='complete'))
" 2>/dev/null || echo 0)
  state=$($PY -I -c "import json;print(json.load(open('$C/RUN_STATE_h100.json')).get('status'))" 2>/dev/null || echo unknown)
  echo "$(date -u +%H:%M:%S) complete=$n/24 run_state=$state"
  if [ "$state" = "failed" ]; then
    echo "REFUSING TO MERGE: the driver failed. Diagnose the cell first."; exit 1
  fi
  [ "$n" -ge 24 ] && break
  sleep 120
done

n=$($PY -I -c "
import json,os
c=json.load(open('$NEW'))
print(sum(1 for x in c['cells']
          if os.path.exists('$C/workers/%s/STATUS.json'%x['id'])
          and json.load(open('$C/workers/%s/STATUS.json'%x['id'])).get('status')=='complete'))
")
if [ "$n" -lt 24 ]; then echo "REFUSING TO MERGE: only $n/24 complete after waiting."; exit 1; fi

echo "=== 24/24 complete; merging $(date -u +%FT%TZ) ==="
rm -rf $VIEW
$PY -I $R/merge_vt3_campaigns.py --out $VIEW $OLD $NEW || { echo "MERGE REFUSED"; exit 1; }

echo "=== reading with the registered analyzer ==="
sha256sum $D/vt3_analyze.py $RS
$PY -I $D/vt3_analyze.py --campaign $VIEW/CAMPAIGN.json --rescore $RS --out $VIEW/READING || exit 1
echo "=== DONE $(date -u +%FT%TZ) ==="
grep -E 'Pre-registered reading|I_P \(primary\)' $VIEW/READING/VT3_RESULTS.md | head -4
