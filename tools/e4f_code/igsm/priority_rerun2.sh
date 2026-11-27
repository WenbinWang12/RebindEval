#!/bin/bash
# A-source rerun extension ahead of the remaining A-source E4c arms (user, 2026-10-23).
# Usage: priority_rerun2.sh freeze   (h100: reserve E4c A-k2 units, freeze + gate rerun2, start the h100 driver,
#                                     release the reservations once every rerun2 unit is claimed)
#        priority_rerun2.sh join     (h200: after this host's E4c smoke passes, re-gate rerun2 and start its driver)
# H200 GPUs 4-7 and H100 GPUs 0-3 only (registered in the campaign); never H200 GPUs 0-3.
R=/home/wenbin/Muon_reasoning
V=$R/scripts/rr_surface_v4_e4c_20261022
E=$R/reports/RR_SURFACE_V4_E4C_20261022
RR=$R/reports/RR_SURFACE_V4_E1RERUN_20261022
C2=$RR/rerun2
LRF=$R/reports/RR_SURFACE_V4_E1S_20261021/e1lr/S/E1_SETTING_LRS.json
DATA=$R/data/rr_surface_v4_E1s
LOG=$RR/LAUNCH_rerun2.log
cd $V
if [ "$1" = freeze ]; then
  PY=/local/scratch/wang.21020/Muon_reasoning/venv/bin/python; HOST=h100
  for u in $($PY -c "import json; print(' '.join(u['id'] for u in json.load(open('$E/e4c/CAMPAIGN.json'))['units'] if u['id'].startswith('A-') and u['id'].endswith('-k2-o22')))"); do
    ( set -o noclobber; echo "{\"unit\": \"$u\", \"host_class\": \"reserved\", \"reason\": \"held for the A-source rerun extension (user 2026-10-23)\", \"time\": $(date +%s)}" > $E/e4c/claims/$u.json ) 2>/dev/null \
      && echo "$(date) reserved E4c unit $u" >> $LOG || echo "$(date) E4c unit $u already claimed, not reserved" >> $LOG
  done
  $PY prepare_rerun2_campaign.py --data-root $DATA --lr-selection $LRF --report $C2 --run-root $R/runs/rr_surface_v4_e1rerun >> $LOG 2>&1 || exit 1
  $PY gate_e4.py --campaign $C2/CAMPAIGN.json >> $LOG 2>&1 || exit 1
  H=$(sha256sum $C2/CAMPAIGN.json | cut -d" " -f1)
  $PY run_e1.py --campaign $C2/CAMPAIGN.json --campaign-sha256 $H --host-class $HOST > $C2/driver_$HOST.log 2>&1 &
  echo "$(date) $HOST rerun2 driver started" >> $LOG
  NU=$($PY -c "import json; print(len(json.load(open('$C2/CAMPAIGN.json'))['units']))")
  until [ "$(ls $C2/claims 2>/dev/null | wc -l)" -ge "$NU" ]; do sleep 60; done
  for f in $E/e4c/claims/A-*-k2-o22.json; do
    grep -q '"host_class": "reserved"' $f && rm -f $f && echo "$(date) released E4c unit $(basename $f .json)" >> $LOG
  done
  # if the h100 E4c driver already exited (everything else claimed and finished), restart it for the released units
  if ! pgrep -u $USER -f "run_e1.py --campaign $E/e4c/CAMPAIGN.json" > /dev/null; then
    HE=$(sha256sum $E/e4c/CAMPAIGN.json | cut -d" " -f1)
    $PY run_e1.py --campaign $E/e4c/CAMPAIGN.json --campaign-sha256 $HE --host-class $HOST >> $E/e4c_${HOST}_driver.log 2>&1 &
    echo "$(date) h100 E4c driver restarted for the released units" >> $LOG
  fi
  wait
elif [ "$1" = join ]; then
  PY=/local/scratch2/wang.21020/Muon_reasoning/venv/bin/python; HOST=h200
  until [ -f $E/smoke_h200r3/SMOKE_SUMMARY.json ] && [ -f $C2/EXECUTION_GATE.json ]; do sleep 60; done
  grep -q '"status": "pass"' $E/smoke_h200r3/SMOKE_SUMMARY.json || { echo "$(date) h200 smoke r3 did not pass; rerun2 stays on h100" >> $LOG; exit 1; }
  $PY gate_e4.py --campaign $C2/CAMPAIGN.json >> $LOG 2>&1 || exit 1
  H=$(sha256sum $C2/CAMPAIGN.json | cut -d" " -f1)
  echo "$(date) $HOST rerun2 driver started" >> $LOG
  $PY run_e1.py --campaign $C2/CAMPAIGN.json --campaign-sha256 $H --host-class $HOST > $C2/driver_$HOST.log 2>&1
  echo "$(date) $HOST rerun2 driver exited ($?)" >> $LOG
fi
