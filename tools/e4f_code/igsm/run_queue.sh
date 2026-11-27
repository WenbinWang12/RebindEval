#!/bin/bash
# Queue chain for one host (user, 2026-10-22: A-source rerun and E4c on H200 GPUs 4-7 and H100 0-3,
# taking any GPU the moment it is idle). Usage: run_queue.sh <h100|h200>
# 1) E4c-trainer smoke on this host (2 arms, 4 steps); 2) the first host to pass freezes both campaigns
#    (A-source rerun first, then E4c); 3) each host re-gates both and starts the rerun driver, and the E4c
#    driver once every rerun unit has been claimed (rerun has priority). Busy-GPU races are deferred, not failed.
R=/home/wenbin/Muon_reasoning
V=$R/scripts/rr_surface_v4_e4c_20261022
E=$R/reports/RR_SURFACE_V4_E4C_20261022
RR=$R/reports/RR_SURFACE_V4_E1RERUN_20261022
LRF=$R/reports/RR_SURFACE_V4_E1S_20261021/e1lr/S/E1_SETTING_LRS.json
DATA=$R/data/rr_surface_v4_E1s
HOST=$1
TAG=${2:-r2}   # r2: after the lazy optim_e4c import fix; r3 (h200): r2 smoke OOM when another user joined GPU 7
SM=smoke_${HOST}${TAG}
if [ "$HOST" = h200 ]; then PY=/local/scratch2/wang.21020/Muon_reasoning/venv/bin/python; else PY=/local/scratch/wang.21020/Muon_reasoning/venv/bin/python; fi
LOG=$E/LAUNCH.log
mkdir -p $R/runs/rr_surface_v4_e4c $R/runs/rr_surface_v4_e1rerun
cd $V
[ -f $E/$SM/CAMPAIGN.json ] || $PY prepare_e4c_campaign.py --phase SMOKE --smoke-tag ${HOST}${TAG} --data-root $DATA \
    --lr-selection $LRF --report $E/$SM --run-root $R/runs/rr_surface_v4_e4c >> $LOG 2>&1 || exit 1
$PY gate_e4.py --campaign $E/$SM/CAMPAIGN.json >> $LOG 2>&1 || exit 1
H=$(sha256sum $E/$SM/CAMPAIGN.json | cut -d" " -f1)
echo "$(date) $HOST smoke queued" >> $LOG
$PY run_e1.py --campaign $E/$SM/CAMPAIGN.json --campaign-sha256 $H --host-class $HOST > $E/${SM}_driver.log 2>&1 \
    || { echo "$(date) smoke driver failed on $HOST" >> $LOG; exit 1; }
$PY smoke_summary_e1.py --campaign $E/$SM/CAMPAIGN.json >> $LOG 2>&1
grep -q '"status": "pass"' $E/$SM/SMOKE_SUMMARY.json || { echo "$(date) smoke failed on $HOST" >> $LOG; exit 1; }
echo "$(date) smoke passed on $HOST" >> $LOG
if mkdir $E/.freeze_lock 2>/dev/null; then
  $PY prepare_rerun_campaign.py --data-root $DATA --lr-selection $LRF --report $RR/rerun --run-root $R/runs/rr_surface_v4_e1rerun >> $LOG 2>&1 || exit 1
  $PY prepare_e4c_campaign.py --phase E4C --data-root $DATA --lr-selection $LRF --report $E/e4c --run-root $R/runs/rr_surface_v4_e4c >> $LOG 2>&1 || exit 1
  echo "$(date) rerun and E4c campaigns frozen by $HOST" >> $LOG
fi
until [ -f $RR/rerun/CAMPAIGN.json ] && [ -f $E/e4c/CAMPAIGN.json ]; do sleep 30; done
sleep 5
$PY gate_e4.py --campaign $RR/rerun/CAMPAIGN.json >> $LOG 2>&1 || exit 1
$PY gate_e4.py --campaign $E/e4c/CAMPAIGN.json >> $LOG 2>&1 || exit 1
HR=$(sha256sum $RR/rerun/CAMPAIGN.json | cut -d" " -f1); HE=$(sha256sum $E/e4c/CAMPAIGN.json | cut -d" " -f1)
$PY run_e1.py --campaign $RR/rerun/CAMPAIGN.json --campaign-sha256 $HR --host-class $HOST > $RR/rerun_${HOST}_driver.log 2>&1 &
echo "$(date) $HOST rerun driver started" >> $LOG
until [ "$(ls $RR/rerun/claims 2>/dev/null | wc -l)" -ge 2 ]; do sleep 30; done
$PY run_e1.py --campaign $E/e4c/CAMPAIGN.json --campaign-sha256 $HE --host-class $HOST > $E/e4c_${HOST}_driver.log 2>&1 &
echo "$(date) $HOST E4c driver started" >> $LOG
wait
echo "$(date) $HOST queue chain finished" >> $LOG
