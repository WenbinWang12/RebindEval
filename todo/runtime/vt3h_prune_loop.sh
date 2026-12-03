#!/bin/bash
# Prune each VT3H checkpoint as soon as its archive receipt re-verifies, continuously.
#
# This is the operator's instruction of 2026-12-03: "每上传完一个，验证完没问题就立即在A100上删除即可"
# -- upload one, verify it, delete it immediately.
#
# It does NOT decide anything. Every refusal lives in prune_archived_checkpoints.py: evaluations
# written (all declared steps plus the selection receipt), the archiver's own receipt verification,
# the receipt naming this repo, every part carrying remote-verified evidence, and the bytes on disk
# still hashing to the archived object. This loop only supplies the schedule.
#
# No HF token: the pruner never talks to the network. It reads receipts the archiver already wrote.
set -u
cd /home/wenbin/Muon_reasoning
W=/home/wenbin/Muon_reasoning/archive/vt3h
LOG=$W/prune_loop.log
LOCK=$W/prune_loop.lock

exec 9>"$LOCK"
if ! flock -n 9; then
  echo "another prune loop holds $LOCK; not starting a second"; exit 0
fi

# Memory rule: a pkill pattern given inline over ssh matches the ssh process carrying it.
printf '%s\n' 'prune_archived_checkpoints' > $W/.killpat_prune

while true; do
  echo "=== $(date -u +%FT%TZ)  free=$(df -h --output=avail /mnt/data | tail -1 | tr -d ' ') ===" >> $LOG
  /home/wenbin/Muon_reasoning/venv/bin/python -I prune_archived_checkpoints.py \
    --root /home/wenbin/Muon_reasoning \
    --work $W \
    --repo WUrbane/rebindeval-vt3h-checkpoints-20261203 \
    --apply 2>&1 | grep -vE 'not archived yet' >> $LOG
  sleep 300
done
