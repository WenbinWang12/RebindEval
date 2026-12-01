#!/bin/bash
# Archive the ghost "running" state of VarTrace 520M spectral block k0-o21 on the OSU h100, so the
# chain can be restarted and the six cells of this block can be run whole.
#
# WHAT ACTUALLY HAPPENED (measured 2026-12-01, and it is not what the 2026-11-30 note assumed).
# The driver started 2026-11-29 08:43 and four cells trained normally for about three hours. Their
# train.attempt1.log files are 120-130 KB and end mid-run at steps 487-532 of 682, with no Python
# traceback, no CUDA error and no "clip" or loss anomaly -- the last line of each is an ordinary
# metrics record. All four stopped within the same second (unix time 1795970623, 2026-11-29
# 11:43 EST), as did the driver. The host did not reboot (up 11 days), nvidia-smi reports no Xid
# or ECC errors, the filesystem was at 89% with 1.2 TB free, /dev/shm is at 37%, and no .FAILED
# marker was written. Four processes dying in the same second points outside the job; the chain's
# stdout was never redirected to a file, so whatever killed them was not recorded and the cause
# is NOT KNOWN.
#
# WHAT SURVIVES AND WHY IT CANNOT BE USED. Each of the four run dirs holds 27 GB: nine checkpoints,
# weights-0020 through weights-0460. The training budget is 682 steps, so the final-step weights do
# not exist and no evaluation ever ran. A partial cell has no COMPLETE.json and cannot enter a
# table. And train_surface.py is not bitwise reproducible (no deterministic kernels, cuDNN
# benchmarking on), so a fresh run is a valid run of the same configuration, not a continuation of
# this one: its weights, spectra and scores must all come from that one run. The six cells are
# therefore re-run whole, and these checkpoints are archived as the record of the lost attempt.
#
# Everything is MOVED into a dated directory with a note, never deleted, and the restart redirects
# its stdout to a file so a second death leaves evidence.
#
# Run with --apply. Without it, this only reports.
set -u
R=/research/nfs_liu_1736/wang.21020/Muon_reasoning
E=$R/reports/RR_E4F_20261121
X=$E/vartrace/520m/spectral/k0-o21
SHM=/dev/shm/wang.21020/rr_e4f/vartrace/520m
DEAD=$X/stalled_20261201
APPLY=${1:-}

echo "=== state now"
echo "  evaluations      : $(ls $X/evaluations 2>/dev/null | wc -l)"
echo "  worker dirs      : $(ls -d $X/workers/*/ 2>/dev/null | wc -l)"
echo "  claims           : $(ls $X/claims/*.json 2>/dev/null | wc -l)"
echo "  driver log bytes : $(stat -c %s $X/driver_h100.log 2>/dev/null || echo absent)"
echo "  our drivers now  : $(ps -eo args | grep -c '[r]un_e1.py')"
echo "  keep daemons     : $(pgrep -c -f keep_spectr[a] || echo 0)   (must be >= 2 before a chain starts)"
echo "  leftover run dirs:"
for d in "$SHM"/*spectral*k0-o21; do
  [ -d "$d" ] || continue
  echo "    $(basename "$d")  $(du -sh "$d" | cut -f1)  $(ls "$d"/weights-*.pt 2>/dev/null | wc -l) checkpoints, last $(ls "$d"/weights-*.pt 2>/dev/null | tail -1 | sed 's#.*/##')"
done

echo
echo "=== the claims and whether their driver is alive"
for f in "$X"/claims/*.json; do
  [ -f "$f" ] || continue
  python3 - "$f" <<'PY'
import json, os, sys
d = json.load(open(sys.argv[1]))
pid = d.get("driver_pid")
print("  {:22s} pid {} alive {}".format(
    os.path.basename(sys.argv[1]), pid, os.path.exists("/proc/{}".format(pid)) if pid else "?"))
PY
done

# refuse if anything of ours is actually running on this campaign
if pgrep -f "run_e1.py.*520m/spectral/k0-o21" >/dev/null 2>&1; then
  echo "REFUSING: a driver is live on this campaign"; exit 1
fi
for f in "$X"/claims/*.json; do
  [ -f "$f" ] || continue
  pid=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('driver_pid',''))" "$f")
  if [ -n "$pid" ] && [ -d "/proc/$pid" ]; then
    echo "REFUSING: claim $(basename "$f") names live pid $pid"; exit 1
  fi
done
# refuse if any cell of this block has a complete result we would be disturbing
if [ -n "$(find "$X/evaluations" -name COMPLETE.json 2>/dev/null | head -1)" ]; then
  echo "REFUSING: this block already has evaluation results"; exit 1
fi

if [ "$APPLY" != "--apply" ]; then
  echo
  echo "dry run. Re-run with --apply to archive the ghost state."
  exit 0
fi

[ -d "$DEAD" ] && { echo "REFUSING: $DEAD exists already"; exit 1; }
mkdir -p "$DEAD/workers" "$DEAD/claims" "$DEAD/partial_runs"

cat > "$DEAD/WHY.md" <<'NOTE'
# Ghost "running" state, archived 2026-12-01

## What happened

The rest-chain on the h100 started a driver at 2026-11-29 08:43 EST. Four cells of this block
trained normally for about three hours and then stopped, all four within the same second
(unix time 1795970623, 2026-11-29 11:43 EST), together with their driver.

```
e4f-vt-520m-M-spectral_p0-k0-o21    reached step 532 of 682
e4f-vt-520m-M-spectral_p05-k0-o21   reached step 527 of 682
e4f-vt-520m-M-spectral_p1-k0-o21    reached step 522 of 682
e4f-vt-520m-A-spectral_p0-k0-o21    reached step 488 of 682
```

The two remaining cells of the block, `A-spectral_p05` and `A-spectral_p1`, never started.

## Why it is not known what killed them

Each `train.attempt1.log` is 120-130 KB and ends mid-run on an ordinary metrics line: no Python
traceback, no CUDA error, no loss or gradient anomaly. The host did not reboot (up 11 days at the
time of the check), `nvidia-smi` reports no Xid and no ECC errors, the project filesystem was at
89% with 1.2 TB free and `/dev/shm` at 37%. No `.FAILED` marker was written. Four processes and
their parent dying in the same second points to something outside the jobs, but the chain's
stdout was never redirected to a file, so nothing recorded it.

## What this state cost

The four worker `STATUS.json` files still said `"running"` and two claims named driver pid
2870646, long dead. Nothing distinguishes that from a live run except the dead pid, so no driver
would ever touch these cells again, and the block stayed at zero evaluations from 2026-11-29
until this was found. In the paper, the VarTrace 520M spectral arms `p=0.5` and `p=1` rest on a
single block because of it.

## Why the partial checkpoints are archived rather than resumed

Each of the four run directories held 27 GB: nine checkpoints, `weights-0020` through
`weights-0460`. The budget is 682 steps, so the final-step weights do not exist and no evaluation
ever ran; there is no `COMPLETE.json` and nothing that can enter a table.

They are not resumed either. `train_surface.py` is not bitwise reproducible -- it seeds the RNG
but never calls `torch.use_deterministic_algorithms()` and leaves cuDNN benchmarking on -- so a
fresh run is a valid run of the same configuration, not a continuation of this one. A cell's
weights, its dW spectra and its scores must all come from one execution. The six cells are
therefore re-run whole, and these checkpoints are kept only as the record of the lost attempt.

Everything here was moved, not deleted. The restart redirects its stdout to
`chain_h100_520m_vartrace_spectral_rest.out` so that a second death leaves evidence.
NOTE

for d in "$X"/workers/*/; do
  [ -d "$d" ] && mv "$d" "$DEAD/workers/$(basename "$d")"
done
for f in "$X"/workers/*.log; do
  [ -f "$f" ] && mv "$f" "$DEAD/workers/"
done
for f in "$X"/claims/*.json; do
  [ -f "$f" ] && mv "$f" "$DEAD/claims/"
done
[ -f "$X/driver_h100.log" ] && mv "$X/driver_h100.log" "$DEAD/driver_h100.log.empty"
for f in "$X"/RUN_STATE_*.json; do
  [ -f "$f" ] && mv "$f" "$DEAD/$(basename "$f").stalled"
done

# the partial run dirs: record what was there, then move them aside so the re-run starts clean.
# They stay on /dev/shm, which is 37% used, until the re-run has produced its own results.
for d in "$SHM"/*spectral*k0-o21; do
  [ -d "$d" ] || continue
  b=$(basename "$d")
  ls -l "$d" > "$DEAD/partial_runs/$b.listing.txt"
  cp "$d/recipe.json" "$DEAD/partial_runs/$b.recipe.json" 2>/dev/null
  cp "$d/metrics.jsonl" "$DEAD/partial_runs/$b.metrics.jsonl" 2>/dev/null
  mv "$d" "$SHM/stalled_20261201_$b"
done

echo
echo "=== after"
echo "  worker dirs : $(ls -d $X/workers/*/ 2>/dev/null | wc -l)"
echo "  claims      : $(ls $X/claims/*.json 2>/dev/null | wc -l)"
echo "  archived to : ${DEAD#$R/}"
echo "  partial runs moved aside on /dev/shm as stalled_20261201_*"
echo "=== ready; restart the chain next"
