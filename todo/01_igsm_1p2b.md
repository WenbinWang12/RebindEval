# 01 — iGSM 1.2B component arms, blocks k0-o22 and k2-o22

**72 cells, about 131 GPU-hours, roughly 17 hours on eight H100s.**
Prerequisite: `00_BOOTSTRAP.md` passed and `HOST_FACTS.md` is committed.

## Goal

Fill the 1.2B column of Table `tab:igsmcomp` (appendix, "Update-Level Interventions"). That column is
today **entirely dashes**. Block k0-o21 is complete on OSU h100 and k2-o21 is running there; these
two blocks are the rest of it, and they are the part that is queued deepest on the h200 backlog.

With all four blocks the 1.2B column can carry the same reading the other scales do: the sign and
size of the slope of Rebind on the Muon share. Two blocks would already let the column exist, which
is why these two are worth 131 GPU-hours.

## Why this is the right thing for this machine

Both blocks are at **zero completed cells**. That is what makes them movable at all — the design
requires every arm of a block to run on one host class, so a block that has already run cells cannot
be split without breaking the contrasts inside it. These two have run nothing.

They are also the deepest items in the h200 queue: VarTrace 1.2B k0-o22 (33 cells left) and k2-o22
(36) come first, then these. At the one GPU our project actually had on h200 on 11-27, these two
blocks alone were more than five days away.

## What you must do before registering: write the amendment

These two blocks already have a `CAMPAIGN.json` on the OSU storage, registered 2026-11-25 for host
class `h200` (`AMENDMENT_E4F_1P2B_20261125.md`). Running them here means that registration is
replaced by one naming `h100x`, and that **changes `campaign_sha256`**. Changing a frozen
registration is allowed only before any run exists — which is the case here — and only with a dated
amendment written **first**.

Write `AMENDMENT_E4F_1P2B_H100X_<date>.md`, in the project folder and in
`reports/RR_E4F_20261121/` on the storage this machine uses, saying:

- which blocks move, from which host class to which, and that both are at zero completed cells;
- **why**: the measured h200 queue depth from `STATE_20261127.md`, with the numbers;
- what is unchanged: tf32, microbatch 4, 682 steps, the design's learning rates, arms, schedules,
  data, trainer and evaluator files, scoring, and the template
  `reports/RR_SURFACE_V5_SCALE_20261024/1.2b/e1/CAMPAIGN.json`;
- the new host class `h100x`, its hostname and GPUs, its torch/cuDNN versions, and whether they match
  the A100's 2.5.1+cu121 / 9.1.0;
- that the OSU chain `h200_1p2b_igsm` must be stopped for these two items, and how (below).

Follow the shape of `AMENDMENT_E4F_A800_20261125.md` in this repo. It is the same situation.

## Stop the OSU chain for these blocks first

If both hosts could register the same block, two campaigns for one block would exist and neither
would be the run of record. H100X does **not** share OSU storage: registering `h100x` on H100X
does not change what h200 sees. Keep the OSU registrations as historical evidence and explicitly
release its queue items before creating the H100X registrations. Check the current process state;
do not kill a PID copied from an old log. See `H100X_SOURCE_HANDOFF_20261127.md` for the latest audit
and complete handoff rules. If a waiting wrapper still exists:

```bash
# on OSU h200, before registering anything here
R=/research/nfs_liu_1736/wang.21020/Muon_reasoning
pgrep -af "e4f_chain.sh|e4f_wait_then_chain.sh" | grep 1p2b_igsm   # find the waiting chain
# stop the chain shell itself, not a running worker: a killed worker leaves an incomplete
# run directory that blocks a rerun, and killing the shell mid-item can write a spurious .FAILED
kill <pid of the h200_1p2b_igsm chain or its wait wrapper>
echo "$(date '+%F %T %Z') stopped by the operator: blocks k0-o22 and k2-o22 move to host class h100x (AMENDMENT_...)" \
  >> $R/reports/RR_E4F_20261121/chain_h200_1p2b_igsm.log
```

`h200_1p2b_igsm` was **waiting**, not running, when this was written (its last log line was
`waiting for chain_h200_1p2b_vartrace.DONE`), so stopping it costs nothing. Check that is still true
before you kill it.

## Register and run

Env file: [`env/h100x_igsm_1p2b.env`](env/h100x_igsm_1p2b.env). Fill in the four values marked
`FILL`, copy it to `scripts/rr_e4f_stage_tools_20261121/` on this machine, then:

```bash
R=<project root>
T=$R/scripts/rr_e4f_stage_tools_20261121
ls $R/reports/RR_E4F_20261121/*.FAILED 2>/dev/null   # must print nothing

cd $T && nohup setsid bash $T/e4f_chain.sh $T/h100x_igsm_1p2b.env \
    >> $R/reports/RR_E4F_20261121/chain_h100x_igsm_1p2b.out 2>&1 < /dev/null &
```

The ssh call will appear to hang and then time out — that is `setsid` doing its job; the process
survives. Confirm from a **second** connection:

```bash
tail -5 $R/reports/RR_E4F_20261121/chain_h100x_igsm_1p2b.log
pgrep -c -f "worker_e1.py --campaign"
nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader
```

The chain registers each block, runs the host-class smoke the first time, then starts the driver,
which keeps as many cells running as there are free GPUs.

## Eight GPUs, two blocks

The env file lists both blocks as items and the chain runs them in order, each using all eight GPUs.
That is the simple arrangement and the right one: a block's 36 cells are independent, 36 does not
divide 8 evenly, and running one block at a time keeps `RUN_STATE_h100x.json` readable.

Do **not** split the eight GPUs into two chains of four to run both blocks at once. It finishes no
sooner (the work is the same 72 cells) and it doubles the number of ways a partial failure can leave
the record ambiguous.

## While it runs

Start the weights/spectra daemon, which is CPU-only and must be running **before** cells complete —
it hard-links the final weights before retention deletes them:

```bash
cd $T && nohup setsid $PY -I e4f_keep_spectra.py --root $R --mode keep > /dev/null 2>&1 < /dev/null &
cd $T && nohup setsid $PY -I e4f_keep_spectra.py --root $R --mode work --threads 8 > /dev/null 2>&1 < /dev/null &
```

Check progress with the count of `COMPLETE.json` at step 682, not with the packager's CSVs (see the
data traps in `STATE_20261127.md`):

```bash
for b in k0-o22 k2-o22; do
  C=$R/reports/RR_E4F_20261121/igsm/1.2b/components/$b
  echo "$b $(find $C/evaluations -name COMPLETE.json -path '*step0682*' 2>/dev/null | wc -l)/36"
done
```

## Acceptance

Done when, for **each** of the two blocks:

- 36 of 36 cells have `status: "complete"` in `workers/<cell>/STATUS.json`, every one at `attempt: 1`
  (a cell at attempt 2 or more is worth a line in the report saying why);
- 36 final-step `COMPLETE.json` exist, and all 10 registered evaluation steps are scored for each;
- `reports/RR_E4F_20261121_DW_SPECTRA/igsm/1.2b/components/<block>/` holds 36 directories, each with
  `DW_SPECTRA.json` and `DW_SIGMA.npz`;
- a package built with
  ```bash
  python -I -B make_e4f_components_pkg_remote.py --profile <this host> --sizes 1.2b \
      --out <dir> --limit-mb 400 --name E4F_IGSM_1P2B_<date>
  ```
  reports **`units not reproduced 0`** and **`scoring conflicts 0`**, and `testzip` is clean.
  `--limit-mb 400` keeps the final-step per-item outputs; the 26 MB default drops them, and the
  VarTrace valid-derivation rescoring needs them. (`--profile` needs a case for this host added to
  `PROFILES` in that script — copy the `a800` entry and change the root and the path rewrites.)

Then pull the package off this machine and report the counts, the two check numbers, and the sha256.

## If a cell fails

Read `workers/<cell>/STATUS.json` for the failing stage and its return code, and the matching
`workers/<cell>-worker.*.log`. A cell that fails twice stops the block: **do not start a third
attempt and do not clear a `.FAILED` marker.** Report the cell, the stage, the return code and the
last 50 log lines, and stop. This has already cost this project a full day once — on 2026-11-25 a
single failed evaluation at `vartrace/520m/spectral_lr_x1/k0-o22` left a marker that five chains are
*still* waiting behind (`04_blocked_spectral_decision.md`).
