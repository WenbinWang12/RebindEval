# Amendment: the role-wise 1.2B leg moves from the OSU H100 to the OSU H200 (2026-12-07)

Written before anything was registered or launched, as the standing rule requires. It changes
**where** sixteen already-designed cells run and nothing else: not the design, not the registered
stack, not the data, not the learning rates, not the analysis.

## What changes

`DESIGN_ROLEWISE_4SCALE.json` has 48 cells at 300M, 520M and 1.2B. The allocation of 2026-12-05
(`todo/SUMMARY_AND_ALLOCATION_20261205.md`, section 4) put 300M on the OSU H200 and **520M and
1.2B on the OSU H100**, and the two queues were started on 12-06 as

```
RUN_ROLEWISE_QUEUE_V2.sh h200 "300m"        RUN_ROLEWISE_QUEUE_V2.sh h100 "520m 1.2b"
```

From 2026-12-07 the 1.2B leg runs on the **H200** instead, as its own queue:

```
RUN_ROLEWISE_QUEUE_V2.sh h200 "1.2b"
```

## Why

The operator gave the A100 and the OSU H100 to the OSDI project on 12-06 and said on 12-07 that
OSDI now has them and that our remaining work should be queued on the OSU cards and the A100. The
two hosts are yielded through the per-GPU locks our own drivers honour, so our queues there simply
wait:

| host | our cards | state at 2026-12-07 01:30 CST | frees |
|---|---|---|---|
| A100 | 4–7 | all four locks held for OSDI; VT3H 520M M waiting at 12/24 | up to 30 h from 12-06 22:01 CST |
| OSU H100 | 0–3 | all four locks held for OSDI; role-wise 520M waiting at 2/16 | 21 h from 12-06 11:37 EST |
| OSU H200 | 4–7 | **ours and idle**; role-wise 300M at 15/16, one cell on GPU 5 | now |

So the only cards we may use are the H200's, and in about an hour they are all free with nothing
queued behind them. 1.2B is the one leg that can move without any cost:

- **Nothing of it has been registered on any host**, so no cell is run twice and no record is
  touched. 520M cannot move: its block k0-o21 from the AdamW source is already complete on the
  H100, and moving the rest would either split that unit across host classes or repeat two cells.
- **No unit is split.** The role-wise estimator is `D = G2_trained_pairs − G2_heldout_pairs` and the
  contrast is `D(Muon) − D(AdamW)` within one (source, block); all sixteen 1.2B cells stay on one
  host class, so every contrast is still within-class.
- The 1.2B models and the source manifest are on the volume both hosts share, and the registrar
  takes the host class as an argument (`--host h200`), so nothing in the stack changes. A dry run
  in scratch on the H200 registered the 1.2B smoke with the expected two cells, microbatch 4 and
  `hosts: {h200}` (campaign sha `b421d75f5172007a`, discarded with its scratch directory).

## How the 1.2B leg was taken off the H100 queue

The H100 queue is a `for size in 520m 1.2b` loop whose argument list cannot be changed in place.
Its process tree was

```
1171458  the loop                 <- only this was sent SIGTERM
1171545    run_one 520m E1        (kept)
1171546    prune_complete_cells   (kept; ends with 1171545)
1171547      run_e1.py driver     (kept)
```

Only the outer loop was signalled, so the 520M driver and its checkpoint pruner continue untouched
and the loop that would have started 1.2B is gone. **No cell was running on that host at the time**
(all four cards were held for OSDI), so nothing was interrupted and no campaign could fail closed.
The 520M leg therefore finishes exactly as registered, and only the queue's two closing log lines
are lost. A line recording this was appended to `queue_h100.log`.

## Disk

The volume is shared and 96% full (511 GB free at the time of writing). The queue checks free space
before each size and refuses to start 1.2B below 350 GB. In flight a 1.2B cell holds about 72 GB and
four run at once, so the H200 leg holds about 288 GB at its peak, and the pruner deletes a cell's
checkpoints once it is complete and all ten steps are scored. If the H100's 520M leg resumes while
1.2B is still running, the two together hold about 410 GB of the 511 GB. **This is the one real risk
of the move** and it is worth watching; if the volume gets tight, holding
`/tmp/rr_surface_gpu6.lock` and `gpu7.lock` on the H200 by hand caps the 1.2B leg at two cells in
flight without touching any campaign.

## What is not changed

The registered stack `scripts/rr_rolewise_4scale_20261205` (contract `a6fc24b3…`), the gate, the
version-2 smoke check, the data compilation `data/rr_rolewise_v1`, the learning-rate table and the
reading rule in `todo/AMENDMENT_ROLEWISE_4SCALE_20261205.md` all stand. The 1.2B leg still runs its
own smoke, its own gate and the version-2 smoke check before the main campaign, as every other size
does.

## Executed (recorded after the fact, 2026-12-07 13:55 CST)

This file as written above (sha256 `cf0e8657…`, 4637 bytes) was placed in
`reports/RR_ROLEWISE_4SCALE_20261205/` at 12:34 EST on 12-06, before the H100 loop was signalled and
before anything of 1.2B was registered. Times below are the OSU hosts' (EST = CST − 13 h).

| step | time (EST, 12-06) | record |
|---|---|---|
| H100 loop signalled; 520M driver and pruner left running | 12:34:54 | line in `queue_h100.log` |
| waiter `rolewise_1p2b_wait_20261207.sh` started on the H200 (sha256 `60288297…`) | 12:35:28 | `queue_h200_1p2b_wait.log` |
| 300M queue ended, `RUN_ROLEWISE_QUEUE_V2.sh h200 "1.2b"` took over | 12:49:28 | space check 529 GB free against 350 GB |
| smoke registered and run, 2 cells | 12:49:29–13:06:06 | campaign `67e34af3…`; smoke summary `pass`; version-2 smoke check `pass` |
| main campaign registered, gate `pass`, launched | 13:06:09 | campaign `789c6499…`, 16 cells, host class h200, microbatch 4 |
| main campaign complete | 22:19:12 | driver rc 0; 16 of 16 cells complete; ten passing evaluation steps per cell |
| checkpoints pruned | 22:19:12 | 16 of 16 cells |

* `rolewise_first_eval_units.py` on the main campaign (run 2026-12-07 00:47 EST): `pass`, 160
  evaluations in 16 cells, all 32 units present with 16 rows each, so the held-out units were scored
  at 1.2B as at the other sizes.
* The disk risk named above did not materialise: 529 GB free at the start of the leg, 460 GB after it
  with the H100's 520M leg at 15 of 16.
* The 520M leg on the H100 resumed by itself when its cards were returned and stood at 15 of 16 at
  00:53 EST on 12-07, the last cell being scored. Its queue's two closing log lines will be missing,
  as said above; the campaign's own `RUN_STATE` and the cells' `STATUS.json` are the record.
* Read on 2026-12-07 with the registered readers: `todo/ROLEWISE_300M_1P2B_READING_20261207.md`.
