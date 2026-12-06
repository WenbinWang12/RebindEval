# Amendment: the role-wise smoke check is replaced (2026-12-06)

Amends the section "Smoke and gate" of `AMENDMENT_ROLEWISE_4SCALE_20261205.md`. **Written before any
role-wise cell above 130M has trained.** No main campaign is registered at any scale, and no result
at these scales exists.

## What happened

Both role-wise queues stopped at the role-wise smoke check on their first size:

| host | size | stopped (EST, 12-05) | CST, 12-06 | smoke campaign sha256 |
|---|---|---|---|---|
| h100 | 520m | 14:49:16 | 03:49 | `a2b41659…` |
| h200 | 300m | 15:25:23 | 04:25 | `edbbef2e…` |

In both, the two smoke cells trained their 4 steps and were scored at steps 2 and 4, the driver
ended `complete`, and the unmodified `smoke_summary_e1.py` wrote `status: pass`. Then
`rolewise_smoke_check.py` wrote `status: fail` with 80 problems, each of the form
`unit <family>/<panel> absent or empty`, and the queue stopped as it is built to. Nothing ran on the
permitted cards from then until this was found on the evening of 12-06 (CST), about 17 hours.

## Cause: the check asked a smoke for something a smoke does not produce

`worker_e1.py` passes `--limit-rows 8` to the evaluator in the SMOKE phase, and the evaluator scores
the first 8 rows of each probe file. `probe_G2.jsonl` has 512 rows, 16 per unit, so the 8 rows a
smoke scores all belong to one unit, `q0_f0/G2_trained_pairs`. Every scored step of every smoke
cell reports exactly that one unit with 8 rows.

The first check required both role-wise units with rows for all ten primary families at both steps.
No smoke of this trainer can satisfy that, at any scale. Nothing was wrong with the runs.

The error is in the check, and it was the assistant's. The rehearsal of 12-05 did not catch it
because its stand-in driver wrote full evaluations; it did not reproduce the row limit of the real
worker. The sentence of the 12-05 amendment "This is the one thing the E1X4 smokes could not show"
is right about what needs showing and wrong that a smoke can show it.

## The new check, `rolewise_smoke_check_v2.py`

What needs showing is unchanged: `rolewise_primary.py` reads
`summaries["G2"]["unit"]["<family>/G2_trained_pairs"]` and `["<family>/G2_heldout_pairs"]` from each
cell's final evaluation, so the scale evaluator must report those units under those names.
Version 2 establishes it in two parts:

1. **From the smoke.** At every scored step of every smoke cell, the units the evaluator reported
   for G2 are exactly the `probe_unit` values of the rows it scored (the first N rows of the
   registered G2 probe file, N being the evaluation's own row count), with the same row count per
   unit.
2. **From the registered probe file** (sha256 checked against the campaign): every one of the ten
   primary families has rows under both `<family>/G2_trained_pairs` and
   `<family>/G2_heldout_pairs`, and the file holds no unit outside the two panels. The main phase
   scores every row; the evaluator refuses `--limit-rows` outside SMOKE.

It reads unit names and row counts. It reads no accuracy. It writes `ROLEWISE_SMOKE_CHECK.json` in
the schema the unmodified gate reads (`status`, `campaign_sha256`), with `check_version: 2`, and
refuses to overwrite.

**What version 2 does not show.** No smoke scores a held-out row, so that the evaluator reports the
held-out unit rests on part 1 plus the evaluator's code: it takes the unit key from each row's
`probe_unit` field, with no list of known units. To close this without waiting sixteen cells,
`rolewise_first_eval_units.py` compares the units of the evaluations a main campaign has written so
far with the probe file (names and row counts only) and can be run while the campaign is in flight.
It is to be run at each scale once the first cell has an evaluation; if a unit is missing the queue
is stopped by hand.

## What is changed and what is not

* **The registered stack is untouched.** `scripts/rr_rolewise_4scale_20261205/` keeps its 17 files,
  whose hashes are in every campaign's `code_files` and are verified by the gate.
  `rolewise_smoke_check.py` (`6f26b99a…`) stays there, registered and no longer run.
* **Two new files beside the queue script**, in `scripts/rr_rolewise_4scale_20261205_queue/`, outside
  the registered stack: `rolewise_smoke_check_v2.py` (`5dee4d88…`) and `RUN_ROLEWISE_QUEUE_V2.sh`
  (`0688a12e…`). The queue differs from the installed one (`14d9f73d…`, kept) in the check it calls,
  one variable naming its own directory, its header and its first log line.
  `rolewise_first_eval_units.py` is placed there too; the queue does not call it.
* **The failed records are kept, under another name.** In each smoke directory
  `ROLEWISE_SMOKE_CHECK.json` (300m `464207de…`, 520m `794d3fd7…`) is renamed
  `ROLEWISE_SMOKE_CHECK.v1_failed_20261206.json`, byte for byte, with a note beside it. Version 2
  then writes its record under the name the gate reads and lists the renamed file under
  `supersedes`.
* **The smokes are not repeated.** They passed their summary; the version-2 record carries the same
  smoke campaign sha256. The queue skips a smoke whose summary and check both read `pass`.
* **The gate is unmodified.** It still requires, at the same scale and host class, a passing smoke
  summary of this trainer and contract and a `ROLEWISE_SMOKE_CHECK.json` with `status: pass` and the
  smoke campaign's sha256.
* **The smoke checkpoints** (11 GB at 300M, 16 GB at 520M) are pruned by the stack's
  `prune_complete_cells.py --smoke`, the step the queue would have taken after a passing check.
* The 1.2B smoke has not run. It will be checked by version 2 from the start.

The smoke evaluations were opened during the diagnosis. They are 4-step runs at 0.3 × the registered
rate scored on 8 rows of one unit; nothing about the optimizers can be read from them, and nothing
was.

## Dry run

Before anything was changed on the volume, version 2 was run from memory-disk scratch against the
two real smokes with `--out` pointing into the scratch: `status: pass` for both, 4 evaluations
checked each, 20 of 20 role-wise units present in the probe file (`79a729a2…`, 512 rows) with 16
rows per unit, and at each step `{"q0_f0/G2_trained_pairs": 8}` reported and expected. The scratch
was removed.

## Executed on the OSU volume, 2026-12-06 (21:59-22:04 CST; 08:59-09:04 EST)

Recorded after the fact. This file as written above (sha256 `245a6ec7…`) was placed in
`reports/RR_ROLEWISE_4SCALE_20261205/` before anything else was changed there.

* **Installed** beside the queue script, none overwriting anything: `rolewise_smoke_check_v2.py`
  (`5dee4d88…`), `RUN_ROLEWISE_QUEUE_V2.sh` (`0688a12e…`), `rolewise_first_eval_units.py`
  (`1f4fb791…`). The registered check (`6f26b99a…`) and the first queue script (`14d9f73d…`) hash as
  before.
* **Failed records renamed** after their sha256 was compared with the ones examined (300m
  `464207de…`, 520m `794d3fd7…`), a note placed beside each.
* **Version 2 run on both smokes**: `status: pass`, `check_version: 2`, the smoke campaign sha256
  (`edbbef2e…`, `a2b41659…`), `supersedes` naming the renamed file. Records `5b7107f1…` (300m) and
  `1a6c99ea…` (520m).
* **Smoke checkpoints pruned** by the stack's `prune_complete_cells.py --smoke`: two cells each,
  receipts written; the run roots went from 11 GB and 16 GB to under 1 MB each.
* **Queues started** with `nohup setsid`, appending to the logs of the first queues:

  | host | sizes | started (EST) | main campaign sha256 | state after start |
  |---|---|---|---|---|
  | h100 | 520m, then 1.2b | 08:59:27 | `d8226d8d…` | smoke skipped as passed; gate `pass`; two cells training on GPUs 0 and 1, the other two cards held by the account's other chain |
  | h200 | 300m | 09:03:41 | `4d1cca62…` | smoke skipped as passed; gate `pass`; four cells training on GPUs 4–7 |

* **`rolewise_first_eval_units.py` rehearsed** in memory-disk scratch against a scratch
  registration of the 300M main campaign: no evaluation yet → `none_yet`, exit 2; one evaluation
  with all 32 units of the probe file → `pass`; one without the held-out units → `fail`, naming
  them; refuses to overwrite its output. The scratch was removed. Run against the two live
  campaigns at 09:08 EST it reported `none_yet` for both. It has not yet passed on a real
  evaluation.
