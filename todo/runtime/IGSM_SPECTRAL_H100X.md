# Prepared iGSM spectral orchestration

`igsm_spectral_h100x.py` is a separate orchestration file. It never replaces the
imported registrar, driver, worker, gate, trainer, selector module or S evaluator.
The default invocation is a read-only preflight; `--execute` is required for
registration and GPU work. No actual spectral campaign has tested this runner.
The source correction in `todo/08_ANSWER_TO_TASK03_REQUEST.md` changes the
starting scale: **only a new 300M grid is supported**. Existing E4S 130M results
already fill the paper's 130M column; they are a CPU known-answer check, not a
request for another 130M GPU grid.

Source inputs are still required. The corrected plan requires reproducing the
historical E4S 130M decision from its actual grid, chosen rates and scores before
registering anything at 300M. No E4S source-format adapter or production PASS
receipt has been fabricated. The historical campaign/decision/score payloads
must arrive before that adapter can be written against their actual format.
The 130M component-template panel omission is no longer a reason to build a
new 130M spectral template. The reviewed 300M template must itself freeze its
selection panel and supporting files. The original
scale-study S-opfix evaluator also requires its `/home/wenbin/Muon_reasoning`
root alias to resolve to the imported project; preflight refuses an unavailable
or different root. It does not create aliases or silently change evaluators.

Supply the reviewed values explicitly:

```bash
PY=/gemini/user/private/RebindEval-assets/envs/rebind-h100x/bin/python
G=/gemini/user/private/RebindEval
R=/gemini/user/private/RebindEval-frozen/project

"$PY" -I -B "$G/todo/runtime/igsm_spectral_h100x.py" \
  --root "$R" --size 300m --template "$REVIEWED_TEMPLATE" \
  --code-dir "$REVIEWED_E4F_CODE" --microbatch "$REVIEWED_MICROBATCH" \
  --run-root /gemini/user/private/RebindEval-runs/igsm/300m \
  --registrar "$R/scripts/rr_e4f_stage_tools_20261121/prepare_e4f_campaign.py" \
  --s-evaluator "$ORIGINAL_S_OPFIX" --s-evaluator-sha256 "$SOURCE_S_OPFIX_SHA256" \
  --selector "$G/todo/runtime/e4f_select_spectral_lr.py" \
  --historical-130m-check "$GENUINE_E4S_REPRODUCTION_RECEIPT" \
  --historical-130m-check-sha256 "$REPRODUCTION_RECEIPT_SHA256" \
  --amendment "$DATED_SPECTRAL_AMENDMENT" --python "$PY"
```

Only after source review and tasks 01/02 pass full acceptance, append:

```bash
  --execute \
  --task01-acceptance /gemini/user/private/RebindEval-results/igsm_20261128/ACCEPTANCE.json \
  --task02-acceptance /gemini/user/private/RebindEval-results/vartrace_20261128/ACCEPTANCE.json \
  --launch-receipt "$CURRENT_RETENTION_LAUNCH_RECEIPT"
```

The priority check requires all 72/36 cells, all registered evaluations, spectra,
and both independently verified private archive receipts. Existing `.FAILED`
markers or unhealthy retention stop further launches. The original iGSM smoke
gate/summary run before the grid. The registrar's k0-o22 assertion is unchanged.
The initial grid has 16 cells; subsequent points come only from the new selector,
with at most three extension rounds. All checkpoints remain on permanent disk.

After a campaign finishes training and its ten evaluation steps, S lanes use
all available GPUs under the same persistent GPU locks as the main workers.
Each lane acquires its lock before checking that memory use is below 1 GiB.
It executes the explicit original S-opfix script and records the command's
status, return code, elapsed time and hashed result files. The runner verifies
panel/checkpoint identity, full row coverage and unit-macro scoring before
selection. Failures stop new lanes; active lanes finish while holding their
locks. Failed or partial attempts require review and are never retried or reset
automatically. Historical markers are never removed.

Outputs include immutable per-round decisions, the final decision, per-case
statuses and `H100X_SPECTRAL_GRID_REPORT.json` with training, ordinary evaluation
and S evaluation seconds for every cell. `GRID_COMPLETE` is not overall task
acceptance: at least some cases must be final, results still need packaging and
verified off-host copies, and 300M cost must be measured and reported alongside
the source's historical 130M timing evidence. New 130M grids and 520M/1.2B grids
are intentionally unavailable in this runner. Running selected rates
on the other blocks also remains a separate, reviewed step.

The historical reproduction receipt is an explicit consumer contract for the
future source-format adapter, **not existing experimental evidence**. It must
have schema `igsm-e4s-130m-known-answer-v1`, status `PASS`, task `igsm`, size
`130m`, experiment `E4S`, mode `cpu_known_answer`, zero `gpu_attempts`, and the
exact derived `selector_sha256`. Its `inputs` list records `path`, `sha256` and
`role`, including `historical_grid`, `historical_decision` and
`historical_scores`. `source_receipt`, `adapter` and `result` each identify a
real file by path and SHA256. The result file records all four source/arm
`expected_lrs` and `reproduced_lrs` plus an empty `mismatches` list. All four
finite positive learning rates must agree exactly, and every referenced byte
hash is rechecked before registration. A changed selector invalidates the
receipt. Summary table accuracies or ordinary E1 optimizer rates alone cannot
satisfy this prerequisite. No producer is implemented until the historical
source format can be inspected and its selection semantics verified.

CPU/filesystem tests use synthetic results and mocked GPU queries/processes:

```bash
TMPDIR=/gemini/user/private/RebindEval-assets/tmp \
  "$PY" -I -B "$G/todo/runtime/test_igsm_spectral_h100x.py" -v
```

Ten tests cover prerequisite receipts, missing/unregistered panels, nonexecuting
ROOT inspection, bounded extensions, full S row/score verification, holding the
GPU lock before the idle check, checkpoint retention, and failure history without
automatic retry. They also reject new 130M runs, changed historical inputs or
selectors, mismatched reproduced rates and receipts lacking actual grid/score
evidence. They do not claim production acceptance.
