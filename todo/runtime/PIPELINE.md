# H100X acceptance supervisor

`h100x_pipeline.py` reads the actual campaign, worker status, all ten evaluations,
and final spectra for every expected cell. A missing registration remains pending;
an empty report tree cannot pass. The full check verifies the campaign hashes,
evaluation file hashes, and singular-value file hashes. Retried cells are listed
in `attempt_exceptions`; failed cells include their stage, return code, and last
50 log lines. This tool does not retry any cell or clear a failure marker.

Pass `--launch-receipt` with the root launch receipt. Every poll checks the
retention daemon PIDs and their exact command lines, and checks the retention
fatal sentinel. If retention fails, the supervisor sends `SIGSTOP` to the project
driver and chain launchers and writes `SAFETY_STOP.json`. Active workers are left
running. No automatic resume occurs. An absent chain with unfinished cells is
reported as failure. The receipt must be updated when an operator intentionally
restarts a daemon; old PIDs must not be reused blindly.

With `--package`, the supervisor invokes the host packager with the 400 MB limit.
It requires all target cells, both reproduction checks equal to zero, a clean ZIP
CRC test, matching internal and external scoring checks, matching manifest hashes,
and all final M/G1/G2 JSONL files. `--archive-repo` adds a private Hugging Face
dataset copy and downloads the pinned uploaded revision to verify its SHA256.
A companion ZIP preserves exact `DW_SPECTRA.json` and `DW_SIGMA.npz` bytes for
every required cell, with campaign identities, per-file hashes and CRC checks.
Both `OFFHOST_RECEIPT.json` and `SPECTRA_OFFHOST_RECEIPT.json` must verify before
full acceptance or task02 launch. Full acceptance also requires `--checkpoint-out`
pointing at the independent checkpoint uploader's work directory. It verifies
`<task>/CHECKPOINTS_RECEIPT.json` against the exact registered campaigns and every
per-cell manifest/receipt: 72 formal iGSM cells or 36 formal VarTrace cells.
Smoke checkpoints are excluded. Result ZIPs alone cannot complete acceptance.

The checkpoint uploader runs separately; this supervisor never starts it or
interrupts GPU workers because an upload is pending. With `--wait`, it checks
coverage at most once per minute and records
`LOCAL_CHECKS_PASS_PENDING_CHECKPOINT_ARCHIVE` until the receipts pass. Without
`--wait`, it returns 2 with the same pending evidence. An inconsistent receipt
produces `CHECKPOINT_ARCHIVE_FAILURE.json` and cannot start the next task.
Supply `HF_TOKEN` only in the process environment. The controller needs online
Hub access when it archives; do not set `HF_HUB_OFFLINE=1` for this process.

`--next-env` also requires `--next-out`, `--launch-receipt`, `--rescorer`,
`--package`, `--archive-repo`, and `--checkpoint-out`.
Only after task 01 has passed all checks and the off-host download is verified
does it launch the VarTrace chain, using the same chain script recorded in the
original launch receipt. It then replaces itself with a VarTrace supervisor in
the same PID, propagating `--checkpoint-out`. VarTrace additionally requires final valid-derivation rescoring
with zero conflicts and exactly the registered M/G1/G2 item counts for every
expected cell.

The main outputs are `PROGRESS.json`, `ACCEPTANCE.json`, the package ZIP and check,
and `OFFHOST_RECEIPT.json`. Failure outputs are `FAILURE_REPORT.json`,
`SAFETY_STOP.json`, `ARCHIVE_FAILURE.json`, or `CHECKPOINT_ARCHIVE_FAILURE.json`. A local check without verified
packaging and archive exits 2 and never reports completed acceptance.

Synthetic tests do not start campaign processes:

```bash
TMPDIR=/gemini/user/private \
  /gemini/user/private/RebindEval-assets/envs/rebind-h100x/bin/python \
  -I -B todo/runtime/test_h100x_pipeline.py -v
```
