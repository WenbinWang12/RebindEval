# H100X status publisher

`publish_h100x_status.py` reads task 01/02 evidence and publishes only
`todo/H100X_LIVE_STATUS.json` to GitHub main. It uses a separate owned checkout at
`/gemini/user/private/RebindEval-results/status-publisher-checkout`; it never
changes the experiment or the primary Git checkout.

Activation on this host requires inheriting the primary checkout's SSH command,
which selects the existing key and proxy. Do not put credentials into the script
or a committed env file. The following command uses that existing configuration:

```bash
G=/gemini/user/private/RebindEval
R=/gemini/user/private/RebindEval-frozen/project
RESULTS=/gemini/user/private/RebindEval-results
PY=/gemini/user/private/RebindEval-assets/envs/rebind-h100x/bin/python
export GIT_SSH_COMMAND="$(git -C "$G" config --get core.sshCommand)"

"$PY" -I -B "$G/todo/runtime/publish_h100x_status.py" \
  --root "$R" \
  --igsm-out "$RESULTS/igsm_20261128" \
  --vartrace-out "$RESULTS/vartrace_20261128" \
  --launch-receipt /gemini/user/private/RebindEval-assets/H100X_LAUNCH_20261128.json \
  --checkpoint-out "$RESULTS/checkpoints_20261128" \
  --checkout "$RESULTS/status-publisher-checkout" \
  --publish --watch
```

The initial activation used PID **5534** and first published commit **d902aae**.
The checkpoint-aware reload used PID **7866**; the current launch receipt is the
authority for process identities. Verify those identities before restarting.
The earlier attempt lacked the inherited proxy SSH configuration and did not
publish. Do not launch a duplicate publisher or overwrite its ownership marker.

The watcher polls once per minute and publishes changed aggregate state every
30 minutes, plus terminal state immediately. It exits after terminal publication
or three consecutive publication failures. One-shot read-only inspection uses
the same command without `--checkout`, `--publish` and `--watch`.

Public output includes counts by task/block, active training steps, attempt and
stage counts, completed-cell median stage durations, campaign/package hashes,
and archive-verification booleans. Checkpoint progress reports each task's
required and verified formal-cell counts, unique checkpoint bytes, aggregate
receipt hash, and sanitized uploader state. An interrupted checkpoint upload
does not mark GPU work failed. Unmeasured `units_not_reproduced` and
`scoring_conflicts` remain `null`, never an assumed zero. Task 02 stays pending
until task 01 acceptance; task 03 completion is never inferred. Task 04 is labeled
`SOURCE_REPORTED_COMPLETE`, reflecting the source README's 2026-11-27 correction.

Raw paths, hostnames, logs, credentials and private HF repository IDs are omitted.
The publisher checks both persisted result/spectra off-host receipts and exact
formal checkpoint coverage before reporting acceptance. `--checkpoint-out` must
match the supervisor and uploader work directory. Missing checkpoint evidence or
an acceptance receipt that differs from current verified coverage prevents success.
Git synchronization rebases only its own single-file status commits and refuses
unrelated local edits or conflicts. Synthetic/local-Git tests do not contact GitHub
or change experiment files.
