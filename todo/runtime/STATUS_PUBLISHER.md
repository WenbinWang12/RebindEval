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
  --checkout "$RESULTS/status-publisher-checkout" \
  --publish --watch
```

The recorded activation used PID **5534** and first published commit **d902aae**.
These identify that launch only; verify current process identity before restarting.
The earlier attempt lacked the inherited proxy SSH configuration and did not
publish. Do not launch a duplicate publisher or overwrite its ownership marker.

The watcher polls once per minute and publishes changed aggregate state every
30 minutes, plus terminal state immediately. It exits after terminal publication
or three consecutive publication failures. One-shot read-only inspection uses
the same command without `--checkout`, `--publish` and `--watch`.

Public output includes counts by task/block, active training steps, attempt and
stage counts, completed-cell median stage durations, campaign/package hashes,
and archive-verification booleans. Unmeasured `units_not_reproduced` and
`scoring_conflicts` remain `null`, never an assumed zero. Task 02 stays pending
until task 01 acceptance; task 03/04 completion is never inferred.

Raw paths, hostnames, logs, credentials and private HF repository IDs are omitted.
The publisher checks both persisted off-host receipts before reporting acceptance.
Git synchronization rebases only its own single-file status commits and refuses
unrelated local edits or conflicts. Eight synthetic/local-Git tests pass; they do
not contact GitHub or change experiment files.
