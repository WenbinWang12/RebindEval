# H100X retention adapter

This separate helper derives from the imported OSU `e4f_keep_spectra.py`.
It does not modify frozen trainer/evaluator or source helper files. The imported
`vtp_keep_export_spectra.py` still supplies the original spectra/export functions.
`RETENTION_PROVENANCE.json` records both source and derived SHA256 values.

Keep/work locks live in `/gemini/user/private/RebindEval-runtime-locks/`
as `e4f_keep_spectra_keep.lock` and `e4f_keep_spectra_work.lock`. Both tasks share
these locks. The adapter creates the directory if needed and does not use /tmp.

Start both processes before component cells complete, using the fixed Python:

```bash
PY=/gemini/user/private/RebindEval-assets/envs/rebind-h100x/bin/python
R=/gemini/user/private/RebindEval-frozen/project
G=/gemini/user/private/RebindEval
$PY -I -B "$G/todo/runtime/e4f_keep_spectra_h100x.py" --root "$R" --mode keep
$PY -I -B "$G/todo/runtime/e4f_keep_spectra_h100x.py" --root "$R" --mode work --threads 8
```

The launch supervisor must watch both processes and
`$R/reports/RR_E4F_20261121/RETENTION_H100X.FAILED.json`. Missing final weights,
exhausted attempts, or unexpected outer-loop errors write the first failure and
exit nonzero. Do not launch further cells after that signal or daemon death.
A pre-existing marker prevents startup and is never cleared by this helper.

Hard links are attempted once per preserved file. EPERM, EXDEV, EOPNOTSUPP,
ENOSYS or ENOENT falls back to an ordinary copy; ENOENT handles an evaluator
unlink between opening the source and linking its path. This is not another
filesystem probe.
Copy publication is atomic and only follows fsync plus full source/destination
SHA256 and size checks. An open source descriptor survives evaluator unlink.
Kept weights remain after spectra rather than being deleted. The helper writes
`KEEP_RECEIPT.json` and marks `DONE` only after successful analysis/export;
subsequent packaging and an off-host verified copy must precede manual cleanup.

The helper polls every 20 seconds for preservation and every 30 seconds for work,
as in the source. Check actual `KEEP_RECEIPT.json`, retained weights and spectra,
not just daemon liveness. The H100X chain does not delete training checkpoints,
including smoke checkpoints. This preserves the final-checkpoint fallback if a
scan misses the evaluation window or copying earlier cells delays a scan. Keep
all checkpoints and retained weights until full acceptance, packaging and a
verified off-host copy; cleanup is a separate manual step after those checks.
The supervisor must act on retention failure before allowing further launches.

`build_chain_adapter.py` reproduces the derived chain from the unchanged OSU
source and updates `HOST_RUNTIME_PROVENANCE.json`. `build_retention_adapter.py`
reproduces the retention helper and `RETENTION_PROVENANCE.json`. Neither builder
modifies campaign registrations or imported source files.
The derived chain refuses startup when any report-level `.FAILED` marker or its
own `.DONE` marker exists. It never clears those records to restart.

Run the small CPU/filesystem checks:

```bash
python3 -B todo/runtime/test_retention_adapter.py
python3 -B todo/runtime/test_chain_retention.py
```

They cover actual persistent-disk preservation, unlink before linking and during copy, interrupted
and corrupt copies, source mutation, no overwrite, the two-attempt ceiling,
missing weights, preserving the first fatal record and retaining completed-cell
checkpoints when the keep process has not yet opened them. No campaigns or GPUs are
used by these tests. They do not substitute for campaign acceptance.
