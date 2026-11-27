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

Hard links are attempted once per preserved file. EPERM, EXDEV, EOPNOTSUPP or
ENOSYS falls back to an ordinary copy; this is not another filesystem probe.
Copy publication is atomic and only follows fsync plus full source/destination
SHA256 and size checks. An open source descriptor survives evaluator unlink.
Kept weights remain after spectra rather than being deleted. The helper writes
`KEEP_RECEIPT.json` and marks `DONE` only after successful analysis/export;
subsequent packaging and an off-host verified copy must precede manual cleanup.

The helper polls every 20 seconds for preservation and every 30 seconds for work,
as in the source. Check actual `KEEP_RECEIPT.json`, retained weights and spectra,
not just daemon liveness. The original chain still prunes training checkpoints;
its supervisor must act on retention failure before allowing further launches.

Run the small CPU/filesystem checks:

```bash
python3 -B todo/runtime/test_retention_adapter.py
```

They cover actual persistent-disk preservation, unlink during copy, interrupted
and corrupt copies, source mutation, no overwrite, the two-attempt ceiling,
missing weights and preserving the first fatal record. No campaigns or GPUs are
used by these tests. They do not substitute for campaign acceptance.
