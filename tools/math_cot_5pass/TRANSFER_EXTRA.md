# Incremental VarTrace transfer to GSM8K

This extension evaluates the 2-, 4- and 8-pass VarTrace checkpoints. Their step counts are 1,364, 2,728 and 5,456. It adds 48 checkpoints in 12 groups and 506,496 samples. It reads the pass-1 and base comparisons from the completed [41-state study](TRANSFER.md). The two directories together cover 89 states and 939,128 samples. The same official test set, prompt, eight draws, sampling parameters and scoring rules apply throughout.

## Locate the parent

Use a Linux checkout with the same Python and CUDA environment as [the original study](TRANSFER.md). Set `SRC="$PWD/tools/math_cot_5pass"`. Set `RUN` to the absolute path of the **original default 41-state study** outside the checkout. Set `EXT` to a separate, empty sibling path. Keep the original sources, replay weights, receipts and generations intact. An existing matching extension can resume in place. Check for live workers and pending allocations first.

```bash
set -euo pipefail
export SRC="$PWD/tools/math_cot_5pass"
export OMP_NUM_THREADS=4 RAYON_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
: "${RUN:?Set RUN to the parent directory}"
: "${EXT:?Set EXT to the extension directory}"
python -m unittest discover -s "$SRC" -p 'test_transfer*.py'
python "$SRC/transfer.py" plan
python "$SRC/transfer_extend.py" plan
```

If no parent exists, follow [TRANSFER.md](TRANSFER.md) for the default single-pass campaign first. For an existing parent use `python "$SRC/transfer.py" status "$RUN"`. Preserve active work. A prepared parent has a matching `READY.json` and protocol. The extension needs approximately 175 GB of additional storage, including 151.98 GB of published weights. Allow at least 395 GB total for both campaigns and extra room for the environment and caches. Use a connected CPU node to download files.

## Overlap downloads with the first study

Once the parent is prepared, this optional command downloads only the 48 new states and verifies their pinned files. It does not read unfinished predictions. It can be repeated after an interrupted download.

```bash
python "$SRC/transfer_extend.py" prefetch "$EXT" --parent "$RUN" --workers 4
```

Wait for prefetch to exit and for the parent's `DONE.json` and valid report. When scheduling the following jobs, make both prerequisites explicit. Where prefetch was omitted, prepare downloads the files. A successful prepare writes an extension protocol and `READY.json`. It checks all parent receipts and pins their digests.

```bash
python "$SRC/transfer_extend.py" prepare "$EXT" --parent "$RUN" --workers 4
```

## Run in an allocation

Use one persistent job with exactly eight visible GPUs on a single node. Keep the scheduler's mask. This launcher also produces the report.

```bash
python -u "$SRC/transfer_extend.py" run "$EXT" --gpus 8
```

For distributed allocations, use `python -u "$SRC/transfer_extend.py" worker "$EXT"` once per GPU, with a single visible GPU per process. All workers must see the same absolute paths on shared storage with reliable file locks. Run `python "$SRC/transfer_extend.py" report "$EXT"` after all workers have exited successfully. Check progress with `python "$SRC/transfer_extend.py" status "$EXT"`. A STOP file in EXT prevents new claims. Diagnose failures in the per-model logs and resume using the same code, environment, data and batch size after the previous workers have exited.

## Audit each study on CPU

Run each audit once its own outputs are complete. These read the raw samples and verify hashes. Redirect to new files outside the input runs. Set `OUT` to a writable reporting directory. The full audit can run concurrently with the extension's GPU evaluation.

```bash
: "${OUT:?Set OUT to a new reporting directory}"
mkdir -p "$OUT"
python "$SRC/transfer_audit.py" "$RUN" > "$OUT/parent_sensitivity.partial"
mv "$OUT/parent_sensitivity.partial" "$OUT/parent_sensitivity.json"
python "$SRC/transfer_audit.py" "$EXT" --extended > "$OUT/extension_sensitivity.partial"
mv "$OUT/extension_sensitivity.partial" "$OUT/extension_sensitivity.json"
```

The frozen scores remain primary. Compare them with a sensitivity score that stops at additional question headings and one that also counts truncated outputs as failures. Check format failures, extra headings, execution environments, and answers inside and outside the integer range 0 through 22. Extension sensitivity covers new states only. The parent audit covers the original states.

Keep each run's protocol, DONE file, report and group summaries. The extension's 16 reported groups include four pass-1 reference groups. Its DONE file counts only the 12 new groups. Report per-source AdamW and Muon pass@1, 2, 4 and 8, base comparisons, paired gaps and intervals. These are cross-task transfer measurements. Interpret comparisons across passes descriptively. Keep pretraining sources separate and keep raw generations and model files on the cluster.
