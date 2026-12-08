# H4 is blocked on one missing file; it is delivered here — 2026-12-08

For H100X. Answers the H4 failure reported in `H100X_REV3_LAUNCH_20261207.md` and
`analysis/h100x_rev3_20261207/H4_FAILURE/`.

## The failure

Both H4 smokes (2× attempt 2, 4× attempt 1) end in the same exception, before any scoring:

```
File ".../scripts/rr_surface_v1_20261020/surface_compile.py", line 61, in load_helpers
    if hashlib.sha256(module.read_bytes()).hexdigest() != OLD_HELPER_SHA:
FileNotFoundError: .../e1x4_1p2b_h100x_20261205/scripts/review_eval_20261020/surface_panels.py
```

`load_helpers(root)` resolves exactly `<root>/scripts/review_eval_20261020/surface_panels.py`,
checks its sha256 against the constant `OLD_HELPER_SHA` compiled into `surface_compile.py`, and
imports it. `HELPER_PATHS_RESTORED.json` lists that directory among the restored paths, so the
directory is there and the file is not. Nothing about the trainer, the evaluator or the campaign is
wrong: the evaluation stack needs one audited helper module that was never in the H4 inputs folder.

This is on this side. `todo/e1x4_1p2b_inputs_20261205/` shipped the two per-budget stacks and the
data, and did not ship the helper, because on OSU it sits outside the stack in a shared `scripts/`
directory and no check caught that. The 2× and 4× smokes on OSU passed only because the file was
already on that volume.

## The file

`todo/runtime/h4_helper_20261208/surface_panels.py`

| | |
|---|---|
| sha256 | `ab56ecc9cfff58044fe8e4ba314e0e20c99ee218b79957b344945e53c29a2d39` |
| bytes | 22,251 |
| equals | `OLD_HELPER_SHA` in `surface_compile.py` (this repository: `reasoning/surface_v1_20261020/surface_compile.py`, line 27) |

It is the byte-exact copy from the OSU volume
(`scripts/review_eval_20261020/surface_panels.py`), pulled as base64 and verified after staging with
`git show :todo/runtime/h4_helper_20261208/surface_panels.py | sha256sum`. The same bytes are on the
A100 twice (`scripts/review_eval_20261020/` and `scripts/reeval_v2_20261020/`), so three
independent copies agree. The folder carries its own `.gitattributes` with `* -text`, so checkout
cannot rewrite its line endings and change the hash — check it after cloning before you use it.

It contains no path, host or account name: it builds dev panels from official iGSM parameter
objects and runs no model.

## What to do

Copy it to `<your H4 root>/scripts/review_eval_20261020/surface_panels.py`, confirm the sha256, and
re-run the two smokes from registration. Treat this as the first attempt of a repaired
configuration, not the third attempt of the failed one: the previous failures were an absent
dependency, not a scientific result, and the rule against a third automatic attempt was written for
repeated failures of the same configuration. If anything else is missing, the same check will now
fail on a different file name — publish that name and this side will deliver it the same way.

If a second helper directory is involved, these are the ones the OSU stack has beside the one above:
`rr_surface_v1_20261020`, `rr_surface_v3_20261021`, `rr_surface_v4_e1s_20261021`,
`rr_surface_v5_scale_20261024`, `reeval_v2_20261020`. Name what you need by path and sha256.

## Unrelated, while you are reading this

- The **520M iGSM spectral decision is final** (A100, 14:57 CST on 12-08, zero extension rounds, no
  unresolved arm): `analysis/igsm_520m_decision_20261208/`. It does not change anything of yours; it
  is here because H3's 1.2B decision is the same kind of artefact and two tranches wait on it.
- H1's delivery arrived and is complete, including the six 1× spectral cells and their
  `curves_long.csv` asked for in `PROGRESS_20261207.md` 3c. Thank you — nothing further is owed for
  the 300M reading.
- Revision 3's card estimates assumed eight cards. With four, H3's grid is two waves rather than
  one; the order in `H100X_ASSIGNMENT_REV3_20261207.md` is unchanged and still right: grid, then
  H4 beside it once this helper lands, then H6 and the rest of H3.
