# H100X assignment H7 — harder variant at 1.2B, family offset 32 (depth 10–13) — 2026-12-06

Adds to `H100X_ASSIGNMENT_20261205.md`; H1–H6 there are unchanged. Registration and reasons:
`AMENDMENT_VT3H_PRIMARY_AND_1P2B_D1013_20261206.md`.

**Revision 1, 12-06 04:15 CST.** The operator confirmed H7 after seeing that amendment's
correction, and ruled that neither 1.2B setting is primary in advance
(`AMENDMENT_VT3H_1P2B_TWO_SETTINGS_20261206.md`). One sentence under "Why" changed. Nothing in the
scope, the inputs or the steps changed.

## Why

The operator ruled on 12-06 that the harder variant is the primary reading and that 1.2B gets a
harder setting. Your offset-16 grid at 1.2B reads 84.1% (source A) and 82.8% (source M) Rebind
over the whole grid, mean over both optimizers: little room. The new setting is family offset 32,
query depth 10–13. It is the hardest setting the frozen evaluator can score.

The offset-16 grid you finished stands as registered. H7 adds a second 1.2B reading; it replaces
nothing. Which of the two leads in the paper is the operator's choice, made after both are read;
both are run and reported in full.

## Scope

| stage | cells | note |
|---|---:|---|
| smoke | 2, four steps each | fresh, on the offset-32 data |
| pilot | 4 | world 0, `anchor_unc`, both sources, both optimizers |
| grid | 48 | only after the pilot gate; at the setting the gate returns |

About 52 cells. Scaled from your offset-16 run with sequences a third longer, roughly 100 to 130
GPU-hours; that figure is soft.

**Place in the queue.** Smoke and pilot as soon as four cards are free. The grid goes ahead of
H3–H6 once the gate opens. H1 is not interrupted.

## Inputs

`todo/vt3h/d1013_1p2b_20261206/`, every file with size and sha256 in its `MANIFEST.json`, plus
the runtime you already hold from `todo/vt3h/harder_runtime_bundle/`.

| file | use |
|---|---|
| `DESIGN_VT3H_1P2B_D1013_20261206.json` | the design; pass it as `--design` |
| `make_vt3h_offset_registrar.py` | derives the offset-32 registrar |
| `data_sha256/rr_vartrace_v3_harder_d1013.sha256` | 156 data files as compiled on the A100 |
| `DATA_AUDIT_SUMMARY.json`, `compile/` | what the A100's compile and audit returned |
| `evidence/`, `tools/` | the blinded readings and token-length measurements behind the design |

## In order

1. Verify the folder against `MANIFEST.json`.
2. **Regenerate the data into its final path** with the bundle's `vt3h_generate.py`
   (sha256 `dd897aa3…`): `--world w --rotation w --seed 20261022 --family-offset 32` for w in 0,
   1, 2. Compare with the sha256 list: all 108 `.jsonl` files must match byte for byte.
   `manifest.json`, `DATA_AUDIT.json`, `eval_plan.json` and `PROBE_NOVELTY.json` may differ only
   where they record an absolute path. Anything else is a stop. Then `vt3_audit.py` on all 12
   regime-worlds, each `status: pass`.
3. **Derive the registrar** with the Python that runs the stack (3.12 or later):
   `python -I make_vt3h_offset_registrar.py <code dir>/prepare_vt3h_campaign.py <code dir>/prepare_vt3h32_campaign.py 32`.
   The result must hash to `d912abaab77e1bf47dab5db8d7f145c2cd75c25d8ca0006c9a93d1d8cadc3f7c`.
   It sits beside the offset-16 registrar and does not replace it. Cell ids then read
   `rrvt3h32-1p2b-…` and the study `RR-vartrace-v3-harder-depth10_13`.
4. **Smoke.** `prepare_vt3h32_campaign.py --task vt3 --size 1.2b --phase SMOKE --sources A`, report
   directory named `smoke*`; gate, drive, `smoke_summary_vt.py`. Do not rely on the offset-16
   smoke: these sequences are the longest this trainer has seen at 1.2B (prompt plus target up to
   398 tokens, against 306).
5. **Pilot.** `--phase PILOT`, one campaign per source, with **its own `--run-root` and report
   directory**. Gate, drive, wait for all four cells.
6. **Read the gate, blind:** `pilot_calibrate.py --read mean <pilot A> <pilot M>`, unmodified.
   Publish the tool's whole output in a note. Then apply the design's rule to its `GATE:` line:

   | `GATE:` | action |
   |---|---|
   | `accept` | run the grid at offset 32 |
   | `too_hard` | stop H7 and say so in a note. The fallback is offset 24; this side compiles and registers it and sends a hash list |
   | `too_easy` | run the grid at offset 32 and say so in the note |
   | `split` | stop; operator decision |

7. **Grid.** `--phase MAIN`, one campaign per source, a fresh `--run-root` that is **not** the
   pilot's. The grid trains all 48 cells; no pilot evaluation is reused. Worlds 0–2, world *w* on
   rotation *w*, order seed 20261022, the `_cov` regimes first. Publish both campaign sha256
   values when registered.
8. After registration check the learning rates, which come from the design file: A AdamW 3e-5,
   Muon 3e-4; M AdamW 3e-6, Muon 1e-4.

**Microbatch.** 16, as you registered for offset 16. If the longer sequences do not fit, say so in
a note; do not change it silently. The global batch is 64 either way.

**Checkpoints.** As for H2: archive to the public dataset under a new campaign-hash namespace.
Final-step weights of world 0 stay local until exported.

## Blinding and readings

- Do not compute or look at any per-optimizer number of the pilot. The gate tool prints one mean
  per source and nothing else.
- **Please say in your next note whether a per-optimizer comparison of the 1.2B offset-16 grid has
  already been computed or looked at on H100X.** Either answer is fine; it has to be on record.
- **Do not read the optimizer contrast of the 1.2B offset-16 grid until step 6 is done.** After
  that it may be read, on H100X, because the per-item files are there: the unmodified
  `vt3_analyze.py` (sha256 `caa92e51…`) with `--rescore` pointing at
  `todo/vt3h/coverage_runtime_bundle/rescore/vt_rescore.py` (`7019dec4…`), one campaign per
  source. Publish `VT3_RESULTS.md` and `VT3_RESULTS.json` for each.
- The offset-32 grid is read the same way once both of its sources are complete.
- Keep the per-item evaluation files of every cell of both settings until both readings are
  published.

## Done when

Four pilot cells and 48 grid cells with ten passing evaluation steps each; the gate output
published; a package under 30 MB on the public dataset (`CAMPAIGN.json`, every
`workers/<cell>/STATUS.json`, every `evaluations/<cell>/step*/COMPLETE.json`, the 12
`DATA_AUDIT.json`, the provenance file) with a read-back receipt; `VT3_RESULTS` for both 1.2B
settings in `analysis/`.

If H100X cannot take H7, say so in a status file. No other host has the disk for 1.2B.
