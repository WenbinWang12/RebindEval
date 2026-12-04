# Amendment: role-wise iGSM at 300M, 520M and 1.2B (2026-12-05)

Amends `designs_4scale/DESIGN_ROLEWISE_4SCALE.json` and follows `AMENDMENT_ROLEWISE_20261202.md`.
**Written before any role-wise cell above 130M is registered or trained.** No result at these scales
exists.

## Instruction

The 130M campaign was read on 2026-12-03: all four intervals cover zero, and held-out accuracy is
exactly 0% for both optimizers in most families, so the estimand is not identified there
(`ROLEWISE_READING_20261203.md`). The operator was asked on 2026-12-05 whether the larger scales
should still run, and answered:

> Role-wise大尺度做，H100不让，那个项目很快就会跑完，排着就行

So the 48 cells of the design file run. This sets aside one sentence of the 12-02 amendment, "If the
130M intervals cover zero, that is the result, and it will be reported as such rather than pursued
at larger scale." The 130M result stands as reported and is not revised by anything here.

## What runs

Unchanged from the design: 16 cells at each of 300M, 520M and 1.2B = sources A and M × {AdamW, Muon}
× four blocks (rotations k0 and k2 × order seeds 20261021 and 20261022); 682 steps of 64, tf32, the
ten E1 evaluation steps; the iGSM one-pass learning rates of each scale and source, not re-selected:

| scale | A AdamW | A Muon | M AdamW | M Muon |
|---|---|---|---|---|
| 300M | 3e-4 | 1e-3 | 1e-5 | 1e-4 |
| 520M | 3e-5 | 1e-3 | 1e-5 | 3e-4 |
| 1.2B | 3e-5 | 1e-3 | 1e-5 | 1e-4 |

**Data.** `data/rr_rolewise_v1`, the compilation the 130M campaign trained on (protocol
`RR-rolewise-v1`, name plan sha256 `7f00619c…`, manifest `status: pass`). Nothing is compiled again.
The rows do not depend on the model.

**Hosts.** The design names the A100 for these scales. Under the operator's allocation of
2026-12-05, 300M runs on the OSU H200 (GPUs 4–7) and 520M and 1.2B on the OSU H100. Each scale is one
campaign on one host class, so every AdamW/Muon pair is. The H100's cards are held by another chain
of the same account, which is not asked to give way; the queue waits.

## The runtime is assembled from registered files

`scripts/rr_rolewise_4scale_20261205/`, built by `build_rolewise_4scale_stack.py`:

| file | taken from | why |
|---|---|---|
| `train_surface.py`, `worker_e1.py`, `run_e1.py`, `smoke_summary_e1.py`, `surface_symbols.py`, `reuse/*` | `scripts/rr_e1x4_4scale_20261205`, byte-identical | the scale-study trainer (`RR-surface-v5-SCALE`) that ran the main experiment at these sizes |
| `surface_contract.py` | `scripts/rr_rolewise_20261202`, byte-identical (`a6fc24b3…`) | the 130M campaign's contract: the E1 contract with the protocol constant `RR-rolewise-v1` |
| `surface_eval_scale_opfix.py` | `scripts/rr_e1x4_4scale_20261205_e1long`, byte-identical (`b2c9f67b…`) | reads the protocol from the stack's contract; the base stack's copy hard-codes the E1 string |
| `prepare_rolewise_4scale.py`, `gate_rolewise_4scale.py`, `rolewise_smoke_check.py`, `prune_complete_cells.py` | new | register, gate, check, prune; none trains or scores |

No trainer, launcher, worker or scoring code is edited. `TRAINER_CODE_SHA256.json` is the base
stack's with the contract entry updated, so the trainer's start-up self-check verifies the role-wise
contract; `RUNTIME_PROVENANCE.json` lists every file with its source and sha256.

## Smoke and gate

One smoke per scale on its host class: two cells (M source, both optimizers, 0.3 × the registered
rate, block k0-o21, 4 steps, scored at steps 2 and 4), the shape of the E1X4 smokes, read by the
unmodified `smoke_summary_e1.py`.

`rolewise_smoke_check.py` then requires that the scale evaluator scored both role-wise probe units,
`<family>/G2_trained_pairs` and `<family>/G2_heldout_pairs`, with rows, for all ten primary families
at both steps. This is the one thing the E1X4 smokes could not show, and without it the registered
analysis would have nothing to read. It checks presence and row counts and reads no accuracy.

The main gate requires, at the same scale and on the same host class, a passing smoke summary of
this trainer and this contract and a passing role-wise smoke check. The scale is read from the
smoke's own campaign file, because the summary carries none.

## Checkpoints are deleted after scoring

The run roots are on a shared volume with about 850 GB free. A finished cell keeps one checkpoint,
about 6 GB at 300M and about four times that at 1.2B; 48 role-wise cells would add roughly 600 GB
next to the E1X4 campaigns. The role-wise design registers no use of the trained weights after
scoring: no dW spectrum, no export.

`prune_complete_cells.py` therefore deletes `checkpoint-*.pt` in a cell's run directory once its
`STATUS.json` says complete **and** all ten registered evaluation steps have a passing
`COMPLETE.json`. It runs beside the driver and makes one last pass when the driver is
gone. A failed or unfinished cell is never touched. Ledgers, metrics, recipe, run manifest and weights index are kept, and a receipt
with the file names, sizes and inodes is written to the worker directory. **A pruned cell cannot be
scored on anything new later.** The 130M campaign's checkpoints are untouched.

## State at writing (06:45 CST, 12-05)

Nothing is on the OSU volume as far as this side can tell: the one upload attempt, at about 06:20
CST, returned nothing, and both hosts timed out on the next try. To be confirmed at the next
connection. No stack is built, no campaign is registered, no cell has run.

The tools were rehearsed off the OSU hosts, in a scratch tree, with a stub in place of the driver
(`todo/runtime/rolewise_4scale_20261205_rehearsal/`; 41 checks, no GPU, no real data, a stand-in for
the 130M contract): the build, the six registrations (cells, blocks, rates, microbatch), the gate
and its refusals (no smoke, a smoke of another size, a smoke of another host class), the whole queue
with the unmodified `smoke_summary_e1.py` and `rolewise_primary.py`, a restart, a failing cell, and
evaluations that lack the held-out unit. The rehearsal cannot show that the scale trainer accepts
the role-wise data; that is what the smoke at each scale is for. Before the first registration the
registrar is still to be dry-run in scratch on the volume against the real manifest.

## Analyses

As registered on 2026-12-02, per scale and per source, with the unmodified `rolewise_primary.py` and
`rolewise_dose_response.py`: the primary contrast over the ten full-contrast families, the secondary
over the seven original-rule families, 2000-draw two-way cluster bootstrap, seed 20261121. With four
blocks instead of six the intervals will be wider than at 130M.

### A floor rule, registered now because it cannot be registered later

The 130M reading ended with: "Any restricted analysis needs its floor criterion registered first,
independently of the optimizer comparison." This is that registration. It was proposed by the
assistant, not asked for by the operator, and is recorded here before any run; the operator may
strike it before the first main campaign is read.

- A family is **floored** at a scale and source if `G2_heldout_pairs` has zero correct at step 682
  in every block for **both** optimizers. The criterion pools the two optimizers and is symmetric in
  them.
- Every reading reports the number of floored families beside the registered primary interval.
- If more than half of the ten primary families are floored at a scale and source, the primary
  interval is reported with the statement that the estimand is not identified there, as at 130M.
- Tertiary, and never in place of the primary: the same contrast over the primary families that are
  not floored, computed only if at least three remain.

No other subset will be introduced after the fact.
