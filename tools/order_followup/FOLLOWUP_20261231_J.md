# One further addition: runs trained to equal displacement, at four widths

Written on 2026-12-31. Parts A to I of [FOLLOWUP_20261229.md](FOLLOWUP_20261229.md), [FOLLOWUP_20261230.md](FOLLOWUP_20261230.md), [FOLLOWUP_20261230_FG.md](FOLLOWUP_20261230_FG.md) and [FOLLOWUP_20261230_HI.md](FOLLOWUP_20261230_HI.md) stay as registered. Part J adds training runs on the 300M base and on the AdamW-pretrained bases of 130M, 520M and 1.2B.

## What had been read when this was written

* The registered outputs of parts A to G, as returned up to commit `67116cc` of the results branch.
* From the returned `runs.csv` of parts C and F, the hidden displacement of every run at step 682. The first peak rates of part J at 300M come from these numbers, and the table below shows them. They are not registered readings of those parts.
* No generated solution of parts B, C, D, F or G.
* Nothing of parts H and I, which had not returned, and nothing of part J, which had no code, plan or run.

The hidden displacement of a run is the Frobenius norm of the difference between its 224 hidden matrices and those of the base.

Hidden displacement at step 682 in each training order and mirror of parts C and F, and the peak rate at which each cell would reach the displacement of its reference in the same order and mirror. The rate is interpolated between the two returned rates on either side, linearly in the logarithms.

| Order, mirror | AdamW 1e-4 | Muon 1e-3 | Muon to AdamW | p1 to AdamW | p05 to AdamW | p025 to AdamW | AdamW to Muon |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2026122801, 0 | 24.62 | 52.26 | 4.53e-4 | 4.11e-4 | 3.47e-4 | 3.27e-4 | 2.36e-4 |
| 2026122801, 1 | 24.56 | 51.79 | 4.53e-4 | 4.12e-4 | 3.46e-4 | 3.27e-4 | 2.32e-4 |
| 2026122802, 0 | 24.54 | 51.12 | 4.51e-4 | 4.08e-4 | 3.50e-4 | 3.29e-4 | 2.32e-4 |
| 2026122802, 1 | 24.19 | 51.12 | 4.43e-4 | 4.01e-4 | 3.45e-4 | 3.24e-4 | 2.32e-4 |

p1, p05 and p025 are the arms of part C that take Muon's Nesterov momentum at Muon's step length and flatten its singular values by the power 1, 0.5 and 0.25. p1 does not flatten them, and Muon flattens them fully.

The registered verdicts on Rebind that this file builds on:

* Part C, *step size*. At AdamW's displacement every arm of Muon's family lay below AdamW: muon −4.15 [−7.21, −1.42], p05 −2.81 [−5.26, −0.57], p1 −3.09 [−5.10, −1.21]. p1 minus muon was +1.05 [−1.19, +3.76].
* Part F, *distance*. AdamW's slope on log displacement was −8.84 [−14.55, −4.01]. Muon minus AdamW at the displacement of Muon at 1e-3 was −0.14 [−2.40, +1.87], and at the displacement of Muon at 5e-4 it was −3.18 [−5.76, −0.85].
* Part A, *replicated*. In the mean of 130M, 520M and 1.2B, at the rates of the 300M runs, a first half of training under Muon lowers Rebind at step 682 by 3.00 [−5.56, −1.45].

## What this leaves open

1. **No model has been trained to the displacement of the other optimizer.** Every comparison "at equal displacement" in parts C and F is a weighted mean of two runs at fixed peak rates, with weights that are linear in log displacement. Neither run sits at the displacement in question. In part C the Muon value at AdamW's displacement lies between the cells at 3e-4 and 5e-4, and the cell at 3e-4 ends at a Seen of 88: the three to four points that remain near AdamW's displacement lean on a cell that has not fit the task as well as the others.
2. **Every reading of displacement is on the 300M base.** Part A carried the switch of optimizers to three other widths and logged no displacement. Whether AdamW loses Rebind as it moves farther, and whether a difference remains at equal displacement, is not known at any other width. Fixed rates cannot be carried over for this: the displacement that a rate gives changes with the width, so a ladder that brackets the other optimizer at 300M need not do so elsewhere.

Part J answers both with one design.

## J. Runs that end at the displacement of the other optimizer

**Cells.** A unit is one training order in one mirror. In every unit two reference cells run first, the native cells of the earlier parts:

| Cell | Hidden optimizer | Peak rate |
|---|---|---|
| `adamw_ref` | AdamW | 1e-4 |
| `muon_ref` | Muon | 1e-3 |

A matched cell is then trained to the displacement of one of them:

| Cell | Hidden optimizer | Ends at the displacement of | Widths |
|---|---|---|---|
| `muon_at_adamw` | Muon | `adamw_ref` | all four |
| `p1_at_adamw` | p1 of part C | `adamw_ref` | all four |
| `p05_at_adamw` | p05 of part C | `adamw_ref` | 300M |
| `p025_at_adamw` | p025 of part C | `adamw_ref` | 300M |
| `adamw_at_muon` | AdamW | `muon_ref` | all four |

At 130M, 520M and 1.2B two cells at fixed rates are added, `adamw_lr2e-4` and `adamw_lr3e-4`, the two larger rates of AdamW in part F.

**The search.** A matched cell is a whole run of 682 updates, on the schedule, the data, the order and the seven readout steps of parts C and F. Only its peak rate differs from one run to the next. The run is repeated until its displacement at step 682 lies within 1% of that of its reference *in the same unit*. That run is the cell of the unit.

The peak rate of each run follows from displacements alone, by the rule in `ch_equal_rule.py`:

* The first run of the pilot unit, order 2026122801 in mirror 0, is at the registered first rate of the cell.
* With runs on both sides of the target, the next rate is interpolated between the two runs nearest the target, linearly in the logarithms of rate and displacement.
* With all runs on one side, the run whose rate lies farthest toward the target is moved along a power law in the rate. Its exponent is that of this run and the next one in rate if it lies in [0.5, 1.3]. Otherwise it is the exponent that the search of the pilot unit ended with, and 0.9 when there is none.
* If the displacement fell as the rate rose between the two runs nearest the target, the run nearest the target is moved by the same power law.
* Every other unit starts one such step away from the accepted run of the pilot unit, toward its own target. It starts at the registered first rate when the pilot unit has no accepted run.
* A rate never leaves the range from one third to three times the registered first rate. A search ends without a cell after five runs, when the rule gives a rate that was already run, or when a training fails numerically.

No readout enters the rule, and the plan of every width holds the digest of the file. The report recomputes every rate of every search from the displacements on record and stops when one differs. A run that is not accepted is never read, and its weights are deleted. A unit without an accepted run is left out of the contrasts of its cell and is listed.

**First rates.** At 300M they come from the table above. At the other widths they are the 300M rates moved on the assumption that Muon's displacement relative to AdamW's falls with the square root of the hidden size, rounded. No run of those widths has entered them, and the search corrects a first rate that is off.

| Cell | 130M | 300M | 520M | 1.2B |
|---|---:|---:|---:|---:|
| `muon_at_adamw` | 3.6e-4 | 4.5e-4 | 5.3e-4 | 6.6e-4 |
| `p1_at_adamw` | 3.3e-4 | 4.1e-4 | 4.8e-4 | 6.0e-4 |
| `p05_at_adamw` | | 3.47e-4 | | |
| `p025_at_adamw` | | 3.27e-4 | | |
| `adamw_at_muon` | 2.9e-4 | 2.33e-4 | 2.0e-4 | 1.6e-4 |

**Widths.** The bases are the four AdamW-pretrained checkpoints at the revisions pinned in `tools/math_cot_5pass/transfer_sources.json`, with hidden sizes 512, 768, 1024 and 1536. All have 32 layers, 224 hidden matrices and the same tokenizer. The recipe of the 300M runs is carried over unchanged, as in part A: a global batch of 64, taken in microbatches of 16, 16, 8 and 4, and the two native rates without tuning. The training data, the orders, the evaluation panels and the grid are those of the 300M switch at every width.

**Orders.** 300M runs the four orders of the 300M switch, 2026122801 to 2026122804, in both mirrors: eight units. The other widths run 2026122801 and 2026122802: four units each. The two further orders are an extension at those widths. It is not run unless it is asked for, and if it is run at a width, all of it is run before that width is read.

**Code.** Every run is a run of frozen code. AdamW and Muon go through `ch_rates.train` of part F, which logs the displacement of each hidden matrix. p1, p05 and p025 go through `ch_spectral.train` of part C. Both read the base through three names, and `ch_equal.bound` points these at the base and the microbatch of the plan for the length of one run. No file that an earlier plan hashes is changed.

**Kept.** The weights at step 682 of the two reference cells and of the accepted runs of `muon_at_adamw` and `adamw_at_muon` are kept. They are pairs of end points at equal displacement, for edits like those of part G.

**Budget.** 56 cells at 300M and 28 at each other width. The first rates at 300M are within about 2% of the table, so most searches there should take one or two runs. A search at another width starts from a first rate that no run supports and may take three or four in the pilot unit. About 70 runs are expected at 300M and 35 to 45 at each other width.

### Reading

Step 682, Rebind, with the 16 families as units, the two mirrors of an order averaged first and the intervals of the earlier parts. A star marks a cell trained to the displacement of the cell it is compared with.

| Contrast | Meaning |
|---|---|
| `near: muon* - adamw` | Muon against AdamW, both at the displacement of AdamW at 1e-4 |
| `near: p1* - adamw` | the unflattened update against AdamW at that displacement |
| `near: p1* - muon*` | what the flattening changes at that displacement |
| `far: muon - adamw*` | Muon against AdamW, both at the displacement of Muon at 1e-3 |
| `distance: adamw* - adamw` | what AdamW loses on its way to Muon's displacement |
| `distance: muon - muon*` | what Muon loses between AdamW's displacement and its own |
| `native: muon - adamw` | the difference at the native rates |
| `slope: adamw on log displacement` | Rebind of AdamW at 1e-4, 2e-4 and 3e-4 against log displacement, as in part F |

The native difference splits exactly in two ways, and each term is a difference between trained cells: `native` = `distance: adamw* - adamw` + `far: muon - adamw*` = `distance: muon - muon*` + `near: muon* - adamw`. The report prints both splits.

**Predictions**, each with the words of the earlier parts (supported; same direction, interval includes zero; opposite direction, interval includes zero; contradicted):

| | Contrast | Predicted sign | From |
|---|---|---|---|
| J1 | `near: muon* - adamw` | negative | part C, −4.15, and part F, −3.18, both interpolated |
| J2 | `distance: adamw* - adamw` | negative | the slope of part F |
| J3 | `near: p1* - adamw` | negative | part C, −3.09 |
| J4 | `distance: muon - muon*` | negative | Muon at 1e-3 against Muon at 5e-4 in part F |
| J5 | `slope: adamw on log displacement` | negative | part F. Read at the three new widths, since part F holds it at 300M |

`far: muon - adamw*`, `near: p1* - muon*`, the two further arms of the family against Muon and `native` carry no predicted sign. J1 and J2 are primary.

**Words of one width.** Four are registered.

* *Reading*, the words of part F, from J2 and J1: *distance and family* when both intervals lie below zero, *distance* when only that of J2 does, *family* when only that of J1 does, *neither shown* otherwise. "Family" here means that Muon trained to AdamW's displacement ends below AdamW.
* *Gap*: *deficit at both distances*, *deficit at AdamW's distance only*, *deficit at Muon's distance only* or *no deficit shown at equal displacement*, by whether the intervals of the near and the far contrast lie below zero.
* *Distance*: *both optimizers lose with distance*, *AdamW only*, *Muon only* or *not shown*, from J2 and J4.
* *Flattening*: *flattening costs* when the interval of `near: p1* - muon*` lies above zero, *flattening helps* when it lies below, *no effect of flattening shown* otherwise.

A contrast whose cell has no accepted run in any order is *not readable*, and so is every word that needs it.

**What the reading of 300M decides.**

* *distance and family*: AdamW trained to Muon's displacement loses Rebind, and Muon trained to AdamW's displacement still ends below AdamW. The account of parts C and F holds with trained models, and the interpolated values are replaced by these.
* *distance*: AdamW loses Rebind with displacement, and no difference is shown where both are trained to AdamW's displacement. The three to four points of parts C and F then came from interpolating through a cell that had not fit, and the account reduces to displacement.
* *family*: Muon ends below AdamW at equal displacement, and AdamW does not lose Rebind when it is trained as far as Muon. This would contradict part F.
* *neither shown*: the runs do not separate the two.

The gap, distance and flattening words say at which of the two displacements a difference lies and whether part C's finding on the spectrum holds with trained models. They do not change the reading.

**Widths together.** 130M, 520M and 1.2B are also read as the mean of their contrasts over the orders that all three have. With the rule of part A on J1 and J2: *replicated* when both are supported in the mean and neither is contradicted at any of the three widths, *not replicated* when either lies in the opposite direction in the mean, *partial* otherwise. 300M is read on its own and does not enter the mean: its first rates come from results that had been read.

The displacement of Muon at 1e-3 relative to that of AdamW at 1e-4, and the native difference in Rebind, are reported for each width next to each other. Four widths do not carry a test of a relation between the two, and none is registered.

**Fit.** Seen is shown for every cell. A cell whose Seen is under 80 is flagged: its Rebind is not a reading at equal fit. Every contrast is also written for Seen and for Rebind minus Seen. Neutral C and the class of part E are shown next to Rebind with the same words, as in part F.

### What is not claimed

* Only the displacement at step 682 is matched, as one number over the 224 hidden matrices. The path to it, its split over the matrices and the displacement of the other parameters are not. The split over the matrices is on record for AdamW and Muon.
* "Equal" means within 1% of the reference of the same unit. The report lists the ratio of every accepted run.
* A matched cell runs at a rate that nobody chose for its fit. Whether it fits as well as its reference is read from Seen, not assumed.
* The reference cells at 300M repeat cells of parts C, D and F on the same machine, where training repeats almost bit for bit. They are not independent replications of those cells.
* The rates at the other widths are those of the 300M runs. A width at which they do not fit is reported as such.
* The number of runs of a search depends on displacements only, so the choice of the run that is read cannot depend on what it is read for.

## Commands

The roots `Q`, `T` and `S` are those of the earlier parts. `J` is the root of this part, with one folder per width.

```
python -m unittest tools.order_followup.test_ch_equal
python -m tools.order_followup.ch_equal prepare --size 300m 130m 520m 1.2b
python -m tools.order_followup.ch_equal smoke --size 300m 130m 520m 1.2b
python -m tools.order_followup.ch_equal worker --size 300m 130m 520m 1.2b      # one per GPU
python -m tools.order_followup.ch_equal status --size 300m 130m 520m 1.2b
python -m tools.order_followup.ch_equal_report --root 300m=$J/300m --root 130m=$J/130m \
    --root 520m=$J/520m --root 1.2b=$J/1.2b --out DIR
```

Every action takes one width or several. `prepare` downloads the base of a width at its pinned revision, checks every file against its registered digest and writes the plan. A worker takes one task at a time from the first width in its list that has one ready: the reference cells first, then the searches of the pilot unit, then the other units. A task that waits for a run held by another worker is taken up when that run is done, and the worker turns to the next width in the meantime. `--blocks extra` runs the extension of a width, and `--no-weights` keeps no end point. The report reads a width that is not complete and says so.

## Files

`ch_equal_rule.py` holds the rule, `ch_equal.py` the tasks, the binding and the queue, `ch_equal_report.py` the reading and `test_ch_equal.py` the checks: the rule, the queue against a displacement law, the frozen runners on a toy model through the binding of another width, and the report on roots written in the format of the runs.
