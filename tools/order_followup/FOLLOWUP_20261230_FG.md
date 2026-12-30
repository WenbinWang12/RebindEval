# Two further additions: AdamW at larger rates, and edits of kept end points

Written on 2026-12-30, after the results of parts B and C came back. Parts A to E of [FOLLOWUP_20261229.md](FOLLOWUP_20261229.md) and [FOLLOWUP_20261230.md](FOLLOWUP_20261230.md) stay as registered. Part F adds 20 training runs. Part G adds no training: it edits the weights that part F keeps and evaluates them.

## What had been read when this was written

* Part A on all four widths, from the registered report: overall *replicated*.
* Of part E, prediction F1 on the 520M and 1.2B switch: *supported*, with an interval that only just excludes zero. Nothing of part E on the runs of parts B and C.
* The registered outputs of parts B and C, as returned at commit `d31a8d1` of the results branch. No generated solution of either part.
* Nothing of part D. No run of it had been returned.

The figures of part C that this file builds on, at step 682, mean of the four runs of a cell:

| Arm | Peak rate | Hidden displacement | Seen | Rebind | neutral C |
|---|---|---:|---:|---:|---:|
| adamw | 1e-4 | 24.48 | 97.0 | 12.30 | 5.38 |
| muon | 3e-4 | 17.35 | 88.2 | 6.84 | 5.86 |
| muon | 5e-4 | 26.75 | 94.7 | 8.50 | 5.53 |
| muon | 1e-3 | 51.55 | 95.7 | 5.27 | 3.71 |
| p1 | 3e-4 | 18.39 | 96.5 | 14.75 | 6.30 |
| p1 | 5e-4 | 29.58 | 94.5 | 5.57 | 4.42 |
| p1 | 1e-3 | 57.17 | 94.6 | 3.61 | 2.71 |

Part C returned the verdict *step size* on Rebind and on neutral C. Its slope on log displacement, averaged over muon, p05 and p1, was −6.44 [−11.90, −1.99] on Rebind. At AdamW's displacement the arms of Muon's family did not differ by spectrum in the registered sense, and each of them lay below AdamW: muon −4.15 [−7.21, −1.42], p05 −2.81 [−5.26, −0.57], p1 −3.09 [−5.10, −1.21].

## What this leaves open

1. **AdamW ran at one rate.** The slope of part C is a slope inside Muon's family. Nothing shows that AdamW loses Rebind when it moves farther, and nothing shows where AdamW would stand at the displacement of Muon at 1e-3. "Equal displacement" was read only at AdamW's end of the range, by interpolating Muon's family down to it.
2. **Where the end points differ.** Parts C and D change how the weights are moved. None of the parts says in which matrices the end point of Muon differs from that of AdamW in a way that matters for Rebind, or whether a longer path hurts because of its length or because of where it leads.

Part F answers the first. Part G answers the second on the end points of part F.

## F. AdamW at larger rates

**Cells.** One native hidden optimizer for all 682 steps on the single-cycle schedule of part C, 48 warmup steps and a cosine to 0.1. The auxiliary AdamW at 3e-5 is common.

| Cell | Hidden optimizer | Peak rate | In part C |
|---|---|---|---|
| `adamw@1e-4` | AdamW | 1e-4 | yes |
| `adamw@2e-4` | AdamW | 2e-4 | no |
| `adamw@3e-4` | AdamW | 3e-4 | no |
| `muon@5e-4` | Muon | 5e-4 | yes |
| `muon@1e-3` | Muon | 1e-3 | yes |

The two new rates were chosen from the displacements above, which grow almost in proportion to the rate: AdamW at 2e-4 should end near the displacement of Muon at 1e-3, and AdamW at 3e-4 beyond it. They are not tuned. The three cells of part C are run again, because training is not reproducible bit for bit and every contrast below is taken inside this root.

**Runs.** Five cells, the two orders of part C (2026122801 and 2026122802, one per rotation) and both mirrors: 20 runs of 682 updates on `OptimizerStudy/adamw_300m_4` ([ch_rates.py](ch_rates.py)). A run is estimated at 0.8 GPU hours, 16 in all.

**Readouts.** As in part C, at steps 155, 248, 341, 434, 527, 620 and 682: 256 Seen and 256 Rebind generations, the pair grid, training M on 256 monitor items and the hidden displacement, here also per matrix. The full grid is decoded at step 682. At step 682 a run also writes a singular-value summary of the displacement of every hidden matrix and keeps its whole state dictionary in FP32, 2.0 GB a run, unless it was started with `--no-weights`. A failure of either file is recorded and does not fail the run.

**A run whose training fails.** If the loss or the gradient of a run stops being finite, the run is recorded as failed, is not tried again, and the other runs go on. The report lists such runs. Any other error stops the worker and leaves the run to be taken again.

**Contrasts** at step 682. The family is the unit, the two mirrors of an order are averaged first, and the intervals are those of the file of 2026-12-29.

| Contrast | Definition |
|---|---|
| slope | Per run cell, the least-squares slope of the measure on the natural logarithm of the displacement across AdamW's three rates |
| gap at Muon's displacement | Muon at 1e-3 minus AdamW at the displacement of that Muon run. AdamW's value is interpolated linearly in log displacement between its rates of the same order and mirror |
| direct | `muon@1e-3` − `adamw@1e-4`, `muon@5e-4` − `adamw@1e-4`, `adamw@2e-4` − `adamw@1e-4`, `adamw@3e-4` − `adamw@1e-4`, `adamw@3e-4` − `adamw@2e-4`, `muon@1e-3` − `muon@5e-4` |

Nothing is extrapolated. If the displacement of a Muon run lies outside the range of the AdamW runs of its order and mirror, that run has no gap, and an order without both mirrors is left out.

**Predictions** on Rebind, with the words *supported* and *contradicted* of the file of 2026-12-29. They are numbered R so that they are not taken for F1 to F3 of part E.

| | Contrast | Predicted sign |
|---|---|---|
| R1 | slope | negative |
| R2 | gap at the displacement of Muon at 1e-3 | negative |
| R3 | `muon@5e-4` − `adamw@1e-4` | negative |
| R4 | `muon@1e-3` − `adamw@1e-4` | negative |

R3 and R4 repeat contrasts of part C, which gave −3.81 [−6.64, −1.27] and −7.03 [−12.40, −2.54]. R1 and R2 are new.

**Rule** on Rebind. "Below" refers to the whole 95% interval.

* **distance and family**: the slope is below zero and the gap is below zero.
* **family**: only the gap is.
* **distance**: only the slope is.
* **neither shown**: neither is.
* **not readable**: one of the two has no value.

**Substitutes, fixed here.** If the slope over three rates can be read in fewer orders than the slope over 1e-4 and 2e-4 alone, the latter takes its place. If the gap at Muon at 1e-3 can be read in fewer orders than the gap at Muon at 5e-4, the latter takes its place. The report says which contrasts the verdict was taken from. The gap at Muon at 5e-4 lies close to the contrast that part C already showed, so a verdict taken from it adds less.

**What the words would mean.** *Distance and family*: AdamW also loses Rebind when it moves farther, and at the same displacement Muon is still lower. The native gap then has two parts that can be sized, one by the slope and one by the gap. *Distance*: at Muon's displacement AdamW is as low as Muon. The gap of part C at AdamW's end of the range would then not carry over to Muon's end. *Family*: moving farther does not cost AdamW Rebind, so the slope of part C belongs to Muon's family and not to distance as such. In every case the word names what these runs show at these rates and no more.

The same rule is shown for neutral C, and for the class `as_given` of part E with the signs reversed. These two are shown and not registered.

**Equal fit and low fit.** The direct contrasts are also written where training M falls to 0.01, interpolated between readouts as in part C. The verdict is the one at step 682. A cell that ends with Seen under 80% is flagged next to the verdict: its Rebind is then not a reading at equal fit.

```bash
export R="$PWD/runs/rates_20261230"
python -m tools.order_followup.ch_rates prepare        # CPU with PyTorch, needs S
python -u -m tools.order_followup.ch_rates smoke       # one GPU: a few updates of AdamW at 3e-4 and Muon at 5e-4
python -u -m tools.order_followup.ch_rates worker      # one process per GPU
python -m tools.order_followup.ch_rates status
python -m tools.order_followup.ch_rates_report --root "$R" --out "$R/report"
python -m unittest tools.order_followup.test_ch_rates
```

`Q`, `T` and `S` are the inputs of parts B and C. A worker takes the five cells of one order and mirror before the next, the three cells that part G needs first. It saves every ten minutes and at every readout step, and can be stopped and started again at any time. The plan hashes `ch_rates.py`, `ch_swap.py` and `ch_swap_optim.py`. No file that an earlier plan hashes is changed. The report ([ch_rates_report.py](ch_rates_report.py)) reads the root through the registered collector of part C and needs NumPy only.

**Limits.** Two orders, one per rotation, so the intervals reflect families and not orders. Three rates of AdamW, the two new ones untuned. Displacement is one scalar summary of a path, and equal displacement does not mean equal trajectory. Interpolating between rates assumes the measure is close to linear in log displacement between neighbours. One base, one width, one schedule, the mixed design.

**Checked before any run.** The unit tests of [test_ch_rates.py](test_ch_rates.py). The schedule, the readout steps and the two orders equal those of part C, and the three shared cells carry its run keys. With a toy model in the real run loop, an AdamW cell and a Muon cell that are interrupted and resumed end on the same weights, bit for bit, as an uninterrupted run, at 66 updates and once at all 682. A failure to keep the weights or to compute the spectrum leaves the readouts in place. The queue records a failed training, goes on, retries nothing, and stops on any other error. The report was tested on synthetic tables for each word of the rule, for both substitutes, and for the case in which nothing can be read.

On inputs rebuilt by `ch_bootstrap`, `prepare` registered the 20 runs, and the smoke ran on a CPU with the real trainer, tokenizer and data and a random 32-layer model of width 16. The report ran on a root filled with packets of the 300M switch, from a directory and from a tar file, with a run left out and a run marked as failed. Its direct contrasts equalled the differences between the paths of the switch counted from the stored outputs. Those are numbers of the switch and say nothing about part F.

Not checked: any run on a GPU, the 300M weights, AdamW at the two new rates, the claiming of runs by several workers, run time, memory and disk use.

## G. Edits of the kept end points

Part G is registered here as a design. Its code is committed separately, before any kept weight file is loaded for an edit, and that commit states what had been read by then.

**Notation.** θ₀ is the base. A kept end point X holds, for each of the 224 hidden matrices *i*, a displacement Δ_X[*i*] from the base. All other parameters were trained by the auxiliary AdamW in every cell. An edited state is built from the base, one or two kept end points of the same order and mirror, and nothing else. No state is trained.

**Evaluation of a state.** The readout of a step before the last one in part F, on the panels of that order and mirror: 256 Seen and 256 Rebind generations, the pair grid and training M on 256 monitor items. The unedited end point is evaluated again in the same way. Every contrast below is taken between states evaluated here. The difference between this evaluation of an unedited end point and the readout its run stored at step 682 is printed for every run, and flagged if Seen or Rebind differs by more than one point.

**Pairs.** P1 is `adamw@1e-4` with `muon@1e-3`, the native pair. P2 is `adamw@1e-4` with `muon@5e-4`, whose displacements were close in part C. A is the AdamW end point of a pair and M its Muon end point.

### G1. Scaling the displacement

For each of the three cells `adamw@1e-4`, `muon@5e-4` and `muon@1e-3` and each run, the state θ₀ + α Δ_X on the hidden matrices with the other parameters of X, for α = 0.5, 0.75, 1 and 1.25. 48 evaluations, 12 of them the unedited end points.

**Rule** on Rebind, per cell. **overshoot**: at α = 0.75 or at α = 0.5, Rebind is above Rebind at α = 1, and Seen at that α is not under 80%. Otherwise **no overshoot shown**. "Above" refers to the whole 95% interval.

Shown next to it: every α with Seen, Rebind, neutral C, `as_given`, training M and the displacement, and `muon@1e-3` at α = 0.5 minus `adamw@1e-4` at α = 1, which compares the two at a similar distance from the base.

*Overshoot* would say that the end point lies too far along its own path: the same direction, taken less far, binds better. Without it, distance does not act along the path, and the slope of part C must come from where a longer path leads.

### G2. Exchange of the lengths

For each pair and run, two states. In `mdir_alen` every hidden matrix has the displacement of M rescaled to the Frobenius norm of the displacement of A, Δ_M[*i*] · ‖Δ_A[*i*]‖ / ‖Δ_M[*i*]‖, with the other parameters of M. In `adir_mlen` it has the displacement of A rescaled to the norm of that of M, with the other parameters of A. 16 evaluations. This is the design of part D applied to end points: there the direction and the length of every update are exchanged during training, here those of the whole displacement afterwards. In P2 the total displacements are close, so the exchange changes mainly how the distance is spread over the matrices.

**Contrasts and rule** on Rebind, per pair, with A, M and the two states in place of the four arms of part D: the native gap M − A, the direction ½ [(M − `adir_mlen`) + (`mdir_alen` − A)], the length ½ [(M − `mdir_alen`) + (`adir_mlen` − A)], the interaction, and the four simple effects. The gate and the words are those of part D: *no native gap in these runs*, *direction and length*, *direction*, *length*, *not attributed*. If one of the two exchanged states has Seen under 80%, the pair is **not readable** in G2.

### G3. Transplant of groups of matrices

For each pair, run and group *g* of hidden matrices, two states: A with the matrices of *g* taken from M, and M with the matrices of *g* taken from A. The other parameters stay with the host.

| Partition | Groups |
|---|---|
| depth | layers 1–8, 9–16, 17–24, 25–32 |
| type | the four attention matrices of a layer, the three MLP matrices of a layer |
| depth × type | the eight intersections |
| all | all 224 hidden matrices |

15 groups, two hosts, two pairs and four runs give 240 evaluations.

**Effects** of a group on a measure, per family. Installing: *s* = (A with *g* of M) − A. Removing: *n* = M − (M with *g* of A). The effect *e* is the mean of the two. Below zero, the matrices of *g* in Muon's end point lower the measure in both hosts on average.

**Rule** on Rebind, per pair, for the partitions depth and type. "Below" refers to the whole 95% interval.

1. Gate: M − A must be below zero. Otherwise **no gap in these runs**.
2. If a state of the partition has Seen under 80%, the partition is **not readable**: the transplant broke the model, and a low Rebind then says nothing about the group.
3. **concentrated in *g***: *e* of *g* is below zero, and *e* of *g* minus *e* of every other group of the partition is below zero.
4. **spread**: no group is concentrated, and *e* is below zero for two or more groups.
5. **not resolved**: *e* is below zero for one group, which is not concentrated.
6. **not located**: *e* is below zero for no group.

Shown next to it: *s* and *n* of every group with their intervals. The sum of *e* over the groups of a partition next to the gap, which says how far the groups add up. The group "all", which says how much of the gap the other parameters carry. The eight intersections, the same rule on neutral C, and on `as_given` with the signs reversed. For every group, the displacement of A and of M inside it and their ratio.

**One prediction.** In P1, among the four depth groups, the one in which the displacement of M is largest relative to that of A has the most negative *e* on Rebind. It is reported as met or not met. Four groups make this a weak test.

**What the words would mean.** *Concentrated in g*: the part of Muon's end point that costs Rebind sits in one group of matrices, in the sense that exchanging that group alone moves Rebind more than exchanging any other. *Spread*: several groups each carry part of it. Either word locates a difference between two end points. It does not show which computation in those matrices fails.

**Order of the work.** A worker takes one order and mirror at a time, loads its three end points and the base, and evaluates the unedited end points first, then G2, G1 and G3. An evaluation is estimated at two to three minutes, about 15 GPU hours in all. This estimate was not measured.

**Limits.** The end points come from four runs per cell, two orders and two mirrors, and training scatters by several points of Rebind from run to run. The edits are paired within a run, so their intervals are narrower than those between cells, and what they show holds for these end points. A hybrid of two fine-tuned models is a model nobody trained. It is read only while it keeps the fit, and even then an effect of a group includes how that group fits the rest of its new host. The intervals of the groups are not corrected for their number. Scaling and exchanging act on the displacement from the base and leave the other parameters as trained.

## Code of part G

Added on 2026-12-30 with the code: [ch_edit.py](ch_edit.py), [ch_edit_report.py](ch_edit_report.py) and [test_ch_edit.py](test_ch_edit.py). Nothing above this heading was changed. When this was committed no run of part F had started. Its four workers were waiting for GPUs that other jobs held. No kept weight existed, and nothing of part D or part F had been read. The results branch stood at `d31a8d1`.

**Details fixed with the code.** The design above left them open.

* α = 1 in G1 is the kept end point as it is. The scaled and the exchanged states are computed in double precision and stored in FP32, the precision of the evaluation.
* Every built state is checked against its definition before it is evaluated: the length of every matrix in G1 and G2 within 1e-4, the direction in G2 by a cosine above 1 − 1e-6, and in G3 that every tensor is the one of the donor inside the group and the one of the host outside it.
* A kept weight file is used only if it has the checksum of the receipt of its run, and if the distance of each of its hidden matrices from the base equals the one that the run stored at step 682, within 1e-6.
* An order and mirror is evaluated once its three end points exist. Its 76 states are written one by one, so a worker that is stopped repeats at most the state it was in.
* "Seen under 80%" refers to the mean over the runs that are read. In G3 it is asked of both states of every group of the partition.
* The displacement of a group is the Frobenius norm over its matrices. The prediction compares the ratio of the mean displacement of M to that of A, over the runs, with the mean of *e*.
* What the other parameters carry is the gap minus *e* of the group "all".

```bash
export G="$PWD/runs/edits_20261230"
python -m tools.order_followup.ch_edit prepare         # CPU, needs the plan of part F in R
python -u -m tools.order_followup.ch_edit smoke        # one GPU, needs one order and mirror of part F with its three end points
python -u -m tools.order_followup.ch_edit worker       # one process per GPU
python -m tools.order_followup.ch_edit status
python -m tools.order_followup.ch_edit_report --root "$G" --out "$G/report"
python -m unittest tools.order_followup.test_ch_edit
```

`T` is the 20-order root and `R` the root of part F. The plan hashes `ch_edit.py`. No file that an earlier plan hashes is changed. The report needs NumPy only.

**Checked before any end point existed.** The unit tests of [test_ch_edit.py](test_ch_edit.py): the 76 states and the 15 groups, each kind of state against its definition on a toy model with the parameter names of the 300M model, the refusal of a state that does not match its recipe, and the queue. The queue evaluates a unit once and only when its three end points exist, repeats a single lost state alone, and stops on weights that differ from their receipt or from their stored distance. The report was tested on synthetic tables for each word of the three rules, both gates, the prediction and the comparison with the stored readouts.

On inputs rebuilt by `ch_bootstrap`, `prepare` registered the four order and mirror cells. The smoke ran on a CPU with the real tokenizer, panels and evaluators, a random 32-layer model of width 16 and three made-up end points. The report ran on a root filled with packets of the 300M switch, from a directory and from a tar file with one cell left out. Its contrasts equalled the differences between the paths of the switch counted from the stored outputs. Those are numbers of the switch and say nothing about part G.

Not checked: any state of the 300M model, any evaluation on a GPU, run time and memory, and whether an edited 300M model keeps its fit.
