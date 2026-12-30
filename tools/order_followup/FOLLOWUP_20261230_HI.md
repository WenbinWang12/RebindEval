# Two further additions: which feature of the direction, and where AdamW's own distance costs Rebind

Written on 2026-12-30, after the results of parts D, F and G came back. Parts A to G of [FOLLOWUP_20261229.md](FOLLOWUP_20261229.md), [FOLLOWUP_20261230.md](FOLLOWUP_20261230.md) and [FOLLOWUP_20261230_FG.md](FOLLOWUP_20261230_FG.md) stay as registered. Part H adds 104 training runs. Part I adds no training: it edits the end points of AdamW that part F kept and evaluates them.

## What had been read when this was written

* The registered outputs of parts A to G, as returned up to commit `67116cc` of the results branch.
* From the returned `runs.csv` of parts C, D and F, the hidden displacement of every cell at every readout step. These tables are shown below where this file builds on them. They are not registered readings of those parts.
* No generated solution of parts B, C, D, F or G.
* Nothing of parts H and I. Neither had code, a plan or a run.

At step 682, mean over the runs of a cell:

| Part | Cell | Runs | Hidden displacement | Seen | Rebind |
|---|---|---:|---:|---:|---:|
| F | AdamW 1e-4 | 4 | 24.48 | 97.0 | 12.30 |
| F | AdamW 2e-4 | 4 | 44.60 | 96.6 | 7.91 |
| F | AdamW 3e-4 | 4 | 65.46 | 95.9 | 3.52 |
| F | Muon 5e-4 | 4 | 26.75 | 94.7 | 8.50 |
| F | Muon 1e-3 | 4 | 51.57 | 95.7 | 6.05 |
| D | AdamW | 8 | 24.45 | 97.0 | 12.06 |
| D | AdamW's direction, Muon's length | 8 | 32.87 | 97.3 | 11.52 |
| D | Muon's direction, AdamW's length | 8 | 42.58 | 95.1 | 6.01 |
| D | Muon | 8 | 51.60 | 95.7 | 6.10 |
| C | p1 at 3e-4 | 4 | 18.39 | 96.5 | 14.75 |
| C | p1 at 5e-4 | 4 | 29.58 | 94.5 | 5.57 |
| C | p1 at 1e-3 | 4 | 57.17 | 94.6 | 3.61 |

p1 is the arm of part C that normalizes Muon's Nesterov momentum to Muon's step length without orthogonalizing it.

The registered verdicts on Rebind that this file builds on:

* Part C, *step size*. At AdamW's displacement every arm of Muon's family lay below AdamW, whatever its spectrum: muon −4.15 [−7.21, −1.42], p05 −2.81 [−5.26, −0.57], p1 −3.09 [−5.10, −1.21].
* Part D, *direction*: direction −5.74 [−10.38, −2.15], length −0.22 [−2.00, +1.29], on four orders.
* Part F, *distance*: AdamW's slope on log displacement −8.84 [−14.55, −4.01]. Muon minus AdamW at the displacement of Muon at 1e-3 was −0.14 [−2.40, +1.87], and at the displacement of Muon at 5e-4 it was −3.18 [−5.76, −0.85].
* Part G. G1: *no overshoot shown* for all three end points. G2: the native pair was not readable, and the pair with Muon at 5e-4 gave *direction*, −4.10 [−7.08, −1.51]. G3 on the native pair: depth *concentrated in d1*, with an effect of −2.73 [−4.69, −1.17] for layers 1–8, and type *concentrated in mlp*, −4.88 [−8.84, −1.76] against −1.42 [−3.03, −0.10] for the attention matrices. Its one prediction was not met. G3 on the pair with Muon at 5e-4 was not readable: the transplants lost the fit.

The cells that parts C, D and F share are the same runs in all but one case, because training on that machine repeats almost bit for bit. They are not independent replications of each other.

## What this leaves open

1. **Which feature of the direction.** Muon at its usual rate moves about twice as far as AdamW, and part F shows that AdamW loses as much Rebind when it is made to move as far. Near AdamW's own displacement three to four points remain, in every arm of Muon's family, with or without orthogonalization. Part D places the difference in the direction of the updates. What the family shares, and AdamW lacks, is two things: its direction is Nesterov momentum with a longer memory, and it is not divided coordinate by coordinate by the root of a second moment. No part separates the two. Part D also shows that Muon's direction at AdamW's step lengths ends 1.7 times as far from the base as AdamW does, and no part says which of the two features makes the same step lengths add up to a longer path.
2. **Where AdamW's own distance costs Rebind.** Part G located the difference between the end point of Muon at 1e-3 and that of AdamW at 1e-4 in layers 1–8 and in the MLP matrices. Part F shows that AdamW at 3e-4 loses nine points of Rebind against AdamW at 1e-4. Nothing says whether that loss sits in the same matrices.

Part H answers the first. Part I answers the second on the end points of part F.

## H. Momentum by coordinate-wise division, at AdamW's step lengths

**Arms.** For a hidden matrix with gradient *g* at a step, AdamW keeps *m* ← 0.9 *m* + 0.1 *g* and *v* ← 0.95 *v* + 0.05 *g*², with bias-corrected values m̂ and v̂, and Muon keeps *b* ← 0.95 *b* + 0.05 *g* and uses the Nesterov momentum *n* = 0.05 *g* + 0.95 *b*. Both states are fed with the gradients of the run in every arm, as in part D. The direction of the step of a matrix is one of four:

| Arm | Momentum | Divided by √v̂ + 1e-8 | Direction |
|---|---|---|---|
| `a_diag_a` | AdamW's | yes | m̂ / (√v̂ + 1e-8), AdamW itself |
| `a_id_a` | AdamW's | no | m̂ |
| `m_diag_a` | Muon's | yes | *n* / (√v̂ + 1e-8) |
| `m_id_a` | Muon's | no | *n* |

The names are those of the one-step factorial in `ch_optim.py`. No direction is orthogonalized. `m_id_a` has the direction of p1 of part C.

**Step length.** In every arm, a matrix moves by κ times the Frobenius length of the step that AdamW takes in that matrix from the weights of the run, at AdamW's scheduled rate with peak 1e-4. `a_diag_a` runs at κ = 1 only, and is then the native AdamW step, bit for bit. Each of the other three arms runs at κ = 0.35, 0.6, 1 and 1.7. The schedule is the single cycle of part C, and the auxiliary AdamW at 3e-5 is common.

The four factors were chosen from the displacements above and are not tuned. With AdamW's step lengths Muon's direction ended 1.74 times as far as AdamW in part D, and at equal step lengths p1 ended about 1.1 times as far as Muon in part C. If displacement grows almost in proportion to the step length, as it did across rates in part F, the four factors bring an arm to AdamW's displacement when it moves between 0.6 and 2.6 times as far as AdamW at equal step lengths.

**Runs.** Thirteen cells for each order and mirror. The core block has the two orders of part C (2026122801 and 2026122802), the extension the other two orders of part D (2026122803 and 2026122804), one per rotation in each block: 52 runs in each, 104 in all, of 682 updates on `OptimizerStudy/adamw_300m_4` ([ch_bridge.py](ch_bridge.py), [ch_bridge_optim.py](ch_bridge_optim.py)). Both blocks belong to the plan. A run needs no Newton-Schulz iteration after its first step, so it should cost about as much as a native AdamW run. This was not measured.

**Readouts.** As in parts C, D and F, at steps 155, 248, 341, 434, 527, 620 and 682: 256 Seen and 256 Rebind generations, the pair grid, training M on 256 monitor items, and the hidden displacement in total and per matrix. The full grid is decoded at step 682. Every update logs the length AdamW would have taken, the length taken, and the cosine between the step taken and AdamW's. At step 682 a run writes a singular-value summary of the displacement of every hidden matrix. It keeps its weights only when started with `--keep-weights`.

**A run whose training fails.** As in part F: if the loss, the gradient or the update of a run stops being finite, the run is recorded as failed, is not tried again, and the other runs go on. The report lists such runs. Any other error stops the worker and leaves the run to be taken again.

**Reading at AdamW's displacement.** At step 682, for each of the three changed arms and each order and mirror, the family table of the arm is interpolated linearly in log displacement between two neighbouring factors of that arm, to the hidden displacement of the `a_diag_a` run of the same order and mirror. Nothing is extrapolated: if AdamW's displacement lies outside the range of an arm's finished runs in an order and mirror, the arm has no value there. The two mirrors of an order are averaged first, an order without both mirrors is left out, and the family is the unit of the intervals, as in the file of 2026-12-29.

**Contrasts.** A is `a_diag_a` at step 682. A′, M and M′ are `a_id_a`, `m_diag_a` and `m_id_a` at A's displacement: the prime marks a direction that is not divided. They are taken on the orders in which all three can be read.

| Contrast | Definition |
|---|---|
| gate | M′ − A |
| division | ½ [(A′ − A) + (M′ − M)], what removing the division does, averaged over the two momenta |
| momentum | ½ [(M − A) + (M′ − A′)], what Muon's momentum does in place of AdamW's, averaged over divided and not |
| interaction | M′ − A′ − M + A |
| simple effects | A′ − A, M′ − M, M − A, M′ − A′ |

The division and the momentum add up to the gate exactly.

**Predictions** on Rebind, with the words *supported* and *contradicted* of the file of 2026-12-29.

| | Contrast | Predicted sign |
|---|---|---|
| H1 | gate | negative |
| H2 | division | negative |

H1 repeats, under AdamW's step lengths and on four orders, what part C showed for p1 at AdamW's displacement. H2 is new. The momentum has no prediction. My prediction R2 of part F, that Muon would stay below AdamW at Muon's own displacement, was not supported.

**Rule** on Rebind. "Below" refers to the whole 95% interval.

1. If the mean Seen of one of A, A′, M and M′, as read at A's displacement, is under 80%, the reading is **not readable**: an arm lost the fit at this displacement.
2. Gate: M′ − A must be below zero. Otherwise **no gap in these runs**.
3. **division and momentum**: both main effects are below zero.
4. **division**: only the division is.
5. **momentum**: only the momentum is.
6. **not attributed**: neither is.

If no order has all four values, the reading is **not readable**. Next to the word the report says whether the interaction is below zero (*more than the sum*), above it (*less than the sum*), or neither.

**Orders of the registered reading.** The reading on the four orders, once all 104 runs are finished or recorded as failed. Before that the report reads the core block alone when its 52 runs are finished, and says so. If the extension is never run, the verdict is the one of the core block on two orders, with intervals that reflect families and not orders.

**What the words would mean.** *Division*: at equal displacement and under one length rule, the step that is not divided coordinate by coordinate leaves a lower Rebind, with either momentum, and the momentum alone does not. What every arm of Muon's family lost at AdamW's displacement in part C would then be what the missing division costs, and neither orthogonalization nor the longer memory would be needed for it. *Momentum*: the longer Nesterov memory carries it, with or without the division. *Division and momentum*: each does on average. *No gap in these runs*: Muon's momentum without the division, at AdamW's step lengths and AdamW's displacement, is not below AdamW. What part C saw for p1 would then depend on Muon's length rule, which is the one thing that separates p1 from `m_id_a`, or would not repeat. In every case the word names what these runs show for these four directions under AdamW's length rule and no more.

**Shown, not registered.**

* The same rule on neutral C, and on the class `as_given` of part E with the signs reversed.
* Every cell at step 682 with Seen, Rebind, neutral C, `as_given` and its displacement, and every changed cell minus A at its own displacement.
* For each arm, the factor at which it reaches A's displacement, and its displacement at κ = 1 over A's. The second says how far each direction carries AdamW's own step lengths, which is the comparison of part D for directions that are not orthogonalized.
* For each arm, the least-squares slope of every measure on log displacement across its factors.
* Per cell, the ratio of the summed lengths taken to AdamW's, the mean cosine with AdamW's step, the displacement over the summed step lengths, and the mean shape of the displacement. A cell is flagged when that ratio differs from its factor by more than 1e-3 in one of its runs. The largest relative error of the length of one matrix at one update is shown and not flagged: it is rounding in FP32, and it reached 0.9% in part D.
* Cells that end with Seen under 80% at step 682.

```bash
export H="$PWD/runs/bridge_20261230"
python -m tools.order_followup.ch_bridge prepare                     # CPU with PyTorch, needs S
python -u -m tools.order_followup.ch_bridge smoke                    # one GPU: a few updates of one cell per arm
python -u -m tools.order_followup.ch_bridge worker --blocks core extra   # one process per GPU
python -m tools.order_followup.ch_bridge status
python -m tools.order_followup.ch_bridge_report --root "$H" --out "$H/report"
python -m unittest tools.order_followup.test_ch_bridge
```

`Q`, `T` and `S` are the inputs of parts B, C, D and F. A worker takes the thirteen cells of one order and mirror before the next, AdamW first, and the core block before the extension. It saves every ten minutes and at every readout step, and can be stopped and started again at any time. The plan hashes `ch_bridge.py`, `ch_bridge_optim.py`, `ch_swap.py` and `ch_optim.py`. No file that an earlier plan hashes is changed. The report ([ch_bridge_report.py](ch_bridge_report.py)) needs NumPy only.

**Limits.** The division and the momentum are changed inside AdamW's length rule, so three of the four arms are not optimizers that anybody uses. An arm whose direction persists longer is read at a factor below 1. It then reaches AdamW's displacement with shorter steps than AdamW's, and this design does not separate that from the direction. Part D found no effect of the step length on Rebind. Displacement is one scalar summary of a path, and equal displacement does not mean equal trajectory. Interpolating between factors assumes that a measure is close to linear in log displacement between neighbours, and the factors are 1.7 apart. The reading is taken at AdamW's displacement. Part F found no gap between Muon and AdamW at twice that distance, so what is read here is the near end of the range. Rebind lies between 4% and 12% in these cells. The intervals are not corrected for the number of contrasts. One base, one width, one schedule, the mixed design. The AdamW cell on these four orders is expected to repeat the AdamW arm of part D run for run, and adds nothing independent to it.

**Checked before any run.** The unit tests of [test_ch_bridge.py](test_ch_bridge.py). `a_diag_a` equals the native AdamW step bit for bit over several steps, and Muon's momentum equals the one that `ch_optim.Shadow` keeps. Each of the four directions equals its formula, computed in the test from the gradients alone, at each factor, and the length taken equals the factor times AdamW's. One step of each arm from an AdamW history equals the candidate of the same name in the one-step factorial of `ch_optim.py`. The factor changes the length and nothing else, Muon's rate does not enter, and twice AdamW's rate at half the factor gives the same path. With a toy model in the real run loop, one cell of each arm that is interrupted and resumed ends on the same weights, bit for bit, as an uninterrupted run, at 66 updates and once at all 682. A failure to compute the spectrum or to keep the weights leaves the readouts in place. The queue takes the core block before the extension, records a failed training, goes on, retries nothing, and stops on any other error. The report was tested on synthetic tables for each word of the rule, the gate, the loss of fit, an arm that cannot be brought to AdamW's displacement from either side, missing runs, and the choice of orders.

On inputs rebuilt by `ch_bootstrap`, `prepare` registered the 104 runs, and the smoke of one cell per arm ran on a CPU with the real trainer, tokenizer and data and a random 32-layer model of width 16. The report ran on a root filled with packets of the 300M switch, at displacements chosen so that the value of every arm at AdamW's displacement is a known combination of paths of the switch. It ran from a directory and from a tar file, with two runs marked as failed, with the extension left out, and with a core run left out. Its contrasts equalled those combinations, counted from the stored outputs. Those are numbers of the switch and say nothing about part H.

## I. Edits between the end points of AdamW

**Notation and evaluation** are those of part G. θ₀ is the base, a kept end point X holds a displacement Δ_X[*i*] for each of the 224 hidden matrices *i*, and a state is built from the base and one or two kept end points of the same order and mirror, never trained, and evaluated like a step before the last one of part F. The unedited end points are evaluated again, and every contrast is taken between states evaluated here.

**Pairs.** The near end point is that of `adamw@1e-4`. Q1 pairs it with `adamw@3e-4`, and Q2 with `adamw@2e-4`, the far end point of the pair. In part F the three displacements were 24.5, 65.5 and 44.6. The state names write N for the near and F for the far end point.

### I1. Scaling the displacement of the far end points

For `adamw@2e-4` and `adamw@3e-4` and each run, the state θ₀ + α Δ_X on the hidden matrices with the other parameters of X, for α = 0.5, 0.75, 1 and 1.25. 24 evaluations beyond the unedited end points. Part G scaled `adamw@1e-4`.

**Rule** on Rebind, per cell, as in G1. **overshoot**: at α = 0.75 or at α = 0.5, Rebind is above Rebind at α = 1, and Seen at that α is not under 80%. Otherwise **no overshoot shown**. "Above" refers to the whole 95% interval.

Shown next to it: every α with Seen, Rebind, neutral C, `as_given`, training M and the displacement, and every scaled state minus the near end point.

### I2. Transplant of groups of matrices

For each pair, run and group *g* of hidden matrices, two states: the near end point with the matrices of *g* taken from the far one, and the far end point with the matrices of *g* taken from the near one. The other parameters stay with the host. The 15 groups are those of part G: four blocks of eight layers, the attention and the MLP matrices, their eight intersections, and all 224. Two hosts, two pairs and four runs give 240 evaluations.

**Effects** of a group on a measure, per family, as in G3. Installing: *s* = (near with *g* of far) − near. Removing: *n* = far − (far with *g* of near). The effect *e* is the mean of the two. Below zero, the matrices of *g* in the far end point lower the measure in both hosts on average.

**Rule** on Rebind, per pair, for the partitions depth and type: the rule of G3 with far − near as the gate. Its words are *no gap in these runs*, *not readable*, *concentrated in g*, *spread*, *not resolved* and *not located*.

**Against part G.** Part G named layers 1–8 and the MLP matrices for the native pair. Per pair:

* **the groups of part G**: depth is *concentrated in d1* and type is *concentrated in mlp*.
* **other groups**: one of the two partitions is concentrated in another group.
* **no gap in these runs**: the gate fails.
* **not decided**: anything else, including a partition that is not readable.

**Predictions** on Rebind in Q1, with the words of the file of 2026-12-29. They are numbered L so that they are not taken for the sections I1 and I2.

| | Contrast | Predicted sign |
|---|---|---|
| L1 | *e* of layers 1–8 | negative |
| L2 | *e* of the MLP matrices minus *e* of the attention matrices | negative |

They are also written for Q2, where they are shown and not registered.

**What the words would mean.** *The groups of part G*: what AdamW loses by moving farther sits in the matrices in which Muon's end point differed from AdamW's. Together with part F, distance would then cost Rebind in one place under both optimizers. *Other groups*: AdamW's own loss sits elsewhere, and the difference that part G located would not be a matter of distance alone. Either word locates a difference between two end points. It does not show which computation in those matrices fails.

**Order of the work.** A worker takes one order and mirror at a time, loads its three end points and the base, and evaluates the unedited end points first, then I1 and I2. The 276 evaluations need the twelve kept weight files of the three AdamW cells of part F.

**If a kept weight file is gone.** Part F is not run again in its own root. The registered code of part F is run in a fresh root, where the same code and inputs give a plan with the same digest, and part I reads that root. The report compares every unedited end point with the readout its run stored. Whether the runs of the fresh root repeat the cells of part F is then reported next to the result.

**Limits.** Those of part G. The end points come from four runs per cell, two orders and two mirrors. A hybrid of two fine-tuned models is a model nobody trained, and it is read only while it keeps the fit. In part G the transplants between AdamW and Muon at 5e-4 lost the fit, with Seen between 20% and 77% in three of the four depth groups, although those two end points lay at almost the same distance. The same may happen here, and the partition is then not readable. An effect of a group includes how that group fits the rest of its new host. The intervals of the groups are not corrected for their number.

```bash
export I="$PWD/runs/edits_adamw_20261230"
python -m tools.order_followup.ch_edit_adamw prepare         # CPU, needs the plan of part F in R
python -u -m tools.order_followup.ch_edit_adamw smoke        # one GPU, needs one order and mirror with its three AdamW end points
python -u -m tools.order_followup.ch_edit_adamw worker       # one process per GPU
python -m tools.order_followup.ch_edit_adamw status
python -m tools.order_followup.ch_edit_adamw_report --root "$I" --out "$I/report"
python -m unittest tools.order_followup.test_ch_edit_adamw
```

`T` is the 20-order root and `R` the root of part F. The plan hashes `ch_edit_adamw.py` and `ch_edit.py`. [ch_edit_adamw.py](ch_edit_adamw.py) builds the unedited and the scaled states with the code of part G and loads, checks and evaluates every state with it. No file that an earlier plan hashes is changed. The report ([ch_edit_adamw_report.py](ch_edit_adamw_report.py)) uses the rule of G3 from the report of part G and needs NumPy only.

**Checked before any state was built.** The unit tests of [test_ch_edit_adamw.py](test_ch_edit_adamw.py): the 69 states, each kind of state against its definition on a toy model with the parameter names of the 300M model, the scaled states against those of part G, the refusal of a state that does not match its recipe, and the queue. The queue evaluates a unit once and only when its three end points exist, repeats a single lost state alone, and stops on weights that differ from their receipt or from their stored distance. The report was tested on synthetic tables for each word of the transplant rule, the gate, the loss of fit, each word of the comparison with part G, both predictions and the scaling rule.

On inputs rebuilt by `ch_bootstrap`, `prepare` registered the four order and mirror cells. The smoke ran on a CPU with the real tokenizer, panels and evaluators, a random 32-layer model of width 16 and three made-up end points. The report ran on a root filled with packets of the 300M switch, from a directory and from a tar file, with one cell left out and with one stored readout that was not the end point's own. Its contrasts equalled the differences between the paths of the switch, counted from the stored outputs. Those are numbers of the switch and say nothing about part I.

## Not checked

For both parts: any run or evaluation on a GPU, the 300M weights, the claiming of work by several workers, run time, memory and disk use. For part H: whether the four factors bring every arm to AdamW's displacement, and whether a run at the largest factor keeps the fit. For part I: whether the kept weights of part F still exist, and whether a transplant between two end points of AdamW keeps the fit.
