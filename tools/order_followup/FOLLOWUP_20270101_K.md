# One further addition: equal displacement on the design of the main table

Written on 2027-01-01. Parts A to J, registered in the earlier files of this folder, stay as they are. Part K adds training runs on four bases: 300M and 1.2B, each pretrained with AdamW and with Muon.

## What had been read when this was written

* The registered outputs of parts A to J, as returned up to commit `f389370` of the results branch, which holds the final report of part J.
* Every result of the main table, and the displacements, sweep and spectral control listed below. All of them use the design of part K.
* Nothing of part K, which had no code, plan or run.

The hidden displacement of a run is the Frobenius norm of the difference between its 224 hidden matrices and those of the base.

**Part J on the mixed design, AdamW-pretrained bases.** Rebind, in points:

| Contrast | 300M | Mean of 130M, 520M, 1.2B |
|---|---:|---:|
| AdamW trained to Muon's displacement, minus AdamW | −6.45 [−10.94, −2.54] | −2.26 [−4.39, −0.44] |
| Muon trained to AdamW's displacement, minus AdamW | −3.22 [−6.84, +0.49] | −1.90 [−4.43, −0.26] |
| Muon minus AdamW trained to Muon's displacement | +1.04 [−1.17, +3.45] | −0.26 [−1.43, +1.27] |

**Earlier runs on the design of the main table, outside the table itself.** Single training orders without a matched displacement:

* 300M, AdamW-pretrained, one block. Muon at 5e-4 ended at a relative displacement of 1.66% and AdamW at 1e-4 at 1.59%. Rebind was 20.96 against 29.69, a difference of −8.72 [−13.41, −4.04], and Seen 89.8 against 91.8. Muon at 3e-4, 5e-4, 7e-4 and 1e-3 gave 18.1, 21.0, 24.6 and 22.0.
* 300M, AdamW-pretrained, 3e-4, two blocks. With Muon's singular values flattened Rebind was 17.3, and with them kept 30.3. The displacements were 22.6 and 18.2, and Seen was 85.2 and 92.0. At equal fit the difference was −10.7 and −13.0 in the two blocks. At 1e-3, in one block, it had the other sign: 15.9 flattened against 9.5 kept.
* Relative displacements at the rates of the main table, two blocks each:

| Base | AdamW | Muon | Muon / AdamW | Rebind gap, same runs |
|---|---:|---:|---:|---:|
| 300M, AdamW-pretrained | 1.580% | 3.189% | 2.02 | −10.7 |
| 1.2B, AdamW-pretrained | 1.486% | 1.786% | 1.20 | −15.3 |
| 300M, Muon-pretrained | 0.967% | 4.508% | 4.66 | −18.6 |
| 1.2B, Muon-pretrained | 0.476% | 1.452% | 3.05 | −19.8 |

## What this leaves open

Parts A to J share one training design, the mixed one, in which half of the names of a family rotate through two roles. They share the AdamW-pretrained bases and the rates 1e-4 and 1e-3. On that design AdamW loses Rebind when it is trained as far as Muon. At AdamW's displacement a difference of about two points remained in the mean of the three new widths, and at Muon's displacement none was shown.

The main table uses another design, in which every training block holds one assignment of names to roles, and its gaps are larger. The earlier runs on it do not fit an account by displacement alone: one block shows nine points at nearly equal displacement, and at 1.2B Muon moves only 1.2 times as far as AdamW for a gap of 15 points. They are single orders, none was trained to a target displacement, and no run at equal displacement exists on a Muon-pretrained base. Part K supplies these runs.

## K. Equal displacement on the main design

**Design.** The data, the schedules, the optimizers, the rates and the probes are those of the main table. A block is a rotation of the name assignment and a training order. The four blocks are those of the table: k0-o21, k0-o22, k2-o21 and k2-o22. Every run is one pass of 682 updates with a global batch of 64, a warmup of 48 updates and AdamW at 3e-5 on all parameters other than the 224 hidden matrices. The seed is 20261022 in every run.

**Cells.** In each base and block two reference cells run first, at the rates of the table:

| Base | `adamw_ref` | `muon_ref` | Microbatch |
|---|---:|---:|---:|
| 300M, AdamW-pretrained | 1e-4 | 1e-3 | 16 |
| 1.2B, AdamW-pretrained | 3e-5 | 3e-4 | 4 |
| 300M, Muon-pretrained | 1e-5 | 3e-4 | 16 |
| 1.2B, Muon-pretrained | 3e-6 | 1e-4 | 4 |

Three matched cells are then trained to the displacement of one of them:

| Cell | Hidden optimizer | Ends at the displacement of |
|---|---|---|
| `muon_at_adamw` | Muon | `adamw_ref` |
| `p1_at_adamw` | Muon's Nesterov momentum with its singular values kept, at Muon's step length | `adamw_ref` |
| `adamw_at_muon` | AdamW | `muon_ref` |

These are 32 reference tasks and 48 matched tasks.

**The search.** A matched cell is a whole run. Only its peak rate differs from one run to the next, and the run is repeated until its displacement at step 682 lies within 2% of that of its reference *in the same base and block*. The rule in `ch_main_rule.py` is the rule of part J with three changes:

* The tolerance is 2% instead of 1%. In part J two searches of 111 ended without a cell, because AdamW's displacement scatters by about 1.4% from run to run.
* A search may take six runs instead of five.
* When the rule gives a rate that was already run, the last run is moved toward the target by the power law instead, and the search goes on. It ends only when that rate has also been run.

The pilot block is k0-o21. The other blocks of a cell start one step away from its accepted run. A rate stays between one third and three times the registered first rate. No accuracy enters the rule. A run that is not accepted is never read, and its weights are deleted.

**First rates.** They follow from the displacements above, moved by a power law with the exponents seen in parts C, F and J. The search corrects a first rate that is off.

| Cell | 300M, AdamW-pretrained | 1.2B, AdamW-pretrained | 300M, Muon-pretrained | 1.2B, Muon-pretrained |
|---|---:|---:|---:|---:|
| `muon_at_adamw` | 4.6e-4 | 2.45e-4 | 5.4e-5 | 2.9e-5 |
| `p1_at_adamw` | 4.2e-4 | 1.82e-4 | 4.9e-5 | 2.2e-5 |
| `adamw_at_muon` | 2.3e-4 | 3.7e-5 | 5.5e-5 | 1.0e-5 |

**What is read.** Every reference run and every accepted run is read at two points with the scoring of the main table, valid derivations under greedy decoding:

* at step 682;
* at equal fit, where the gold loss on the training probe first reaches 0.01, as in the table. The loss is taken every 31 steps from step 62. Accuracies are interpolated between the two nodes around the level, linearly in the logarithm of the loss.

**Budget.** 80 tasks and about 100 to 110 runs. The final weights of reference and accepted runs are kept at 300M, 40 files of about 2 GB, and none at 1.2B.

### Reading

Rebind at step 682. A star marks a cell trained to the displacement of the other optimizer.

| Contrast | Meaning |
|---|---|
| `native: muon - adamw` | the gap of the main table, in these runs |
| `near: muon* - adamw` | both at AdamW's displacement |
| `distance: adamw* - adamw` | what AdamW loses on its way to Muon's displacement |
| `flattening: muon* - p1*` | what flattening the singular values changes at equal displacement |
| `rest: p1* - adamw` | Muon's momentum with its singular values kept against AdamW, at equal displacement |
| `far: muon - adamw*` | both at Muon's displacement |
| `distance: muon - muon*` | what Muon loses between AdamW's displacement and its own |

Two identities hold exactly, and the report prints both as points and as shares of the native gap:

* `native` = `distance: muon - muon*` + `flattening` + `rest`
* `native` = `distance: adamw* - adamw` + `far`

**Predictions.** All three are negative.

| | Contrast | From |
|---|---|---|
| K1 | `near: muon* - adamw` | the single block above, −8.7 |
| K2 | `distance: adamw* - adamw` | part J |
| K3 | `flattening: muon* - p1*` | the spectral control at 3e-4, −10.7 and −13.0 |

The primary reading is the plain mean over the four bases. Each base is also read on its own. Intervals are 95% percentile intervals from 20,000 bootstrap draws of the 16 name families and the four blocks. Both are drawn once per draw for all bases, since all bases share them.

A prediction is *supported* when its Rebind interval lies below zero and Rebind falls by more than Seen in the mean. When only the first holds, the word is *supported on Rebind, but Seen falls as much*, and the prediction does not count as supported below. The other words are those of the earlier parts.

**The registered word.** It is read only when the native gap is itself supported. Otherwise the word is *no native gap to explain*.

| K1 | K2 | K3 | Word |
|---|---|---|---|
| no | yes | any | *distance* |
| yes | no | yes | *flattening* |
| yes | yes | yes | *distance and flattening* |
| yes | no | no | *another property of Muon* |
| yes | yes | no | *distance and another property of Muon* |
| no | no | any | *not separated* |

* *distance*: no gap is shown once Muon moves only as far as AdamW, and AdamW loses Rebind when it moves as far as Muon. An account by displacement then covers the main table as well.
* *flattening*: the gap stays at equal displacement, and it goes with the flattened singular values. This supports the explanation by the spectrum of the update.
* *distance and flattening*: both contribute, and the splits give their shares.
* *another property*: the gap stays at equal displacement, and flattening does not account for it.

`rest` and `far` carry no predicted sign. `rest` says whether a gap to AdamW remains when neither displacement nor flattening differs.

**Check at equal fit.** The same contrasts are formed where the training loss first reaches 0.01. Each prediction *holds at equal fit* when its interval lies below zero there, has the *same direction* when only its mean does, and *does not hold* otherwise. This check is reported next to the word and does not change it. The displacements are matched at step 682 only, and the report prints those at the fit level.

**Completeness.** A base is read only when all of its 20 tasks have ended, and the mean only when all four bases are complete. Until then the report prints the missing tasks and no accuracy. A search that ends without an accepted run has ended and is listed. A contrast needs at least three of the four blocks, and a split uses the blocks that hold all five cells. There is no extension: no block, rate or base is added after any of it has been read.

**Fit.** Train and Seen are printed for every cell. A matched cell whose Seen differs from that of its reference by more than five points is listed. The gaps of the main table are printed next to the native gaps of these runs for comparison, without a test.

### What is not claimed

* Only the displacement at step 682 is matched, as one number over the 224 hidden matrices. Its path, its split over the matrices and the displacement of the other parameters are not. The displacement of each matrix is kept in the record of every run.
* `p1` differs from Muon in its singular values. It takes the same step length per matrix, and it is not AdamW: `rest` mixes every other difference between the two.
* Training is not repeatable bit for bit on every machine. A run scatters, and four blocks average over this scatter only in part.
* The bootstrap over four blocks is coarse. Two rotations and two orders cannot stand for all assignments and orders.
* The reference cells repeat the cells of the main table with new runs. They do not replace the table.
* The four bases are two sizes and two pretraining optimizers. The mean over them is a summary of these four bases.

## Commands

`K` is the root of this part, a new empty directory.

```
python -m unittest tools.order_followup.test_ch_main
python -m tools.order_followup.ch_main prepare
python -m tools.order_followup.ch_main smoke
python -m tools.order_followup.ch_main worker           # one per GPU
python -m tools.order_followup.ch_main status
python -m tools.order_followup.ch_main_report --root $K --out DIR
```

`prepare` generates the data, downloads the four bases at their pinned revisions, checks every file against its registered digest and writes the plan. `smoke` runs three updates of every hidden optimizer on every base, stops and resumes each of them after the second, and generates all probes once per base. A worker takes one task at a time from the first base in its `--bases` list that has one ready. A task that waits for a run held by another worker is taken up when that run is done. An interrupted worker is started again with the same command and resumes from the last saved node.

## Files

`ch_main_rule.py` holds the rule, `ch_main.py` the plan, the training, the readout and the queue, `ch_main_report.py` the reading and `test_ch_main.py` the checks. No file that an earlier plan hashes is changed.
