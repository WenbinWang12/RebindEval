# Parts A to J on the Muon-pretrained bases

Written on 2027-01-01. Parts A to J stay as registered in [FOLLOWUP_20261229.md](FOLLOWUP_20261229.md), [FOLLOWUP_20261230.md](FOLLOWUP_20261230.md), [FOLLOWUP_20261230_FG.md](FOLLOWUP_20261230_FG.md), [FOLLOWUP_20261230_HI.md](FOLLOWUP_20261230_HI.md) and [FOLLOWUP_20261231_J.md](FOLLOWUP_20261231_J.md), and part K in [FOLLOWUP_20270101_K.md](FOLLOWUP_20270101_K.md). All of A to J ran on AdamW-pretrained bases, most of them at 300M only. Part L repeats them on the four Muon-pretrained bases: 130M, 300M, 520M and 1.2B.

## What had been read when this was written

* The registered outputs of parts A to J on the AdamW-pretrained bases.
* The main table, and the displacements of its runs on all eight bases.
* Nothing of part K, and no run of the mixed design on a Muon-pretrained base. None exists.

## The question

The gap of the main table is larger on the Muon-pretrained bases than on the AdamW-pretrained ones, and the two optimizers lie farther apart in displacement there:

| Muon-pretrained base | Displacement, AdamW | Displacement, Muon | Ratio | Rebind, Muon minus AdamW |
|---|---:|---:|---:|---:|
| 130M | 1.640% | 3.629% | 2.21 | −11.7 |
| 300M | 0.967% | 4.508% | 4.66 | −18.6 |
| 520M | 0.393% | 1.448% | 3.69 | −16.1 |
| 1.2B | 0.476% | 1.452% | 3.05 | −19.8 |

(Main design, at the rates of the main table, means of the two blocks k0-o23 and k2-o23. The displacement is relative to the norm of the base.)

On the AdamW-pretrained bases, parts F and J read the gap of the mixed design as a matter of displacement. Part L asks whether the same holds where the gap is largest.

## Design

**Nothing of the runs changes but the base, the microbatch and the peak rates of the hidden optimizers.** The data, the orders, the mirrors, the schedules, the steps, the readouts, the scoring, the plans and the reports are those of parts A to J, and so is the code: `ch_mbase.py` calls the frozen modules and edits none of them. The auxiliary group keeps AdamW at 3e-5. The microbatch is 16, 16, 8 and 4 at 130M, 300M, 520M and 1.2B, as in parts A and J, at a global batch of 64.

**Rates.** Each frozen module names its cells by a peak rate. Here this name is a label of the role of the cell, and the real rate follows from the base:

| Label | Role | 130M | 300M | 520M | 1.2B |
|---|---|---:|---:|---:|---:|
| AdamW 1e-4 | native, as in the main table | 3e-5 | 1e-5 | 3e-6 | 3e-6 |
| AdamW 2e-4 | short of Muon's displacement | 6.4e-5 | 4.9e-5 | 1.1e-5 | 9.1e-6 |
| AdamW 3e-4 | beyond Muon's displacement | 1.1e-4 | 8.5e-5 | 2e-5 | 1.6e-5 |
| Muon 1e-3 | native, as in the main table | 3e-4 | 3e-4 | 1e-4 | 1e-4 |
| Muon 5e-4 | somewhat beyond AdamW's displacement | 1.4e-4 | 5.9e-5 | 2.6e-5 | 3.2e-5 |
| Muon 3e-4 | short of AdamW's displacement | 6.5e-5 | 2.8e-5 | 1.2e-5 | 1.5e-5 |

The labels of Muon hold for every arm that takes Muon's step length (p1, p05, p025, p0).

The native rates were chosen for these bases on the development set of the main table. The other four follow from a rule fixed here. With R the ratio of the two displacements in the first table, a power law of exponent 0.9 gives the rate at which one optimizer moves as far as the other does at its native rate: native times R^(1/0.9) for AdamW, native divided by it for Muon. On the four AdamW-pretrained bases the rates that part J found on the mixed design lay 7% to 19% above the same estimate for AdamW and 1% to 9% below it for Muon (displacements of the main table carried to 1e-4 and 1e-3 by the same exponent where the native rates differ), so the estimate is multiplied by 1.1 and by 0.95. AdamW then takes 0.8 and 1.4 times its matching rate, and Muon 1.15 and 0.55 times its own, rounded to two digits. The ladder of parts C and F on the AdamW-pretrained 300M base stood around its matching rates in the same way. Multiplying these native rates by the old factors of 2 and 3 would not do: at 300M AdamW would reach about half of Muon's displacement, and the contrasts at equal displacement could not be read.

In part J a label is the real rate in units of the native one, because the search moves it freely. Its first labels are the matching rates of the same rule. Those of p1, p05 and p025 are moved by their ratio to Muon's in part J at the same width:

| Cell | 130M | 300M | 520M | 1.2B |
|---|---:|---:|---:|---:|
| `muon_at_adamw` | 3.9e-4 | 1.7e-4 | 2.2e-4 | 2.8e-4 |
| `p1_at_adamw` | 4e-4 | 1.6e-4 | 1.9e-4 | 2e-4 |
| `p05_at_adamw` |  | 1.3e-4 |  |  |
| `p025_at_adamw` |  | 1.2e-4 |  |  |
| `adamw_at_muon` | 2.7e-4 | 6.1e-4 | 4.7e-4 | 3.8e-4 |

A label times 0.1 (AdamW) or 0.3 (Muon's family) is the real rate at 300M, and so on by the native rates of the first table of rates.

The real rate acts inside the step of the hidden optimizer, is logged at every update as `applied`, and is checked against the plan for every run before anything is read.

**What runs at a width**, in two rounds and in the order of this table. Every part of the first round goes before any of the second.

| Part | First round | Second round |
|---|---|---|
| J, runs trained to equal displacement | 20 tasks (28 at 300M) | 28 tasks at 300M |
| F, rate ladder | 20 runs | |
| G and I, edits of the end points of F | 4 units each, no training | |
| A, switch of the optimizer at half time | 16 parents | |
| D, direction by length | 16 runs | 16 runs |
| B, switch of the data at half time | 16 prefixes | |
| H, momentum by coordinate-wise division | 52 runs | 52 runs |
| C, spectral exponent by step size | 40 runs | 16 runs, at 130M and 300M only |
| E, form of the first error in A, B and C | reading only | |

Two things differ from the earlier runs in extent. Part J has no ladder of its own, since part F runs at every width. The second round of part C, whose exact decompositions take most of the time of a run and grow fast with the width, is left out at 520M and 1.2B unless it is asked for before any of part C at that width has been read.

All parts of a width run on one machine, because training is not repeatable bit for bit across machines. Two widths may run on different machines.

## Reading

**At each width.** Every part is read by its own frozen report, with the predictions, the rules and the words registered for it. A name such as `muon@0.001` in a report is a label of the table above. A part is read when its first round is complete.

**Over the widths.** The means over the four bases are formed once, when all four are complete in the part in question, from the family tables that the report writes. Every width enters with equal weight and with the two core orders only, and the intervals come from the bootstrap of the earlier reports over families and orders. The rules are those of the part:

* *Part J* decides the question. Its rule is applied to the mean of the four widths, and its words keep their meaning. *Distance* means that AdamW loses Rebind on its way to Muon's displacement while no gap between the optimizers is shown at equal displacement. *Family* means that a gap is left at equal displacement. The account by displacement *carries over* to the Muon-pretrained bases if the word for the mean is *distance*, *carries over in part* if it is *distance and family*, *does not carry over* if it is *family*, and is *undecided* if it is *neither shown*.
* *Part A* is read by the pooled rule of `ch_scales_report`, over four widths instead of three. All four count as new.
* *Parts F, C, D, H, G, I and B* are reported as the mean of each registered contrast, without a word of their own for the mean.

The fit is printed next to every reading. A cell whose Seen lies below 80 is marked as in the earlier parts.

## What is not claimed

* Part L is on the mixed design. The gaps of the main table come from another design, and only part K matches displacements there.
* The ladder rates are set from displacements on the main design with an assumed exponent. Where a ladder does not enclose its target, the frozen reports say that the contrast cannot be read, and no rate is added.
* The bases of one size differ in more than the pretraining optimizer's name. Differences between part L and parts A to J are described, not tested.
* Two orders per rotation and sixteen families are few. The intervals do not cover other families of tasks.

## Commands

`Q`, `T` and `S` are the shared inputs, rebuilt by `ch_bootstrap` where they do not exist. `MBASE` is the root of this part, a new empty directory.

```
python -m unittest tools.order_followup.test_ch_mbase
python -m tools.order_followup.ch_mbase prepare --sizes 130m 300m 520m
python -m tools.order_followup.ch_mbase smoke   --sizes 130m 300m 520m --gpus 0 1 2 3 4 5 6 7
python -m tools.order_followup.ch_mbase node    --sizes 130m 300m 520m --gpus 0 1 2 3 4 5 6 7
python -m tools.order_followup.ch_mbase status  --sizes 130m 300m 520m
python -m tools.order_followup.ch_mbase_report --root $MBASE --sizes 130m 300m 520m --out DIR
```

`node` keeps every GPU at the first stage that has work. It can be stopped at any time and started again with the same command: finished runs are skipped and interrupted ones resume from their last snapshot. After three failures in a row without a finished task, a GPU leaves a stage and goes on with the next one.

## Files

`ch_mbase.py` holds the rates, the binding and the queue of a node, `ch_mbase_report.py` the reading and `test_ch_mbase.py` the checks. No earlier file is changed.
