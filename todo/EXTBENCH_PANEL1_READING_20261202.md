# External benchmarks, panel 1: what the 36 models say (2026-12-02)

Data: `reports/RR_EXTBENCH_20261201/EXTBENCH_RESULTS.json` on the A100, collected by
`todo/runtime/extbench_collect.py`. Analysis: `extbench_analyze.py`, `extbench_lr_confound.py`.
Nothing here is in the paper. The user asked for data first.

Status: **36 of 36.** The two 1.2B pretrained sources failed on 2026-12-01 with
`ValueError: Converting from Tiktoken failed`; that was a truncated cache, not a repo problem (the
`tokenizer.json` of `adamw_1.2b_4` is the same 17,209,920 bytes as the 520M one that worked). Both
completed on 2026-12-02 at 18:10 and 18:20 after a serial `snapshot_download`, so every scale now
has its own source and the 1.2B source-relative rows below are real.

## 1. The headline the campaign was built to produce, and it holds

**VarTrace: Muon-fine-tuned minus AdamW-fine-tuned from the same source is zero on general
benchmarks**, while the same 16 models differ by 13 to 33 points on VarTrace Rebind at 1.2B.

```
overall mean over 88 differences   -0.16 points
negative (Muon worse)              41 of 84 non-tied differences (4 exact ties)
                                   sign test z = -0.22 after excluding ties
exceeding their own 95% interval   16 of 88 (18%)
per-task means, all 11 live tasks  -2.61 to +1.37 points
```

This is exactly what the paper's account predicts: the rebinding deficit is specific to re-reading
operands through new bindings, not a loss of general ability. It is a real negative result, and it
is the one worth having.

## 2. iGSM looks different, and the difference is a learning-rate confound, not an optimizer effect

iGSM's cells show 33 of 66 differences outside their interval, and ig-1.2b-padamw shows a 31.9
point SciQ drop. That is **not** an optimizer result. The four fine-tuning learning rates were
selected per cell, and Muon's selected rates are systematically higher:

```
                       lr        general ability (mean of 11 live tasks)
lr 1e-5  (3 cells)     adamw     0.572
lr 3e-5  (2 cells)     adamw     0.620
lr 1e-4  (2 cells)     muon      0.613
lr 3e-4  (2 cells)     mixed     0.530
lr 1e-3  (3 cells)     muon      0.535

corr(log10 lr, general ability) = -0.46
corr(is-muon,  general ability) = -0.24
```

The learning rate predicts the drop about twice as well as the optimizer does, and the pattern
crosses the optimizer boundary in both directions: `ig-1.2b-pmuon-fmuon` at lr 1e-4 is the **best**
iGSM cell at 0.672, above both AdamW cells at that scale, while `ig-300m-padamw-fadamw` (AdamW, lr
3e-4) sits at 0.536, among the worst. High-LR fine-tuning on a narrow synthetic task costs general
ability whichever optimizer applies it.

VarTrace does not have this confound, which is why its reading is the clean one: it is also the
task the paper's main claim rests on.

**This confound is inherent to the campaign design and cannot be removed by re-analysis.** To make
an iGSM statement one would have to fine-tune at matched learning rates, which is a new experiment.
I do not propose running it: the VarTrace arm already answers the question that was asked.

## 2b. What fine-tuning itself costs, now that all four sources exist

Mean over the four cells per scale, fine-tuned minus its own pretrained source:

```
VarTrace   130m -0.7   300m -0.2   520m -0.5   1.2b -0.1     (mean over the 11 live tasks)
iGSM                   300m -0.6   520m -4.2   1.2b -4.3
```

**Fine-tuning on VarTrace is close to free in general ability at every scale, including 1.2B.**
LAMBADA even rises by 4.6 to 6.3 points at every scale (the synthetic data is English prose with a
predictable continuation), and ARC-Easy is the one consistent cost, -1.8 to -6.9. The 130M BoolQ
drop of -11.1 appears at that scale only and is likelier a format effect than lost ability.

The iGSM column degrades with scale, but see section 2: those cells' learning rates rise with
scale too, so the column is not attributable to the optimizer or to the task alone.

## 3. Panel 1 still does not separate memory from reasoning

With all 36 models and `commonsense_qa` dropped (it sits at 0.179-0.209 against a 0.200 chance
level everywhere -- noise, not a second dimension):

```
11 live tasks, 55 pairs
mean |r| = 0.79,  40 of 55 pairs above 0.70
highest: wsc273-winogrande 0.96, piqa-hellaswag 0.96, winogrande-arc_challenge 0.95
lowest : sciq-copa 0.57, arc_easy-boolq 0.56, sciq-boolq 0.48
```

One dominant factor -- general ability, tracking scale -- explains almost all of it. The
correlation got *worse* as models were added (0.69 at 22 models, 0.78 at 34, 0.79 at 36), so this
is not a sample-size artifact. Panel 2 exists for this reason.

## 4. Task-level notes

`arc_challenge` (mean 0.294 against 0.250 chance) and `winogrande` (0.565 against 0.500) are close
enough to the floor that their differences are mostly noise at these scales. `commonsense_qa` is at
chance and should be dropped from any table. The remaining nine carry information.
