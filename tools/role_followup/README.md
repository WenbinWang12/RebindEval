# VarTrace paired name intervention

The question is whether changing only a variable name shifts predictions
toward the value in its old training role, and whether this shift differs
between optimizers. The panel is built before any checkpoint is scored.

## Scope

Use the archived E4F endpoints from block `k0-o21`, step 682. The two
pretraining optimizers are crossed with the two fine-tuning optimizers at
130M, 300M, 520M and 1.2B. These 16 checkpoints are supplemented by 18
spectral checkpoints at powers 0, 0.5 and 1 for the three smaller sizes.
The archive has no 1.2B spectral cells. Each of the eight bases also gets
one paired displacement analysis, for 42 tasks in total.

This is conditional on one training block and the archived learning rates.
It does not estimate a training-seed interval or match the arms on training
loss. The two 130M displacement comparisons are exploratory because the
original exports did not record the base revision.

## Measurements

* Start at the gold prefix preceding the first numeric operand in G2.
  Replace the operand name throughout the prefix with each of two names
  that were assigned distinct other roles in training. Keep the numbers,
  graph, correct token and both alternative tokens fixed. Each alternative
  identifies a unique value already shown in the prefix. Include eligible
  sites irrespective of generation success. There are 958 of 2,448 sites,
  covering 160 parents and 13 of 16 families.
* Let `a` and `b` denote the values of the training roles for names A and B.
  Attraction is half the change in log odds of `a` versus `b` between the
  A and B prefixes. Positive values can occur without a rank reversal.
  Report signed ranking preference and the correct-token margin as well.
  Repeat on 609 sites with equal name exposures and on 604 where neither
  competitor is the second operand. These subsets may overlap.
* Generate the original M, G1 and G2 probes separately. Measure valid traces,
  correct answers and exact matches. The G2 gap is Muon minus AdamW in
  percentage points of valid traces.
* For each base, project both actual displacements `W_base - W_end` on
  gradients from the same 256 M training anchors. Each anchor supplies
  the average gradient of two permutations, the original minus that
  average, and the difference between the two permutations. Fit pooled
  normal equations with and without the third noise component. Compare
  absolute pairing-to-shared coefficient ratios. This projection is
  descriptive and does not establish mediation.

Behavior and attraction contrasts average within parent, then family.
Use 20,000 paired family resamples and preserve the shared family across
checkpoints in macro estimates. Displacement intervals refit the pooled
equations in each paired family resample.

## Reproduction

Use a fresh Linux output directory, accessible pinned Hugging Face assets,
PyTorch 2.5.1 with CUDA, Transformers 4.47.0, NumPy and safetensors.
The example uses one already allocated visible GPU. The run automatically
checks the code, data, model and panel hashes and resumes complete outputs.

```bash
python -m unittest discover -s tools/role_followup
python tools/role_followup/run.py run --root runs/vartrace-replication --gpus 0 --batch 32
python tools/role_followup/run.py report --root runs/vartrace-replication
```

The `packet` directory contains the protocol, coverage, per-arm records,
`summary.json` and `SUMMARY.md`. The summary requires all 42 outputs.
The independent CPU analysis in `osu_sensitivity.py` takes the previous
OSU step-zero run with its schedules, manifests, logs and per-question
Gram arrays. It repeats the family bootstrap after removing decomposition
rows sharing a parent with the update batch. Keep those estimates separate
from the endpoint displacements and from runs with different update batches.
