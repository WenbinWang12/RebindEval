# Additional AdamW sources and wider validation search

This exploratory expansion follows the fixed-rate SmolLM3 result, the
original two zero-step baselines, and partial SmolLM3 validation scores.
The SmolLM3 and Qwen-7B searches retain their existing rules. Additional
base releases were identified from explicit pretraining recipes before
examining any of their VarTrace outputs. The reference list and revisions
are in [the source audit](../../analysis/open_weight_vartrace_reading_20261217/SOURCES.md)
and [sources.py](sources.py).

1. Include SmolLM2-135M, SmolLM2-360M, SmolLM2-1.7B, TinyLlama-1.1B
   (3T base), original Qwen-1.8B and OLMo-2-0425-1B. Evaluate each
   untouched base on M, G1 and G2. Keep a single GPU class per model.
2. Use the same VarTrace schedule, training budget, optimizer split,
   evaluation, gate, Val selection and boundary rule as in the
   [previous amendment](AMENDMENT_LR_20261216.md). Widen the initial
   AdamW grid to 3e-6, 1e-5, 3e-5, 1e-4, 3e-4 and the initial Muon grid
   to 3e-5, 1e-4, 3e-4, 1e-3, 3e-3. Keep auxiliary AdamW at 3e-5
   and weight decay at zero in all runs. Test both directions of error.
3. For each of the six additional models with two resolved choices,
   use those rates unchanged for a second paired block with rotation 2
   and order seed 20261021. This shifts each family between the common
   and rare halves. It reuses the original probes and therefore tests
   sensitivity to training, with no new independent test sample.
4. Always report the signed Muon minus AdamW valid-derivation gap for
   Rebind alongside the gaps for Train and Seen. Flag a directional
   match to the paper's descriptive pattern only when both fit gaps
   have absolute value at most three percentage points and the Rebind
   gap is negative. Report the reverse, ties, unmatched fit, incomplete
   grids and failed runs as well. A directional match alone does not
   establish statistical significance. Use the paper's log-odds
   interaction alongside the descriptive percentage-point difference.
   No selection or repetition depends on a test gap, its sign or its size.
