# Two larger open-weight releases, 2026-12-17

The first ten two-block comparisons were known before selecting these two
additional checkpoints. This exploratory extension uses public pretraining
records for both releases. Freeze before measuring either
new release on VarTrace. Report all results regardless of direction.

- Ai2 Olmo-3-1025-7B, revision `a81bae42db3975be1671e27b9c9a56da1a9f980f`.
  Label its pretraining optimizer separately as SkipStepAdamW, a variant
  that can suppress updates on loss or gradient norm outliers. H200 NVL,
  training microbatch 8.
- LittleLearner unfiltered-5b-base, revision `5a4b4c69fbcf940d1d19009b6c2fea37f9ee9066`.
  Independent Qwen3 architecture, sharded Muon pretraining. H100 NVL,
  training microbatch 4. It provides a second size within the LittleLearner
  project. It gives no information on Alibaba's training optimizer.

Apply the [five-rate search](AMENDMENT_EXPAND_20261216.md), including a
step-zero baseline, one epoch per run, the same 64-example global batch,
AdamW auxiliaries at 3e-5, the frequent Seen gate, separate Val choices
and the original boundary rule. At most two extensions per side and arm.
Use both selected rates unchanged in rotation 2 with seed 20261021.
Use the same test items, primary valid derivation metric, three-point fit
criterion and paired log-odds interaction. Compare within each release.
Include the two new models alongside the original ten in the final scan.

The [memory check](MEMORY_20261217.md) subsequently set the LittleLearner
microbatch to 2 before the first candidate. The [device record](AMENDMENT_DEVICES_20261217.md)
specifies which candidates ran on H100 NVL or H200 NVL.
