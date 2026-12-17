# Equal fit on ten public checkpoints

The exploratory follow-up uses the 40 selected optimizer trajectories in the completed ten-model scan. Results at the one-epoch endpoint were known. The learning rates and checkpoint revisions were fixed from the original ten-model snapshot before the new measurements. Every release has AdamW and Muon fine-tuning in k0 (order seed 20261022) and k2 (20261021). Training uses the original microbatch, total batch of 64, optimizer implementation, data schedule, and learning-rate schedule with a horizon of 682 updates. The replay stops early only once the required fit measurements are available.

## Measurement

At steps 20, 30, 45, 70, 100, 150, 220, 320, 460 and 682 we measure teacher-forced token NLL on the 64 Train examples in the four families at 10,240 exposures in that block. Each example contributes the mean cross-entropy of the reference solution and EOS, excluding its prompt. The panel mean weights all 64 examples equally. Step zero is measured as a guard against crossings before step 20. Decoding uses the settings of the open-checkpoint extension, including BF16 autocast, the original prompts and a greedy limit of 256 new tokens. Gold NLL uses FP32 without TF32 matmuls.

For each trajectory separately, find the first adjacent pair of scheduled readings that goes from above 0.01 to at most 0.01. An initial value at or below threshold and a trajectory that never reaches threshold are recorded separately, without extrapolation. Only the preceding state needs to be retained in host memory. The two bracketing states are evaluated on 256 Seen and 768 Rebind examples. A bracket involving step zero is marked in the report.

For each panel interpolate the count of valid outputs between these two states using the fraction of distance to the threshold in log NLL, flooring NLL at 1e−7 for the logarithm. Divide by the panel size to obtain the interpolated validity rate. For the interaction, round the interpolated count to the nearest integer (ties to even) and add 0.5 to the correct and incorrect counts before taking the log odds. Compute the Muon minus AdamW contrast on Rebind, subtract the corresponding contrast on Seen, then average the two block interactions with equal weights. A sensitivity analysis retains fractional counts. Do not divide rates on a 0–1 scale by 100.

Intervals condition on the selected rates and NLL crossing locations. They use 10,000 paired bootstrap samples of 16 families and two blocks with replacement, with shared family draws across probes, endpoints, arms and blocks. Single-block intervals only resample families. Two blocks give limited information on training variability. No adjustment for multiplicity is applied.

## Scope and validation

These are fresh replays. All use idle H200 NVL devices. The initial H100 NVL runs of SmolLM2-135M, SmolLM2-360M, SmolLM3-3B and Qwen-7B therefore change GPU class for both optimizers. Per-step reference losses are retained for comparison with the earlier trajectories. The remaining six bases stay on H200 NVL. The run receipts retain the baseline and replay hardware, original code and schedule hashes, per-item NLL, generated text, and matched endpoint scores. The final-step results in the side-by-side table are taken from the original experiments. The threshold results come from these new runs. A difference between these readouts need not be caused by fit alone.

The audit rechecks every endpoint generation with the VarTrace scorer. Only complete pairs enter block estimates. Both blocks must be present for the model mean. Empty table entries denote unavailable estimates.
