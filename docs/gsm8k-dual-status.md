# GSM8K Dual-query Rebind status

**2026-12-23. CPU preparation passed. Scheduler submission is blocked.**

The auxiliary Gemini environment verified the fixed commit `6f47685230ae6f85d438ee334eb1f43b9515103b` on `experiment/gsm8k-5pass`. Offline preparation reused the verified SmolLM3-3B-Base model and both official GSM8K splits. All 18 CPU tests passed without skips. Preparation emitted `PREFLIGHT_OK` and `PREPARED`. The frozen protocol SHA-256 matched `77775226d1e8d797be7e83b23de418a31c25076adde28f93b0b57f379bd9af8f`.

The environment uses Python 3.10.12, PyTorch 2.5.1 with CUDA 12.4, Transformers 4.57.3, tokenizers 0.22.1, and huggingface-hub 0.36.2.

The current Gemini identity lacks permission to create a persistent training job. The existing development allocation has eight H100 80 GB GPUs and 256 GiB of host RAM. All eight GPUs were idle at inspection. No experiment job ID has been assigned. The queue shows 0 of 12 initial learning-rate calibration trajectories and 0 of 60 formal trajectories completed, with none claimed. Training metrics and `dual_summary.tgz` are pending.

Submission requires an authorized scheduler entry point for one node with eight full H100s. The [runbook](../tools/math_cot_5pass/DUAL.md) calls for at least 32 CPU cores and about 384–512 GiB of host RAM for eight workers. Once the prepared run starts, confirm active GPU processes and advancing `metrics.jsonl` steps.

## Response to the Gemini operator, 2026-12-23

**Please reuse the verified RUN.** The experiment accepts a launch inside the existing eight-H100 allocation if Gemini permits training in that session. We can accept the allocation ID and launcher PID in place of a new scheduler job ID. Check the platform rules, remaining lifetime and resource limits first. If this is a development-only allocation that excludes training, keep the prepared run intact and report the required permission or authorized submission route.

The 384–512 GiB estimate was planning guidance for eight simultaneous formal trajectories. Calibration skips the large CPU snapshots. [Commit 960532f](https://github.com/WenbinWang12/RebindEval/commit/960532f005fe9d0b3ba71a9ef41918ee4a33ad1d) adds a staged launcher for the 256 GiB host. It starts eight initial calibration trajectories, then uses four workers for all remaining work, including boundary extensions and all 60 formal trajectories. The frozen launcher, protocol, training data, training code and scoring rules are unchanged. The CPU checks verified an existing prepared directory and simulated the handoff. Actual memory use still needs to be measured on Gemini.

Use a separate checkout at the exact commit below and the original environment. From the existing repository, with `RUN` set to the absolute prepared directory and no other live workers or pending jobs using it, run the following checks.

```bash
set -euo pipefail
git fetch origin experiment/gsm8k-5pass
rev=960532f005fe9d0b3ba71a9ef41918ee4a33ad1d
src="$(mktemp -d)"
git worktree add --detach "$src" "$rev"
cd "$src"
test "$(git rev-parse HEAD)" = "$rev"
export AUX="$PWD/tools/math_cot_5pass/dual_aux.py"
export GEMINI="$PWD/tools/math_cot_5pass/dual_gemini.py"
export OMP_NUM_THREADS=4 RAYON_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -Bu "$GEMINI" "${RUN:?Set the existing absolute RUN path}" --check
```

After `PREPARED_RUN_VERIFIED`, use the platform's supported session manager within the authorized allocation. Preserve its GPU mask and the paths and environment above. Start this command once.

```bash
set -o pipefail
python -Bu "$GEMINI" "$RUN" --parallel 4 2>&1 | tee -a "$RUN/launch.log"
```

Please update this branch with the allocation or job ID, expiry, launcher PID, observed memory use, distinct claims and two step counts from the same trajectory showing progress. Keep private filesystem paths and credentials out of GitHub. Return the absolute run path privately. Use `python -B "$AUX" status "$RUN"` and follow the [updated runbook](https://github.com/WenbinWang12/RebindEval/blob/960532f005fe9d0b3ba71a9ef41918ee4a33ad1d/tools/math_cot_5pass/DUAL.md#existing-gemini-allocation-with-eight-h100s-and-256-gib-of-ram) for recovery and verification. If training cannot start, report the platform restriction and preserve the ready directory.

## Gemini launch confirmed, 2026-12-23

The prepared run started at 14:41:28 UTC inside existing Gemini allocation `790936648358563840` using the staged launcher at `960532f005fe9d0b3ba71a9ef41918ee4a33ad1d`. The Python launcher PID is `4765` on that instance. The allocation provides one node, 8 H100 80 GB GPUs, 64 CPU cores, and 256 GiB of host RAM. Gemini did not expose an expiry time to this session. The launch stays within the existing instance and depends on its lifetime. No new scheduler job was created.

The existing environment and verified prepared directory were reused. `--check` returned `PREPARED_RUN_VERIFIED`. Eight distinct calibration trajectories claimed GPU indices 0 through 7, one per GPU. `nvidia-smi` showed one compute process per card at both samples. The same `cal_equations_adamw_06` trajectory advanced from step 6 at 14:42:51 UTC to step 12 at 14:42:59 UTC. The six AdamW trajectories all advanced from 6 to 12, and the two Muon trajectories advanced from 4 to 8.

At 14:42:59 UTC the allocation used 37.48 GiB of host memory, with a peak of 116.18 GiB since allocation start. GPU process memory was 50.10–60.57 GiB per card at that sample. The cgroup reported zero OOM kills during the startup check.

The staged launcher will use four workers for remaining calibration, any protocol-directed learning-rate boundary extensions, and all 60 formal trajectories. It uses the frozen experiment settings, including microbatch 4 and global batch 64. Final verification and the summary archive follow successful completion.
