# GSM8K Dual-query Rebind status

**2026-12-23. CPU preparation passed. Scheduler submission is blocked.**

The auxiliary Gemini environment verified the fixed commit `6f47685230ae6f85d438ee334eb1f43b9515103b` on `experiment/gsm8k-5pass`. Offline preparation reused the verified SmolLM3-3B-Base model and both official GSM8K splits. All 18 CPU tests passed without skips. Preparation emitted `PREFLIGHT_OK` and `PREPARED`. The frozen protocol SHA-256 matched `77775226d1e8d797be7e83b23de418a31c25076adde28f93b0b57f379bd9af8f`.

The environment uses Python 3.10.12, PyTorch 2.5.1 with CUDA 12.4, Transformers 4.57.3, tokenizers 0.22.1, and huggingface-hub 0.36.2.

The current Gemini identity lacks permission to create a persistent training job. The existing development allocation has eight H100 80 GB GPUs and 256 GiB of host RAM. All eight GPUs were idle at inspection. No experiment job ID has been assigned. The queue shows 0 of 12 initial learning-rate calibration trajectories and 0 of 60 formal trajectories completed, with none claimed. Training metrics and `dual_summary.tgz` are pending.

Submission requires an authorized scheduler entry point for one node with eight full H100s. The [runbook](../tools/math_cot_5pass/DUAL.md) calls for at least 32 CPU cores and about 384–512 GiB of host RAM for eight workers. Once the prepared run starts, confirm active GPU processes and advancing `metrics.jsonl` steps.
