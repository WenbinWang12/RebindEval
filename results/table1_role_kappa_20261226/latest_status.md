# Table 1 role-gradient κ status

**no new experiment result found**

Inspected on `2026-12-26T08:51:07+00:00` (UTC) at code commit `47c20752487bc3b1f3d00609a95ed3469d6218a7` on `experiment/gsm8k-5pass`.

| Condition | Expected | Completed | Running | Failed | Missing |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed frequency | 8 | 0 | 0 | 0 | 8 |
| Same frequency | 32 | 0 | 0 | 0 | 32 |
| Total | 40 | 0 | 0 | 0 | 40 |

The 40 logical tasks are incomplete in this snapshot. No target result directory, run log or queue record was found in the inspected locations. Statuses reflect the inspected node and accessible storage. The job status on other nodes could not be queried.

Node `ff71ebeb3f754d7975612bd4c7eda4c6-taskrole1-0` had eight idle NVIDIA H100 80GB HBM3 GPUs. Each showed 0 MiB of 81,559 MiB allocated and 0% GPU utilization. No GPU owner, PID or command was present. NVIDIA driver `580.82.07` reported CUDA support through `13.0`.

No per-run protocol warnings were observed because there were no results to verify. The checkpoint, row selection, direction, noise, bootstrap and runtime checks remain unverified for all 40 tasks.

The CSVs have headers and zero measurements. Each result would identify its estimand in the `estimand` column.

- [Mixed-frequency summary](summary_mixed.csv)
- [Same-frequency summary](summary_same_frequency.csv)
- [Machine-readable status](latest_status.json)
- [Queue snapshot and job inventory](queue_status.json)
- [Protocol checks and checkpoint revisions](CHECKS.md)
