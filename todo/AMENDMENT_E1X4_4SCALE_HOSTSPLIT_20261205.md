# Amendment: E1X4 4-scale, one host class per scale (2026-12-05)

Follows `AMENDMENT_E1X4_4SCALE_20261205.md`. Written before any campaign named here was launched.

## Instruction

The operator (registrant), 2026-12-05, with OSU reachable again:

> OSU现在可以连上了，你可以根据GPU资源数进行完整重新分配了，这样可以不跑重复的实验。这一次性把所有需要跑的都安排分配完吧
>
> OSU可用的GPU是H200 4-7和H100

## What was measured (OSU, 2026-12-04 16:06–16:20 EST)

- H200: of the permitted GPUs 4–7, three run the 300M-2× main campaign (`c496b72f…`, 1 of 8 cells
  complete, 3 running); GPU 5 is held by another user. The serial queue had started nothing: its log
  holds one line, "queue started".
- H100: GPUs 1–3 idle, GPU 0 held by another user.
- A finished 300M-2× cell took 2834 s to train and 1117 s to evaluate, and keeps 5.7 GB; a cell in
  flight holds 16–25 GB. Run roots are on the shared NFS volume, which has 835 GB free (92% used).

## The split

| scale | budgets | host class | campaigns |
|---|---|---|---|
| 300M | 2×, 4× | `h200` | as registered: `300m/e1long/main_h200` (running), `300m/e1x4/{smoke,main}_h200` |
| 520M | 2×, 4× | `h100` | **new**: `520m/e1long/{smoke,main}_h100`, `520m/e1x4/{smoke,main}_h100` |
| 1.2B | 2×, 4× | `h100x` | registered there; inputs in `todo/e1x4_1p2b_inputs_20261205/` |

Every (scale, budget) campaign runs on one host class, so each AdamW/Muon pair does. The spectral
arms at 4× follow the same table: a scale's spectral cells run on the host class of its 4× cells.

Reasons. The H100's idle cards were unused while five campaigns waited behind one driver on the
H200. And the volume cannot hold the 1.2B stage next to the rest: scaled from the 300M cell, sixteen
finished 1.2B cells keep about 320 GB and four in flight about 400 GB more. `h100x` archives and
prunes its checkpoints; OSU has no such loop for this stack.

Nothing else changes: data, learning rates, blocks, step counts, evaluation steps, the per-budget
contract stacks and the gate are those of the first amendment.

## Campaigns withdrawn before launch

Eight frozen `h200` campaigns are not launched. Each was checked to have no claim and no worker
directory; its `CAMPAIGN.json` is untouched and a `WITHDRAWN_UNLAUNCHED_20261205.txt` sits beside it.

| campaign | sha256 |
|---|---|
| `520m/e1long/smoke_h200` | `532f4ece…` |
| `520m/e1long/main_h200` | `755778c2…` |
| `520m/e1x4/smoke_h200` | `22909621…` |
| `520m/e1x4/main_h200` | `089c7cbb…` |
| `1.2b/e1long/smoke_h200` | `94c49224…` |
| `1.2b/e1long/main_h200` | `464e7756…` |
| `1.2b/e1x4/smoke_h200` | `524aa2f7…` |
| `1.2b/e1x4/main_h200` | `135a43b1…` |

The 520M campaigns are registered again with `--host h100` by the unmodified
`prepare_e1x4_4scale.py`. The 520M smokes run again on `h100`, because the gate requires a passing
smoke summary at the same size on each host class a main campaign uses.

## Queue mechanics

`RUN_QUEUE.sh` was stopped while it was still waiting on the 300M-2× driver; that driver was started
by hand and is not touched. Two scripts replace it, both derived from it by `sed` and differing only
in the lines listed:

- `RUN_QUEUE_H200_V2.sh` (on the H200): waits for the 300M-2× main, then 300M-4× smoke and main.
  Differs from the original in its pair list and log messages.
- `RUN_QUEUE_H100.sh` (on the H100): 520M-2× smoke and main, then 520M-4× smoke and main. Differs in
  the python path, host class, report tags (`smoke_h100`, `main_h100`), run-root names, log file
  (`queue_h100.log`) and pair list, and does not wait on the 300M driver.

Each stops at the first failure. Drivers claim idle cards only.
