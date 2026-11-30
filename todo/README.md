# todo — work queued for the new 8×H100 host

**2026-11-30:** [VarTrace activation and verified prior uploads](H100X_VARTRACE_START_20261130.md). Previous iGSM 72 + 144 cells are accepted and archived; this container currently has four H100s.

**130M execution authorized and started:** [144-cell run](H100X_130M_RUN_20261129.md).
Operator waived same-hardware restriction; six campaigns registered, smoke running before formal chain.

**2026-11-29 recovery work started:** [executed recovery and remaining source questions](H100X_RECOVERY_PROGRESS_20261129.md).
Checkpoint uploader/finalizer resumed; missing schedules and trainer manifest recovered by exact hashes.

**2026-11-29 H100X recovery:** see [current local queue and blockers](H100X_QUEUE_AND_BLOCKERS_20261129.md)
and [machine-readable queue](H100X_QUEUE_20261129.json). Local iGSM is 72/72 compute-complete
(40/72 checkpoints archived); local VarTrace is blocked at smoke registration.
GPU chains are stopped; the live-status snapshot now distinguishes the active checkpoint uploader.

Written 2026-11-27 from the measured state of every host (`STATE_20261127.md`). Read that file first:
every number below comes from it, and if it is more than a day or two old, re-measure before acting.

**2026-11-27 source handoff:** the missing 1.2B inputs have now been recovered from OSU/A100
into a private, hash-verified transfer bundle. Read
[`H100X_SOURCE_HANDOFF_20261127.md`](H100X_SOURCE_HANDOFF_20261127.md) before continuing bootstrap.
It also corrects the separate-storage queue handoff and records a fresh OSU audit; source recovery
does not mean H100X has imported the bundle or passed smoke.

**2026-11-27 13:40 UTC H100X correction:** the 493-file bundle and 93 explicit
template records verified, but actual iGSM smoke exposed five omitted indirect
builder data files. Both smoke cells passed training and failed first-attempt
evaluation; no component cell ran. The chain's FAILED marker is retained.
See [the missing-input handoff](H100X_MISSING_RUNTIME_INPUTS_20261127.json),
[failure evidence](H100X_SMOKE_FAILURE_20261127.json), and current
[HOST_FACTS.md](HOST_FACTS.md). The exporter/checker now require those files;
`--profile igsm-runtime-support` exports only the five original missing inputs.

## What this folder is

The experiment tooling that **runs** is on the servers, frozen and SHA256-checked at registration.
A **reference copy of it is now in [`../tools/`](../tools/)** — read it to understand what a stage
does and what an env file must contain, but never copy a file from there onto a server that has run
campaigns: one changed byte stops every campaign registered against the old hash.

This folder carries the *plan*: which experiments, in which order, on which blocks, with the exact env
files and commands, and the acceptance test for each. `00_BOOTSTRAP.md` says how to get the code,
data, models and template campaigns onto the new machine.

Every task file is self-contained: goal, why it is worth GPU time, exact commands, what to check
before starting, what must be true when it is done, and what to do when it is not.

## The one-paragraph summary

OSU h200 is the bottleneck of the whole campaign. Four 1.2B blocks — 144 cells, about 162 GPU-hours —
are queued behind one another on it, and other users hold most of its GPUs, so our share has been
as low as one GPU. At one GPU that queue is eight days. The new 8×H100 exists to take that queue.
Moving those three blocks is worth roughly **20 hours instead of 2–8 days**, and it completes the
1.2B column of two tables in the paper, which is today the largest visible hole in the results.

## Read this first: what changed since the plan was written

This folder was written on 2026-11-27 without knowing what the new host was. Several things in it
have since been corrected, twice because H100X was right and the plan was wrong. **The corrections
are the current instructions**; where a task file and this list disagree, the task file wins.

| | |
|---|---|
| **Task 3's premise was wrong.** | It said the iGSM spectral table was "empty at every scale". It is empty **above 130M**: `DESIGN_E4F.json` records `spectral_arms.reused = "igsm/130m (E4S, six blocks)"` and those numbers are already in the paper. **Start at 300M, not 130M.** H100X caught this; see [`08`](08_ANSWER_TO_TASK03_REQUEST.md). |
| **Task 4 is done.** | The failed evaluation was re-run on an idle GPU on 2026-11-27: M, G1, G2 and CF batch checks all pass, `COMPLETE.json` `status: pass`, STATUS set to complete with the failed attempt preserved, and the `.FAILED` marker cleared. Five chains are unblocked. |
| **The runtime files are not 5, they are 24.** | A SHA256 preflight cannot catch them: none is in any campaign's `code_files`/`data_files`. See [`07`](07_RUNTIME_DEPS.md), which also carries every authoritative hash. |
| **`requirements.txt` was missing `networkx`.** | `same_family()` compares program graphs with it, and a wrong version fails a run whose data is correct. Now pinned at 3.4.2 — my omission. |
| **Downloads from the mirror drop part-way.** | Not slow: they die. Use `curl -C -` retried until the SHA256 matches. Measured, after an earlier note in this folder claimed the opposite. |

## The full inventory of what is left

[`OUTSTANDING_20261129.md`](OUTSTANDING_20261129.md) lists **every** experiment the design files
specify and the project has not produced — seven items, checked against both the designs and the
dashes left in the paper's generated tables. Read it before picking up work that is not in the
priority order below; two of the items there are cheaper and more valuable than they look, and one
(role-wise iGSM) is blocked by a data-compilation step rather than by compute.

## Priority order

| # | task | state |
|---|---|---|
| 1 | [iGSM 1.2B, k0-o22 + k2-o22](01_igsm_1p2b.md) | 72 cells, ~131 GPU-h. Inputs delivered; the point of this machine |
| 2 | [VarTrace 1.2B, k2-o22](02_vartrace_1p2b_k2o22.md) | 36 cells, ~31 GPU-h. Completes `tab:vtcomp` 1.2B |
| 3 | [iGSM spectral selector](03_igsm_spectral_selector.md) | code, no GPU until its grid runs. **Start at 300M**; inputs delivered |
| 4 | [the 520M spectral failure](04_blocked_spectral_decision.md) | **done 2026-11-27**, kept for the record |

## Delivered to this host, and where

Everything below is in the private dataset `WUrbane/rebindeval-transfer-20261127`, fetched through
`hf-mirror.com`. Each prefix carries a `RECEIPT.json` with per-file hashes.

| prefix | what | sha256 of the archive |
|---|---|---|
| (root) | `osu-complete.tar.gz` — the two 1.2B templates and their full closure, 493 files | `653ed094…` |
| `runtime_20261128/` | the 24 runtime files the builder reads, 324 MB raw | `69410e58…` |
| `igsm300m_20261128/` | iGSM 300M template + closure + decisions + model identities, 92 files | `2554ac8e…` |
| `igsm130m_20261128/` | iGSM 130M `TEMPLATE_20261125` + closure + amendment + the E4S/E4C spectral audit, 63 files | `88cc1df6…` |

**Nothing is now owed from the source side.** All five requests in
`TASK03_SELECTOR_PREPARATION.md` are answered; see [`08`](08_ANSWER_TO_TASK03_REQUEST.md) for what
each archive contains and for two findings that matter:

- `scripts/rr_surface_v5_scale_20261024/` **does not exist on OSU**, confirming your report. The 16
  affected files were located **by SHA256 across the whole tree**, not by name — and three of them
  are *not* in `rr_e4f_igsm_20261121/`, while two files of that name there have different hashes.
  Copying that directory wholesale would have given you the wrong `train_surface.py`. One file,
  `TRAINER_CODE_SHA256.json`, is unresolved and listed as such in the receipt.
- the design's "six blocks" for the reused 130M spectral arms spans **two** campaigns, E4S (four
  blocks) and E4C (two). Reconciling "E4S" against a four-block campaign alone looks like a gap and
  is not one.

## The other files here

[`STATE_20261127.md`](STATE_20261127.md) is the measured state the plan rests on — re-measure before
trusting it. [`00_BOOTSTRAP.md`](00_BOOTSTRAP.md) and [`HOST_FACTS.md`](HOST_FACTS.md) are the
provisioning record. [`pkg_profile_h100x.patch.md`](pkg_profile_h100x.patch.md) adds this machine to
the packager, and is **not optional**: by rule 5 below an unpackaged result on a machine that can go
away is not a result. [`06_RELAY_STATUS.md`](06_RELAY_STATUS.md) covers the transfer route.
[`CODEX_PROMPT.md`](CODEX_PROMPT.md) is the prompt for an agent here, sanitised — this repository is
public, so no key may be committed to it.

## Rules that are not negotiable

These come from the project's standing practice and from mistakes already made and paid for:

1. **Never edit a frozen `CAMPAIGN.json`.** If a campaign must change host class, it is re-registered,
   which changes `campaign_sha256`, and that needs a dated `AMENDMENT_*.md` written *before* the first
   run and copied to the project folder and the server's report dir. Re-registering a block that has
   already run cells is a different and much heavier thing than re-registering one at zero.
2. **One host class per block.** All arms of a block run on one host class so that every contrast is
   between runs on the same hardware. The three blocks in tasks 1 and 2 are at **zero** completed
   cells, which is the only reason they can move at all.
3. **Take GPUs only when idle.** No other user's job is ever displaced. The worker takes a single
   device under `flock` on `/tmp/rr_surface_gpu<N>.lock`; exit code 75 means deferred, not failed.
4. **A `.FAILED` marker stops everything behind it.** Run `ls reports/RR_E4F_20261121/*.FAILED`
   before starting any chain, and do not clear a marker to get past it.
5. **Package before anything is deleted.** Trained weights are hard-linked and their dW spectra
   computed before deletion; results are packaged with `make_e4f_components_pkg_remote.py`. A result
   that exists only on a machine that can go away is not a result yet.
6. **Report what happened, including what failed.** If a cell fails twice, stop and say so with the
   log; do not restart it a third time and do not fabricate a marker.

## Host class naming

The new machine must use its **own host class name**, not `h100`. OSU's H100 box is already
`h100`, and `e4f_chain.sh` refuses to run unless `hostname` equals the env file's `HN`, while a
campaign registered for one class is skipped by every chain of another class. Using `h100` again
would make two different machines indistinguishable in the campaign record.

Use **`h100x`**. It appears in `RUN_STATE_h100x.json`, `driver_h100x.log`, `smoke_h100x/`, and in
the `hosts` key of every campaign this machine registers — which is exactly what keeps it separable
from OSU in the record.
