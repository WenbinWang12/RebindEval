# todo — work queued for the new 8×H100 host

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

## Priority order

| # | task | cells | GPU-h | why now |
|---|---|---|---|---|
| 1 | [iGSM 1.2B, blocks k0-o22 and k2-o22](01_igsm_1p2b.md) | 72 | 131 | completes `tab:igsmcomp` 1.2B; the deepest part of the h200 queue |
| 2 | [VarTrace 1.2B, block k2-o22](02_vartrace_1p2b_k2o22.md) | 36 | 31 | completes `tab:vtcomp` 1.2B |
| 3 | [iGSM spectral selector](03_igsm_spectral_selector.md) | — | code | the only reason iGSM spectral arms are empty at **every** scale |
| 4 | [the 520M spectral failure](04_blocked_spectral_decision.md) | 1 cell | minutes | one `.FAILED` marker stalls five chains; needs a re-run on a quiet GPU, not a decision |

[`CODEX_PROMPT.md`](CODEX_PROMPT.md) is the prompt to hand an agent on the new host, together
with what was checked about the two API credentials (neither is needed for the runs as
configured). It is kept sanitised: this repository is public, so no key may be committed to it.

Two supporting files belong to tasks 1 and 2 and are not optional:
[`HOST_FACTS.md`](HOST_FACTS.md), which the bootstrap fills in and whose values the env files need,
and [`pkg_profile_h100x.patch.md`](pkg_profile_h100x.patch.md), which adds this machine to the
packager — without it the results cannot be packaged, and by rule 5 below an unpackaged result on a
machine that can go away is not a result.

Tasks 1 and 2 are pure GPU work and can start as soon as the bootstrap passes. Task 3 is a code task
that unblocks a whole family of experiments and needs no GPU until its grid runs. Task 4 turned out
to be a re-run rather than a decision: the failing evaluation is a roughly one-in-1540 tie-break
flip under GPU contention, and it passes when re-run.

Do task 1 first, pass its acceptance test, then do task 2. Each block uses all eight idle GPUs;
task 1's two blocks run in order, as its task file specifies. Do not split the GPUs between these
chains. Task 3 follows tasks 1 and 2; task 4 remains the user's decision.

For this host, the operator requires all files, including run directories and packages, under
the persistent `/gemini/user/private` storage. Its availability and the bootstrap blockers are
recorded in `HOST_FACTS.md`; neither the Git checkout nor base-model downloads substitute for the
frozen experiment project and its 1.2B templates. The operator subsequently selected direct use
of this storage and instructed us to stop investigating cross-directory links; use
`RUNS=/gemini/user/private/RebindEval-runs`. Persistent session continuation starts at
`/gemini/user/private/RebindEval-session/START_HERE.md`.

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
