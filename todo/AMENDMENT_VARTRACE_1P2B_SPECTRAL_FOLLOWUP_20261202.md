# VarTrace 1.2B spectral continuation on H100X — 2026-12-02

Written before any extension or remaining-block campaign is registered. Authorized
by the operator to perform LR selection and start the subsequent experiments;
ALLOCATION_20261129.md assigns the 1.2B spectral grid and rest to H100X. GitHub main
checked at e19210b. All 270 previously completed formal cells passed the sync audit.

Initial selection on the completed 16-cell k0-o22 grid requires extensions for all
four source/arm cases. A/p05 and A/p1 extend to 1e-5; M/p05 and M/p1 extend to 3e-6.
These are new LR points, not retries. Frozen G1 levels 0–1 eligibility >=90%, S
selection score, smaller-LR tie break and maximum three half-decade extensions
remain unchanged. Persist each round decision; do not write FINAL until no case
requires extension. An unresolved case is excluded from tuned follow-up arms.

Use the same frozen root vartrace1p2b-h100x-20261130, current host
84f9950f98b5d1ce0f1994ec69d6c592-taskrole1-0, GPUs 0–3, microbatch 16, original template
and original prepare/gate/driver/trainer. Existing campaign bytes stay unchanged.
The derived shell adapter only changes host runtime paths, preserves checkpoints,
and refuses existing failure/DONE markers. No marker is cleared and no automatic
scientific retries are allowed. The existing retention and HF archive daemons
continue discovering new registered spectral campaigns in this root. A supervisor
checks the original retention PID/start-time/command identities and fatal sentinel;
on failure it stops the follow-up process group and records the reason.

After selection is final, register previously unstarted spectral blocks k2-o22,
k0-o21 and k2-o21 here, in that order, with the decision file included in campaign
provenance. This implements the allocated spectral migration from the old h200/h100
rest envs; it does not migrate their already-started component campaigns. Each block
has two p0 cells plus up to four tuned cells (18 cells if all cases resolve).
The prior 40-cell estimate is not a fixed campaign count: actual base grid+p0+rest
is 16+2+18=36, with data-dependent extension points added separately. Do not launch
unresolved tuned cases just to reach the planning count.
