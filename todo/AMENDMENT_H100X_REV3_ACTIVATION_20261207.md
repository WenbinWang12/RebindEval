# H100X revision 3 activation, 2026-12-07

Reviewed allocation 1eb449f. Current container exposes four H100 GPUs 0–3, all idle;
use those four only, superseding the assumed eight. H1 grid16+extension1+rest17 are
complete with registered evaluation coverage; no rerun. H4's two old budget smokes
trained but failed evaluation before scoring because reeval_runner was unavailable;
no formal H4 registration exists. Preserve original campaigns and failure evidence.

H3 is authorized by revision 2 after H1's first production selection. Use a separate
root igsm1p2b-h100x-20261207; original 1.2B template/data/models/design/trainer and
S-opfix scoring rule. Derived runner admits 1.2B as well as 300M; S-opfix only relocates
its ROOT to this project; worker omits --delete-weights to preserve evaluation weights.
All scientific settings and the historical 130M known-answer requirement stay intact.
Register current hostname with GPUs0–3, microbatch16, original smoke/gate. Selection
extensions follow the frozen maximum-three-round rule. H5 remains on A100.

H4 recovery restores external helper paths without changing registered trainer bytes;
new host registrations will use fresh reports/runs and preserve old failed smokes.
No formal job may start before its budget-specific smoke passes. H6 waits for final
H3 decision and 4x base registration, then has priority over short H3 rest cells.

## H3 retention-only smoke-summary correction

All two training stages and four evaluated steps passed, including six batch-identity
checks. The original summary failed solely because the deliberately preserved evaluation
weights were not deleted. Correct only that operational predicate: require each retained
weight's SHA256 to match its training weight_report and evaluation COMPLETE weight hash.
Keep original status/manifest/checkpoint/batch/evaluation predicates unchanged. Record the
source and derived summary hashes and preserve the original failed summary/controller marker.
No scientific run or evaluation is retried. Only after the corrected retention proof passes,
archive the resolved marker and resume the existing runner with original preflight evidence.
