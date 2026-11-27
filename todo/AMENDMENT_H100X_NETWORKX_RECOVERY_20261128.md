# H100X NetworkX recovery and zero-cell hostname registration

Written before recovery on 2026-11-28 (machine UTC clock: 2026-11-27).

The operator explicitly instructed: “解除限制，，你用新的后这不是不失败了嘛，，按照要求完成所有安排的实验吧”.
This authorizes evaluation attempt 3 for the two existing iGSM smoke cells after
the source-prescribed NetworkX 3.4.2 fix. It supersedes the earlier prohibition
on a third attempt for this resolved failure. The original two failed attempts,
logs and campaign remain intact; no new smoke identity hides those attempts.
Future unrelated failures retain the documented stop-and-diagnose procedure.

NetworkX 3.7 changed directed graph hashes. With 3.4.2, all 1,088 registered
M/G1/G2 probes pass both stored hashes and full BuilderV2 reconstruction, as
recorded in H100X_NETWORKX_FIX_VERIFIED.json. Frozen data, training, scoring
code and smoke campaign cc367b1ccae4ddd50cd587906c8d0e9e6d2e24a045089267fc7c3589cab72b2f
are unchanged. Training is reused, and only evaluation is repeated on idle
GPUs under the same persistent locks.

Before evaluation, copy and SHA256-verify every smoke step weight and snapshot
the report evidence under permanent recovery storage. The unchanged evaluator
may then remove its original weight paths after scoring, as required by the
original smoke acceptance test; identical preserved copies and checkpoints
remain. No only-copy trained bytes are discarded. Package and verify an
off-host copy of the resulting reports before any preserved data is removed.

Only after the original smoke summary passes may the original chain FAILED
marker be moved into the recovery archive with a resolution receipt, following
todo/07_RUNTIME_DEPS.md. Never clear it merely to launch a chain.

The current hostname is 48054ad87e6cfb9cc1b16add6cfb7d96-taskrole1-0. The formal
iGSM k0-o22 registration has zero attempted/completed cells and no claims.
Archive its existing report directory outside the active report tree, then
re-register through the existing registrar with this hostname, the same root
and other arguments. Record a complete field comparison before first training;
only the hostname and registration timestamp may differ. k2-o22 and VarTrace
will be registered for this hostname when their sequential chains reach them.
The previous amendment covering these three h100x blocks still applies.

The non-frozen acceptance supervisor may accept attempt 3 only for these exact
two smoke cells, with this amendment and the graph preflight hash linked in
AUTHORIZED_ATTEMPT3.json, successful worker status, and original smoke summary
pass. Formal cell retry counts and all task acceptance tests remain unchanged.
