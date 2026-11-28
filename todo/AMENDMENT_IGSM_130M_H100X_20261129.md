# Amendment: 144 new iGSM 130M component cells on H100X

Written before registration and before any new 130M run, 2026-11-29 Asia/Shanghai.
Operator explicitly authorized running all 144 new component cells here and waived the same-hardware
requirement. Reused six reference arms remain source results; report the cross-host comparison in
analysis. This authorization supersedes the OSU h100/h200 allocation for these new local runs.

Scope: 12 arms (q,k,v,o,attn,gate,up,down,ffn_every3,even_layers,attn_down,gate_up),
two sources A/M, six blocks k0/k2 x 20261021/22/23. No reused arm is retrained.
Use original design learning rates, fp32, global batch 64, 682 steps and ten registered evaluations.
Host class h100x, current hostname at registration; all eight idle H100 GPUs eligible, microbatch 32.
Run the original two-cell four-step E4F smoke before formal work.

Use a distinct report project `RebindEval-frozen/igsm130m-h100x-20261129` and distinct permanent run
root `RebindEval-runs/igsm130m_20261129`. Its scripts/data are references to the existing verified
OSU project, not replacements. The immutable delivered template retains its source root; all frozen
inputs and source identities are checked before the new registrations. Missing original source
manifest and model aliases may be installed only at previously absent paths with byte/hash validation.

The old VarTrace chain FAILED marker has been inspected: smoke registration failed on a missing
schedule, now restored by its original manifest SHA256. That legacy chain remains stopped and its
marker is preserved. This new independently authorized 130M campaign has separate reports/failure
state; it does not resume VarTrace or suppress any failure in the new campaign.

No frozen campaign or runtime is edited. Use the existing H100X persistent-lock driver and retention
adapter. Run retention before formal cells; never prune checkpoints before verified packaging and
remote archive. Fail closed on smoke, gate, driver or retention errors; no automatic third attempt.
All original model/code/data hashes and registration/launch evidence are retained. Source ownership
notice is published in this repository; operator has directed immediate local execution, not waiting
for source queue acknowledgement. No GitHub pull is performed before operator notification.
