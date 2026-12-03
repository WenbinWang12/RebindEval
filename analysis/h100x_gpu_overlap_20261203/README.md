# H100X idle-GPU diagnosis and scheduling change

At inspection GPUs 0/3 were empty while GPUs 1/2 trained at 99–100% utilization.
Cause: the outer shell waited for all six cells of k2-o22 before registering the
next independent six-cell block. This is queue tail underutilization, not slow kernels.

The dated amendment enables two independent chain launchers for k0-o21 and k2-o21,
sharing the existing GPU pool and original worker's exclusive GPU locks. Both
campaigns passed the original execution gate and started at 05:58:23 UTC Dec 3.
The old outer shell alone is suspended; its driver and active workers continue.
The overlap supervisor resumes it after both new chains finish, so it skips them.

All four GPUs now have scientific workers: two original evaluations on GPUs 1/2
and two new training workers on GPUs 0/3. GPU utilization can dip during model loading,
checkpoint I/O and evaluation; full occupancy is not a promise of 100% sampled SM
utilization at every instant. Pending cells can fill free GPUs across block boundaries.
No training settings, cell membership, host-class pairing or checkpoints were changed.
