# Rev4 status first — H100X 2026-12-11

Upstream bb63fc8 reviewed; operator subsequently explicitly authorized launching H4/H6
and using every available GPU. This inventory precedes any launch in the new host.

Eight H100 80GB GPUs are visible, all idle; hostname is
`e584c370c8b36a6a04a4f3068ce68ea7-taskrole1-0`. Old worker/driver PIDs do not survive.
Persistent campaign/run files do survive. STATUS.json is a coverage inventory, not
full acceptance: complete means worker complete plus every registered eval marker.

H4 formal: 0/16 completed (8 at 2x and 8 at 4x). H6 formal: three unaffected k0-o22
cells completed with all 14 evaluation markers: A/p05, A/p1, M/p05. They must not
be rerun. The M/p1 1e-4 attempt is excluded; the corrected rate is 3e-5 per the
0dbd8fea… decision amendment. H6 has five remaining valid target cells.

H3 completed grid: 16 base + 2 extension. k0-o22 p0 has 1/2 complete; the rev4
assignment limits H100X to H4/H6. No H3 rest campaign exists under this host's
1.2B root, so no locally completed rest cell conflicts with OSU's 18-cell ownership.

The original frozen campaigns, old smoke failures and tie hold remain immutable.
Recovery will document any hostname-only infrastructure registration and any
corrected H6 campaign before launching; finished evidence is preserved and reused.

Activation update: both H4 smokes passed, all eight GPUs now hold formal workers. See [running status](../../todo/H4_H6_RUNNING_REV4_20261211.md) and ACTIVE_STATUS.json.
