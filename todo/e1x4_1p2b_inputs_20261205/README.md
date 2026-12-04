# E1X4 4-scale at 1.2B — inputs for H4 and H6

Exported from the OSU shared volume on 2026-12-05 for `../H100X_ASSIGNMENT_20261205.md`
(revision 2). Read `../AMENDMENT_E1X4_4SCALE_20261205.md` and
`../AMENDMENT_E1X4_4SCALE_HOSTSPLIT_20261205.md` first: they hold the contract failure that shaped
the stacks and the split that sends 1.2B to `h100x`.

## Contents

| path | what |
|---|---|
| `scripts/rr_e1x4_4scale_20261205_e1long/` | the frozen stack for the 2× budget (`RR-surface-v4-E1long`, 1364 steps) |
| `scripts/rr_e1x4_4scale_20261205_e1x4/` | the frozen stack for the 4× budget (`RR-surface-v4-E1x4`, 2728 steps) |
| `data_rr_surface_v4_E1long_E1x4.tar.gz` | both budget data directories, 16.3 MB, sha256 `5453d94f…`; extract at the project root |
| `evidence/` | what `gate_e1x4_4scale.py` reads: the two data audits, the two CPU-test logs, the E1 stop-equivalence files, the 1.2B source manifest, and the passing 300M smoke summary from `h200` as a format reference |
| `campaigns_registered_h200/` | the four 1.2B campaigns as frozen on OSU. **Withdrawn before launch**; reference only |
| `INPUTS_MANIFEST.json` | sha256 and size of every file here, and of every member inside the tarball |

The `STOP_EQUIV_*.json` files under `evidence/` are OSU's own runs of the stop-equivalence checks,
the ones the OSU gate read. They differ in bytes from the A100's files of the same names in
`../igsm_e1s_gate_evidence_a100_20261205/`; all eight read `status: pass`.

The two stacks differ from each other in `surface_contract.py` and `TRAINER_CODE_SHA256.json` only.
Every file that a 1.2B campaign registers was hashed against its registered value before it was
copied; none was refused. End-of-line conversion is disabled in this folder.

## Not shipped, because H100X holds them

Four registered members are byte-identical to members of the iGSM closure already on H100X. Check
them by sha256:

| registered path | sha256 |
|---|---|
| `data/rr_surface_v3_SC_o20261022/train.jsonl` | `a6b7b0a9…` |
| `data/rr_surface_v3_SC_o20261022/dev_seen.jsonl` | `1cbcb5b5…` |
| `data/rr_surface_v4_E1s_selection/probe_S.jsonl` | `496a6cbc…` |
| `data/rr_surface_v4_E1s_selection/manifest.json` | `0fa00af4…` |

Full values are under `not_shipped_already_on_h100x` in the manifest. If one is missing, name it in
a status file.

## What the registration must reproduce

- 16 cells: two budgets × sources A, M × {AdamW, Muon} × blocks k0-o22, k2-o22.
- Learning rates, the 682-step selections, not retuned: A AdamW 3e-5, Muon 1e-3; M AdamW 1e-5,
  Muon 1e-4. They are the `lr_table` of the four reference campaigns.
- Evaluation steps: 2× adds 1000 and 1364 to the ten E1 steps; 4× adds 2000 and 2728 as well. Read
  them from the reference campaigns rather than from this sentence.
- One smoke per budget on `h100x` before its main campaign. The gate requires a passing smoke
  summary of the same trainer at the same size on each host class a main campaign uses, and the
  summary carries no size key, so a 300M summary must not be allowed to stand in for 1.2B.
- `prepare_e1x4_4scale.py` knows the host classes `h100` and `h200`. Deriving a paths-only
  relocation for `h100x`, as for the earlier tranches, is expected; the microbatch default is 4 at
  1.2B.
- The 1× cells are not re-run. They are the main-experiment cells of the same blocks.

## Measured on OSU, for planning only

One 300M cell at 2× on an H200: 2834 s training, 1117 s evaluation, 5.7 GB kept, 16–25 GB while in
flight. Nothing at 1.2B has run for this extension on any host.

## Weights

The design keeps final-step weights until the dW spectra are computed and block k0-o22 is exported.
