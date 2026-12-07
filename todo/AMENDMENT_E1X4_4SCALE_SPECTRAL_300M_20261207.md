# Amendment: E1X4 4-scale, the spectral arms at 4× — 300M, OSU H200 (2026-12-07)

Written, and placed on the volume, before any spectral cell of this extension was registered on any
host. It adds no cell to the design. It records how the design's `spectral_4x` cells are registered
at 300M now that the learning-rate decision they wait for exists, and one consequence of that
decision: the tranche has **six cells, not eight**.

## 1. What the design says, and what was waiting

`designs_4scale/DESIGN_E1X4_4SCALE.json` (sha256 `f028ab6d…`): `spectral_p05` and `spectral_p1` run at
1× and at 4× (2,728 steps); the 1× cells are the E4F spectral cells of the same blocks and are not
re-run; the 4× cells are new, eight per scale (two sources × two arms × rotations k0 and k2 of order
seed 20261022), at "the learning rates selected in E4F for spectral_p05 and spectral_p1 at that scale
and source (E4F_SPECTRAL_LR_DECISION.json). Spectral cells are registered only after that decision
exists".

The allocation of 2026-12-05 (`todo/H100X_ASSIGNMENT_20261205.md`, H6) puts a scale's spectral cells
on the host class of its 4× AdamW/Muon cells: 300M on the OSU H200, 520M on the OSU H100, 1.2B on
H100X. The 300M AdamW/Muon cells at 2× and 4× finished on the H200 on 12-05 (16 of 16).

## 2. The decision

H100X published the iGSM 300M decision in commit `8de3442`:
`analysis/h100x_resume_20261207/IGSM_300M_FINAL_DECISION.json`, sha256
`f01ea209fd420954092093317eed2536245930c237235d7ebbfe789857b30c41`, 7,393 bytes, schema
`e4f-spectral-lr-decision`, task iGSM, size 300M, block k0-o22, `complete: true`, one extension round.

| source | arm | learning rates tried | decision |
|---|---|---|---|
| A | spectral_p05 | 1e-4, 3e-4, 1e-3, 3e-3 | **1e-3**, final |
| A | spectral_p1 | 1e-4, 3e-4, 1e-3, 3e-3 | **unresolved**: no point eligible (Seen stays below the 90% the rule requires; best 85.9%) |
| M | spectral_p05 | 1e-5, 3e-5, 1e-4, 3e-4 | **3e-5**, final |
| M | spectral_p1 | 1e-5, 3e-5, 1e-4, 3e-4, 1e-3 | **3e-4**, final |

## 3. Six cells, not eight

`DESIGN_E4F.json`, `spectral_arms.learning_rate`: "If no point is eligible the case is reported as
unresolved and its arm is not run on the other blocks." The E1X4 design gives a 4× spectral cell the
rate *selected* in E4F; for source A at p = 1 nothing was selected. So that (source, arm) gets **no
4× cell**, as it gets no further 1× cell in H100X's continuation of H1 (five cells a block instead of
six, its note of 12-07). No rate is substituted: the best ineligible rate would be a rate the
selection rule rejected, and a new grid would be a retuning the design rules out.

Registered: A p=0.5 at 1e-3, M p=0.5 at 3e-5, M p=1 at 3e-4, each at rotations k0 and k2: **6 cells**.

Consequence for the reading, stated now. The design's spectral reading is "advantage persists if the
interval of p1 − muon excludes 0 above in **both** sources". At 300M that contrast exists for source
M only, so the "both sources" condition **cannot be evaluated at 300M**; p1 − Muon is reported for
source M, p05 − Muon for both, and the missing cell is reported as unresolved, not as a null.

If the operator wants the A, p = 1 pair run at a chosen rate after all, that is a new registration
under its own note; the two cells would fit behind this queue on the same host.

## 4. How the cells are registered

The registered 4-scale stack `scripts/rr_e1x4_4scale_20261205_e1x4` is used **unmodified**: trainer
(`train_surface.py`, `2a7b5081…`, the trainer of the E4F iGSM selection at this scale), worker,
driver, evaluator, gate, smoke summary. Its worker already passes `--spectral-power` and
`--spectral-anneal-steps` when a cell's optimizer is `spectral`. What it lacks is a registrar that
writes such cells; `prepare_e1x4_4scale.py` writes AdamW and Muon only.

New, outside the stack, in `scripts/rr_e1x4_4scale_20261207_spectral_tools/` on the volume and in
`todo/runtime/e1x4_4scale_20261205/` here:

| file | sha256 | role |
|---|---|---|
| `prepare_e1x4_4scale_spectral.py` | `4a9b947e4ac4bd523bb707211d557ad50efbd6aa955ca983e75155ff22854ae3` | registrar: reads the rates from the decision file and from nowhere else; refuses a decision of another task, size or block, an incomplete one, or one whose own list of unresolved units disagrees with its entries; registers on the 4× data contract only |
| `RUN_QUEUE_E1X4_SPECTRAL.sh` | `af2670922c6429877786f73a2b486a7b082555a924558c16997fbaa4de2b2ca6` | smoke → smoke summary → main, the `run_one` of `RUN_QUEUE_H200_V2.sh`; checks the decision's sha256 and 150 GB of free space first; waits while another of our drivers runs on the host |

The registrar and the decision file are both entered in each campaign's frozen inputs (`code_files`,
`data_files`), so the gate and every worker re-hash them and refuse to run if either has changed.

A dry run of both registrations in scratch on the H200 (01:10 EST on 12-07, discarded) showed, against
the registered AdamW/Muon 4× campaign of the same size:

- every spectral cell differs from the AdamW cell of the same source and rotation **only** in `id`,
  `unit`, `run_dir`, `optimizer` and (source M) `main_lr`, and adds `arm`, `spectral_power`,
  `spectral_anneal_steps` (0, as in E4F). Schedule and its hash, 2,728 steps, the fourteen evaluation
  steps, auxiliary rate 3e-5, TF32, source model: identical;
- the 14 stack code files are the same 14, byte-identical; the data files are the same, plus the
  decision file; campaign keys identical except the report and run paths, the learning-rate table and
  three added keys (`arms`, `spectral_lr_decision`, `unresolved`);
- a second registration into an existing report directory is refused; a 520M registration from the
  300M decision is refused; the gate passes the smoke campaign and **refuses the main campaign while
  no spectral smoke exists**.

Each cell is its own unit (as the 130M spectral cells of E1X4 were): no optimizer pair has to share a
host class, because every cell of this tranche runs on one.

## 5. Smoke

The gate of this stack accepts, for a main campaign, any passing smoke of the same trainer and size
found under the folder it is pointed at. Pointed at `300m/e1x4`, it would accept the AdamW/Muon smoke
of 12-04, which never built the spectral optimizer. The queue points it at **`300m/e1x4_spectral`**,
so the main campaign requires a passing smoke of the spectral optimizer on the H200.

Smoke cells: source M, p = 0.5 at 9e-6 and p = 1 at 9e-5 (0.3 × the decided rates, the stack's smoke
convention), rotation k0, 4 steps, scored at steps 2 and 4 on eight rows per probe.

## 6. Where, and at what cost

| | |
|---|---|
| host, cards | OSU H200, GPUs 4–7, idle cards only (all four idle since the role-wise 1.2B leg ended at 22:19 EST on 12-06) |
| reports | `reports/RR_E1X4_4SCALE_20261205/300m/e1x4_spectral/{smoke_h200,main_h200}`, decision copied beside them |
| run directories | `runs/rr_e1x4_4scale/{smoke,main}_300m_e1x4_spectral` |
| log | `reports/RR_E1X4_4SCALE_20261205/queue_spectral_h200.log` |

The spectral update takes a singular value decomposition of every hidden matrix at every step. In
E4F at 300M that cost about 13.7 s a step on the A100 (a 682-step cell took 3.2 h against 0.6 h). A
2,728-step cell is therefore expected to take 11 to 13 h, and six cells on four cards about a day.
The estimate is from another host class and will be replaced by the measured figure.

Disk: the volume had 469 GB free at 01:05 EST. A finished 300M cell keeps about 6 GB (final
checkpoint; scored weights are deleted as they are scored). The final checkpoints stay in the run
directories for the update spectra the design asks for; this queue prunes nothing.

## 7. What is still owed for this tranche

- The reader. `e1x4_4scale_analyze.py` reads AdamW and Muon and lists other arms as pending. Reading
  the spectral cells needs the arm, which each cell carries (`arm`, `spectral_power`), and the 1×
  spectral cells of the same two blocks: k0-o22 is the selected grid cell on H100X, k2-o22 is one of
  the blocks H100X's H1 continuation is running. The reader is extended before anything is read.
- 520M (OSU H100) with the same two files, once H5's 520M decision is published; 1.2B is H100X's H6.

## 8. Executed (recorded after launch, 2026-12-07 14:30 CST)

Sections 1 to 7 as written above (sha256 `613d8d0e61f621aa1c6038a22c332bf83e963520c7ba90f091eb38a7775849b8`,
8,318 bytes) were placed in `reports/RR_E1X4_4SCALE_20261205/` on the volume at 01:13 EST on 12-07,
when `300m/e1x4_spectral` did not yet exist (the launch script checks this and stops otherwise).
Times below are the OSU host's (EST = CST − 13 h), all on 12-07.

| step | time (EST) | record |
|---|---|---|
| registrar, queue script and decision on the volume, hashes verified | 01:13:22 | the two sha256 of section 4; decision `f01ea209…` at `300m/e1x4_spectral/E4F_SPECTRAL_LR_DECISION.json` |
| queue started (`nohup setsid`), cards 4–7 idle, no other driver of ours on the host, 475 GB free | 01:13:47 | `queue_spectral_h200.log` |
| smoke registered, gate `pass`, run | 01:13:47–01:23:16 | campaign `100597613c21d251…`, 2 cells (M, p=0.5 at 9e-6; M, p=1 at 9e-5) |
| smoke result | 01:23:16 | both cells: train rc 0 (256 s, 236 s), evaluate rc 0 (278 s, 279 s), steps 2 and 4 complete with weights deleted after scoring, three batch checks `pass` at step 2, peak 5.9 GB; `SMOKE_SUMMARY.json` `pass`, host class `h200`, trainer `2a7b5081…` |
| main campaign registered, gate `pass` on that spectral smoke, launched | 01:23:16 | campaign `354188d4933d819070f58103843cacc60444622c24b2ab68a3e9ed37a56bd68d`, 6 cells in 6 units |

The six cells, as registered: `rrsurf-e1x4-300m-{A-spectral_p05-lr1e-3, M-spectral_p05-lr3e-5,
M-spectral_p1-lr3e-4}-{k0,k2}-o22`; `unresolved: ["A/spectral_p1"]` is recorded in the campaign.

Two things about how this was done that the record should carry:

- The dry run of section 4 used the registrar one line earlier than the registered one
  (`63c9715b…`): the smoke rates were then `0.3 × rate` unrounded (8.999999999999999e-05). The
  registered file rounds them to three significant figures. No line that builds a main cell changed.
- The first upload, at 01:09 EST, went to a wrong path under the account's home directory (the
  local shell had rewritten the remote paths). The three files were removed a minute later, the
  volume was untouched, and nothing was registered from them.
