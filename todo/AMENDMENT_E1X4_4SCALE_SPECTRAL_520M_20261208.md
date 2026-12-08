# Amendment: E1X4 4-scale, the spectral arms at 4× — 520M, OSU H100 (2026-12-08)

Written, and placed on the volume, before any 520M spectral cell of this extension is registered.
It adds no cell to the design. It is the 520M counterpart of
`AMENDMENT_E1X4_4SCALE_SPECTRAL_300M_20261207.md` and uses the same two tools, unchanged. Where that
tranche lost two cells to an unresolved arm, this one has **all eight**.

## 1. The decision this waited for

`designs_4scale/DESIGN_E1X4_4SCALE.json` gives a 4× spectral cell the rate selected in E4F at that
scale and source, and registers spectral cells "only after that decision exists". The 520M decision
was produced by the A100 chain of `AMENDMENT_H5_IGSM_520M_SPECTRAL_A100_20261207.md` (H5) and became
final at **14:57 CST on 12-08**, after the 16 grid cells of block k0-o22 and **zero extension
rounds**:

`reports/RR_E4F_20261121/igsm/520m/E4F_SPECTRAL_LR_DECISION.json`, sha256
`f58455b66da9247fd2fc03dc554ef70daab68a44a8b159f2c7d706a822c6d94f`, schema
`e4f-spectral-lr-decision`, task iGSM, size 520M, block k0-o22, `complete: true`, `unresolved: []`.
Published here as `analysis/igsm_520m_decision_20261208/IGSM_520M_FINAL_DECISION.{json,md}`.

| source | arm | rates tried | decision | selection score at the best rate | G1 (all families) |
|---|---|---|---|---:|---:|
| A | spectral_p05 | 1e-4, 3e-4, 1e-3, 3e-3 | **3e-4**, final | 76.2 | 96.5 |
| A | spectral_p1 | 1e-4, 3e-4, 1e-3, 3e-3 | **3e-4**, final | 70.6 | 95.7 |
| M | spectral_p05 | 3e-5, 1e-4, 3e-4, 1e-3 | **1e-4**, final | 78.9 | 95.7 |
| M | spectral_p1 | 3e-5, 1e-4, 3e-4, 1e-3 | **1e-4**, final | 86.2 | 97.7 |

Every selected rate is in the interior of its grid (the rate below and the rate above were both
tried and both scored lower), so the rule's edge clause never fired and no extension round was
needed. That is the cleanest of the three iGSM decisions so far: 130M used one extension round and
300M left `A/spectral_p1` unresolved.

## 2. Eight cells

Sources A and M × arms p = 0.5 and p = 1 × rotations k0 and k2 of order seed 20261022, at the four
rates above: **8 cells**, the number the design names per scale. `unresolved` is empty in the
campaign.

Because both sources have a p = 1 cell here, the design's spectral reading — "advantage persists if
the interval of p1 − muon excludes 0 above in **both** sources" — **can be evaluated at 520M**. It
cannot at 300M, where source A has no p = 1 rate. That difference between the two scales is a
property of the E4F selection, not of this tranche, and is reported with the reading.

## 3. How, and with what

Unchanged from the 300M tranche, which is the point of reusing them:

| file (volume: `scripts/rr_e1x4_4scale_20261207_spectral_tools/`) | sha256 |
|---|---|
| `prepare_e1x4_4scale_spectral.py` | `4a9b947e4ac4bd523bb707211d557ad50efbd6aa955ca983e75155ff22854ae3` |
| `RUN_QUEUE_E1X4_SPECTRAL.sh` | `af2670922c6429877786f73a2b486a7b082555a924558c16997fbaa4de2b2ca6` |

Both were on the volume already and their hashes were re-checked at launch; neither was uploaded
again. The registered 4× stack `scripts/rr_e1x4_4scale_20261205_e1x4` is used unmodified (trainer
`2a7b5081…`), as are its gate and smoke summary. The registrar refuses a decision of another task,
size or block, an incomplete one, or one whose own `unresolved` list disagrees with its entries, and
enters both itself and the decision file in each campaign's frozen inputs.

The queue registers and gates a **spectral smoke on this host class first** (source M, p = 0.5 at
3e-5 and p = 1 at 3e-5, i.e. 0.3 × the decided rates, rotation k0, 4 steps, scored at steps 2 and
4), and the gate is pointed at `520m/e1x4_spectral`, so the AdamW/Muon smoke of 12-05 cannot satisfy
it.

| | |
|---|---|
| host, cards | OSU H100, GPUs 0–3, idle cards only |
| reports | `reports/RR_E1X4_4SCALE_20261205/520m/e1x4_spectral/{smoke_h100,main_h100}` |
| run directories | `runs/rr_e1x4_4scale/{smoke,main}_520m_e1x4_spectral` |
| log | `reports/RR_E1X4_4SCALE_20261205/queue_spectral_h100.log` |

**Disk, and the one parameter that differs from 300M.** A finished 520M cell at 4× keeps about
26.9 GiB (measured on the AdamW/Muon tranche of 12-05), so eight cells are about 215 GB, and the
queue prunes nothing because the design keeps final-step weights for the update spectra. The volume
had 461 GB free at launch. The queue's free-space guard is therefore raised from its default of 150
GB to **`NEED_GB=300`**: enough that the tranche cannot fill the volume on another chain's behalf,
and low enough to start today. Nothing else about the script changes.

**Cost.** The 300M cells of this budget took 9.7 h of training and about 0.4 h of evaluation each on
the H200. At 520M on the H100, by the AdamW/Muon 4× cells of 12-05 (1.94 h train at 682 steps ×4)
and the spectral slowdown measured at 300M, a cell is expected to take 15 to 20 h; eight cells on
four cards, two waves, about a day and a half.

## 4. Reading

The reader exists and is registered: `todo/runtime/e1x4_4scale_20261205/e1x4_4scale_spectral_analyze.py`
(`a13b88ea…`), section 9 of the 300M amendment. It refuses to run unless it reproduces the
registered AdamW/Muon reading of this scale exactly. For the design's "(and x1)" contrasts at 520M
the 1× spectral cells of blocks k0-o22 and k2-o22 are needed; at 520M those are the A100's own E4F
cells — the k0-o22 grid cells at the decided rates, and the k2-o22 cells the rest chain is running
now — so no other host has to deliver them.

## 5. Executed

Recorded after launch; times are the OSU host's (EST = CST − 13 h) unless marked.

| step | time | record |
|---|---|---|
| sections 1 to 4 placed on the volume | — | `reports/RR_E1X4_4SCALE_20261205/AMENDMENT_E1X4_4SCALE_SPECTRAL_520M_20261208.md` |
| decision copied beside the campaign, hash verified | — | `520m/e1x4_spectral/E4F_SPECTRAL_LR_DECISION.json`, `f58455b6…` |
| queue started | — | `queue_spectral_h100.log` |
| smoke | — | |
| main campaign | — | |
