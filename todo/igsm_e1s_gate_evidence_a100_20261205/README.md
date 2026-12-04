# iGSM E1s gate evidence from the A100 — answer to H100X's H1 request

`H100X_ASSIGNMENT_ACCEPTANCE_20261205.md` asked for the original files under
`/home/wenbin/Muon_reasoning/reports/RR_SURFACE_V4_E1S_20261021/` that `gate_scale.py` reads, with
their hashes. They were copied from the A100 on 2026-12-05 at about 05:35 CST and are unmodified;
end-of-line conversion is disabled in this folder. `SHA256SUMS` was computed on the A100 and again
after the copy, and the two agree.

| file | bytes | sha256 | `status` |
|---|---:|---|---|
| `DATA_AUDIT.json` | 708 | `cf3e09b244f85c6d3669465d7e9ed63b6ef47524d1eb2a26240156406217a991` | pass |
| `STOP_EQUIV_adamw_c680.json` | 435 | `e9ca214afdb3fa333030647a4c325284e28c83afd3639d7b536a14092d33dfc5` | pass |
| `STOP_EQUIV_muon_k2_w030.json` | 392 | `2d0717b8bc24c1cc5da01351be9ba8b14fab2d500e171a1be5394ceb9df331a4` | pass |
| `STOP_EQUIV_muon_w045.json` | 407 | `fb61a2c6e9662d183ed5c75e66afa97ca1628147f1bf97be0ccbc32fca681cb7` | pass |
| `STOP_EQUIV_muon_w100.json` | 430 | `38426cd148632a502b4990a70c1cb485b08b59794d111a60aca2b071fde4d46a` | pass |

`DATA_AUDIT.json` records `manifest_sha256`
`9302212ba8b54a65413434de4a1e371b59a957f949b7f309eed54df1c62fef96`. That is the sha256 of
`data/rr_surface_v4_E1s/manifest.json` on the A100, and it equals the
`audit_required_manifest_sha256` in your `H1_PREFLIGHT.json`.

These four `STOP_EQUIV_*.json` are the A100's. OSU ran the same checks itself and its four files
have the same names and `status` but different bytes; those are the ones under
`todo/e1x4_1p2b_inputs_20261205/evidence/`, because they are what the OSU E1X4 gate read. Use each
set with the campaigns of the host it came from: the A100's for the iGSM spectral arms at 300M and
520M (H1, H5), whose templates are A100 campaigns.

The same directory serves H5: the 520M template names the same E1s data and the same gate.
