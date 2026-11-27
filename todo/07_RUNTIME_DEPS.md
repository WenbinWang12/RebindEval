# 07 — The runtime data the smoke needs, and why the preflight did not catch it

Written 2026-11-28 in answer to `H100X_CONTINUATION_CHECK.json`
(`status: BLOCKED_MISSING_ORIGINAL_RUNTIME_DATA`).

Your diagnosis was right and the five files you named are real. The list is **incomplete**: there
are **24** files, not 5, and the two you could not have found by tracing the error are the ones that
would have failed you a second time. All 24 are now delivered.

## Where to get them

Same private dataset as the main bundle, under a new prefix:

```bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_TOKEN=<the operator's token>

huggingface-cli download WUrbane/rebindeval-transfer-20261127 \
    --repo-type dataset --include 'runtime_20261128/*' \
    --local-dir /gemini/user/private/RebindEval-incoming

cd /gemini/user/private/RebindEval-incoming/runtime_20261128
cat runtime-deps.tar.gz.part?? > runtime-deps.tar.gz
sha256sum runtime-deps.tar.gz
# must be 69410e588cd10d49b8f300b96f03456c501f6545542629c11e38de795ef55897
```

### The download drops part-way. Use resume, and retry until the hash matches.

**Corrected after measuring it properly.** An earlier note here said the transfer was merely slow;
that was inferred from the first 25 seconds and it was wrong. Measured end to end from a host on
the same network on 2026-11-28:

```
plain curl, 6m08s   ->  2,808,855 of 34,722,683 bytes, hash wrong
```

The mirror serves the repository metadata but redirects the LFS object to **`us.aws.cdn.hf.co`**,
and that connection **dies part-way** rather than just running slowly. A `snapshot_download` fails
the same way: 600 s produced only `RECEIPT.json`.

What works is resume, retried until the file is whole:

```bash
cd /gemini/user/private/RebindEval-incoming/runtime_20261128
for i in 1 2 3 4 5; do
  curl -sS -L -C - -H "Authorization: Bearer $HF_TOKEN"     -o runtime-deps.tar.gz.part00 --max-time 120     "https://hf-mirror.com/datasets/WUrbane/rebindeval-transfer-20261127/resolve/main/runtime_20261128/runtime-deps.tar.gz.part00"
  echo "round $i: $(stat -c %s runtime-deps.tar.gz.part00) / 34722683"
done
sha256sum runtime-deps.tar.gz.part00
# must be 69410e588cd10d49b8f300b96f03456c501f6545542629c11e38de795ef55897
```

Verified on exactly that route: round 1 reached 5.4 MB, round 2 reached 6.9 MB, round 3 completed
all 34,722,683 bytes and the hash matched. `-C -` is what makes the retries additive.

**The SHA256 is the test, not whether a command exited.** The same applies to the main
`osu-complete.tar.gz` parts if they ever need re-fetching.

`RECEIPT.json` beside the parts lists every member with its own SHA256 and byte count, so a bad
member can be found without re-downloading.

Unpack **relative to your project root** `$R` — the paths inside the archive are already the
repository-relative ones the code expects:

```bash
R=/gemini/user/private/RebindEval-frozen/project
tar xzf runtime-deps.tar.gz -C "$R" --skip-old-files
```

`--skip-old-files` matters: it will not overwrite anything you already imported. If a member already
exists with different bytes, **stop and compare against `RECEIPT.json`** rather than letting one
copy win.

## What is in it, and why 24 and not 5

| group | files | bytes |
|---|---:|---:|
| `data/rr_formal_v5/` (incl. `train_fit.jsonl`) | 5 | 33.1 MB |
| `data/rr_surface_v1/` | 10 | 74.9 MB |
| `data/native80k/pool.jsonl` | 1 | 215.8 MB |
| code read or fingerprinted (`surface_compile*.py`, `surface_panels.py`, `rrpilot/*`, `iGSM_legacy/*`) | 8 | 0.16 MB |
| **total** | **24** | **324 MB** (34.7 MB compressed) |

Two groups you did not have on your list, and both would have stopped you:

- **`data/rr_formal_v5/train_fit.jsonl`.** `surface_compile_v3.py:475` reads it and immediately
  asserts `len(fit_source) == 256` — "expected original 256 training-fit parents". Your static trace
  found the four files named in the `sources` list but not this one, because it is read separately.
- **the whole of `data/rr_surface_v1/`** — 10 files including `schedule_U.jsonl` and
  `schedule_L0.jsonl` at 30 MB each. These come in through `V1_DATA = ROOT / "data/rr_surface_v1"`
  plus `*[V1_DATA / f"dev_{c}.jsonl" for c in sc.DEV_CONDITIONS]`, where `DEV_CONDITIONS` is
  `("seen", "name", "order", "both")` and is defined in a **different** module
  (`rr_surface_v1_20261020/surface_compile.py:28`), not in the one doing the globbing.

The list was not assembled by reading the code and guessing. The real modules were imported on a
host that has them, `DEV_CONDITIONS` resolved at runtime, and every path hashed from disk.

## Why the SHA256 preflight passed and the smoke still failed

This is the part worth internalising, because it will happen again on the next host.

`surface_compile_v3.py` reads these files at **runtime**. **None of them is in any campaign's
`code_files` or `data_files`.** The frozen lists cover what the campaign registers and hashes; the
builder's own inputs are outside them. So:

- `check_inputs.py` and bootstrap step 5 pass — every registered file really is present and correct;
- the smoke then dies on the first missing builder input.

**This exact trap has now fired twice.** The A800 container hit it on 2026-11-25 with
`data/rr_surface_v1` — the same directory — and its first smoke failed in the evaluate stage for the
same reason (`AMENDMENT_E4F_A800_20261125.md`; `00_BOOTSTRAP.md` step 3 warns about it). Your
`H100X_INPUT_PASS_20261127.json` saying PASS was not wrong; it was answering a narrower question
than "can a run start".

A preflight that would have caught it has to do what the smoke does: resolve the builder's own
imports on the target host and stat every path it will read. The 4-step smoke is the cheapest
version of that check, which is why it runs before the first campaign on a new host class.

## After unpacking

1. Re-run `check_inputs.py` — it should still pass, since nothing registered changed.
2. Re-run the iGSM smoke. If it now fails on a *different* missing path, that is a third member of
   the same family: report the path and I will trace and send it, rather than you reconstructing it.
3. The `chain_h100x_igsm_1p2b.FAILED` marker from the stopped smoke can be cleared **once a smoke
   passes** — the condition that produced it will be gone. Do not clear it before that.

## Note on your hostname changes

`H100X_CONTINUATION_CHECK.json` records a third hostname
(`48054ad87e6cfb9cc1b16add6cfb7d96-taskrole1-0`), and `HOST_FACTS.md` a fourth. Each change makes
`run_e1.py:75` reject the registration, because it compares `socket.gethostname()` with the
`hosts[<class>]["hostname"]` recorded in the campaign.

Re-registering before every run is legitimate while a block stands at **zero completed cells**, and
it is what the A800 container did when its own hostname changed between containers. Two things make
it safe, and both are worth copying:

- register through the **path alias**, not the raw storage path. Done that way, the new registration
  differed from the old one in the **hostname and nothing else** — verified field by field, 47 code
  files and every data file byte-identical (`AMENDMENT_E4F_A800_K2O21_RESUME_20261127.md`).
- if a block ever has completed cells when the hostname changes, **do not** delete the unit claim to
  force a re-claim. `run_e1.py:134` extends `pending` with *every* cell of a freshly claimed unit,
  with no `cell_done` filter, so a fresh claim re-runs the whole unit. Four already-complete cells
  were re-run that way on the A800 and failed at evaluate, because
  `surface_eval_scale_opfix.py:321` asserts an existing step result's `campaign_sha256` equals the
  current one. Write a claim carrying the new hostname instead.

Your blocks are at zero, so this is a note for later, not a problem now.


---

# Addendum, 2026-11-28: `rendered program graph changed`

Added after reading `H100X_SECOND_SMOKE_FAILURE.json`. Your second smoke failed differently from the
first, which is progress: the missing-file error is gone, and the builder now runs and **rejects the
data it was given**.

```
surface_compile_v3.py:148   raise ValueError("rendered program graph changed")
```

## What that check is

Line 148 is the last of a dozen consistency checks in `build()`. Each one re-derives something from
the runner pool and compares it with what the stored row says. By the time it reaches line 148 the
name mapping, the order signature, the joint signature, the prompt, the target, the raw text, the
symbol scheme and the answer have **all** matched. Then:

```python
program = parse_gold(list(q.solution), int(q.ans))
if program["numeric_graph_hash"] != source["program"]["numeric_graph_hash"] or not same_family(...):
    raise ValueError("rendered program graph changed")
```

`source` comes from `self.runner[...]`, i.e. from `data/rr_formal_v5/runner_v1/`. So the message
means: the program rebuilt from the runner pool does not have the graph the stored row records.

**This is a data-identity failure, not a bug and not a GPU problem.** The builder is doing exactly
what it is for.

## The most likely cause, and how to settle it in one command

Your traceback shows the builder being read from
`/research/nfs_liu_1736/wang.21020/Muon_reasoning/scripts/rr_surface_v3_20261021/...` — the OSU
path, resolved through your alias to your own copy. That is correct and expected. But it also means
`ROOT` resolves to **your** tree, so `ROOT / "data/rr_formal_v5/runner_v1/..."` is **your** copy of
the runner pool, whatever its provenance.

`HOST_FACTS.md` says six files were installed and eighteen already existed. The eighteen are the
ones to check: if any came from a different source than the original tree, the hashes will differ
and line 148 is the first place it shows.

**Every file's authoritative SHA256 is below.** Run this and compare:

```bash
R=/gemini/user/private/RebindEval-frozen/project
cd "$R" && sha256sum   data/rr_formal_v5/runner_v1/train_pool.jsonl   data/rr_formal_v5/runner_v1/dev.jsonl   data/rr_formal_v5/train.jsonl   data/rr_formal_v5/dev.jsonl   data/rr_formal_v5/train_fit.jsonl
```

Expected:

```
a7ab3fe291a46d35...  data/rr_formal_v5/runner_v1/train_pool.jsonl
79d419bf34801589...  data/rr_formal_v5/runner_v1/dev.jsonl
bdbfa41e90b965db...  data/rr_formal_v5/train.jsonl
3c9b36f847311d5d...  data/rr_formal_v5/dev.jsonl
aeac08851989b399...  data/rr_formal_v5/train_fit.jsonl
```

Any mismatch is the answer. Replace that file from the bundle under `runtime_20261128/` — which
carries all 24 at the hashes below, each verified by reading it back out of the archive — and
re-run the smoke.

## Full manifest with authoritative hashes

Taken from the original tree on the A100 on 2026-11-28, and identical to what the archive contains.

| path | bytes | sha256 |
|---|---:|---|
| `scripts/rr_surface_v3_20261021/surface_compile_v3.py` | 39975 | `e606d79202cccc79521f59c01fd553ff90d6da842df2399967cd493d53b53571` |
| `scripts/rr_surface_v3_20261021/surface_symbols.py` | 4777 | `d44159860f75dccd99982bf86571e5be2549aaadaf889dc815dbf13736670d24` |
| `scripts/rr_surface_v1_20261020/surface_compile.py` | 30718 | `1ec822a3f7b6f7d3640637fe397ffb848b9472e5fb0dc87ea54bedfbb714fa09` |
| `scripts/review_eval_20261020/surface_panels.py` | 22251 | `ab56ecc9cfff58044fe8e4ba314e0e20c99ee218b79957b344945e53c29a2d39` |
| `data/rr_formal_v5/train.jsonl` | 18476647 | `bdbfa41e90b965db62e2e4c58db81a5c7c2e892f850bb68aec5bc3297638fbc1` |
| `data/rr_formal_v5/dev.jsonl` | 4617747 | `3c9b36f847311d5dd2659c8c0f43811a0e842d92388883357047bd650fb243f4` |
| `data/rr_formal_v5/train_fit.jsonl` | 1155551 | `aeac08851989b399e25040a06eda58eefc200137f5768e55e8ec489401915b29` |
| `data/rr_formal_v5/runner_v1/train_pool.jsonl` | 7045980 | `a7ab3fe291a46d35d612dad291d9be88255315bd2f881a55fc064fce3029a801` |
| `data/rr_formal_v5/runner_v1/dev.jsonl` | 1759508 | `79d419bf34801589c2e61a005d926df0d7d398c3dc2e1faf9415171aa531d658` |
| `Muon_Rare_Composition_Pilot_v1/rrpilot/fixed_dag.py` | 8110 | `dca86feb5a0c8335d14ad5c54537b5949052c9d23065e2de48d7692c3f5a42ef` |
| `Muon_Rare_Composition_Pilot_v1/rrpilot/program.py` | 6303 | `ee46927531824c1ac59c1266d131458a4514fd0f0e8a0e26263e00cf34c248fb` |
| `iGSM_legacy_a1ed1d0/math_gen/problem_gen.py` | 40856 | `c773fb10b660708fd94d9782a0d3110b1d12354a46fccd451b880344087e7ac7` |
| `iGSM_legacy_a1ed1d0/tools/tools_test.py` | 11632 | `f8c80197a3d8b3ffc2737ae703cb4b4293158b835facadb0138482ece56c0b84` |
| `data/rr_surface_v1/manifest.json` | 11009 | `24bc588061dad0c6482d14dc4a3431d3a28bff6da6d1db1484f445d90bc47a39` |
| `data/rr_surface_v1/family_surface_plan.json` | 125096 | `84211844bff710c1dd815ff80922f5c274bc996af3bea1486730f656299b3287` |
| `data/rr_surface_v1/fit.jsonl` | 2252578 | `3b56c357a5dc27e60153a9b42633fc19e05343f231f977f0e7df92abadc8d19a` |
| `data/rr_surface_v1/token_lengths.jsonl` | 6842624 | `02db1c0a201f9653535f0340e66992d386ef0e5945efaa050bc57018ee2fbbea` |
| `data/rr_surface_v1/schedule_U.jsonl` | 30626970 | `1e4c03351677206a6ec35b95ca0372bc299de5564d4d173e0de2bd1ade05353d` |
| `data/rr_surface_v1/schedule_L0.jsonl` | 30717082 | `74cd9211f9fd5eb21ba2bb91edfd2472b43307819134376f1d74a7c0952a8e4b` |
| `data/rr_surface_v1/dev_seen.jsonl` | 1091018 | `b01f1e9a69a89ff931c72ea88fe1509ed75f880a5a992c9c7196f00f9fa4c76b` |
| `data/rr_surface_v1/dev_name.jsonl` | 1089570 | `0e634a67d7d5873eefbfd07dde287a8bfe158b1aac939e0374b7d149a309c434` |
| `data/rr_surface_v1/dev_order.jsonl` | 1091274 | `731427a1ab31a2d52bbd1cf4dbbab5f0473ca7d87f3dea20ffdc02849c8db894` |
| `data/rr_surface_v1/dev_both.jsonl` | 1089570 | `6f2e92703526195ae6b84a21e0be71d0d7151d463e16bcfb95ac052b1c257604` |
| `data/native80k/pool.jsonl` | 215780984 | `3329f2b91f2b7a6812cf60487bccdc95df22ebe317c7ea570619b9eece3aa751` |

## If every hash already matches

Then the data is right and the fault is elsewhere, which is genuinely new information and worth
reporting rather than working around. The next things I would look at, in order:

1. `Muon_Rare_Composition_Pilot_v1/rrpilot/program.py` — `parse_gold` and `same_family` live there,
   and a different revision of that file would change `numeric_graph_hash` without any data being
   wrong. Its hash is in the table.
2. `iGSM_legacy_a1ed1d0` — `git rev-parse HEAD` must be
   `a1ed1d04600add811beb08b58d9912ed30999642` with a clean tree. The problem generator is there.
3. **`networkx` — check this one first, it is the most likely of the three.** Your log shows a
   `networkx` UserWarning on the line immediately before the traceback. `same_family()` compares
   program graphs with networkx, so a different version can order a graph differently and fail a
   run whose data is perfectly correct.

   **My `requirements.txt` did not pin it** — an omission, now fixed. torch pulls networkx in as a
   dependency, so whatever version resolved on your host is what you have, and it need not match.

   ```bash
   /gemini/user/private/RebindEval-assets/envs/rebind-h100x/bin/python -c "import networkx;print(networkx.__version__)"
   ```

   The source stack that produced every existing result has **3.4.2**. If yours differs:

   ```bash
   /gemini/user/private/RebindEval-assets/envs/rebind-h100x/bin/python -m pip install 'networkx==3.4.2'
   ```

   and re-run the smoke. Report the version you found either way — if it was already 3.4.2 that
   rules this out and narrows the search.

**Do not** regenerate any of this data to make the check pass. The check exists to catch exactly
that.
