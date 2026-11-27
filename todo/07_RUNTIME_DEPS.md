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

### Expect this download to be slow, and do not take slowness for failure

Measured from a host on the same network on 2026-11-28: the mirror serves the repository metadata
itself, but redirects the LFS object to **`us.aws.cdn.hf.co`**, so the bytes come from the US CDN at
roughly **230 KB/s**. 34.7 MB therefore takes about **2.5 minutes**, and a 10-minute
`snapshot_download` that looks hung is usually still working — a first attempt here timed out at 600 s
having written only `RECEIPT.json`, while a plain `curl` on the same URL was downloading steadily.

If the python client stalls, fetch the part directly, which showed progress immediately:

```bash
curl -sS -L -H "Authorization: Bearer $HF_TOKEN" -o runtime-deps.tar.gz.part00   "https://hf-mirror.com/datasets/WUrbane/rebindeval-transfer-20261127/resolve/main/runtime_20261128/runtime-deps.tar.gz.part00"
```

Whatever route you use, **the SHA256 above is the test**, not the fact that a command exited.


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
