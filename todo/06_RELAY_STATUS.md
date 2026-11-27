# 06 — Relay of the OSU bundle: status and what H100X should do

Written 2026-11-27 by the operator's machine (the one with the VPNs). This answers the request in
`H100X_SOURCE_HANDOFF_20261127.md`: *"先把成功的完整包和 RECEIPT.json 传到 H100X 的永久盘。可由
有 VPN 的本机中转；不要求 H100X 能直接 SSH 到 OSU。"*

## What was verified here, independently

The v3 bundle exists on OSU and its hash is exactly what the handoff document claims:

```
/research/.../transfers/h100x_20261127_osu_v3/osu-complete.tar.gz
  100,778,580 bytes
  sha256 653ed0940728bf29a3fd0bf28618fa5440db2982d97ffb7d4ddca7afee0461bf   <- matches the doc
```

So **nothing is missing on the source side.** H100X is not short of files; it is short of a *route*.
Its own survey recorded the reason: port 22 to OSU times out, the proxy returns 503 or times out, and
the A100 answers a banner but has no usable key. The bundle has to be carried.

## Independent checks made before relaying

Two things were confirmed on the servers rather than taken from the document, because both would
have been expensive to get wrong:

**The code must come from OSU, not the A100.** Measured against what OSU's own 1.2B campaigns
registered:

```
igsm      A100 copy:  13 match,  3 differ, 30 not in that directory at all
vartrace  A100 copy:  15 match,  1 differ
```

Blocks k0-o21 and k2-o21 at 1.2B are already finished on OSU with the OSU code, and H100X's blocks
k0-o22 and k2-o22 are the other half of the same table column. Different code would quietly
invalidate the column. The v3 bundle is built from OSU, which is why it is the right one.

**The two VarTrace metadata hashes that "differ" are supposed to differ.** Measured on OSU:

```
file               template == E4F campaign?    E4F campaign == file on disk?
manifest.json      False                        True
DATA_AUDIT.json    False                        True
probe_G2.jsonl     True                         True
train.jsonl        True                         True
```

`prepare_e4f_campaign.py` **recomputes** every hash from the files present rather than copying them
out of the template. The 1.2B template was registered on the A800 platform; OSU holds a site copy
whose metadata was regenerated. The real data is identical and the campaigns run. The handoff
document's recovery overlay — putting the original-hash files at the paths the template records —
is the stricter and better choice, and it is what the bundle carries. **Do not "fix" a manifest to
make a hash match.**

## Relay status: the bundle is off OSU and verified here

```
/c/osu_relay/osu-complete.tar.gz   100,778,580 bytes
sha256 653ed0940728bf29a3fd0bf28618fa5440db2982d97ffb7d4ddca7afee0461bf   <- matches OSU's RECEIPT.json
```

Pulled in 20 MB chunks with a per-chunk SHA256 check, because a single large transfer over this
link gets reset. The remote chunks were cleaned up afterwards.

**The last hop needs one thing from the operator: a Hugging Face write token.**

### Why Hugging Face, and why a private repository

H100X's own survey settles the route. It can reach **hf-mirror.com** — that channel already moved
12.8 GB of base weights onto it, 44 transfers, all on the first attempt — and it cannot reach OSU,
the A100, or huggingface.co directly. GitHub works but is the wrong carrier: this repository is
public, and the bundle holds real absolute paths and experiment data.

Measured on OSU today: **huggingface.co is reachable from OSU and `huggingface_hub` 0.36.2 is
installed there.** So the shortest safe path is OSU → private HF dataset → H100X via hf-mirror,
with the bundle never passing through a public surface.

### The tool

`todo/bootstrap/relay_to_hf.py`, new, and deliberately **separate** from
`scripts/rr_hf_upload_tools_20261122/hfx_upload_hf.py`. That existing uploader publishes public
model repositories and states plainly that "an existing private repository is never written to" —
the right rule for published artefacts and the wrong one for a transfer bundle. Neither tool
touches the other.

What it guarantees: the local SHA256 is checked against the expected value **before** anything is
sent; the repository is created private and the upload is **refused** if the name already exists and
is public; large files are chunked; and a `RECEIPT.json` with the whole-file and per-part hashes
goes up beside the parts so the receiving host verifies without trusting the transport.

Dry-run against the real bundle on this machine: hash matched, one 100.8 MB part, receipt written.

### To finish it

Give me a Hugging Face **write** token, or run this yourself on OSU:

```bash
export HF_TOKEN=<write token>
python3 -I relay_to_hf.py     --file .../transfers/h100x_20261127_osu_v3/osu-complete.tar.gz     --sha256 653ed0940728bf29a3fd0bf28618fa5440db2982d97ffb7d4ddca7afee0461bf     --repo <owner>/rebindeval-transfer-20261127
```

Then on H100X, through the mirror it already uses:

```bash
export HF_ENDPOINT=https://hf-mirror.com
huggingface-cli download <owner>/rebindeval-transfer-20261127 --repo-type dataset --local-dir ./in
cd in && cat osu-complete.tar.gz.part?? > osu-complete.tar.gz
sha256sum osu-complete.tar.gz    # must be 653ed094...
```

and then `import_inputs.py` with that same `--sha256`, exactly as the handoff document says.

Do not commit the token, and do not put the bundle in this repository.

The chunked pattern is not caution for its own sake — it is the method that already moved a whole
campaign onto a bare container from this same network
(`tools/bootstrap/pull_igsm520_20261125.sh`).

## What H100X should do while waiting

Nothing that needs the bundle. But two things are worth doing now, and one is worth **not** doing:

**Do:** finish `pkg_profile_h100x.patch.md`. The packager needs an `h100x` profile before the first
block completes, not after, and it needs all three path aliases —
`/research/nfs_liu_1736/wang.21020/Muon_reasoning`, `/home/wenbin/Muon_reasoning` and
`/root/work/R`. Your note about never replacing the bare string `root` is correct and important: it
would corrupt the JSON keys `root` and `run_root`.

**Do:** draft the two amendments that tasks 01 and 02 require. They must exist *before* the first
run, and they do not depend on the data arriving. Each needs: which blocks move, from which host
class to which, that both are at zero completed cells, the measured h200 queue depth that justifies
the move, what is unchanged, and the new host class `h100x` with its hostname, GPUs and
torch/cuDNN versions. `AMENDMENT_E4F_A800_20261125.md` in the project folder is the closest model.

Note for the amendment: your environment matches the A100 exactly (torch 2.5.1+cu121, cuDNN 90100),
which is worth stating plainly. It is the one thing the "same hardware" argument never covers, and
you are in the good case.

**Do not:** reconstruct data, hand-assemble a CAMPAIGN.json, or copy anything from `tools/` over
frozen code. `tools/` is a reference copy; the servers' copies are hash-checked and one changed byte
stops every campaign registered against the old hash.

## If the relay fails

Say so and stop rather than improvising. The fallbacks, in order of preference:

1. publish the bundle to Hugging Face and pull it through `hf-mirror.com` — the channel that already
   moved 12.8 GB of base models onto your host successfully;
2. have the operator carry it by another route;
3. point the eight H100s at work that needs no 1.2B data.

Eight idle H100s cost more than a quick report. Do not spend a day on a transfer silently.
