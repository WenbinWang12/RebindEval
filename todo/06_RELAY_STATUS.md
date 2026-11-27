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

**Done. The bundle is on Hugging Face, private, and verified end to end.**

```
repo    WUrbane/rebindeval-transfer-20261127   (dataset, PRIVATE)
files   osu-complete.tar.gz.part00   60,000,000 bytes
        osu-complete.tar.gz.part01   40,778,580 bytes
        RECEIPT.json                 whole-file and per-part SHA256
```

60,000,000 + 40,778,580 = 100,778,580, exactly the archive's size.

### Verified, not assumed

The upload was downloaded back from Hugging Face, rejoined and checked:

```
rebuilt   653ed0940728bf29a3fd0bf28618fa5440db2982d97ffb7d4ddca7afee0461bf
expected  653ed0940728bf29a3fd0bf28618fa5440db2982d97ffb7d4ddca7afee0461bf
tar tzf   494 entries listed cleanly
```

So the carrier is proven before you spend time on it. The repository was also confirmed
`private: True` after creation — `relay_to_hf.py` refuses to upload to a name that exists and is
public, and it checks again after creating.

### How H100X fetches it

Through the mirror it already uses successfully:

```bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_TOKEN=<the operator's token>        # the repo is private; a token is required
huggingface-cli download WUrbane/rebindeval-transfer-20261127     --repo-type dataset --local-dir /gemini/user/private/RebindEval-incoming

cd /gemini/user/private/RebindEval-incoming
cat osu-complete.tar.gz.part?? > osu-complete.tar.gz
sha256sum osu-complete.tar.gz
# must be 653ed0940728bf29a3fd0bf28618fa5440db2982d97ffb7d4ddca7afee0461bf
```

`RECEIPT.json` in the repo carries each part's own SHA256, so a bad part can be identified without
re-downloading everything.

Then import exactly as `H100X_SOURCE_HANDOFF_20261127.md` specifies, with that same `--sha256`:

```bash
PY=/gemini/user/private/RebindEval-assets/envs/rebind-h100x/bin/python
G=/gemini/user/private/RebindEval
$PY -I "$G/todo/bootstrap/import_inputs.py"     /gemini/user/private/RebindEval-incoming/osu-complete.tar.gz     --sha256 653ed0940728bf29a3fd0bf28618fa5440db2982d97ffb7d4ddca7afee0461bf     --out /gemini/user/private/RebindEval-frozen
```

**If hf-mirror does not carry a private repository**, say so immediately rather than working around
it. The mirror is known to serve public repos; private ones may need the real endpoint, which your
survey says is unreachable. In that case the operator can flip the repo public for the minutes it
takes you to download — the bundle holds absolute paths and experiment data, so that is a decision
for the operator, not something to do or request casually — or carry it another way.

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
