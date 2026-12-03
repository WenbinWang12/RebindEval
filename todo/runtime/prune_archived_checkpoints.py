"""Delete a local checkpoint ONLY after its archive receipt re-verifies.

This is the step the archiver deliberately does not do. archive_vt3h_checkpoints.py asserts
`local_checkpoints_retained` in every receipt it writes, and that assertion is true when written;
this file is what makes it false, so it is separate, it runs later, and it re-checks everything
rather than trusting that the earlier run was fine.

WHY DELETION IS WANTED AT ALL. The 144-cell harder-variant grid needs about 1.63 TB of checkpoints
and /mnt/data has 1.1 TB free, so the 1.2B stage cannot run while every earlier checkpoint is kept.
The evaluations the analysis actually reads are already in reports/; a checkpoint is needed only to
re-evaluate with a new probe or to resume.

WHAT IS CHECKED BEFORE ANY BYTE IS REMOVED, in order, all must pass:

  0. The cell's EVALUATIONS ARE WRITTEN. Every step in cell['eval_steps'] has a passing
     evaluations/<cell>/stepNNNN/COMPLETE.json, and the cell has a passing selection receipt at
     S/<cell>/COMPLETE.json. This is not the archiver's criterion and must not be confused with it
     -- see evaluations_written() for why the difference deleted four checkpoints in rehearsal.
  1. The cell is discovered as complete by the archiver's own discovery, from the registered
     CAMPAIGN.json -- not from a directory listing.
  2. verify_cell_receipt() passes. That is the archiver's own acceptance: receipt schema, campaign
     sha256, cell id, step, visibility, manifest readback verified, parts remotely verified,
     endpoint, manifest path, manifest sha256 and byte count, and the trainer provenance. Any
     mismatch raises and this cell is skipped.
  3. The receipt names the repository we were told to prune against (--repo), so a receipt written
     against some other archive cannot authorise a delete here.
  4. Every object in the manifest has parts, and every part carries remote_verified evidence.
  5. The bytes on disk are still the archived bytes. Size is always checked; the full SHA256 is
     rehashed unless --no-rehash is passed. Rehashing 5.6 GB takes about half a minute and the
     alternative is deleting something that is not what was uploaded.

Only then are the checkpoint-*.pt aliases unlinked. Everything else in the run directory --
metrics, recipe, run_manifest, weights_index, actual_consumption -- is kept, because that is what
provenance reads and it is tiny.

THE STAGED PARTS ARE DELETED TOO, and that is a second, weaker check deliberately. The archiver
splits every checkpoint into ~400 MiB parts under <work>/objects/<sha256>/ in order to upload them
and to be able to resume a half-finished upload. It never removes them: measured 2026-12-03, 33.4
GiB of staged parts for 7 objects, about 4.8 GiB per cell, growing without bound. On this host
<work> is on / (2.0 TB, 401 GB free) while the checkpoints are on /mnt/data, so pruning was freeing
the data disk and filling the root filesystem instead -- 144 cells would stage ~690 GiB and exhaust
it. Root exhaustion is worse than data-disk exhaustion.

Staging cleanup does NOT use verify_cell_receipt, because that function compares the manifest
against the checkpoint files still in the run directory, which is exactly the comparison that must
fail once this script has done its job. For staged parts the question is only "are these bytes
provably in HF", so the check is: the receipt says status pass, it names --repo, and every part in
the manifest carries remote_verified evidence. The in-flight object named by STATUS.json is always
skipped. This also lets the backlog from cells pruned before this existed be cleaned up, which a
campaign-driven pass could not do -- discovery now skips pruned cells by design.

DRY RUN BY DEFAULT. Nothing is deleted without --apply.

    python -I prune_archived_checkpoints.py --root <project root> --work <archiver work dir>         --repo <dataset repo> [--apply]
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

SPEC = importlib.util.spec_from_file_location(
    "archive_vt3h", Path(__file__).with_name("archive_vt3h_checkpoints.py"))
if SPEC is None or SPEC.loader is None:
    raise SystemExit("archive_vt3h_checkpoints.py must sit next to this file "
                     "(derive it with make_vt3h_archiver.py)")
ARCHIVE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ARCHIVE)

GiB = 1 << 30


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parts_all_verified(manifest):
    """Every object must have parts, and every part must carry remote verification evidence."""
    objects = manifest.get("objects") or []
    if not objects:
        return False, "manifest lists no objects"
    for obj in objects:
        parts = obj.get("parts") or []
        if not parts:
            return False, "object %s has no parts" % str(obj.get("sha256"))[:12]
        for p in parts:
            if not p.get("remote_verified"):
                return False, ("object %s has a part without remote_verified evidence"
                               % str(obj.get("sha256"))[:12])
    return True, ""


def evaluations_written(campaign_path, campaign, cell):
    """Return (ok, why). Every declared evaluation step must have a passing receipt.

    WHY THIS IS NOT THE ARCHIVER'S CHECK. archive_vt3h_checkpoints.completed_candidates() accepts a
    cell the moment run_manifest.json reports status 'pass' at the declared step. That is the right
    test for "the checkpoint is final, upload it" and the wrong test for "the checkpoint is
    expendable". Measured on main_300m_A on 2026-12-03: 14 cells had passed training and 11 had
    finished evaluating, so pruning on the archiver's criterion alone would have deleted three
    checkpoints whose evaluations were still being written -- one of them mid-flight at 9 of 10
    steps. Those evaluations are the only thing the analysis reads; the checkpoint is how they get
    re-made. Deleting in that order would have cost a retrain, or a restore-and-re-evaluate, for no
    gain.

    The operator's instruction is evaluations first, then archive, then delete. This enforces the
    first clause instead of assuming it.

    Two independent signals are required even though they agreed on all 24 cells when this was
    written, because they can fail apart: the per-step receipts are written by the evaluator and the
    selection receipt by the driver, so requiring both catches a driver that reports a cell finished
    before its evaluator did, and an evaluator whose last step was never collected.
    """
    steps = cell.get("eval_steps") or []
    if not steps:
        return False, "cell declares no eval_steps, so 'evaluations written' is not checkable"

    eval_root = campaign.get("eval_root")
    if not eval_root:
        return False, "campaign declares no eval_root"
    eval_root = Path(eval_root)

    for s in steps:
        p = eval_root / cell["id"] / ("step%04d" % s) / "COMPLETE.json"
        if not p.is_file():
            return False, "evaluation not written: step%04d of %d steps" % (s, len(steps))
        try:
            status = ARCHIVE.read(p).get("status")
        except Exception as exc:
            return False, "evaluation receipt unreadable at step%04d: %s" % (s, exc)
        if status != "pass":
            return False, "evaluation status %r at step%04d" % (status, s)

    sel = Path(campaign_path).parent / "S" / cell["id"] / "COMPLETE.json"
    if not sel.is_file():
        return False, "no selection receipt at S/%s/COMPLETE.json" % cell["id"]
    try:
        status = ARCHIVE.read(sel).get("status")
    except Exception as exc:
        return False, "selection receipt unreadable: %s" % exc
    if status != "pass":
        return False, "selection receipt status %r" % status

    return True, ""


def prunable(root, work, repo, rehash):
    """Yield (cell_id, [paths to unlink], freed_bytes, manifest) for cells safe to prune.

    The receipt directory layout is the archiver's, not one invented here:
    archive_cell() computes `cell_dir = work / 'cells' / sha(CAMPAIGN.json) / cell_id`, so the same
    expression is used to find it. An earlier draft of this file guessed
    `root/archive/checkpoints/...`; it would have reported every cell as "not archived yet" and
    pruned nothing forever -- fail-safe, but silently useless.
    """
    for campaign_path, campaign, cell in ARCHIVE.completed_candidates(root):
        cid = cell["id"]
        ok, why = evaluations_written(campaign_path, campaign, cell)
        if not ok:
            yield cid, None, 0, "evaluations not finished -- %s" % why
            continue
        cell_dir = Path(work) / "cells" / ARCHIVE.sha(campaign_path) / cid
        receipt_path = cell_dir / "COMPLETE.json"
        if not receipt_path.is_file():
            yield cid, None, 0, "not archived yet (no COMPLETE.json)"
            continue
        try:
            ARCHIVE.verify_cell_receipt(campaign_path, campaign, cell, cell_dir)
        except Exception as exc:                       # the archiver's own acceptance refused
            yield cid, None, 0, "receipt failed verification: %s" % exc
            continue
        receipt = ARCHIVE.read(receipt_path)
        if receipt.get("repo") != repo:
            yield cid, None, 0, ("receipt is for repo %r, not %r" % (receipt.get("repo"), repo))
            continue
        manifest = ARCHIVE.read(cell_dir / "MANIFEST.json")
        ok, why = parts_all_verified(manifest)
        if not ok:
            yield cid, None, 0, why
            continue

        run = Path(cell["run_dir"])
        paths, freed, bad = [], 0, None
        for obj in manifest["objects"]:
            aliases = obj["aliases"]
            primary = run / aliases[0]
            if not primary.is_file():
                bad = "already gone: %s" % aliases[0]
                break
            if primary.stat().st_size != obj["bytes"]:
                bad = "size on disk differs from the archived object (%s)" % aliases[0]
                break
            if rehash and sha256_of(primary) != obj["sha256"]:
                bad = "SHA256 on disk differs from the archived object (%s)" % aliases[0]
                break
            present = [run / a for a in aliases if (run / a).is_file()]
            paths.extend(present)
            freed += obj["bytes"]                      # aliases are hardlinks: one payload freed
        if bad:
            yield cid, None, 0, bad
            continue
        yield cid, paths, freed, manifest


def verified_object_digests(work, repo):
    """Digests whose parts are provably in HF, from the receipts alone.

    Deliberately independent of the campaign and of verify_cell_receipt: see the module docstring.
    A cell whose checkpoint this script already deleted still has a valid receipt and manifest, and
    its staged parts are still removable -- in fact that is the backlog this has to clear.
    """
    digests = {}
    for receipt_path in sorted(Path(work).glob("cells/*/*/COMPLETE.json")):
        try:
            receipt = ARCHIVE.read(receipt_path)
            manifest = ARCHIVE.read(receipt_path.with_name("MANIFEST.json"))
        except Exception:
            continue
        if receipt.get("status") != "pass" or receipt.get("repo") != repo:
            continue
        ok, _ = parts_all_verified(manifest)
        if not ok:
            continue
        for obj in manifest["objects"]:
            digests[obj["sha256"]] = receipt.get("cell")
    return digests


def in_flight_digest(work):
    """The object the archiver is uploading right now, which must never be touched."""
    try:
        return ARCHIVE.read(Path(work) / "STATUS.json").get("object_sha256")
    except Exception:
        return None


def prune_staging(work, repo, apply_it):
    """Remove staged parts for objects already verified remotely. Returns bytes freed."""
    staging_root = Path(work) / "objects"
    if not staging_root.is_dir():
        return 0, 0
    verified = verified_object_digests(work, repo)
    active = in_flight_digest(work)
    freed = count = 0
    for d in sorted(staging_root.iterdir()):
        if not d.is_dir():
            continue
        if d.name == active:
            print("  staging %s... in flight, kept" % d.name[:12])
            continue
        if d.name not in verified:
            print("  staging %s... not verified remotely, kept" % d.name[:12])
            continue
        size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
        print("  staging %s...  %6.2f GiB  %s" % (d.name[:12], size / GiB, verified[d.name]))
        if apply_it:
            for f in sorted(d.rglob("*"), reverse=True):
                f.unlink() if f.is_file() else f.rmdir()
            d.rmdir()
        freed += size
        count += 1
    return freed, count


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="project root holding reports/ and runs/")
    ap.add_argument("--work", type=Path, required=True,
                    help="the archiver's --work directory, which holds cells/<campaign sha256>/"
                         "<cell>/COMPLETE.json. Must be the same one the upload used.")
    ap.add_argument("--repo", required=True, help="the dataset repo the receipts must name")
    ap.add_argument("--apply", action="store_true", help="actually delete; omit for a dry run")
    ap.add_argument("--no-rehash", action="store_true",
                    help="skip the full SHA256 re-read (size is still checked). Faster, weaker.")
    ap.add_argument("--limit", type=int, default=0, help="prune at most N cells this run")
    ap.add_argument("--no-staging", action="store_true",
                    help="keep the archiver's staged parts under <work>/objects/. They are "
                         "redundant once a part is remotely verified, and unbounded if kept.")
    a = ap.parse_args()

    print("root      : %s" % a.root)
    print("work      : %s" % a.work)
    print("repo      : %s" % a.repo)
    print("mode      : %s" % ("APPLY -- checkpoints will be deleted" if a.apply else "dry run"))
    print("integrity : %s" % ("size only (--no-rehash)" if a.no_rehash else "size + full SHA256"))
    print("gate      : evaluations written (all declared steps + selection receipt), then receipt")
    print()

    freed_total, pruned, skipped = 0, 0, []
    for cid, paths, freed, info in prunable(a.root, a.work, a.repo, not a.no_rehash):
        if paths is None:
            skipped.append((cid, info))
            continue
        if a.limit and pruned >= a.limit:
            skipped.append((cid, "not attempted: --limit %d reached" % a.limit))
            continue
        names = ", ".join(p.name for p in paths)
        print("%-46s %6.2f GiB  %s" % (cid, freed / GiB, names))
        if a.apply:
            for p in paths:
                p.unlink()
            run = Path(info["provenance"]["run_manifest.json"]["path"]).parent \
                if info.get("provenance", {}).get("run_manifest.json", {}).get("path") \
                else paths[0].parent
            (run / "CHECKPOINTS_PRUNED.json").write_text(json.dumps({
                "schema": "vt3h-checkpoint-pruned-v1",
                "cell": cid,
                "deleted": sorted(p.name for p in paths),
                "bytes_freed": freed,
                "archived_objects": [{"sha256": o["sha256"], "bytes": o["bytes"],
                                      "aliases": o["aliases"]} for o in info["objects"]],
                "archive_repo": a.repo,
                "archive_endpoint": ARCHIVE.ENDPOINT,
                "campaign_sha256": info["campaign_sha256"],
                "integrity_checked": "size" if a.no_rehash else "size+sha256",
                "evaluations_written_verified": True,
                "note": ("Deleted only after the archive receipt re-verified: parts remotely "
                         "verified at a pinned revision and the manifest independently read back. "
                         "Restore from the archive repo before re-evaluating this cell."),
            }, indent=1) + "\n", encoding="utf-8")
        freed_total += freed
        pruned += 1

    print()
    print("%d cell(s) %s, %.1f GiB %s"
          % (pruned, "pruned" if a.apply else "prunable",
             freed_total / GiB, "freed" if a.apply else "would be freed"))
    if skipped:
        print()
        print("not pruned (%d):" % len(skipped))
        for cid, why in skipped[:20]:
            print("  %-46s %s" % (cid, why))
        if len(skipped) > 20:
            print("  ... and %d more" % (len(skipped) - 20))
    if not a.no_staging:
        print()
        print("staged parts (redundant once remotely verified):")
        sfreed, scount = prune_staging(a.work, a.repo, a.apply)
        print("%d staged object(s) %s, %.1f GiB %s"
              % (scount, "removed" if a.apply else "removable",
                 sfreed / GiB, "freed" if a.apply else "would be freed"))
        freed_total += sfreed

    if not a.apply and (pruned or freed_total):
        print()
        print("Dry run. Re-run with --apply to delete.")


if __name__ == "__main__":
    main()
