"""Fail-closed registration and actual-consumption ledger for the RR-surface-v4 E1x4 schedules.

E1x4 (2026-10-27): the E1-long contract (2026-10-23) with PASSES = 4: each schedule is the registered E1 schedule
traversed four times (same order), so every family sees four times its E1 exposures with the same parents: levels below 256 use the same nested subset with
each parent exactly PASSES times, the others repeat every parent equally. Variant rotation continues across
passes under the registered rule. Everything else is the E1 contract unchanged.

Training rows must be byte-identical to the audited RR-surface-v3 SC file (SHA bound
in the manifest). The selected schedule is re-derived independently: per-family
exposure quota for its rotation, nested parent subsets for levels below 256 (fixed
per-family hash order), equal repetition otherwise, and each parent's variant
rotation in order of appearance. The ledger is verbatim from surface v1-v3.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any

PROTOCOL = "RR-surface-v4-E1x4"
SALT = "rr-surface-v1-20261020"
BASE_LEVELS = (10240, 512, 128, 32)   # E1 levels (P0 preregistered x4 shift down, top level topped up)
PASSES = 4
LEVELS = tuple(PASSES * e for e in BASE_LEVELS)


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def rows(path):
    text = Path(path).read_text(encoding="utf-8-sig")
    if not text.endswith("\n"):
        raise ValueError(f"Missing final newline: {path}")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def family_order(parents_by_family, purpose):
    """Same ordering as the v1 compiler's hash_balanced_ranks (per family)."""
    ranked = {}
    for family, parents in parents_by_family.items():
        key = lambda p: hashlib.sha256(json.dumps([SALT, purpose, family, p], ensure_ascii=False, sort_keys=True,
                                                  separators=(",", ":")).encode()).hexdigest()
        for i, p in enumerate(sorted(parents, key=key)):
            ranked[p] = i
    return ranked


def validate_manifest(manifest_path, *, train, dev, schedule, distribution,
                      steps, schedule_total_steps, global_batch_size):
    manifest_path = Path(manifest_path).resolve(strict=True)
    data = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if (data.get("protocol") != PROTOCOL or data.get("status") != "pass" or tuple(data.get("levels", ())) != LEVELS
            or data.get("passes") != PASSES or tuple(data.get("base_levels", ())) != BASE_LEVELS):
        raise ValueError("E1x4 training requires a passing RR-surface-v4-E1x4 manifest")
    if global_batch_size != 64:
        raise ValueError("E1 uses global batch 64")
    if Path(train).resolve() != Path(data["train"]["path"]).resolve() or sha_file(train) != data["train"]["sha256"]:
        raise ValueError("Training rows differ from the audited SC rows")
    if Path(dev).resolve() != Path(data["dev"]["path"]).resolve() or sha_file(dev) != data["dev"]["sha256"]:
        raise ValueError("Dev monitor panel differs from registration")
    registered = {(manifest_path.parent / v["path"]).resolve(): (k, v) for k, v in data["files"].items()
                  if k.startswith("schedule_")}
    key_item = registered.get(Path(schedule).resolve())
    if key_item is None:
        raise ValueError("Selected schedule is not registered")
    key, item = key_item
    if sha_file(schedule) != item["sha256"]:
        raise ValueError("Registered schedule SHA mismatch")
    meta = data["schedules"][key]
    events = rows(schedule)
    if len(events) != meta["events"] or len(events) != schedule_total_steps * global_batch_size:
        raise ValueError("Schedule length must equal the scheduler horizon times the global batch")
    if not (steps == schedule_total_steps or steps in (1, 2, 4)):
        raise ValueError("E1 runs the full schedule (or a 1/2/4-step smoke)")
    train_rows = rows(train)
    by_id = {r["id"]: r for r in train_rows}
    parents = defaultdict(set)
    tier_of = {}
    for r in train_rows:
        parents[r["family_id"]].add(r["parent_id"])
        tier_of[r["family_id"]] = r["tier"]
    subset_rank = family_order(parents, data["parent_rank_purpose"])
    offset = {p: v % 4 for p, v in family_order(parents, data["variant_offset_purpose"]).items()}
    counts = Counter()
    family_counts = Counter()
    seen = Counter()
    for index, event in enumerate(events):
        if event.get("position") != index or event.get("id") not in by_id:
            raise ValueError("Event position/id invalid")
        row = by_id[event["id"]]
        for field in ("parent_id", "variant_id", "family_id", "tier"):
            if event.get(field) != row[field]:
                raise ValueError(f"Event/row mismatch: {field}")
        parent = event["parent_id"]
        if event["variant_id"] != (seen[parent] + offset[parent]) % 4:
            raise ValueError("Variant rotation differs from the registered rule")
        seen[parent] += 1
        counts[parent] += 1
        family_counts[event["family_id"]] += 1
    for family, members in parents.items():
        level = (tier_of[family] + meta["rotation"]) % 4
        exposures = LEVELS[level]
        if family_counts[family] != exposures or meta["quotas"][family]["exposures"] != exposures:
            raise ValueError(f"{family}: exposure quota mismatch")
        base = BASE_LEVELS[level]
        if base < 256:
            expected = {p for p in members if subset_rank[p] < base}
            if {p for p in members if counts[p]} != expected or any(counts[p] != PASSES for p in expected):
                raise ValueError(f"{family}: tail subset is not the registered nested subset")
        elif any(counts[p] != exposures // 256 for p in members):
            raise ValueError(f"{family}: unequal repetition at level {level}")
    return {"protocol": PROTOCOL, "schedule": key, "rotation": meta["rotation"], "order_seed": meta["seed"],
            "distribution_label": distribution, "manifest_sha256": sha_file(manifest_path),
            "manifest": str(manifest_path), "train_sha256": data["train"]["sha256"],
            "schedule_sha256": item["sha256"], "events": len(events), "scheduler_horizon": schedule_total_steps,
            "family_exposures": dict(family_counts)}


class EventLedger:
    """Record only batches that actually completed backward; commits mark updates."""
    def __init__(self, path, events, *, resume_cursor=0):
        self.path = Path(path)
        self.events = events
        self.cursor = 0
        self.committed_cursor = 0
        self.parents = Counter()
        self.variants = Counter()
        self.families = Counter()
        self.tokens = 0
        self.stream_digest = hashlib.sha256()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if resume_cursor:
            if not self.path.is_file():
                raise ValueError("Resume requires existing actual consumption ledger")
            for item in rows(self.path):
                self._accept(item)
            if self.cursor != resume_cursor or self.committed_cursor != resume_cursor:
                raise ValueError("Ledger is not exactly at resumed checkpoint; preserve and inspect")
        elif self.path.exists():
            raise FileExistsError("Refuse to overwrite consumption ledger")
        self.stream = self.path.open("a", encoding="utf-8")

    def _accept(self, item):
        if item["kind"] == "optimizer_update":
            if item["cursor"] != self.cursor or item["step"] * 64 != self.cursor:
                raise ValueError("Optimizer update cursor does not match actual consumption")
            self.committed_cursor = self.cursor
            return
        if item["kind"] != "microbatch" or item["start"] != self.cursor:
            raise ValueError("Actual consumption positions do not continue")
        for observed in item["rows"]:
            expected = self.events[self.cursor]
            for key in ("id", "parent_id", "variant_id", "family_id", "tier"):
                if observed.get(key) != expected.get(key):
                    raise ValueError(f"Consumed event differs from schedule at{self.cursor}/{key}")
            if type(observed["supervised_tokens"]) is not int or observed["supervised_tokens"] < 1:
                raise ValueError("Consumed sample has no supervised tokens")
            if not isinstance(observed.get("native_tokens_sha256"), str) or len(observed["native_tokens_sha256"]) != 64:
                raise ValueError("Consumed native token digest is missing")
            self.stream_digest.update(bytes.fromhex(canonical_sha(observed)))
            self.parents[observed["parent_id"]] += 1
            self.variants[observed["id"]] += 1
            self.families[observed["family_id"]] += 1
            self.tokens += observed["supervised_tokens"]
            self.cursor += 1

    def consume(self, metadata, step):
        entries = []
        for meta in metadata:
            entries.append({**{k: meta[k] for k in ("id", "parent_id", "variant_id", "family_id", "tier")},
                            "supervised_tokens": sum(v != -100 for v in meta["labels"]),
                            "native_tokens_sha256": canonical_sha({
                                "input_ids": meta["input_ids"], "labels":meta["labels"]})})
        item = {"kind":"microbatch", "step":step, "start":self.cursor, "rows":entries}
        self._accept(item)
        self.stream.write(json.dumps(item, sort_keys=True)+"\n")

    def commit(self, step):
        item = {"kind":"optimizer_update", "step":step, "cursor":self.cursor}
        self._accept(item)
        self.stream.write(json.dumps(item, sort_keys=True)+"\n")
        self.stream.flush()

    def receipt(self):
        self.stream.flush()
        return {"path":str(self.path), "sha256":sha_file(self.path),
                "consumed_events":self.cursor, "committed_events":self.committed_cursor,
                "supervised_tokens":self.tokens, "actual_stream_sha256":self.stream_digest.hexdigest(),
                "parent_exposure":dict(self.parents), "variant_exposure":dict(self.variants),
                "family_exposure":dict(self.families)}

    def close(self):
        self.stream.close()
