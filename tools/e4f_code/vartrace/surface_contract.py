"""Fail-closed registration and actual-consumption ledger for the VarTrace E1 schedules (RR-vartrace-v1-E1).

The selected schedule is re-derived independently of the compiler: per-family exposure quota for its rotation
(LEVELS[(tier + rotation) % 4]), nested parent subsets for levels below 256 (fixed per-family hash order), equal
repetition otherwise, and each parent's variant rotation in order of appearance from a hashed offset. The ledger is
verbatim from the RR-surface contracts.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

PROTOCOL = "RR-vartrace-v1-E1"
LEVELS = (10240, 512, 128, 32)
PARENTS = 256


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


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def _rank(items, purpose):
    return {x: i for i, x in enumerate(sorted(items, key=lambda x: _digest([purpose, x])))}


def validate_manifest(manifest_path, *, train, dev, schedule, distribution,
                      steps, schedule_total_steps, global_batch_size):
    manifest_path = Path(manifest_path).resolve(strict=True)
    data = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if data.get("protocol") != PROTOCOL or data.get("status") != "pass" or tuple(data.get("levels", ())) != LEVELS:
        raise ValueError("VarTrace training requires a passing RR-vartrace-v1-E1 manifest")
    if global_batch_size != 64:
        raise ValueError("E1 uses global batch 64")
    if Path(train).resolve() != Path(data["train"]["path"]).resolve() or sha_file(train) != data["train"]["sha256"]:
        raise ValueError("Training rows differ from the registration")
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
    subset_rank = {}
    for family, members in parents.items():
        subset_rank.update(_rank(members, f"vt-parent-subset-{family}"))
    offset = {p: r % 4 for p, r in _rank(sorted(p for m in parents.values() for p in m), "vt-variant-offset").items()}
    counts, family_counts, seen = Counter(), Counter(), Counter()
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
        if len(members) != PARENTS:
            raise ValueError(f"{family}: expected {PARENTS} training parents")
        level = (tier_of[family] + meta["rotation"]) % 4
        exposures = LEVELS[level]
        if family_counts[family] != exposures or meta["quotas"][family]["exposures"] != exposures:
            raise ValueError(f"{family}: exposure quota mismatch")
        if exposures < PARENTS:
            expected = {p for p in members if subset_rank[p] < exposures}
            if {p for p in members if counts[p]} != expected or any(counts[p] != 1 for p in expected):
                raise ValueError(f"{family}: tail subset is not the registered nested subset")
        elif any(counts[p] != exposures // PARENTS for p in members):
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
