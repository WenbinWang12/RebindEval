"""Canonical hashing helper used by the local Fantastic reuse modules."""
from __future__ import annotations
import hashlib
import json
from typing import Any

def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
