"""Tamper-evident local audit log.

One JSON object per line in an append-only file. Every entry carries the
SHA-256 of its own content and of the previous entry, so editing, deleting,
inserting or reordering a line breaks the chain from that point on, and
``verify_chain`` reports where.

What this protects against: silent edits to past decisions. What it doesn't:
someone who rewrites the whole file and recomputes every hash. For that, copy
the latest hash somewhere else from time to time (an "anchor"); a rewritten
chain won't contain it.

Entries must never contain personal data. Callers build them from an explicit
allow-list (see ``app/services/audit_summary.py``); this module only stores
what it is given. Single process only (one writer, guarded by a lock).
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

GENESIS_HASH = "0" * 64


def _canonical(entry: dict[str, Any]) -> bytes:
    return json.dumps(entry, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def entry_hash(entry_without_hash: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical(entry_without_hash)).hexdigest()


class AuditLog:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._seq, self._last_hash = self._read_tail()

    def _read_tail(self) -> tuple[int, str]:
        if not self.path.is_file():
            return 0, GENESIS_HASH
        last = None
        with self.path.open("rb") as f:
            for line in f:
                if line.strip():
                    last = line
        if last is None:
            return 0, GENESIS_HASH
        try:
            entry = json.loads(last)
            return int(entry["seq"]), str(entry["hash"])
        except (ValueError, KeyError, TypeError):
            # A damaged last line: keep appending, chained to the damaged
            # bytes, so the verifier reports exactly that line.
            return -1, hashlib.sha256(last.strip()).hexdigest()

    def record(self, event: str, check_id: str, data: dict[str, Any]) -> dict[str, Any]:
        """Append one entry and return it. ``data`` must already be free of personal data."""
        with self._lock:
            entry = {
                "seq": self._seq + 1,
                "time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "event": event,
                "check_id": check_id,
                "data": data,
                "prev_hash": self._last_hash,
            }
            entry["hash"] = entry_hash(entry)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(_canonical(entry).decode("utf-8") + "\n")
                f.flush()
                os.fsync(f.fileno())  # a decision isn't "logged" until it's on disk
            self._seq, self._last_hash = entry["seq"], entry["hash"]
            return entry


@dataclass
class ChainReport:
    ok: bool
    entries: int
    last_hash: str
    problem: str | None = None
    line: int | None = None  # 1-based line number of the first problem


def verify_chain(path: Path) -> ChainReport:
    """Re-check every entry's hash and link. Stops at the first problem."""
    prev, seq, count = GENESIS_HASH, 0, 0
    path = Path(path)
    if not path.is_file():
        return ChainReport(True, 0, GENESIS_HASH)
    with path.open("rb") as f:
        for lineno, raw in enumerate(f, start=1):
            if not raw.strip():
                continue
            try:
                entry = json.loads(raw)
                stored = entry.pop("hash")
            except (ValueError, KeyError, TypeError, AttributeError):
                return ChainReport(False, count, prev, "line is not a valid log entry", lineno)
            if entry.get("prev_hash") != prev:
                return ChainReport(False, count, prev,
                                   "chain broken: an entry before this one was removed, added or changed", lineno)
            if entry_hash(entry) != stored:
                return ChainReport(False, count, prev, "entry content was changed after it was written", lineno)
            if entry.get("seq") != seq + 1:
                return ChainReport(False, count, prev, f"sequence jumps from {seq} to {entry.get('seq')}", lineno)
            prev, seq, count = stored, entry["seq"], count + 1
    return ChainReport(True, count, prev)
