"""Check that the audit log hasn't been edited, shortened in the middle or reordered.

Usage (from the repo root):
    python scripts/verify_audit_log.py [path]        default: logs/audit.jsonl
    python scripts/verify_audit_log.py --anchor HASH also confirm an earlier
                                                     recorded hash is still in the chain

Prints the latest hash. Copy it somewhere else from time to time (an
"anchor"): anyone rewriting the whole file and recomputing every hash would
produce a chain that no longer contains it.

Exit code 0: intact. 1: problem found.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.core.audit import verify_chain  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", nargs="?", default=str(ROOT / "logs" / "audit.jsonl"))
    parser.add_argument("--anchor", help="a hash recorded earlier that must still be in the chain")
    args = parser.parse_args()
    path = Path(args.path)

    report = verify_chain(path)
    print(f"Audit log: {path}")
    if not report.ok:
        print(f"PROBLEM at line {report.line}: {report.problem}")
        print(f"The {report.entries} entries before it are intact.")
        return 1
    print(f"Intact: {report.entries} entries.")
    print(f"Latest hash (keep a copy elsewhere as an anchor): {report.last_hash}")

    if args.anchor:
        hashes = {json.loads(line)["hash"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()} \
            if path.is_file() else set()
        if args.anchor not in hashes:
            print("PROBLEM: the anchor hash is not in this log. It was rewritten or replaced.")
            return 1
        print("Anchor found: the log still contains the entry recorded earlier.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
