#!/usr/bin/env python
"""Inspect or clear one exact Bailian free-tier exhaustion record."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.libs.model_routing import FreeTierCapability, FreeTierStateStore  # noqa: E402

DEFAULT_STATE_PATH = "./data/db/bailian_free_tier_state.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    status = subparsers.add_parser("status", help="Show exhausted model records")
    status.add_argument("--state", default=DEFAULT_STATE_PATH)

    clear = subparsers.add_parser("clear", help="Clear one exact model record")
    clear.add_argument("--state", default=DEFAULT_STATE_PATH)
    clear.add_argument(
        "--capability",
        required=True,
        choices=[item.value for item in FreeTierCapability],
    )
    clear.add_argument("--model", required=True)
    return parser.parse_args()


def _status(path: Path) -> int:
    store = FreeTierStateStore(path)
    del store
    if not path.exists():
        print("No exhausted free-tier models.")
        return 0
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        print("State file is unreadable; the router will treat it as empty.")
        return 0
    records = payload.get("exhausted", []) if isinstance(payload, dict) else []
    if not records:
        print("No exhausted free-tier models.")
        return 0
    for record in records:
        if not isinstance(record, dict):
            continue
        print(
            f"{record.get('capability', '')}\t{record.get('model', '')}\t"
            f"{record.get('reason_code', '')}\t"
            f"{record.get('configured_expires_at', '')}"
        )
    return 0


def main() -> int:
    args = parse_args()
    path = Path(args.state)
    if args.command == "status":
        return _status(path)
    removed = FreeTierStateStore(path).clear_model(args.capability, args.model)
    if removed:
        print(f"Cleared {args.capability}/{args.model}.")
        return 0
    print(f"No matching record for {args.capability}/{args.model}.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
