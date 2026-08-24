"""Append only log of every evaluator verdict.

Each answer attempt writes one line. score_report.py reads the file back, and
the numbers it prints are what drove the prompt and retrieval changes recorded
in prompts.py.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from career_agent.paths import EVALUATION_LOG as LOG_PATH


def record(entry: dict) -> dict:
    """Write one evaluation to the log and return the stored row."""
    row = {"logged_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **entry}
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def load() -> list[dict]:
    if not LOG_PATH.exists():
        return []
    rows = []
    for line in LOG_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows
