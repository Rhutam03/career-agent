"""Every path the project writes to, resolved from the repository root.

Keeping them here means a module can be imported from anywhere without caring
what the working directory is, and each one can be pointed elsewhere with an
environment variable when running somewhere other than a laptop.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PROFILE_DIR = Path(os.getenv("PROFILE_DIR", ROOT / "profile"))
INDEX_DIR = Path(os.getenv("PROFILE_INDEX_DIR", ROOT / "profile_index"))
MEMORY_DB = Path(os.getenv("VISITOR_MEMORY_DB", ROOT / "visitor_memory.db"))
EVALUATION_LOG = Path(os.getenv("EVALUATION_LOG", ROOT / "logs" / "evaluations.jsonl"))
GRAPH_CHECKPOINTS = Path(os.getenv("GRAPH_CHECKPOINTS", ROOT / "graph_checkpoints.db"))
