"""
Format reward: checks that the model's terminal output is a well-formed
ranked document ID list.

Expected model output (the `report` tool call arg):
  {"ranked_ids": ["doc_001", "doc_042", ...]}
"""

from __future__ import annotations

import json
import re
from typing import Any


def parse_ranked_ids(raw: str) -> list[str] | None:
    """
    Parse the model's report output. Returns a list of doc IDs, or None on failure.
    Accepts both:
      {"ranked_ids": [...]}
      ["doc_001", ...]   (bare list)
    """
    raw = raw.strip()
    try:
        obj = json.loads(raw)
        if isinstance(obj, list):
            ids = obj
        elif isinstance(obj, dict) and "ranked_ids" in obj:
            ids = obj["ranked_ids"]
        else:
            return None
        if not isinstance(ids, list):
            return None
        if not all(isinstance(x, str) for x in ids):
            return None
        return ids
    except (json.JSONDecodeError, TypeError):
        return None


def format_reward(raw: str) -> float:
    """1.0 if parseable, 0.0 otherwise."""
    return 1.0 if parse_ranked_ids(raw) is not None else 0.0
