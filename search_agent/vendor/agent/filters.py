"""
Metadata filters for the v2 harness's search tools (SID-2 "filtered" tasks).

A filter is a dict of field -> condition; all fields must match (AND):

    {"title": "Bourne"}                          title contains "Bourne"
    {"title": {"not_contains": "film"}}          exclusion
    {"title": {"in": ["Paris", "Lyon"]}}         exact match against a list
    {"year": {"gte": 1980, "lte": 1990}}         numeric range

A bare string is shorthand for {"contains": ...}; a bare number for {"eq": ...}.
Text comparisons ignore case. Filterable fields are the document's metadata
fields (everything except doc_id, text and corpus); a field is numeric when
every document's value is a number.
"""

from __future__ import annotations

import json
import threading
from typing import Any, Callable

import numpy as np

NOT_METADATA = {"doc_id", "text", "corpus"}
TEXT_OPS = {"eq", "ne", "contains", "not_contains", "in", "not_in"}
NUM_OPS = {"eq", "ne", "in", "not_in", "gt", "gte", "lt", "lte"}


class FilterError(ValueError):
    """Bad filter from the model; the message is shown back to it."""


def metadata_fields(docs: list[dict]) -> dict[str, str]:
    """field -> 'number' | 'text' for every metadata field present in the docs."""
    seen: dict[str, str] = {}
    for d in docs:
        for k, v in d.items():
            if k in NOT_METADATA or v is None:
                continue
            is_num = isinstance(v, (int, float)) and not isinstance(v, bool)
            if k not in seen:
                seen[k] = "number" if is_num else "text"
            elif not is_num:
                seen[k] = "text"
    return dict(sorted(seen.items()))


def _norm(v: Any) -> Any:
    return v.lower() if isinstance(v, str) else v


def _condition(field: str, kind: str, cond: Any) -> Callable[[Any], bool]:
    if not isinstance(cond, dict):
        cond = {"contains": cond} if isinstance(cond, str) and kind == "text" else {"eq": cond}
    if not cond:
        raise FilterError(f"empty condition for field '{field}'")
    allowed = TEXT_OPS if kind == "text" else NUM_OPS
    tests = []
    for op, val in cond.items():
        if op not in allowed:
            raise FilterError(f"operator '{op}' is not valid for {kind} field '{field}'; "
                              f"use one of {sorted(allowed)}")
        if op in ("in", "not_in"):
            if not isinstance(val, (list, tuple)):
                raise FilterError(f"'{op}' needs a list, e.g. {{\"{op}\": [\"a\", \"b\"]}}")
            vals = {_norm(x) for x in val}
            tests.append((lambda x, vals=vals: _norm(x) in vals) if op == "in"
                         else (lambda x, vals=vals: _norm(x) not in vals))
            continue
        if kind == "number":
            if not isinstance(val, (int, float)) or isinstance(val, bool):
                raise FilterError(f"'{op}' on number field '{field}' needs a number")
            tests.append({
                "eq": lambda x, v=val: x == v, "ne": lambda x, v=val: x != v,
                "gt": lambda x, v=val: x > v, "gte": lambda x, v=val: x >= v,
                "lt": lambda x, v=val: x < v, "lte": lambda x, v=val: x <= v,
            }[op])
        else:
            if not isinstance(val, str):
                raise FilterError(f"'{op}' on text field '{field}' needs a string")
            v = val.lower()
            tests.append({
                "eq": lambda x, v=v: x == v, "ne": lambda x, v=v: x != v,
                "contains": lambda x, v=v: v in x, "not_contains": lambda x, v=v: v not in x,
            }[op])

    def check(value: Any) -> bool:
        if value is None:
            return False
        x = value.lower() if kind == "text" else value
        return all(t(x) for t in tests)
    return check


def compile_filter(spec: Any, fields: dict[str, str]) -> Callable[[dict], bool]:
    """Turn a filter dict into a predicate over document dicts (raises FilterError)."""
    if not isinstance(spec, dict) or not spec:
        raise FilterError('filter must be a non-empty object, e.g. {"title": "Bourne"}')
    checks = []
    for field, cond in spec.items():
        if field not in fields:
            known = ", ".join(fields) or "none"
            raise FilterError(f"unknown filter field '{field}'; filterable fields: {known}")
        checks.append((field, _condition(field, fields[field], cond)))
    return lambda doc: all(check(doc.get(f)) for f, check in checks)


class FilterCache:
    """Boolean row masks for recently used filters (filters repeat a lot in training)."""

    def __init__(self, maxsize: int = 256) -> None:
        self.maxsize = maxsize
        self._masks: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()   # rollouts call tools from worker threads

    def mask(self, spec: Any, docs: list[dict], fields: dict[str, str]) -> np.ndarray:
        key = json.dumps(spec, sort_keys=True, default=str)
        with self._lock:
            hit = self._masks.pop(key, None)
        if hit is None:
            pred = compile_filter(spec, fields)
            hit = np.fromiter((pred(d) for d in docs), dtype=bool, count=len(docs))
        with self._lock:
            self._masks[key] = hit       # most recently used last
            while len(self._masks) > self.maxsize:
                self._masks.pop(next(iter(self._masks)))
        return hit
