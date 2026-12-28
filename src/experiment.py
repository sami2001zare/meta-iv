"""Append-only experiment ledger (JSONL).

Every experiment should be comparable: same fields, same validation
protocol names, recorded before anyone looks at the leaderboard.
This module is deliberately tiny -- validation, append, load -- so
scripts and pipeline stages can record runs without ceremony.

Required fields (raise if missing, so incomplete records can't drift
into the ledger): experiment_id, git_commit, config, seed,
data_version, feature_set, model, validation, score.
Recommended: macro_f1, auc, mcc, per_class, train_seconds,
infer_ms_row, size_mb, notes, timestamp (added automatically).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

REQUIRED_FIELDS = (
    "experiment_id", "git_commit", "config", "seed", "data_version",
    "feature_set", "model", "validation", "score",
)
RECOMMENDED_FIELDS = (
    "macro_f1", "auc", "mcc", "per_class", "train_seconds",
    "infer_ms_row", "size_mb", "notes",
)


def validate_record(record: dict) -> dict:
    missing = [f for f in REQUIRED_FIELDS if f not in record]
    if missing:
        raise ValueError(f"experiment record missing required fields: {missing}")
    return record


def append_experiment(path, record: dict) -> dict:
    """Validate and append one record; returns the stored record."""
    validate_record(record)
    rec = dict(record)
    rec.setdefault("timestamp", time.strftime("%Y-%m-%dT%H:%M:%S"))
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, sort_keys=True, default=str) + "\n")
    return rec


def load_experiments(path):
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def best_by_validation(records, validation):
    """Best record (max score) under one named validation protocol."""
    cand = [r for r in records if r.get("validation") == validation]
    return max(cand, key=lambda r: float(r["score"])) if cand else None
