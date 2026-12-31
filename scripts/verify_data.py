"""Verify the training file the pipeline will actually read.

    python scripts/verify_data.py
    python scripts/verify_data.py --data data/train_benchmark_2.csv

Prints the resolved path, size, row/column counts, label balance, missing
values, and a content hash.  Run this right after dropping the CSV in
place: every later command (pipeline, train, check_package, analyze_shift)
uses the same resolver, so what you see here is what they will read.

The resolved file defaults to data/train_benchmark_2.csv (CSV-first) and
falls back to data/data_snappy.parquet only when that is a real parquet
object (not a Git-LFS pointer).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import verify_data  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=None,
                    help="training file (default: CSV, else real parquet)")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/data_verification.json")
    args = ap.parse_args()

    info = verify_data(args.data)
    print(json.dumps(info, indent=2))
    print(f"\nOK: pipeline will read {info['path']}")
    print(f"  {info['n_rows']} rows x {info['n_features']} features "
          f"({info['size_bytes'] / 1e6:.1f} MB)")
    print(f"  label fractions: {info['label_fractions']}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
