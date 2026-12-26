"""Step 2: fit feature builder on train80 and cache candidate features.

Run once; later steps reuse work/ checkpoints:
  python scripts/step2_build_features.py --data data/data_snappy.parquet
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import add_common_arguments, stage_features  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    stage_features(parser.parse_args())
