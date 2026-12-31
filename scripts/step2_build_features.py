"""Step 2: fit feature builder on train80 and cache candidate features.

Run once; later steps reuse work/ checkpoints:
  python scripts/step2_build_features.py --data data/train_benchmark_2.csv
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import add_common_arguments, stage_features  # noqa: E402
from src.step_logging import step_log  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    _args = parser.parse_args()
    with step_log("features", _args.reports / "logs"):
        stage_features(_args)
