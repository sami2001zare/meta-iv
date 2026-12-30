"""Step 3: GA feature selection (the long step -- result stored in work/).

Re-running this script without --force reuses work/feature_selection.json:
  python scripts/step3_feature_selection.py
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import add_common_arguments, stage_select  # noqa: E402
from src.step_logging import step_log  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    _args = parser.parse_args()
    with step_log("select", _args.reports / "logs"):
        stage_select(_args)
