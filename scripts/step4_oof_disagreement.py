"""Step 4: out-of-fold probabilities for all members + disagreement report.

Uses the selected features stored by step 3; results cached in work/:
  python scripts/step4_oof_disagreement.py
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import add_common_arguments, stage_oof  # noqa: E402
from src.step_logging import step_log  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    _args = parser.parse_args()
    with step_log("oof", _args.reports / "logs"):
        stage_oof(_args)
