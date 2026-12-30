"""Step 6: final fits, single holdout check, write submission package.

Reuses checkpoints from steps 2-5; the holdout evaluation itself is
cached in work/holdout_eval.json so re-running step 6 does not
re-evaluate the holdout (use --force to redo it):
  python scripts/step6_final_package.py
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import add_common_arguments, stage_final  # noqa: E402
from src.step_logging import step_log  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    _args = parser.parse_args()
    with step_log("final", _args.reports / "logs"):
        stage_final(_args)
