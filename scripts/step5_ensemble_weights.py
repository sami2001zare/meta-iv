"""Step 5: GA ensemble weights + class offsets from stored OOF probs.

Fast (works on cached probabilities):  python scripts/step5_ensemble_weights.py
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import add_common_arguments, stage_weights  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    stage_weights(parser.parse_args())
