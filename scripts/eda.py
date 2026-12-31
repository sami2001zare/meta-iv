"""EDA CLI: python scripts/eda.py --data data/train_benchmark_2.csv"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eda import write_eda  # noqa: E402
from src.step_logging import step_log  # noqa: E402
from src.train import load_data  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=None,
                    help="training file (default: CSV, else real parquet)")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/eda.json")
    args = ap.parse_args()
    with step_log("eda", args.out.parent / "logs"):
        df = load_data(args.data)
        summary = write_eda(df, args.out)
        print(f"Wrote {args.out} (+ .md): {summary['n_rows']} rows x "
              f"{summary['n_features']} features, labels={summary.get('label_counts')}")
