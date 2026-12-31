"""Diagnose a hidden-test collapse: does the packaged submission work
when fed rows exactly the way the evaluator feeds them?

The package's update() never raises -- any internal exception silently
falls back to the majority label.  Local CV (0.67) vs hidden score
(0.43, MCC ~0.02) can therefore mean either a serving bug (exceptions,
transform/pickle mismatch) or genuine distribution shift.  This script
settles which, on YOUR data in YOUR packaging environment:

  * loads the package (dir or submission ZIP) via the manifest,
  * replays rows through Model.update() with one-row DataFrame windows
    (mirroring ea_sdk.replay.run_self_contained_section),
  * counts per-member exceptions (rows that fell back to majority),
  * scores predictions with the official metric, overall and per
    pseudo-regime cluster (src.combiner.regime_groups).

Usage:
  python scripts/check_package.py --package submissions/<zip or dir> \\
      --data data/train_benchmark_2.csv --rows tail --n-rows 5000

Interpretation:
  * member exceptions > 0  -> serving bug: failing members poison every
    row they touch (update falls back to the majority class).
  * score healthy (>= ~0.55) on training-file rows, no exceptions ->
    the package works; the hidden gap is distribution shift.
  * score poor even on training rows, no exceptions -> bundle/transform
    mismatch between training and packaging.

Run it in the same environment that produced the submission
(environment.yml), since pickled sklearn members are version-sensitive.
"""
import argparse
import collections
import json
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ea_sdk.metrics import evaluate  # noqa: E402


def _load_package(package: Path):
    if package.is_file() and package.suffix == ".zip":
        tmp = tempfile.mkdtemp(prefix="pkgcheck_")
        with zipfile.ZipFile(package) as z:
            z.extractall(tmp)
        # ZIPs written by src.naming contain files at the root; be
        # tolerant of a single wrapping directory.
        root = Path(tmp)
        if not (root / "manifest.json").exists():
            subs = [p for p in root.iterdir() if p.is_dir()]
            if len(subs) == 1 and (subs[0] / "manifest.json").exists():
                root = subs[0]
        return root
    return package


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--package", type=Path, required=True,
                    help="submission directory or ZIP")
    ap.add_argument("--data", type=Path, default=None,
                    help="training file (default: CSV, else real parquet)")
    ap.add_argument("--rows", choices=["tail", "head", "random"], default="tail",
                    help="which rows of the data file to replay")
    ap.add_argument("--n-rows", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    package = args.package.resolve()
    if not package.exists():
        print(f"ERROR: package not found: {package}", file=sys.stderr)
        return 2
    pkg = _load_package(package)
    if not (pkg / "manifest.json").exists():
        print(f"ERROR: {package} has no manifest.json (not a submission "
              "package / ZIP); run src.pipeline final or pass a valid path.",
              file=sys.stderr)
        return 2
    manifest = json.loads((pkg / "manifest.json").read_text())
    module_name, class_name = manifest["entrypoint"].split(":")
    sys.path.insert(0, str(pkg))
    module = __import__(module_name, fromlist=[class_name])
    model = getattr(module, class_name)(str(pkg / manifest["artifacts_dir"]))
    model.reset(args.seed)

    # Instrument member calls: count exceptions per kind (update()
    # would otherwise swallow them into the majority-label fallback).
    exc_counts = collections.Counter()
    call_counts = collections.Counter()
    orig_member_probs = model._member_probs
    orig_row_features = model._row_features

    def wrapped_member(kind, payload, class_idx, X):
        call_counts[kind] += 1
        try:
            return orig_member_probs(kind, payload, class_idx, X)
        except Exception as e:  # noqa: BLE001 - diagnostic counter
            exc_counts[kind] += 1
            if exc_counts[kind] == 1:
                print(f"  [first {kind} exception] {type(e).__name__}: {e}")
            raise

    def wrapped_row_features(window):
        try:
            return orig_row_features(window)
        except Exception as e:  # noqa: BLE001
            exc_counts["__row_features__"] += 1
            if exc_counts["__row_features__"] == 1:
                print(f"  [row-features exception] {type(e).__name__}: {e}")
            raise

    model._member_probs = wrapped_member
    model._row_features = wrapped_row_features

    from src.data import load_data as _load_data
    df = _load_data(args.data)
    if "label" not in df.columns:
        raise ValueError("data has no 'label' column")
    n_all = len(df)
    n = min(args.n_rows, n_all)
    if args.rows == "tail":
        idx = np.arange(n_all - n, n_all)
    elif args.rows == "head":
        idx = np.arange(n)
    else:
        idx = np.random.default_rng(args.seed).choice(n_all, size=n, replace=False)
        idx.sort()
    features = df.drop(columns=["label"])
    y_true = df["label"].to_numpy()[idx]

    preds = []
    t0 = time.time()
    for k, i in enumerate(idx):
        window = features.iloc[i:i + 1].copy(deep=True).reset_index(drop=True)
        preds.append(int(model.update(window, k)))
    elapsed = time.time() - t0
    preds = np.asarray(preds)

    res = evaluate(y_true, preds)
    print(json.dumps({
        "package": str(args.package),
        "rows": args.rows, "n": int(n),
        "score": round(res["score"], 4), "auc_hard": round(res["auc"], 4),
        "macro_f1": round(res["macro_f1"], 4), "mcc": round(res["mcc"], 4),
        "balanced_acc": round(res["balanced_accuracy"], 4),
        "confusion_-1/0/1_rows_true": res["confusion_matrix"],
        "pred_distribution": {str(k): int(v) for k, v in
                              zip(*np.unique(preds, return_counts=True))},
        "true_distribution": {str(k): int(v) for k, v in
                              zip(*np.unique(y_true, return_counts=True))},
        "member_calls": dict(call_counts),
        "member_exceptions": dict(exc_counts),
        "ms_per_row": round(1000.0 * elapsed / max(n, 1), 2),
    }, indent=2))

    # Per-regime breakdown: is the package brittle on some clusters?
    try:
        from src.combiner import regime_groups
        X_eval = features.iloc[idx].to_numpy(dtype=np.float32)
        groups = regime_groups(X_eval, seed=42)
        print("\nper-regime scores (clusters with >=200 rows):")
        for g in sorted(np.unique(groups)):
            m = groups == g
            if m.sum() < 200:
                continue
            r = evaluate(y_true[m], preds[m])
            print(f"  regime {int(g):2d} n={int(m.sum()):6d} "
                  f"score={r['score']:.4f} f1={r['macro_f1']:.4f} mcc={r['mcc']:.3f}")
    except Exception as e:  # noqa: BLE001
        print(f"(regime breakdown skipped: {type(e).__name__}: {e})")

    if exc_counts:
        print("\nVERDICT: SERVING BUG SUSPECT -- member(s) above raise on "
              "real rows; those rows silently predicted the majority class.")
    elif res["score"] >= 0.55:
        print("\nVERDICT: package works on training-file rows -- the hidden "
              "gap is distribution shift, not a serving bug.")
    else:
        print("\nVERDICT: package underperforms even on training-file rows "
              "with no exceptions -- bundle/transform mismatch suspect; "
              "compare per-member predictions vs in-memory estimators.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
