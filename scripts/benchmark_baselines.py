"""Baseline models under three validation protocols.

Random holdout (same shuffled mixture) is the protocol our pipeline
mostly optimizes; grouped holdout (held-out pseudo-regime clusters)
and transfer holdout (unseen regime / later file section) estimate
unseen-distribution performance.  Every model is scored under all
applicable protocols with the official metric, so robustness (or its
absence) is visible instead of a single optimistic number.

Datasets:
  plain   synthetic latent-threshold data (tests/test_smoke style)
  shift   synthetic spurious-reversal regimes (benchmark_distribution_shift)
  real    --real-data PATH (parquet/csv): builder fitted on the first
          80% of rows as stored; random = stratified split inside that
          80%, grouped = held-out regime clusters inside it,
          transfer = last 20% (still shuffled-file rows, NOT a true
          future period -- the file has no time order).

Usage:
  python scripts/benchmark_baselines.py [--data plain|shift|real]
      [--real-data data/train_benchmark_2.csv] [--seed 7]
      [--models logreg,lda,lgbm_a,ebm] [--out results.json]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.combiner import regime_groups  # noqa: E402
from src.models import make_member, predict_proba_aligned  # noqa: E402
from src.scoring_fast import fast_score, to_codes  # noqa: E402
from src.validation import per_group_scores  # noqa: E402

DEFAULT_MODELS = ["logreg", "lda", "gnb", "centroid_knn", "knn", "svc",
                  "random_forest", "extratrees", "histgb", "lgbm_a",
                  "lgbm_b", "xgboost", "catboost", "mlp", "dlp", "fm", "ebm"]


def make_custom(name, seed=42):
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import RobustScaler
    if name == "knn":
        from sklearn.neighbors import KNeighborsClassifier
        return Pipeline([("imputer", SimpleImputer(strategy="median")),
                         ("scaler", RobustScaler()),
                         ("clf", KNeighborsClassifier(
                             n_neighbors=25, weights="distance", n_jobs=2))])
    if name == "svc":
        from sklearn.svm import SVC
        return Pipeline([("imputer", SimpleImputer(strategy="median")),
                         ("scaler", RobustScaler()),
                         ("clf", SVC(C=1.0, gamma="scale", probability=True,
                                     class_weight="balanced",
                                     random_state=seed))])
    raise ValueError(name)


def plain_data(seed):
    rng = np.random.default_rng(seed)
    n, p = 9000, 30
    X = rng.normal(size=(n, p)).astype(np.float32)
    X[:, 5] = np.exp(rng.normal(0, 0.7, size=n)).astype(np.float32)
    X[:, 6] *= 0.01
    latent = (1.3 * X[:, 0] + 0.9 * X[:, 1] * X[:, 2] - 0.6 * X[:, 3] ** 2
              + 0.8 * np.abs(X[:, 4]) + rng.normal(0, 1.1, size=n))
    y = np.where(latent > 0.9, 1, np.where(latent < -0.9, -1, 0)).astype(int)
    X[rng.random((n, p)) < 0.02] = np.nan
    X[rng.random(n) < 0.005, 0] *= 40
    return X, y, None, None


def shift_data(seed):
    spec = importlib.util.spec_from_file_location(
        "bench_shift", ROOT / "scripts/benchmark_distribution_shift.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    X, y, regime = mod.make_data(seed=seed)
    pool = np.where(regime < 2)[0]
    transfer = np.where(regime == 2)[0]
    return X[pool], y[pool], X[transfer], y[transfer]


def real_data(path, seed):
    from src.data import load_data as _load_data
    from src.features import RowFeatureBuilder
    df = _load_data(path)
    cols = [c for c in df.columns if c != "label"]
    X_raw = df[cols].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy(dtype=int)
    n = len(df)
    cut = int(0.8 * n)
    builder = RowFeatureBuilder(seed=seed)
    builder.fit(X_raw[:cut], y[:cut], feature_names=cols)
    X = builder.transform(X_raw)
    return X[:cut], y[:cut], X[cut:], y[cut:]


def protocols(X, y, X_tr_extra, y_tr_extra, seed):
    """Yield (name, Xtr, ytr, Xte, yte)."""
    from sklearn.model_selection import StratifiedShuffleSplit
    rng = np.random.default_rng(seed)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=seed)
    tr, te = next(sss.split(X, y))
    yield "random", X[tr], y[tr], X[te], y[te]

    groups = regime_groups(X, seed=seed, n_clusters=8)
    ug = np.unique(groups)
    test_groups = rng.choice(ug, size=min(2, len(ug)), replace=False)
    m_te = np.isin(groups, test_groups)
    yield "grouped_clusters", X[~m_te], y[~m_te], X[m_te], y[m_te]

    if X_tr_extra is not None:
        yield "transfer", X, y, X_tr_extra, y_tr_extra


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", choices=["plain", "shift", "real"], default="plain")
    ap.add_argument("--real-data", type=Path, default=None,
                    help="training file for --data real (default: CSV, else real parquet)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--models", type=str, default="",
                    help="comma list subset (default: all baselines)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.data == "plain":
        X, y, Xx, yx = plain_data(args.seed)
    elif args.data == "shift":
        X, y, Xx, yx = shift_data(args.seed)
    else:
        X, y, Xx, yx = real_data(args.real_data, args.seed)
    models = [m.strip() for m in args.models.split(",") if m.strip()] or DEFAULT_MODELS
    prots = list(protocols(X, y, Xx, yx, args.seed))
    print(f"data={args.data} pool={X.shape} transfer="
          f"{None if Xx is None else Xx.shape} protocols={[p[0] for p in prots]}")

    rows = []
    for name in models:
        row = {"model": name}
        for pname, Xtr, ytr, Xte, yte in prots:
            t0 = time.time()
            try:
                if name in ("knn", "svc"):
                    est = make_custom(name, seed=args.seed)
                else:
                    est = make_member(name, seed=args.seed, n_jobs=2, level="fast")
                est.fit(Xtr, ytr)
                proba = predict_proba_aligned(est, Xte)
                pred = np.array([-1, 0, 1])[np.argmax(proba, axis=1)]
                s = fast_score(yte, pred)
                row[pname] = {k: round(float(v), 4) for k, v in s.items()}
                row[pname]["fit_s"] = round(time.time() - t0, 1)
            except Exception as e:  # noqa: BLE001 - record, don't abort sweep
                row[pname] = {"error": f"{type(e).__name__}: {e}"}
        rows.append(row)
        cells = "  ".join(
            f"{p}={row[p].get('score', row[p].get('error', '?'))}" for p, *_ in prots)
        print(f"{name:16s} {cells}", flush=True)

    if args.out:
        args.out.write_text(json.dumps(
            {"data": args.data, "seed": args.seed, "rows": rows}, indent=2))
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
