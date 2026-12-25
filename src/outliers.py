"""Outlier handling beyond winsorization (Cookbook ch05).

Default defence is *clipping* (in RowFeatureBuilder): extreme rows in
trading-like data often carry the +/-1 outcomes, so deleting them can
delete signal.  This module provides the optional, reported variant:
drop training rows whose robust z-score (median/IQR, fitted on train)
exceeds a high threshold in any column, or an IsolationForest filter.
Both are OFF by default and their effect must be verified on the
untouched holdout before enabling (see train.py --drop-extreme-rows /
--isolation-filter).
"""
from __future__ import annotations

import numpy as np


def fit_robust_z(X):
    Xc = np.where(np.isfinite(X), X, np.nan).astype(np.float64)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            med = np.nanmedian(Xc, axis=0)
            q25 = np.nanquantile(Xc, 0.25, axis=0)
            q75 = np.nanquantile(Xc, 0.75, axis=0)
    med = np.nan_to_num(med, nan=0.0)
    iqr = np.nan_to_num(q75 - q25, nan=0.0)
    iqr = np.where(iqr <= 0, 1.0, iqr)
    return med, iqr


def extreme_row_mask(X, med, iqr, z_threshold=10.0) -> np.ndarray:
    """True where the row should be dropped (|robust z| > threshold)."""
    Xf = np.asarray(X, dtype=np.float64)
    z = np.abs((np.where(np.isfinite(Xf), Xf, np.nan) - med) / iqr)
    z = np.nan_to_num(z, nan=0.0)
    return (z > z_threshold).any(axis=1)


def isolation_row_mask(X_train, X_to_flag, *, seed=42, contamination=0.005,
                       subsample=50_000):
    """Fit IsolationForest on a subsample; True = flagged outlier row."""
    from sklearn.ensemble import IsolationForest

    rng = np.random.default_rng(seed)
    X = np.asarray(X_train, dtype=np.float32)
    if len(X) > subsample:
        idx = rng.choice(len(X), size=subsample, replace=False)
        fit_X = X[idx]
    else:
        fit_X = X
    # IsolationForest dislikes NaN/inf: fill with column medians of fit_X.
    med = np.nan_to_num(np.nanmedian(np.where(np.isfinite(fit_X), fit_X, np.nan), axis=0), nan=0.0)
    def clean(A):
        A = np.where(np.isfinite(A), A, np.nan).astype(np.float32)
        return np.where(np.isnan(A), med.astype(np.float32), A)
    model = IsolationForest(n_estimators=100, contamination=contamination,
                            random_state=seed, n_jobs=2)
    model.fit(clean(fit_X))
    return model.predict(clean(np.asarray(X_to_flag, dtype=np.float32))) == -1
