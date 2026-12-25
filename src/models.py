"""Ensemble member factories.

Members (user-requested + one extra linear for diversity):
  lgbm_a        LightGBM, balanced class weights, colsample 0.8
  lgbm_b        LightGBM multiclassova, natural priors, colsample 0.65
                (different objective/geometry -> decorrelated errors)
  random_forest sklearn RandomForest (capped depth/rows for size+speed)
  logreg        multinomial logistic regression on RobustScaler pipeline
  lda           LDA (second, very different linear rule; cheap)

`level` = "full" | "fast" (GA proxy / quick mode).
All members expose predict_proba; use predict_proba_aligned() to reorder
columns to LABELS = [-1, 0, 1].
"""
from __future__ import annotations

import numpy as np
import lightgbm as lgb
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

LABELS = [-1, 0, 1]
MEMBER_NAMES = ["lgbm_a", "lgbm_b", "random_forest", "logreg", "lda"]


def make_lgbm_a(seed=42, n_jobs=2, level="full"):
    if level == "fast":
        params = dict(n_estimators=180, learning_rate=0.08, num_leaves=31,
                      min_child_samples=40)
    else:
        params = dict(n_estimators=650, learning_rate=0.05, num_leaves=63,
                      min_child_samples=40)
    return lgb.LGBMClassifier(
        objective="multiclass",
        subsample=0.85, subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        class_weight="balanced",
        random_state=seed,
        n_jobs=n_jobs,
        verbose=-1,
        **params,
    )


def make_lgbm_b(seed=42, n_jobs=2, level="full"):
    if level == "fast":
        params = dict(n_estimators=160, learning_rate=0.08, num_leaves=31,
                      min_child_samples=30)
    else:
        params = dict(n_estimators=500, learning_rate=0.06, num_leaves=31,
                      min_child_samples=30)
    return lgb.LGBMClassifier(
        objective="multiclassova",
        subsample=0.9, subsample_freq=1,
        colsample_bytree=0.65,
        reg_alpha=0.1,
        reg_lambda=1.0,
        class_weight=None,
        random_state=seed + 101,
        n_jobs=n_jobs,
        verbose=-1,
        **params,
    )


def make_random_forest(seed=42, n_jobs=2, level="full"):
    if level == "fast":
        return RandomForestClassifier(
            n_estimators=50, max_depth=12, min_samples_leaf=10,
            max_features="sqrt", class_weight="balanced_subsample",
            random_state=seed + 202, n_jobs=n_jobs)
    return RandomForestClassifier(
        n_estimators=120, max_depth=15, min_samples_leaf=10,
        max_features="sqrt", class_weight="balanced_subsample",
        random_state=seed + 202, n_jobs=n_jobs)


def make_logreg(seed=42, n_jobs=2, level="full"):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
        ("clf", LogisticRegression(
            C=0.1, max_iter=600 if level == "full" else 300,
            class_weight="balanced", random_state=seed)),
    ])


def make_lda(seed=42, n_jobs=2, level="full"):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
        ("clf", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
    ])


BUILDERS = {
    "lgbm_a": make_lgbm_a,
    "lgbm_b": make_lgbm_b,
    "random_forest": make_random_forest,
    "logreg": make_logreg,
    "lda": make_lda,
}


def make_member(name: str, seed=42, n_jobs=2, level="full"):
    return BUILDERS[name](seed=seed, n_jobs=n_jobs, level=level)


def _member_classes(est):
    classes = getattr(est, "classes_", None)
    if classes is None:  # sklearn Pipeline before fit-proxy safety
        classes = est[-1].classes_
    return np.asarray(classes)


def predict_proba_aligned(est, X) -> np.ndarray:
    """predict_proba with columns reordered to LABELS order [-1, 0, 1]."""
    proba = np.asarray(est.predict_proba(X), dtype=np.float64)
    classes = _member_classes(est)
    out = np.zeros((proba.shape[0], 3), dtype=np.float64)
    for k, lab in enumerate(LABELS):
        hits = np.where(classes == lab)[0]
        if len(hits):
            out[:, k] = proba[:, hits[0]]
    row_sums = out.sum(axis=1, keepdims=True)
    bad = (row_sums[:, 0] <= 0) | ~np.isfinite(row_sums[:, 0])
    if bad.any():
        out[bad] = 1.0 / 3.0
        row_sums = out.sum(axis=1, keepdims=True)
    return out / row_sums
