"""Ensemble combiners: how member probabilities become a prediction.

Taxonomy (see docs/METHOD.md §5b for the full discussion):

  - Heterogeneous parallel ensemble (soft voting): diverse model
    families trained independently, probabilities averaged with
    learned weights + class offsets.  Our original combiner.
  - Homogeneous parallel ensembles: bagging (RandomForest,
    ExtraTrees, bagged LightGBM) -- many of the *same* learner.
    Already inside the member set.
  - Sequential ensembles: boosting (LightGBM/XGBoost/HistGB/
    AdaBoost) -- later learners correct earlier ones.  Also members.
  - Grouped (hierarchical) voting: members are averaged *within*
    families first (boosting / bagging / linear / DL), then family
    outputs are weighted.  Stops one correlated family (e.g. six
    GBDTs) from drowning out an uncorrelated family (DL/linear).
  - Stacking: a meta-learner (logistic regression or a small GBDT)
    trained on out-of-fold member probabilities learns the
    combination itself, including per-class patterns voting cannot
    express.

Which wins is an empirical question, so `evaluate_combiners` scores
every candidate with 5-fold CV *over the OOF rows* (base predictions
are already out-of-fold; combiners are refit per meta-fold) and
`--combiner auto` picks the winner.  Specs are plain dicts (arrays /
boosters inside) mirrored exactly by the package combiner in
submission/model.py.
"""
from __future__ import annotations

import numpy as np
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler

from .ga import optimize_ensemble_weights
from .scoring_fast import LABELS, fast_score_codes, predict_codes_from_probs, to_codes

FAMILIES = {
    "boosting": ["lgbm_a", "lgbm_b", "lgbm_bagged", "lgbm_goss", "lgbm_dart",
                 "xgboost", "histgb", "adaboost", "catboost"],
    "bagging": ["random_forest", "extratrees"],
    "linear": ["logreg", "lda", "gnb"],
    "dl": ["dlp", "mlp"],
    "neighbourhood": ["centroid_knn"],
    "distilled": ["tabpfn"],
}
COMBINER_KINDS = ["ga_voting", "grouped_voting", "stacking_lr", "stacking_lgbm"]


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def family_groups(members):
    """[(family, [member_indices]), ...] for families present, fixed order."""
    groups = []
    for fam, names in FAMILIES.items():
        idx = [i for i, m in enumerate(members) if m in names]
        if idx:
            groups.append((fam, idx))
    # Any member not in a known family forms its own group.
    covered = {i for _, idx in groups for i in idx}
    for i, m in enumerate(members):
        if i not in covered:
            groups.append((m, [i]))
    return groups


def _family_probs(member_probs_list, groups):
    return [np.mean([member_probs_list[i] for i in idx], axis=0)
            for _, idx in groups]


def meta_features(member_probs_list, mode="prob"):
    """(n, M*3) meta-features, grouped by member in list order."""
    stacked = np.stack([np.asarray(p, dtype=np.float64) for p in member_probs_list])
    n = stacked.shape[1]
    X = np.transpose(stacked, (1, 0, 2)).reshape(n, -1)
    if mode == "logprob":
        X = np.log(np.clip(X, 1e-12, None))
    return X


def _class_idx(classes):
    classes = np.asarray(classes)
    idx = []
    for lab in LABELS:
        hits = np.where(classes == lab)[0]
        idx.append(int(hits[0]) if len(hits) else -1)
    return idx


def _reorder(proba, class_idx):
    out = np.zeros((proba.shape[0], 3), dtype=np.float64)
    for k in range(3):
        if class_idx[k] >= 0:
            out[:, k] = proba[:, class_idx[k]]
    s = out.sum(axis=1, keepdims=True)
    return np.divide(out, s, out=np.full_like(out, 1.0 / 3.0), where=s > 0)


def _softmax(logits):
    m = logits.max(axis=1, keepdims=True)
    e = np.exp(logits - m)
    return e / e.sum(axis=1, keepdims=True)


# ----------------------------------------------------------------------
# Fit / apply combiners
# ----------------------------------------------------------------------
def fit_combiner(kind, member_probs_list, y_labels, members, *, seed=42,
                 n_jobs=2, ga_pop=18, ga_gens=30, refine=True):
    y_code = to_codes(y_labels)
    if kind == "ga_voting":
        opt = optimize_ensemble_weights(
            y_code, member_probs_list, seed=seed, pop_size=ga_pop,
            generations=ga_gens, refine=refine)
        return {"kind": kind, "members": list(members),
                "weights": [float(x) for x in opt["weights"]],
                "offsets": [float(x) for x in opt["offsets"]]}
    if kind == "grouped_voting":
        groups = family_groups(members)
        fam_probs = _family_probs(member_probs_list, groups)
        opt = optimize_ensemble_weights(
            y_code, fam_probs, seed=seed, pop_size=ga_pop,
            generations=ga_gens, refine=refine)
        return {"kind": kind, "members": list(members),
                "families": [[int(i) for i in idx] for _, idx in groups],
                "family_names": [name for name, _ in groups],
                "weights": [float(x) for x in opt["weights"]],
                "offsets": [float(x) for x in opt["offsets"]]}
    if kind == "stacking_lr":
        X = meta_features(member_probs_list, mode="logprob")
        scaler = RobustScaler()
        Xs = scaler.fit_transform(X)
        clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced",
                                 random_state=seed)
        clf.fit(Xs, y_labels)
        return {"kind": kind, "members": list(members), "feature": "logprob",
                "coef": np.asarray(clf.coef_), "intercept": np.asarray(clf.intercept_),
                "scaler_center": np.asarray(scaler.center_),
                "scaler_scale": np.asarray(scaler.scale_),
                "class_idx": _class_idx(clf.classes_)}
    if kind == "stacking_lgbm":
        X = meta_features(member_probs_list, mode="prob")
        clf = lgb.LGBMClassifier(
            objective="multiclass", n_estimators=250, learning_rate=0.05,
            num_leaves=15, min_child_samples=100, reg_lambda=1.0,
            class_weight="balanced", random_state=seed + 555,
            n_jobs=n_jobs, verbose=-1)
        clf.fit(X, y_labels)
        return {"kind": kind, "members": list(members), "feature": "prob",
                "booster": clf.booster_, "class_idx": _class_idx(clf.classes_)}
    raise ValueError(f"Unknown combiner kind: {kind}")


def equal_voting_spec(members):
    n = len(members)
    return {"kind": "ga_voting", "members": list(members),
            "weights": [1.0 / n] * n, "offsets": [0.0, 0.0, 0.0]}


def apply_combiner(spec, member_probs_list):
    """Return (probs (n,3) in LABELS order, offsets or None)."""
    kind = spec["kind"]
    if kind == "ga_voting":
        w = np.asarray(spec["weights"], dtype=np.float64)
        w = w / w.sum()
        probs = np.zeros_like(np.asarray(member_probs_list[0], dtype=np.float64))
        for wi, pi in zip(w, member_probs_list):
            probs += wi * np.asarray(pi, dtype=np.float64)
        return probs, np.asarray(spec["offsets"], dtype=np.float64)
    if kind == "grouped_voting":
        fam_probs = []
        for idx in spec["families"]:
            fam_probs.append(np.mean([member_probs_list[i] for i in idx], axis=0))
        w = np.asarray(spec["weights"], dtype=np.float64)
        w = w / w.sum()
        probs = np.zeros_like(fam_probs[0])
        for wi, pi in zip(w, fam_probs):
            probs += wi * np.asarray(pi, dtype=np.float64)
        return probs, np.asarray(spec["offsets"], dtype=np.float64)
    if kind == "stacking_lr":
        X = meta_features(member_probs_list, mode=spec.get("feature", "logprob"))
        Xs = (X - np.asarray(spec["scaler_center"])) / np.asarray(spec["scaler_scale"])
        logits = Xs @ np.asarray(spec["coef"]).T + np.asarray(spec["intercept"])
        return _reorder(_softmax(logits), spec["class_idx"]), None
    if kind == "stacking_lgbm":
        X = meta_features(member_probs_list, mode=spec.get("feature", "prob"))
        proba = np.asarray(spec["booster"].predict(X), dtype=np.float64)
        return _reorder(proba, spec["class_idx"]), None
    raise ValueError(f"Unknown combiner kind: {kind}")


def expanded_weights(spec, members):
    """Per-member flat weights equivalent to the combiner (summary/pruning).

    For stacking kinds there is no flat equivalent -- returns equal
    weights as a placeholder (pruning is disabled for stacking).
    """
    kind = spec["kind"]
    if kind == "ga_voting":
        return np.asarray(spec["weights"], dtype=np.float64)
    if kind == "grouped_voting":
        out = np.zeros(len(members))
        for wi, idx in zip(spec["weights"], spec["families"]):
            for i in idx:
                out[i] = wi / len(idx)
        return out
    return np.full(len(members), 1.0 / len(members))


def _score_spec(spec, member_probs_list, y_code):
    probs, offsets = apply_combiner(spec, member_probs_list)
    pred = predict_codes_from_probs(probs, offsets)
    return fast_score_codes(y_code, pred)["score"]


def evaluate_combiners(member_probs_list, y_labels, members, *, seed=42,
                       n_jobs=2, ga_pop=12, ga_gens=15, n_splits=5):
    """Meta-CV: refit each candidate combiner per fold on OOF rows."""
    y = np.asarray(y_labels)
    y_code = to_codes(y)
    candidates = ["equal_voting"] + COMBINER_KINDS
    fold_scores = {c: [] for c in candidates}
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + 9999)
    for f_tr, f_va in skf.split(np.zeros(len(y)), y):
        tr_probs = [p[f_tr] for p in member_probs_list]
        va_probs = [p[f_va] for p in member_probs_list]
        y_tr_labels = y[f_tr]
        fold_scores["equal_voting"].append(
            _score_spec(equal_voting_spec(members), va_probs, y_code[f_va]))
        for kind in COMBINER_KINDS:
            spec = fit_combiner(kind, tr_probs, y_tr_labels, members,
                                seed=seed, n_jobs=n_jobs, ga_pop=ga_pop,
                                ga_gens=ga_gens, refine=False)
            fold_scores[kind].append(_score_spec(spec, va_probs, y_code[f_va]))
    return {c: {"cv_score": float(np.mean(s)), "fold_scores": [float(x) for x in s]}
            for c, s in fold_scores.items()}
