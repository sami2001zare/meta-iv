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
  - Greedy ensemble selection (Caruana et al.): forward selection
    with replacement over OOF rows, adding whichever model most
    improves the running average's score; counts become weights.
    The classic Kaggle blending recipe -- simple, and constrained to
    sparse integer weights (less prone to CV overfitting than free
    GA weights or a stacker).

Whichever combiner wins, the *final* fit additionally gets class
offsets tuned directly on the official metric (additive log-prob
shifts, coordinate search on OOF) -- the "log-bias correction" step
top Kaggle solutions use to fix argmax calibration; see
``with_tuned_offsets``.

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
from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import RobustScaler

from .ga import optimize_ensemble_weights
from .scoring_fast import LABELS, fast_score_codes, predict_codes_from_probs, to_codes

FAMILIES = {
    "boosting": ["lgbm_a", "lgbm_b", "lgbm_bagged", "lgbm_ms", "lgbm_goss", "lgbm_dart",
                 "xgboost", "histgb", "adaboost", "catboost"],
    "bagging": ["random_forest", "extratrees"],
    "linear": ["logreg", "lda", "gnb", "fm"],
    "dl": ["dlp", "dlp_scarf", "mlp"],
    "additive": ["ebm"],
    "neighbourhood": ["centroid_knn"],
    "distilled": ["tabpfn", "tabicl"],
}
COMBINER_KINDS = ["ga_voting", "greedy_voting", "grouped_voting",
                  "stacking_lr", "stacking_lgbm"]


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
    if kind == "greedy_voting":
        w = _greedy_weights(member_probs_list, y_code, seed=seed)
        return {"kind": kind, "members": list(members),
                "weights": [float(x) for x in w],
                "offsets": [0.0, 0.0, 0.0]}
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


def _spec_offsets(spec):
    """Spec offsets as an array, or None if the spec carries none."""
    offs = spec.get("offsets") if isinstance(spec, dict) else None
    return None if offs is None else np.asarray(offs, dtype=np.float64)


def apply_combiner(spec, member_probs_list):
    """Return (probs (n,3) in LABELS order, offsets or None)."""
    kind = spec["kind"]
    if kind in ("ga_voting", "greedy_voting"):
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
        return _reorder(_softmax(logits), spec["class_idx"]), _spec_offsets(spec)
    if kind == "stacking_lgbm":
        X = meta_features(member_probs_list, mode=spec.get("feature", "prob"))
        proba = np.asarray(spec["booster"].predict(X), dtype=np.float64)
        return _reorder(proba, spec["class_idx"]), _spec_offsets(spec)
    raise ValueError(f"Unknown combiner kind: {kind}")


def expanded_weights(spec, members):
    """Per-member flat weights equivalent to the combiner (summary/pruning).

    For stacking kinds there is no flat equivalent -- returns equal
    weights as a placeholder (pruning is disabled for stacking).
    """
    kind = spec["kind"]
    if kind in ("ga_voting", "greedy_voting"):
        return np.asarray(spec["weights"], dtype=np.float64)
    if kind == "grouped_voting":
        out = np.zeros(len(members))
        for wi, idx in zip(spec["weights"], spec["families"]):
            for i in idx:
                out[i] = wi / len(idx)
        return out
    return np.full(len(members), 1.0 / len(members))


def _greedy_weights(member_probs_list, y_code, *, seed=42, max_rows=150_000):
    """Caruana forward selection with replacement on OOF rows.

    Repeatedly adds the member whose inclusion most improves the
    official score of the running equal-weight average, stopping
    when no addition improves it by more than 1e-5.  Selection
    counts become the voting weights (a zero count excludes a member
    entirely).  Deterministic; rows are subsampled (seeded) above
    ``max_rows`` so the search stays cheap on very large OOF tables.
    """
    P = [np.asarray(p, dtype=np.float64) for p in member_probs_list]
    codes = np.asarray(y_code)
    n, m = len(codes), len(P)
    if m == 1 or n == 0:
        return np.ones(m) / m
    if n > max_rows:
        idx = np.random.default_rng(seed + 777).choice(
            n, size=max_rows, replace=False)
        idx.sort()
        P = [p[idx] for p in P]
        codes = codes[idx]
    stack = np.stack(P)
    counts = np.zeros(m, dtype=np.float64)
    cur = np.zeros_like(stack[0])
    total = 0
    best_score = -np.inf
    max_total = int(min(30, max(10, 3 * m)))
    for _ in range(max_total):
        best_j, cand_score = -1, -np.inf
        for j in range(m):
            cand = (stack[j] if total == 0
                    else (cur * total + stack[j]) / (total + 1))
            s = fast_score_codes(codes, predict_codes_from_probs(cand))["score"]
            if s > cand_score:
                cand_score, best_j = float(s), j
        if total and cand_score <= best_score + 1e-5:
            break
        cur = (stack[best_j] if total == 0
               else (cur * total + stack[best_j]) / (total + 1))
        counts[best_j] += 1.0
        total += 1
        best_score = cand_score
    return counts / counts.sum()


def tune_offsets(probs, y_code, init=None):
    """Tune additive log-prob class offsets directly on the official metric.

    Coordinate search (coarse grid, then fine) over the three offsets
    of ``predict_codes_from_probs``.  Only 2 effective parameters on
    very large OOF tables, so the optimism is negligible; the search
    never worsens the starting offsets because zero deltas are in
    both grids.  Returns ``(offsets, score)``.
    """
    probs = np.asarray(probs, dtype=np.float64)
    codes = np.asarray(y_code)
    offs = (np.zeros(3, dtype=np.float64) if init is None
            else np.asarray(init, dtype=np.float64).copy())

    def _score(o):
        return float(fast_score_codes(
            codes, predict_codes_from_probs(probs, o))["score"])

    best = _score(offs)
    for deltas in (np.linspace(-0.4, 0.4, 17), np.linspace(-0.06, 0.06, 13)):
        for _pass in range(6):
            improved = False
            for c in range(3):
                bd, bs = 0.0, best
                for d in deltas:
                    if d == 0.0:
                        continue
                    trial = offs.copy()
                    trial[c] += float(d)
                    s = _score(trial)
                    if s > bs + 1e-9:
                        bs, bd = s, float(d)
                if bd != 0.0:
                    offs[c] += bd
                    best = bs
                    improved = True
            if not improved:
                break
    return offs, best


def with_tuned_offsets(spec, member_probs_list, y_labels):
    """Attach metric-optimal class offsets to any combiner spec.

    Softmax/log-prob calibration drift (e.g. from class imbalance or
    temperature scaling) shows up as systematically wrong argmax
    margins; a post-hoc log-bias correction fit on OOF predictions
    fixes exactly that.  Works for every combiner kind, stacking
    included (their specs previously carried no offsets).  Returns
    ``(new_spec, info)`` with before/after OOF scores.
    """
    probs, _ = apply_combiner(spec, member_probs_list)
    y_code = to_codes(y_labels)
    init = _spec_offsets(spec)
    before = float(fast_score_codes(
        y_code, predict_codes_from_probs(probs, init))["score"])
    offs, after = tune_offsets(probs, y_code, init=init)
    out = dict(spec)
    out["offsets"] = [float(x) for x in offs]
    info = {"score_before": before, "score_after": float(after),
            "offsets": [float(x) for x in offs]}
    return out, info


def _score_spec(spec, member_probs_list, y_code):
    probs, offsets = apply_combiner(spec, member_probs_list)
    pred = predict_codes_from_probs(probs, offsets)
    return fast_score_codes(y_code, pred)["score"]


def regime_groups(X, *, seed=42, n_clusters=16, fit_rows=20000):
    """Unsupervised regime clusters for grouped validation.

    Rows are shuffled, so no time split exists -- but the hidden test is a
    separate period, i.e. a distribution shift.  Clustering robust-scaled
    selected features gives pseudo-regimes; evaluating combiners with
    ``StratifiedGroupKFold`` over these groups scores how a combiner
    generalizes to *unseen* regimes instead of the same shuffled mixture,
    which penalises brittle stackers/weights tuned to one period.
    Deterministic for a fixed seed.  Returns one group id per row.
    """
    X = np.asarray(X)
    n = int(len(X))
    if n == 0:
        return np.empty(0, dtype=int)
    rng = np.random.default_rng(seed + 4242)
    fit_idx = (rng.choice(n, size=min(fit_rows, n), replace=False)
               if n > fit_rows else np.arange(n))
    Xfit = np.nan_to_num(np.asarray(X[fit_idx], dtype=np.float64),
                         nan=0.0, posinf=0.0, neginf=0.0)
    center = np.median(Xfit, axis=0)
    q25, q75 = np.quantile(Xfit, [0.25, 0.75], axis=0)
    scale = np.asarray(q75 - q25, dtype=np.float64)
    scale[~(scale > 0)] = 1.0

    def _scale(A):
        Z = (np.asarray(A, dtype=np.float64) - center) / scale
        return np.clip(np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0), -8.0, 8.0)

    Zfit = _scale(Xfit)
    k = int(max(2, min(n_clusters, max(2, len(Zfit) // 20)))) if len(Zfit) >= 40 else 1
    if k < 2:
        return np.zeros(n, dtype=int)
    km = KMeans(n_clusters=k, n_init=4, random_state=int(seed)).fit(Zfit)
    centroids = np.asarray(km.cluster_centers_, dtype=np.float64)
    c_norm = np.sum(centroids * centroids, axis=1)
    groups = np.empty(n, dtype=int)
    for s in range(0, n, 10000):
        Z = _scale(X[s:s + 10000])
        d2 = (np.sum(Z * Z, axis=1, keepdims=True) + c_norm[None, :]
              - 2.0 * (Z @ centroids.T))
        groups[s:s + len(Z)] = np.argmin(d2, axis=1)
    return groups


def choose_combiner(evals, *, epsilon=0.002):
    """Pick the combiner kind from meta-CV scores, preferring robust kinds.

    Within ``epsilon`` of the best score, simpler/more robust combiners
    win (grouped voting, then GA voting, then stacking): negligible
    random-CV gains from a stacker are exactly what tends to evaporate
    under period shift.  ``equal_voting`` maps to its GA counterpart.
    """
    if not evals:
        return "ga_voting"
    best = max(v["cv_score"] for v in evals.values())
    for cand in ("grouped_voting", "ga_voting", "greedy_voting",
                 "stacking_lr", "stacking_lgbm", "equal_voting"):
        if cand in evals and evals[cand]["cv_score"] >= best - float(epsilon):
            return "ga_voting" if cand == "equal_voting" else cand
    chosen = max(evals, key=lambda k: evals[k]["cv_score"])
    return "ga_voting" if chosen == "equal_voting" else chosen


def evaluate_combiners(member_probs_list, y_labels, members, *, seed=42,
                       n_jobs=2, ga_pop=12, ga_gens=15, n_splits=5, groups=None):
    """Meta-CV: refit each candidate combiner per fold on OOF rows.

    If ``groups`` (regime cluster ids, see ``regime_groups``) are supplied,
    folds are grouped so a combiner is scored on unseen regimes;
    otherwise plain stratified folds are used.
    """
    y = np.asarray(y_labels)
    y_code = to_codes(y)
    candidates = ["equal_voting"] + COMBINER_KINDS
    fold_scores = {c: [] for c in candidates}
    splits = None
    fold_scheme = "stratified"  # recorded per candidate below (audit W6)
    if groups is not None:
        groups = np.asarray(groups)
        if len(groups) == len(y) and len(np.unique(groups)) >= n_splits:
            try:
                splits = list(StratifiedGroupKFold(
                    n_splits=n_splits, shuffle=True,
                    random_state=seed + 9999).split(np.zeros(len(y)), y, groups))
                fold_scheme = "grouped"
            except Exception as exc:
                print(f"[combiner-metaCV] grouped folds failed ({exc!r}); "
                      "falling back to stratified folds", flush=True)
                splits = None
                fold_scheme = "stratified_fallback_grouped_failed"
        else:
            fold_scheme = "stratified_fallback_invalid_groups"
            print("[combiner-metaCV] groups unusable for grouped folds; "
                  "falling back to stratified folds", flush=True)
    if splits is None:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + 9999)
        splits = list(skf.split(np.zeros(len(y)), y))
    print(f"[combiner-metaCV] fold scheme: {fold_scheme} "
          f"({len(splits)} folds)", flush=True)
    for f_tr, f_va in splits:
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
    return {c: {"cv_score": float(np.mean(s)),
                  "fold_scores": [float(x) for x in s],
                  "fold_scheme": fold_scheme}
            for c, s in fold_scores.items()}
