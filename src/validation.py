"""Grouped / unseen-regime evaluation utilities.

Random stratified CV answers "how well does this do on the same
shuffled mixture?"  The hidden test is a separate period, so model
selection also needs "how well does this do on regimes it has not
seen?"  These helpers score *fixed* predictions (e.g. OOF
probabilities) per regime group and summarize worst-group behaviour.
They never refit anything -- they are evaluation only, so they can be
applied to stored OOF probabilities from any pipeline stage.
"""
from __future__ import annotations

import numpy as np

from .scoring_fast import fast_score, predict_codes_from_probs, to_codes


def per_group_scores(y_true, y_pred, groups):
    """Official-metric breakdown per group id (sorted keys)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    groups = np.asarray(groups)
    out = {}
    for g in sorted(np.unique(groups).tolist()):
        m = groups == g
        if m.sum() == 0:
            continue
        s = fast_score(y_true[m], y_pred[m])
        s["n"] = int(m.sum())
        out[int(g)] = s
    return out


def worst_group_summary(y_true, y_pred, groups):
    """Mean/worst per-group score -- the unseen-regime headline numbers."""
    per = per_group_scores(y_true, y_pred, groups)
    if not per:
        return {"mean_group_score": 0.0, "worst_group_score": 0.0,
                "worst_group": None, "n_groups": 0}
    scores = {g: v["score"] for g, v in per.items()}
    worst = min(scores, key=scores.get)
    return {
        "mean_group_score": float(np.mean(list(scores.values()))),
        "worst_group_score": float(scores[worst]),
        "worst_group": int(worst),
        "worst_group_mcc": float(per[worst]["mcc"]),
        "n_groups": len(per),
        "per_group": per,
    }


def grouped_holdout_scores(member_probs_list, weights, y_true, groups,
                           offsets=None):
    """Combine member probabilities, then score per group.

    Equivalent to taking stored OOF probabilities and asking how the
    combined predictor does inside each regime -- useful for comparing
    weighting/offset choices by worst-regime instead of pooled score.
    """
    from .scoring_fast import combine_probs

    probs = combine_probs(list(member_probs_list), np.asarray(weights, dtype=float))
    pred_codes = predict_codes_from_probs(probs, offsets)
    from .scoring_fast import codes_to_labels

    y_pred = codes_to_labels(pred_codes)
    return worst_group_summary(np.asarray(y_true), y_pred, groups)
