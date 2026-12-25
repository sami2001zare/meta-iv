"""Fast equivalent of ea_sdk.metrics.evaluate for hard predictions.

The official score is 0.5*OvR-AUC + 0.5*Macro-F1 computed from the *hard*
labels -1/0/1.  For a single-threshold binary classifier,
AUC = (TPR + TNR) / 2, and both AUC and Macro-F1 are exact functions of the
3x3 confusion matrix.  So during GA search we can score a candidate in
O(n) with one bincount instead of calling sklearn's roc_auc_score.
``tests/test_smoke.py`` verifies exact agreement with ea_sdk.metrics.
"""
from __future__ import annotations

import numpy as np

LABELS = np.array([-1, 0, 1])


def to_codes(y_labels) -> np.ndarray:
    return np.searchsorted(LABELS, np.asarray(y_labels)).astype(np.int64)


def codes_to_labels(codes) -> np.ndarray:
    return LABELS[np.asarray(codes).astype(np.int64)]


def confusion_from_codes(y_code: np.ndarray, p_code: np.ndarray) -> np.ndarray:
    flat = np.bincount(y_code * 3 + p_code, minlength=9)
    return flat.reshape(3, 3).astype(np.float64)


def score_from_cm(cm: np.ndarray) -> dict:
    cm = np.asarray(cm, dtype=np.float64)
    total = cm.sum()
    if total == 0:
        return {"score": 0.0, "auc": 0.0, "macro_f1": 0.0, "mcc": 0.0}
    aucs, f1s = [], []
    for k in range(3):
        tp = cm[k, k]
        fn = cm[k, :].sum() - tp
        fp = cm[:, k].sum() - tp
        tn = total - tp - fn - fp
        if cm[k, :].sum() == 0:  # class absent from truth -> 0.5 (SDK rule)
            aucs.append(0.5)
        elif (fp + tn) == 0 or (tp + fn) == 0:
            aucs.append(0.5)
        else:
            aucs.append(0.5 * (tp / (tp + fn) + tn / (tn + fp)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0)
    auc = float(np.mean(aucs))
    macro_f1 = float(np.mean(f1s))
    # Multiclass MCC from the confusion matrix.
    c = float(np.trace(cm))
    s = total
    tk = cm.sum(axis=1)  # true counts
    pk = cm.sum(axis=0)  # predicted counts
    denom = np.sqrt((s * s - float(np.sum(pk ** 2))) * (s * s - float(np.sum(tk ** 2))))
    mcc = float((c * s - float(np.sum(pk * tk))) / denom) if denom > 0 else 0.0
    return {
        "score": 0.5 * auc + 0.5 * macro_f1,
        "auc": auc,
        "macro_f1": macro_f1,
        "mcc": mcc,
    }


def fast_score_codes(y_code: np.ndarray, pred_code: np.ndarray) -> dict:
    return score_from_cm(confusion_from_codes(y_code, pred_code))


def fast_score(y_true_labels, y_pred_labels) -> dict:
    return fast_score_codes(to_codes(y_true_labels), to_codes(y_pred_labels))


def combine_probs(member_probs, weights) -> np.ndarray:
    """Weighted average of aligned (n, 3) probability matrices."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    out = np.zeros_like(np.asarray(member_probs[0], dtype=np.float64))
    for wi, pi in zip(w, member_probs):
        out += wi * np.asarray(pi, dtype=np.float64)
    return out


def predict_codes_from_probs(probs: np.ndarray, offsets=None) -> np.ndarray:
    probs = np.asarray(probs, dtype=np.float64)
    if offsets is None:
        return np.argmax(probs, axis=1)
    adj = np.log(np.clip(probs, 1e-12, None)) + np.asarray(offsets, dtype=np.float64)
    return np.argmax(adj, axis=1)


def ensemble_score_codes(y_code, member_probs, weights, offsets=None) -> dict:
    probs = combine_probs(member_probs, weights)
    pred = predict_codes_from_probs(probs, offsets)
    return fast_score_codes(y_code, pred)
