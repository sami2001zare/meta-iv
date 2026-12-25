import numpy as np
import pandas as pd
from sklearn.metrics import (f1_score, balanced_accuracy_score,
                             matthews_corrcoef, confusion_matrix,
                             roc_auc_score, classification_report)
from sklearn.preprocessing import label_binarize

LABELS = [-1, 0, 1]
# Primary ranking score: equal-weight blend of AUC and Macro-F1.
SCORE_WEIGHTS = {"auc": 0.5, "macro_f1": 0.5}


def evaluate(y_true, y_pred):
    truth, pred = np.asarray(y_true), np.asarray(y_pred)
    if truth.ndim != 1 or pred.ndim != 1 or len(truth) != len(pred):
        raise ValueError("Expected equal-length one-dimensional arrays")
    mask = ~pd.isna(truth)
    truth, pred = truth[mask], pred[mask]
    if not len(truth):
        raise ValueError("No labeled rows available for scoring")
    if not np.isin(truth, LABELS).all() or not np.isin(pred, LABELS).all():
        raise ValueError("Labels must be -1, 0, or 1")
    report = classification_report(truth, pred, labels=LABELS,
                                   output_dict=True, zero_division=0)
    # Hard labels -> one-hot columns: one-vs-rest ROC AUC, macro-averaged over
    # the three classes. A class absent from y_true contributes 0.5 (chance).
    yt = label_binarize(truth, classes=LABELS)
    yp = label_binarize(pred, classes=LABELS)
    per_class_auc = {
        str(lab): (float(roc_auc_score(yt[:, k], yp[:, k]))
                   if yt[:, k].min() != yt[:, k].max() else 0.5)
        for k, lab in enumerate(LABELS)
    }
    auc = float(np.mean(list(per_class_auc.values())))
    macro_f1 = float(f1_score(truth, pred, labels=LABELS,
                              average="macro", zero_division=0))
    score = float(SCORE_WEIGHTS["auc"] * auc + SCORE_WEIGHTS["macro_f1"] * macro_f1)
    return {
        "labels": LABELS,
        "n_scored": int(len(truth)),
        "auc": auc,
        "per_class_auc": per_class_auc,
        "macro_f1": macro_f1,
        "score": score,
        "score_weights": dict(SCORE_WEIGHTS),
        "balanced_accuracy": float(balanced_accuracy_score(truth, pred)),
        "mcc": float(matthews_corrcoef(truth, pred)),
        "confusion_matrix": confusion_matrix(truth, pred, labels=LABELS).tolist(),
        "per_class": {str(k): report[str(k)] for k in LABELS},
    }
