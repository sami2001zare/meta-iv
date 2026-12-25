"""Model-disagreement analysis on out-of-fold predictions.

Answers: do members actually disagree?  Is the ensemble better than its
best member, and where (unanimous vs contested rows)?  How much headroom
would a perfect selector (oracle) have?  Reported per training run in
reports/disagreement.json (+ .md table via format_markdown).
"""
from __future__ import annotations

import itertools

import numpy as np

from .scoring_fast import (
    LABELS, combine_probs, confusion_from_codes, fast_score_codes,
    predict_codes_from_probs, score_from_cm, to_codes,
)


def _kappa_from_cm(cm: np.ndarray) -> float:
    n = cm.sum()
    if n == 0:
        return 0.0
    po = np.trace(cm) / n
    rows = cm.sum(axis=1) / n
    cols = cm.sum(axis=0) / n
    pe = float(np.sum(rows * cols))
    if pe >= 1.0:
        return 0.0
    return float((po - pe) / (1 - pe))


def disagreement_report(member_probs: dict, y_labels, weights=None, offsets=None) -> dict:
    y_code = to_codes(y_labels)
    names = list(member_probs.keys())
    preds = {k: np.argmax(np.asarray(v), axis=1) for k, v in member_probs.items()}
    per_member = {}
    for k in names:
        sc = fast_score_codes(y_code, preds[k])
        sc["accuracy"] = float(np.mean(preds[k] == y_code))
        per_member[k] = sc

    pairwise = {}
    disagreements = []
    for a, b in itertools.combinations(names, 2):
        dis = float(np.mean(preds[a] != preds[b]))
        disagreements.append(dis)
        pa = preds[a] * 3 + preds[b]
        cm = np.bincount(pa, minlength=9).reshape(3, 3).astype(np.float64)
        ea = (preds[a] != y_code).astype(np.float64)
        eb = (preds[b] != y_code).astype(np.float64)
        corr = float(np.corrcoef(ea, eb)[0, 1]) if ea.std() > 0 and eb.std() > 0 else 0.0
        pairwise[f"{a} vs {b}"] = {
            "disagreement_rate": dis,
            "cohen_kappa": _kappa_from_cm(cm),
            "error_correlation": corr,
        }

    # Oracle: correct if ANY member is correct.
    best_name = max(names, key=lambda k: per_member[k]["score"])
    any_correct = np.zeros(len(y_code), dtype=bool)
    for k in names:
        any_correct |= preds[k] == y_code
    oracle_pred = np.where(any_correct, y_code, preds[best_name])
    oracle = fast_score_codes(y_code, oracle_pred)

    unanimous = np.ones(len(y_code), dtype=bool)
    for k in names[1:]:
        unanimous &= preds[k] == preds[names[0]]

    def subset_score(mask):
        if mask.sum() == 0:
            return None
        return fast_score_codes(y_code[mask], preds[best_name][mask])

    report = {
        "labels": [int(x) for x in LABELS],
        "n_rows": int(len(y_code)),
        "per_member": per_member,
        "best_member": best_name,
        "best_member_score": per_member[best_name]["score"],
        "pairwise": pairwise,
        "mean_pairwise_disagreement": float(np.mean(disagreements)) if disagreements else 0.0,
        "oracle_any_member_correct": {
            "fraction_rows": float(np.mean(any_correct)),
            **oracle,
        },
        "unanimous_fraction": float(np.mean(unanimous)),
        "best_member_on_unanimous": subset_score(unanimous),
        "best_member_on_disagreed": subset_score(~unanimous),
    }

    if weights is not None:
        probs_list = [np.asarray(member_probs[k]) for k in names]
        ens_probs = combine_probs(probs_list, weights)
        ens_pred = predict_codes_from_probs(ens_probs, offsets)
        ens = fast_score_codes(y_code, ens_pred)
        report["ensemble"] = {
            "weights": {k: float(w) for k, w in zip(names, weights)},
            "offsets": [float(x) for x in (offsets if offsets is not None else np.zeros(3))],
            **ens,
            "gain_vs_best_member": float(ens["score"] - per_member[best_name]["score"]),
            "on_unanimous": fast_score_codes(y_code[unanimous], ens_pred[unanimous])
            if unanimous.any() else None,
            "on_disagreed": fast_score_codes(y_code[~unanimous], ens_pred[~unanimous])
            if (~unanimous).any() else None,
        }
    return report


def format_markdown(report: dict) -> str:
    lines = ["# Model disagreement (out-of-fold)", ""]
    lines.append(f"- Rows scored (OOF): {report['n_rows']}")
    lines.append(f"- Unanimous-member fraction: {report['unanimous_fraction']:.3f}")
    lines.append(f"- Mean pairwise disagreement: {report['mean_pairwise_disagreement']:.3f}")
    lines.append(f"- Oracle (any member correct) fraction: "
                 f"{report['oracle_any_member_correct']['fraction_rows']:.3f}, "
                 f"score {report['oracle_any_member_correct']['score']:.4f}")
    if "ensemble" in report:
        e = report["ensemble"]
        lines.append(f"- Ensemble OOF score: {e['score']:.4f} "
                     f"(AUC {e['auc']:.4f}, Macro-F1 {e['macro_f1']:.4f})")
        lines.append(f"- Best single member: {report['best_member']} "
                     f"({report['best_member_score']:.4f}); "
                     f"ensemble gain {e['gain_vs_best_member']:+.4f}")
    lines += ["", "## Per-member OOF", "",
              "| member | score | AUC | Macro-F1 | MCC | accuracy |",
              "|---|---|---|---|---|---|"]
    for k, sc in report["per_member"].items():
        lines.append(f"| {k} | {sc['score']:.4f} | {sc['auc']:.4f} | "
                     f"{sc['macro_f1']:.4f} | {sc['mcc']:.4f} | {sc['accuracy']:.4f} |")
    lines += ["", "## Pairwise", "",
              "| pair | disagreement | Cohen kappa | error corr |",
              "|---|---|---|---|"]
    for k, v in report["pairwise"].items():
        lines.append(f"| {k} | {v['disagreement_rate']:.3f} | "
                     f"{v['cohen_kappa']:.3f} | {v['error_correlation']:.3f} |")
    return "\n".join(lines) + "\n"
