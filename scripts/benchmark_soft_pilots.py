"""Synthetic gates for the soft-computing track (ELM + Fuzzy C-Means).

Separate-track pilots, synthetic data only — no real-data claim is made or
implied. Protocols mirror scripts/benchmark_grouped_validation.py on the
spurious-reversal shift suite (regimes 0-1 = train pool, regime 2 =
unseen transfer): random stratified OOF, pseudo-regime grouped OOF, and
true transfer. Regime definitions (KMeans groups and FCM memberships) are
unsupervised and fitted on pool X only (labels unused), consistent with
the existing regime_groups convention — disclosed transductive definition.

Pre-set gates (from docs/ELM_FCM_PROPOSALS.md):
  ELM:  transfer >= dlp_transfer - 0.005            (else ELM line stops)
  FCM soft-balance: no-harm vs hard balance (>= -0.002 on transfer AND
  grouped, both learners); "strong" if > +0.002 somewhere without harm.

Usage:
  python scripts/benchmark_soft_pilots.py [--seed 7] [--out reports/soft_pilots.json]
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
from src.elm import NumpyELMClassifier  # noqa: E402
from src.fuzzy import (assign_memberships, fuzzy_regime_memberships,  # noqa: E402
                       soft_balance_weights)
from src.models import SeedAveragedClassifier, make_member, predict_proba_aligned  # noqa: E402
from src.scoring_fast import fast_score  # noqa: E402
from src.shift import regime_balance_weights  # noqa: E402
from src.validation import grouped_kfold_splits  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

LABELS = np.array([-1, 0, 1])


def _fit_predict(make, Xtr, ytr, Xte, wtr=None):
    est = make()
    if wtr is None:
        est.fit(Xtr, ytr)
    else:
        est.fit(Xtr, ytr, sample_weight=wtr)
    return predict_proba_aligned(est, Xte)


def oof_score(make, X, y, splits, weights=None):
    probs = np.zeros((len(y), 3))
    for tr, va in splits:
        w = None if weights is None else np.asarray(weights)[tr]
        probs[va] = _fit_predict(make, X[tr], y[tr], X[va], w)
    return fast_score(y, LABELS[np.argmax(probs, axis=1)])["score"]


def transfer_score(make, X, y, Xt, yt, w=None):
    p = _fit_predict(make, X, y, Xt, w)
    return fast_score(yt, LABELS[np.argmax(p, axis=1)])["score"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=ROOT / "reports/soft_pilots.json")
    args = ap.parse_args()
    seed = args.seed

    spec = importlib.util.spec_from_file_location(
        "bench_shift", ROOT / "scripts/benchmark_distribution_shift.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    X_all, y_all, regime = mod.make_data(seed=seed)
    pool = np.where(regime < 2)[0]
    trans = np.where(regime == 2)[0]
    X, y = X_all[pool], y_all[pool]
    Xt, yt = X_all[trans], y_all[trans]

    pseudo = regime_groups(X, seed=seed, n_clusters=8)
    U, finfo = fuzzy_regime_memberships(X, seed=seed, n_clusters=8, m=2.0)
    Ut = assign_memberships(Xt, finfo)
    w_hard = regime_balance_weights(pseudo)
    w_soft = soft_balance_weights(U)
    print(f"[fcm] k={finfo['n_clusters']} J={finfo['J_m']:.1f} "
          f"iter={finfo['n_iter']} converged={finfo['converged']} "
          f"PC={finfo['partition_coefficient']:.3f}", flush=True)
    for lab in ("-1", "0", "1"):
        ph = [float(np.mean(y[pseudo == g] == int(lab))) for g in np.unique(pseudo)]
        hard_lab = np.argmax(U, axis=1)
        pf = [float(np.mean(y[hard_lab == g] == int(lab))) for g in np.unique(hard_lab)]
        print(f"[regimes] P(y={lab}) spread kmeans={max(ph)-min(ph):.3f} "
              f"fcm-hard={max(pf)-min(pf):.3f}", flush=True)

    skf = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(X, y))
    gkf = grouped_kfold_splits(3, y, pseudo, seed=seed)

    def make_elm():
        return SeedAveragedClassifier(
            lambda s, **_kw: NumpyELMClassifier(n_hidden=1024, seed=s),
            seeds=[seed, seed + 101, seed + 202])

    def mk(name):
        return lambda: make_member(name, seed=seed, n_jobs=2, level="fast")

    results = {"elm_gate": {}, "fcm_weights": {}, "fcm_features": {}}
    print("\n== ELM gate (transfer bar: elm >= dlp - 0.005) ==", flush=True)
    for name, make in [("elm", make_elm), ("dlp", mk("dlp")), ("logreg", mk("logreg")),
                       ("lgbm_a", mk("lgbm_a")), ("centroid_knn", mk("centroid_knn"))]:
        t0 = time.time()
        r = {"transfer": transfer_score(make, X, y, Xt, yt),
             "oof_random": oof_score(make, X, y, skf),
             "oof_grouped": oof_score(make, X, y, gkf)}
        results["elm_gate"][name] = r
        print(f"{name:14s} transfer={r['transfer']:.4f} random={r['oof_random']:.4f} "
              f"grouped={r['oof_grouped']:.4f} ({time.time()-t0:.0f}s)", flush=True)
    elm_t = results["elm_gate"]["elm"]["transfer"]
    dlp_t = results["elm_gate"]["dlp"]["transfer"]
    gate_pass = elm_t >= dlp_t - 0.005
    print(f"ELM_GATE {'PASS' if gate_pass else 'FAIL'}: elm_transfer={elm_t:.4f} "
          f"dlp_transfer={dlp_t:.4f} diff={elm_t - dlp_t:+.4f} (bar -0.005)", flush=True)
    results["elm_gate"]["_verdict"] = ("PASS" if gate_pass else "FAIL")

    print("\n== FCM soft-balance vs hard-balance vs ERM (transfer + grouped) ==", flush=True)
    for lname, make in [("lgbm_a", mk("lgbm_a")), ("dlp", mk("dlp"))]:
        for wname, w in [("erm", None), ("hard", w_hard), ("soft", w_soft)]:
            t0 = time.time()
            r = {"transfer": transfer_score(make, X, y, Xt, yt, w),
                 "oof_grouped": oof_score(make, X, y, gkf, w)}
            results["fcm_weights"][f"{lname}:{wname}"] = r
            print(f"{lname}:{wname:5s} transfer={r['transfer']:.4f} "
                  f"grouped={r['oof_grouped']:.4f} ({time.time()-t0:.0f}s)", flush=True)
    no_harm, strong = True, False
    for lname in ("lgbm_a", "dlp"):
        for proto in ("transfer", "oof_grouped"):
            d = (results["fcm_weights"][f"{lname}:soft"][proto]
                 - results["fcm_weights"][f"{lname}:hard"][proto])
            no_harm &= d >= -0.002
            strong |= d > 0.002
    verdict = "STRONG_PASS" if (no_harm and strong) else ("NO_HARM_PASS" if no_harm else "FAIL")
    print(f"SOFT_BALANCE {verdict} (no_harm={no_harm}, strong={strong})", flush=True)
    results["fcm_weights"]["_verdict"] = verdict

    print("\n== Membership features (logreg +/- U) ==", flush=True)
    Xh, Xth = np.hstack([X, U]), np.hstack([Xt, Ut])
    r0 = {"transfer": transfer_score(mk("logreg"), X, y, Xt, yt),
          "oof_grouped": oof_score(mk("logreg"), X, y, gkf)}
    r1 = {"transfer": transfer_score(mk("logreg"), Xh, y, Xth, yt),
          "oof_grouped": oof_score(mk("logreg"), Xh, y, gkf)}
    results["fcm_features"] = {"logreg": r0, "logreg+U": r1}
    print(f"logreg    transfer={r0['transfer']:.4f} grouped={r0['oof_grouped']:.4f}", flush=True)
    print(f"logreg+U  transfer={r1['transfer']:.4f} grouped={r1['oof_grouped']:.4f}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(
        {"seed": seed, "dataset": "synthetic spurious-reversal (make_data)",
         "fcm_info": {k: (float(v) if isinstance(v, (int, float, np.floating)) else str(v))
                      for k, v in finfo.items() if k not in ("centers", "center", "scale")},
         "results": results}, indent=2))
    print(f"\nWrote {args.out}")
    print("Synthetic only — real-data verdicts require B1 + grouped A/B on the real file.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
