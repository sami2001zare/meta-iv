"""Is grouped OOF a better predictor of transfer than random OOF?

On the synthetic spurious-reversal shift data (regimes 0-1 train,
regime 2 unseen transfer), compute for each member:
  * random stratified OOF score (current pipeline protocol),
  * pseudo-regime grouped OOF score (regime_groups clusters,
    StratifiedGroupKFold -- the proposed --oof-grouped protocol),
  * true-regime leave-one-regime-out score (oracle groups),
  * transfer score (fit on all train regimes, test on regime 2).
Then correlate each OOF protocol's per-model ranking with the
transfer ranking (Spearman) and measure optimism gap
(mean OOF - transfer).  Grouped protocols win if their ranking
correlates better with transfer and/or their gap is smaller.

Synthetic evidence only -- the real-data verdict needs
--oof-grouped runs on the actual file (different processes, same
code paths).  Usage:
  python scripts/benchmark_grouped_validation.py [--seed 7]
      [--models logreg,lda,extratrees,lgbm_a,fm,ebm]
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.combiner import regime_groups  # noqa: E402
from src.models import make_member, predict_proba_aligned  # noqa: E402
from src.scoring_fast import fast_score  # noqa: E402
from src.validation import grouped_kfold_splits  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

LABELS = np.array([-1, 0, 1])


def oof_score(make, X, y, splits):
    probs = np.zeros((len(y), 3))
    for tr, va in splits:
        est = make()
        est.fit(X[tr], y[tr])
        probs[va] = predict_proba_aligned(est, X[va])
    pred = LABELS[np.argmax(probs, axis=1)]
    return fast_score(y, pred)["score"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--models", type=str, default="logreg,lda,extratrees,lgbm_a,fm,ebm")
    args = ap.parse_args()

    spec = importlib.util.spec_from_file_location(
        "bench_shift", ROOT / "scripts/benchmark_distribution_shift.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    X_all, y_all, regime = mod.make_data(seed=args.seed)
    pool = np.where(regime < 2)[0]
    trans = np.where(regime == 2)[0]
    X, y = X_all[pool], y_all[pool]
    true_groups = regime[pool]
    pseudo_groups = regime_groups(X, seed=args.seed, n_clusters=8)

    skf = list(StratifiedKFold(n_splits=3, shuffle=True,
                               random_state=args.seed).split(X, y))
    pseudo_splits = grouped_kfold_splits(4, y, pseudo_groups, seed=args.seed)
    loro_splits = [(np.where(true_groups != g)[0], np.where(true_groups == g)[0])
                   for g in (0, 1)]

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    rows = {}
    for name in models:
        def make(name=name):
            return make_member(name, seed=args.seed, n_jobs=2, level="fast")

        t0 = time.time()
        est = make(); est.fit(X, y)
        p_tr = predict_proba_aligned(est, X_all[trans])
        transfer = fast_score(y_all[trans], LABELS[np.argmax(p_tr, axis=1)])["score"]
        r = {
            "transfer": transfer,
            "oof_random": oof_score(make, X, y, skf),
            "oof_pseudo_grouped": oof_score(make, X, y, pseudo_splits),
            "oof_true_loro": oof_score(make, X, y, loro_splits),
        }
        rows[name] = r
        print(f"{name:14s} transfer={transfer:.4f} random={r['oof_random']:.4f} "
              f"pseudoGrp={r['oof_pseudo_grouped']:.4f} trueLORO={r['oof_true_loro']:.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)

    from scipy.stats import spearmanr
    transfer = np.array([rows[m]["transfer"] for m in models])
    print("\nprotocol          spearman_vs_transfer   mean_optimism_gap")
    for proto in ("oof_random", "oof_pseudo_grouped", "oof_true_loro"):
        vals = np.array([rows[m][proto] for m in models])
        rho = float(spearmanr(vals, transfer).statistic) if len(models) > 2 else float("nan")
        print(f"{proto:20s} {rho:+.3f}                  {float(np.mean(vals - transfer)):+.4f}")
    print("\nNote: synthetic spurious-reversal data; real-data verdict "
          "requires --oof-grouped runs on the actual file.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
