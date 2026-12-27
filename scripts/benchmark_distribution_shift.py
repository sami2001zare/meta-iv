"""Equal-budget benchmark: distribution-shift methods from the
awesome-distribution-shift list, adapted to this project.

Setup mirrors our contract (NOT the vision benchmarks in that repo):
dense numeric table, 3 classes, training regimes 0-1 with a spurious
feature block that is strongly label-correlated in training and
*reverses* in the unseen regime 2 (subpopulation/domain shift in the
WILDS sense); all methods are row-wise, target-free (no test-domain
data, no true group labels except the diagnostic arms), and package
compatible (plain sklearn/LightGBM estimators).

Arms (all fast-level lgbm_a unless noted):
  A  ERM baseline (well-tuned GBDT -- the DomainBed/TableShift lesson)
  B  Pseudo-regime balance: inverse-frequency^1 weights (capped) over
     unsupervised KMeans regimes (src.combiner.regime_groups) --
     subpopulation-shift upsampling (JTT-paper baseline / WILDS)
  C  Oracle-regime balance: same but with the TRUE regimes (ceiling
     diagnostic for pseudo-groups; not available on real data)
  D  JTT (Just Train Twice): underfit identifier model, upweight its
     training errors x8, retrain -- no group labels needed
  E  Worst-group upweighting: ERM per-pseudo-group losses -> softmax
     group weights (one-step Group DRO / CVaR-flavoured reweighting)
  F  Regularized ERM: shallow leaves + strong lambda/min-child
     (flat-minimum/smoother analogue for trees; cf. SWAD/DWA spirit)
  G  Seed-averaged ERM (3 seeds): variance/flatness reduction, the
     tabular analogue of SWAD/DWA weight averaging
  H  Core-only ERM (diagnostic ceiling: invariant features only)

Scored on held-out same-regime rows, on a subpopulation-shift test
(regime-1 rows only: the minority training regime becomes the whole
test set -- the WILDS setting reweighting methods target), and on the
unseen regime 2.

Usage:  python scripts/benchmark_distribution_shift.py [--seed 7]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.combiner import regime_groups  # noqa: E402
from src.models import LABELS, make_member, predict_proba_aligned  # noqa: E402
from src.scoring_fast import fast_score_codes, to_codes  # noqa: E402

D = 90
CORE = np.arange(0, 20)
SPUR = np.arange(20, 35)
REG0 = np.arange(35, 45)
REG1 = np.arange(45, 55)
REST = np.arange(55, 90)
SPUR_SIGN = {0: 1.0, 1: 0.7, 2: -0.35}  # weakens/reverses in the unseen regime


def make_data(seed=7, n=16000):
    rng = np.random.default_rng(seed)
    regime = rng.choice(3, size=n, p=[0.45, 0.35, 0.20])
    X = rng.normal(size=(n, D)).astype(np.float64)
    Wc = rng.normal(size=(len(CORE), 3)) * 0.55
    bias = {0: np.array([0.0, 0.25, 0.0]), 1: np.array([0.15, 0.0, 0.1]),
            2: np.array([0.3, 0.0, -0.1])}
    codes = np.zeros(n, dtype=int)
    for r in range(3):
        idx = np.where(regime == r)[0]
        logits = X[np.ix_(idx, CORE)] @ Wc + bias[r] + rng.normal(size=(len(idx), 3)) * 1.05
        codes[idx] = np.argmax(logits, axis=1)
    onehot = np.full((n, 3), -0.5)
    onehot[np.arange(n), codes] = 1.0
    for j in SPUR:
        sig = 0.75 * onehot[:, j % 3]
        for r in range(3):
            idx = np.where(regime == r)[0]
            X[idx, j] = SPUR_SIGN[r] * sig[idx] + 1.25 * rng.normal(size=len(idx))
    for blk, rr in ((REG0, 0), (REG1, 1)):
        for j in blk:
            active = regime == rr
            X[active, j] = 0.55 * onehot[active, j % 3] + 1.1 * X[active, j]
    for k, j in enumerate(REST):
        if k % 3 == 0:
            X[:, j] = X[:, CORE[k % len(CORE)]] + 0.35 * rng.normal(size=n)
    y = np.array(LABELS)[codes]
    return X.astype(np.float32), y, regime


def score_est(est, X, y, cols=None):
    Xx = X if cols is None else X[:, cols]
    p = predict_proba_aligned(est, Xx)
    return fast_score_codes(to_codes(y), np.argmax(p, axis=1))["score"]


def fit_lgbm(X, y, w=None, seed=42, **over):
    est = make_member("lgbm_a", seed=seed, n_jobs=2, level="fast")
    for k, v in over.items():
        est.set_params(**{k: v})
    if w is None:
        est.fit(X, y)
    else:
        est.fit(X, y, sample_weight=w)
    return est


def group_balance_weights(groups, power=1.0, cap=4.0):
    groups = np.asarray(groups)
    _, counts = np.unique(groups, return_counts=True)
    freq = counts / counts.sum()
    gw = (1.0 / freq) ** power
    gw = gw / gw.mean()
    gw = np.clip(gw, 1.0 / cap, cap)
    wmap = {g: gw[i] for i, g in enumerate(np.unique(groups))}
    w = np.array([wmap[g] for g in groups], dtype=np.float64)
    return w / w.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    t0 = time.time()
    X, y, regime = make_data(seed=args.seed)
    rng = np.random.default_rng(0)
    train_pool = np.where(regime < 2)[0]
    rng.shuffle(train_pool)
    tr, same = train_pool[:6000], train_pool[6000:8000]
    trans = np.where(regime == 2)[0][:2500]
    subpop_idx = np.where(regime == 1)[0]
    subpop_idx = np.setdiff1d(subpop_idx, tr)[:2000]
    Xtr, ytr = X[tr], y[tr]
    Xs, ys, Xt, yt = X[same], y[same], X[trans], y[trans]
    Xsub, ysub = X[subpop_idx], y[subpop_idx]
    print(f"train={len(tr)} same={len(same)} transfer={len(trans)} "
          f"true train regimes={np.bincount(regime[tr])}", flush=True)

    results = {}

    def run(name, est, cols=None):
        s_same = score_est(est, Xs, ys, cols)
        s_sub = score_est(est, Xsub, ysub, cols)
        s_trans = score_est(est, Xt, yt, cols)
        results[name] = {"same_regime": round(float(s_same), 4),
                         "subpop_regime1": round(float(s_sub), 4),
                         "transfer_regime2": round(float(s_trans), 4)}
        print(f"{name:28s} same={s_same:.4f} subpop_r1={s_sub:.4f} "
              f"transfer={s_trans:.4f}", flush=True)
        return est

    # A: ERM baseline
    est_a = run("A_erm", fit_lgbm(Xtr, ytr, seed=args.seed))

    # B: pseudo-regime balance (what we could actually run)
    groups = regime_groups(Xtr, seed=args.seed, n_clusters=8)
    w_b = group_balance_weights(groups)
    run("B_pseudo_balance", fit_lgbm(Xtr, ytr, w_b, seed=args.seed))

    # C: oracle true-regime balance (diagnostic ceiling)
    w_c = group_balance_weights(regime[tr])
    run("C_oracle_balance", fit_lgbm(Xtr, ytr, w_c, seed=args.seed))

    # D: JTT -- underfit identifier, upweight its training errors
    from sklearn.ensemble import HistGradientBoostingClassifier
    ident = HistGradientBoostingClassifier(max_iter=20, learning_rate=0.06,
                                           max_depth=2, max_leaf_nodes=7,
                                           min_samples_leaf=40, random_state=0)
    ident.fit(Xtr, ytr)
    pred_tr = ident.predict(Xtr)
    w_d = np.where(pred_tr != ytr, 8.0, 1.0)
    print(f"  JTT identifier train-error rate: {np.mean(pred_tr != ytr):.3f}")
    run("D_jtt_x8", fit_lgbm(Xtr, ytr, w_d, seed=args.seed))

    # E: one-step worst-group reweighting from ERM losses (GroupDRO-lite)
    p_tr = predict_proba_aligned(est_a, Xtr)
    codes_tr = to_codes(ytr)
    losses = -np.log(np.clip(p_tr[np.arange(len(ytr)), codes_tr], 1e-9, None))
    ug = np.unique(groups)
    gl = np.array([losses[groups == g].mean() for g in ug])
    gw = np.exp(2.0 * (gl - gl.mean()))
    gw = np.clip(gw / gw.mean(), 0.5, 4.0)
    wmap = {g: gw[i] for i, g in enumerate(ug)}
    w_e = np.array([wmap[g] for g in groups])
    w_e = w_e / w_e.mean()
    run("E_worst_group", fit_lgbm(Xtr, ytr, w_e, seed=args.seed))

    # F: regularized / smoother ERM
    from lightgbm import LGBMClassifier
    est_f = LGBMClassifier(n_estimators=260, learning_rate=0.06, num_leaves=15,
                           min_child_samples=80, reg_lambda=10.0,
                           subsample=0.85, subsample_freq=1, colsample_bytree=0.8,
                           class_weight="balanced", random_state=args.seed, n_jobs=2)
    est_f.fit(Xtr, ytr)
    run("F_regularized", est_f)

    # G: seed-averaged ERM (3 seeds, proba averaged)
    class _Avg:
        def __init__(self, ests):
            self.ests = ests
            self.classes_ = ests[0].classes_

        def predict_proba(self, Xx):
            return np.mean([predict_proba_aligned(e, Xx) for e in self.ests], axis=0)

    est_g = _Avg([fit_lgbm(Xtr, ytr, seed=args.seed + 1111 * i) for i in range(3)])
    run("G_seed_avg3", est_g)

    # H: core-only ERM (invariant-feature diagnostic ceiling)
    est_h = fit_lgbm(Xtr[:, CORE], ytr, seed=args.seed)
    run("H_core_only", est_h, cols=CORE)

    print(f"\nTotal elapsed {time.time() - t0:.0f}s")
    for k, v in results.items():
        print(k, v)


if __name__ == "__main__":
    main()
