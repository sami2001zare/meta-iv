"""Equal-budget benchmark: GA v2 vs paper-inspired variants.

Variants (all share the same cached fitness evaluator and roughly the
same number of proxy-model fits):
  A  GA v2 as-is (src.ga.optimize_feature_mask)
  B  GA v2 + memetic polish (greedy single-flip hill climbing)
  C  Filter pre-screen (mutual-information top-60%) + GA v2
  D  Regime-stability selection (3 GA runs on different regime mixes,
     features kept if selected in >= 2 of 3 runs; budget split 3 ways)

Data: synthetic candidates with planted core / regime-specific /
redundant / noise features.  Fitness uses fast-LGBM proxy score on a
GA train/val split drawn from regimes 0-1 (mirroring pipeline step 3);
arms are finally scored by a full model on held-out same-regime rows
and on regime 2, whose relevant set differs (core + regime-1 features).

Usage:  python scripts/benchmark_feature_selection.py [--seed 7]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ga import optimize_feature_mask  # noqa: E402
from src.models import LABELS, make_member, predict_proba_aligned  # noqa: E402
from src.scoring_fast import fast_score_codes, to_codes  # noqa: E402

D = 200
CORE = np.arange(0, 30)
R0 = np.arange(30, 55)
R1 = np.arange(55, 80)
REDUNDANT = np.arange(80, 120)
NOISE = np.arange(120, 200)
TRANSFER_RELEVANT = np.union1d(CORE, R1)


def make_data(seed=7, n=14000):
    rng = np.random.default_rng(seed)
    regime = rng.choice(3, size=n, p=[0.55, 0.30, 0.15])
    X = rng.normal(size=(n, D))
    for k, j in enumerate(REDUNDANT):
        X[:, j] = X[:, CORE[k % len(CORE)]] + 0.35 * rng.normal(size=n)
    rel = {0: np.union1d(CORE, R0), 1: TRANSFER_RELEVANT, 2: TRANSFER_RELEVANT}
    W = {r: rng.normal(size=(len(rel[r]), 3)) * 0.55 for r in rel}
    bias = {0: np.array([0.0, 0.25, 0.0]), 1: np.array([0.15, 0.0, 0.1]),
            2: np.array([0.3, 0.0, -0.1])}
    codes = np.zeros(n, dtype=int)
    for r in range(3):
        idx = np.where(regime == r)[0]
        logits = X[np.ix_(idx, rel[r])] @ W[r] + bias[r] + rng.normal(size=(len(idx), 3)) * 0.7
        codes[idx] = np.argmax(logits, axis=1)
    y = np.array(LABELS)[codes]
    return X.astype(np.float32), y, regime


class Evaluator:
    """Cached proxy fitness: fast-LGBM official score - parsimony*size."""

    def __init__(self, Xtr, ytr, Xva, yva, seed=42):
        self.Xtr, self.ytr, self.Xva, self.yva = Xtr, ytr, Xva, yva
        self.seed = seed
        self.cache = {}
        self.n_fits = 0

    def __call__(self, mask):
        mask = np.asarray(mask, dtype=bool)
        key = np.packbits(mask).tobytes()
        if key not in self.cache:
            est = make_member("lgbm_a", seed=self.seed, n_jobs=2, level="fast")
            est.fit(self.Xtr[:, mask], self.ytr)
            proba = predict_proba_aligned(est, self.Xva[:, mask])
            pred = np.argmax(proba, axis=1)
            s = fast_score_codes(to_codes(self.yva), pred)["score"]
            self.cache[key] = float(s - 2e-5 * int(mask.sum()))
            self.n_fits += 1
        return self.cache[key]


def polish(mask, fitness, max_fits, seed=0):
    """Greedy single-flip hill climbing under a fit budget (memetic step)."""
    rng = np.random.default_rng(seed)
    base = fitness.n_fits
    best = fitness(mask)
    improved = True
    while improved and fitness.n_fits - base < max_fits:
        improved = False
        for j in rng.permutation(len(mask)):
            if fitness.n_fits - base >= max_fits:
                break
            cand = mask.copy()
            cand[j] = ~cand[j]
            if cand.sum() < 5:
                continue
            s = fitness(cand)
            if s > best + 1e-9:
                mask, best, improved = cand, s, True
    return mask, best


def final_scores(mask, Xtr, ytr, X_same, y_same, X_trans, y_trans, seed=42):
    est = make_member("lgbm_a", seed=seed, n_jobs=2, level="fast")
    est.fit(Xtr[:, mask], ytr)

    def _score(X, y):
        p = predict_proba_aligned(est, X[:, mask])
        return fast_score_codes(to_codes(y), np.argmax(p, axis=1))["score"]

    return _score(X_same, y_same), _score(X_trans, y_trans)


def mask_stats(mask):
    sel = set(np.where(mask)[0].tolist())
    rel = set(TRANSFER_RELEVANT.tolist())
    inter = len(sel & rel)
    return {"size": int(len(sel)),
            "transfer_precision": round(inter / max(1, len(sel)), 3),
            "transfer_recall": round(inter / len(rel), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    t0 = time.time()
    X, y, regime = make_data(seed=args.seed)
    rng = np.random.default_rng(0)

    pool = np.where(regime < 2)[0]
    rng.shuffle(pool)
    ga_tr, ga_va = pool[:1500], pool[1500:2100]
    rest_same = pool[2100:3600]
    trans = np.where(regime == 2)[0][:2500]
    Xtr_fit, ytr_fit = X[ga_tr], y[ga_tr]

    def ev_for(tr_idx, va_idx):
        return Evaluator(X[tr_idx], y[tr_idx], X[va_idx], y[va_idx], seed=args.seed)

    results = {}

    def run_arm(name, mask, ev):
        s_same, s_trans = final_scores(mask, Xtr_fit, ytr_fit, X[rest_same],
                                       y[rest_same], X[trans], y[trans],
                                       seed=args.seed)
        results[name] = {"same_regime": round(s_same, 4),
                         "transfer_regime2": round(s_trans, 4),
                         "fits": ev.n_fits, **mask_stats(mask)}
        print(f"{name:28s} same={s_same:.4f} transfer={s_trans:.4f} "
              f"fits={ev.n_fits} {mask_stats(mask)}", flush=True)

    # A: GA v2 as-is
    ev = ev_for(ga_tr, ga_va)
    mask_a, fit_a, _ = optimize_feature_mask(ev, D, seed=args.seed, pop_size=12,
                                             generations=10, min_features=10)
    run_arm("A_ga_v2", mask_a, ev)

    # B: GA (smaller) + memetic polish
    ev = ev_for(ga_tr, ga_va)
    mask_b, _, _ = optimize_feature_mask(ev, D, seed=args.seed, pop_size=10,
                                         generations=8, min_features=10)
    mask_b, fit_b = polish(mask_b, ev, max_fits=70, seed=args.seed)
    run_arm("B_ga+polish", mask_b, ev)

    # C: MI filter pre-screen top-60% + GA on reduced pool
    from sklearn.feature_selection import mutual_info_classif
    mi = mutual_info_classif(Xtr_fit, ytr_fit, random_state=args.seed)
    keep = np.argsort(mi)[::-1][: int(0.6 * D)]
    keep.sort()
    ev_full = ev_for(ga_tr, ga_va)

    def fit_reduced(sub_mask):
        full = np.zeros(D, dtype=bool)
        full[keep] = sub_mask
        return ev_full(full)

    sub_mask, _, _ = optimize_feature_mask(fit_reduced, len(keep), seed=args.seed,
                                           pop_size=12, generations=10, min_features=10)
    mask_c = np.zeros(D, dtype=bool)
    mask_c[keep] = sub_mask
    run_arm("C_filter+ga", mask_c, ev_full)

    # D: regime-stability (equal total budget split across 3 runs)
    votes = np.zeros(D, dtype=int)
    ev_d = ev_for(ga_tr, ga_va)
    mixes = [(0,), (1,), (0, 1)]
    for i, regs in enumerate(mixes):
        sub_pool = np.where(np.isin(regime, regs))[0]
        rng_i = np.random.default_rng(100 + i)
        rng_i.shuffle(sub_pool)
        tr_i, va_i = sub_pool[:1500], sub_pool[1500:2100]

        def fit_i(mask, tr_i=tr_i, va_i=va_i):
            est = make_member("lgbm_a", seed=args.seed, n_jobs=2, level="fast")
            est.fit(X[tr_i][:, mask], y[tr_i])
            p = predict_proba_aligned(est, X[va_i][:, mask])
            s = fast_score_codes(to_codes(y[va_i]), np.argmax(p, axis=1))["score"]
            return float(s - 2e-5 * int(mask.sum()))

        m_i, _, _ = optimize_feature_mask(fit_i, D, seed=args.seed + i,
                                          pop_size=8, generations=6, min_features=10)
        votes += m_i.astype(int)
    mask_d = votes >= 2
    if mask_d.sum() < 10:
        mask_d = votes >= 1
    # D's fits are spent across its own per-run evaluators (budget split 3 ways)
    s_same, s_trans = final_scores(mask_d, Xtr_fit, ytr_fit, X[rest_same],
                                   y[rest_same], X[trans], y[trans], seed=args.seed)
    results["D_stability"] = {"same_regime": round(s_same, 4),
                              "transfer_regime2": round(s_trans, 4),
                              "fits": "~3x70 (split budget)", **mask_stats(mask_d)}
    print(f"{'D_stability':28s} same={s_same:.4f} transfer={s_trans:.4f} "
          f"{mask_stats(mask_d)}", flush=True)

    print(f"\nTotal elapsed {time.time() - t0:.0f}s")
    for k, v in results.items():
        print(k, v)


if __name__ == "__main__":
    main()
