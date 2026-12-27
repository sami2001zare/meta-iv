"""Distribution-shift sample weighting (opt-in, training-only).

Motivation (docs/DISTRIBUTION_SHIFT.md): the hidden test comes from a
shifted period while training rows are shuffled.  Two classical,
target-free remedies from the distribution-shift literature transfer
to this tabular/GBDT setting:

* **Subpopulation balancing** -- upweight rows from under-represented
  (pseudo-)regimes so the fit is not dominated by the majority regime
  (the WILDS subpopulation-shift setting; the simple upsampling
  baseline that matches Group DRO on CivilComments-WILDS in the JTT
  paper).  Pseudo-regimes come from ``src.combiner.regime_groups``
  (unsupervised KMeans), never from true period labels (we have none).
* **JTT (Just Train Twice, Liu et al. 2021)** -- fit a deliberately
  underfit identifier model, upweight the training rows it gets wrong
  (they concentrate where majority-regime/spurious patterns disagree
  with the stable signal), then train the real members with those
  weights.  No group labels needed.

Both are *sample weights only*: package inference is untouched, the
default is off (``TrainConfig.shift_weighting = "none"``), and the
step-4/step-6 fingerprints include the mode so caches invalidate when
the user A/B-tests it.  Synthetic shifted-tabular benchmark
(scripts/benchmark_distribution_shift.py, seed 7): ERM transfer
0.467 vs balance 0.471 / oracle-balance 0.473 / JTT 0.494, with JTT
also best on the subpopulation-shift test -- small but consistent,
which is why this ships as a validated opt-in, not a new default.
"""
from __future__ import annotations

import numpy as np

from .combiner import regime_groups


def regime_balance_weights(groups, power=1.0, cap=4.0):
    """Inverse-frequency weights per group (capped, mean-normalized)."""
    groups = np.asarray(groups)
    uniq, counts = np.unique(groups, return_counts=True)
    if len(uniq) < 2 or len(groups) == 0:
        return np.ones(len(groups), dtype=np.float64)
    freq = counts / counts.sum()
    gw = (1.0 / freq) ** float(power)
    gw = gw / gw.mean()
    gw = np.clip(gw, 1.0 / float(cap), float(cap))
    _, inv = np.unique(groups, return_inverse=True)
    w = gw[np.asarray(inv).ravel()]
    return w / w.mean()


def jtt_weights(X, y, seed=42, upweight=8.0):
    """JTT error-set upweighting from an underfit identifier model.

    Safeguards: if the identifier very nearly memorizes the training
    data (error rate < 1%) its errors are mostly label noise; if it is
    hopeless (> 70% errors) the weights would be meaningless -- in
    both cases fall back to uniform weights.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier

    X = np.asarray(X)
    y = np.asarray(y)
    ident = HistGradientBoostingClassifier(
        max_iter=20, learning_rate=0.06, max_depth=2, max_leaf_nodes=7,
        min_samples_leaf=40, random_state=int(seed) % 100000)
    ident.fit(X, y)
    err = ident.predict(X) != y
    rate = float(err.mean()) if len(y) else 0.0
    if rate < 0.01 or rate > 0.70:
        return np.ones(len(y), dtype=np.float64)
    w = np.where(err, float(upweight), 1.0)
    return w / w.mean()


def compute_shift_weights(X, y, cfg):
    """Per-row training weights for a fit set, per ``cfg.shift_weighting``.

    Returns ``None`` for mode ``"none"`` (plain ERM, the default).
    """
    mode = str(getattr(cfg, "shift_weighting", "none") or "none").lower()
    if mode == "none":
        return None
    X = np.asarray(X)
    if mode in ("balance", "dro"):
        # "dro": non-gradient members get the one-step balance weights;
        # dlp/fm additionally receive the groups themselves and run
        # true exponentiated-gradient GroupDRO (compute_shift_groups).
        groups = regime_groups(X, seed=int(getattr(cfg, "seed", 42)))
        return regime_balance_weights(groups)
    if mode == "jtt":
        return jtt_weights(
            X, y, seed=int(getattr(cfg, "seed", 42)),
            upweight=float(getattr(cfg, "shift_upweight", 8.0)))
    raise ValueError(f"unknown shift_weighting mode: {mode!r} "
                     "(expected 'none', 'balance' or 'jtt')")


def compute_shift_groups(X, cfg):
    """Pseudo-regime group ids for GroupDRO members, or None.

    Only mode ``"dro"`` needs groups (for dlp/fm); computed on the
    exact rows being fitted so no information crosses fold boundaries
    beyond the unsupervised clustering already used for balance mode.
    """
    mode = str(getattr(cfg, "shift_weighting", "none") or "none").lower()
    if mode != "dro":
        return None
    return regime_groups(np.asarray(X), seed=int(getattr(cfg, "seed", 42)))
