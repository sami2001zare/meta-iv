"""Per-member temperature scaling fitted on out-of-fold probabilities.

Members come from very different families (GBDTs, forests, LDA, DL);
their raw softmax probabilities live on different scales, so a plain
weighted average lets over-confident members dominate.  Temperature
scaling (Guo et al., 2017) divides each member's logits by a scalar
T > 0 fitted to minimize OOF negative log-likelihood:

    p_T = softmax(log(p) / T)

T < 1 sharpens, T > 1 softens.  Argmax per member is unchanged, so
per-member hard scores are unaffected; only the *combination* improves.
Temperatures are fitted on OOF predictions only, stored in the bundle,
and applied in the package before weighted averaging.

Fitting is a deterministic golden-section search on log(T) -- no scipy
dependency needed at training time either.
"""
from __future__ import annotations

import numpy as np

from .scoring_fast import to_codes


def temper_probs(probs, T: float) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, None)
    if T == 1.0:
        return p / p.sum(axis=1, keepdims=True)
    q = p ** (1.0 / float(T))
    return q / q.sum(axis=1, keepdims=True)


def _nll(probs, y_code, T):
    q = temper_probs(probs, T)
    return float(-np.mean(np.log(np.clip(q[np.arange(len(y_code)), y_code], 1e-12, None))))


def fit_temperature(probs, y_labels, lo=0.2, hi=5.0, iters=60) -> float:
    """Golden-section minimization of OOF NLL over T in [lo, hi]."""
    y_code = to_codes(y_labels)
    a, b = np.log(lo), np.log(hi)
    gr = (np.sqrt(5.0) - 1.0) / 2.0
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc, fd = _nll(probs, y_code, np.exp(c)), _nll(probs, y_code, np.exp(d))
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = _nll(probs, y_code, np.exp(c))
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = _nll(probs, y_code, np.exp(d))
    T = float(np.exp(0.5 * (a + b)))
    # Never accept a temperature worse than T=1 on OOF NLL.
    if _nll(probs, y_code, T) > _nll(probs, y_code, 1.0):
        return 1.0
    return T


def fit_temperatures(member_probs: dict, y_labels) -> dict:
    return {name: fit_temperature(probs, y_labels)
            for name, probs in member_probs.items()}


def temper_member_probs(member_probs: dict, temperatures: dict) -> dict:
    return {name: temper_probs(probs, temperatures.get(name, 1.0))
            for name, probs in member_probs.items()}
