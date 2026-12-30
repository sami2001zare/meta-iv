"""Fuzzy C-Means soft pseudo-regimes — soft-track pilot.

Implements FCM (Dunn 1973; Bezdek 1981, 1984): minimise
    J_m(U, V) = sum_i sum_k u_ik^m ||x_k - v_i||^2,   m > 1,
by alternating the first-order updates for memberships U and centres V.
Unlike `src.combiner.regime_groups` (hard KMeans), every row receives a
soft membership vector over regimes — the representation this project
actually believes in for shuffled pre-period rows.

Contract mirrors regime_groups: robust scaling (median/IQR, clip +-8)
fitted on a seeded subsample of <= fit_rows rows; deterministic for a
fixed seed (initial centres from seeded KMeans); assignment of all rows
in chunks. Unsupervised only — labels are never used.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans


def _scale_fit(Xf):
    center = np.median(Xf, axis=0)
    q25, q75 = np.quantile(Xf, [0.25, 0.75], axis=0)
    scale = np.asarray(q75 - q25, dtype=np.float64)
    scale[~(scale > 0)] = 1.0
    return center, scale


def _scale_apply(X, center, scale):
    Z = (np.asarray(X, dtype=np.float64) - center) / scale
    return np.clip(np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0), -8.0, 8.0)


def _memberships(Z, V, m):
    """U from distances to centres V (chunked internally by caller rows)."""
    # d2: (n, k) squared distances
    z2 = np.sum(Z * Z, axis=1, keepdims=True)
    v2 = np.sum(V * V, axis=1)[None, :]
    d2 = np.maximum(z2 + v2 - 2.0 * (Z @ V.T), 0.0)
    power = 1.0 / (float(m) - 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.where(d2 > 0, d2 ** (-power), 0.0)
    zero = d2 <= 0
    has_zero = zero.any(axis=1)
    U = np.empty_like(inv)
    if (~has_zero).any():
        s = inv[~has_zero].sum(axis=1, keepdims=True)
        s = np.where(s > 0, s, 1.0)
        U[~has_zero] = inv[~has_zero] / s
    if has_zero.any():
        U[has_zero] = zero[has_zero] / np.maximum(zero[has_zero].sum(axis=1, keepdims=True), 1.0)
    return U


def fuzzy_regime_memberships(X, *, seed=42, n_clusters=16, m=2.0,
                             fit_rows=20000, max_iter=100, tol=1e-5):
    """Fit FCM on a subsample; return (U_all (n,k) float32, info dict)."""
    X = np.asarray(X)
    n = int(len(X))
    if n == 0:
        return np.empty((0, 0), dtype=np.float32), {}
    rng = np.random.default_rng(seed + 4242)
    fit_idx = (rng.choice(n, size=min(fit_rows, n), replace=False)
               if n > fit_rows else np.arange(n))
    Xfit = np.nan_to_num(np.asarray(X[fit_idx], dtype=np.float64),
                         nan=0.0, posinf=0.0, neginf=0.0)
    center, scale = _scale_fit(Xfit)
    Zfit = _scale_apply(Xfit, center, scale)
    k = int(max(2, min(n_clusters, max(2, len(Zfit) // 20)))) if len(Zfit) >= 40 else 1
    if k < 2:
        info = {"centers": np.zeros((1, Zfit.shape[1])), "center": center,
                "scale": scale, "m": float(m), "n_clusters": 1,
                "J_m": 0.0, "n_iter": 0, "converged": True,
                "partition_coefficient": 1.0}
        return np.ones((n, 1), dtype=np.float32), info

    km = KMeans(n_clusters=k, n_init=4, random_state=int(seed)).fit(Zfit)
    V = np.asarray(km.cluster_centers_, dtype=np.float64)
    U_prev = None
    converged = False
    n_iter = 0
    for n_iter in range(1, int(max_iter) + 1):
        U = _memberships(Zfit, V, m)
        Um = U ** float(m)
        mass = Um.sum(axis=0)
        empty = mass <= 1e-10
        if empty.any():  # repair: farthest point from current centres
            dmin = np.min(np.sum((Zfit[:, None, :] - V[None, :, :]) ** 2, axis=2), axis=1) \
                if len(Zfit) * k <= 4_000_000 else None
            if dmin is None:
                d2 = (np.sum(Zfit ** 2, axis=1, keepdims=True)
                      + np.sum(V ** 2, axis=1)[None, :] - 2.0 * (Zfit @ V.T))
                dmin = np.min(np.maximum(d2, 0.0), axis=1)
            V[empty] = Zfit[int(np.argmax(dmin))]
            continue
        V = (Um.T @ Zfit) / mass[:, None]
        if U_prev is not None and float(np.linalg.norm(U - U_prev)) < float(tol):
            converged = True
            U_prev = U
            break
        U_prev = U
    U_fit = _memberships(Zfit, V, m)
    d2_fit = (np.sum(Zfit ** 2, axis=1, keepdims=True)
              + np.sum(V ** 2, axis=1)[None, :] - 2.0 * (Zfit @ V.T))
    J_m = float(np.sum((U_fit ** float(m)) * np.maximum(d2_fit, 0.0)))
    pc = float(np.mean(np.sum(U_fit ** 2, axis=1))) if len(U_fit) else 1.0

    U_all = np.empty((n, k), dtype=np.float32)
    for s in range(0, n, 10000):
        U_all[s:s + 10000] = _memberships(
            _scale_apply(X[s:s + 10000], center, scale), V, m).astype(np.float32)
    info = {"centers": V, "center": center, "scale": scale, "m": float(m),
            "n_clusters": int(k), "J_m": J_m, "n_iter": int(n_iter),
            "converged": bool(converged), "partition_coefficient": pc}
    return U_all, info


def assign_memberships(X, info):
    """Memberships for new rows under a previously fitted FCM (info dict)."""
    X = np.asarray(X)
    if len(X) == 0 or int(info.get("n_clusters", 0)) < 1:
        return np.empty((len(X), int(info.get("n_clusters", 1))), dtype=np.float32)
    Z = _scale_apply(X, info["center"], info["scale"])
    return _memberships(Z, np.asarray(info["centers"]), float(info["m"])).astype(np.float32)


def hard_from_memberships(U):
    return np.argmax(np.asarray(U), axis=1)


def soft_balance_weights(U, power=1.0, cap=4.0):
    """Soft analogue of regime_balance_weights (shift.py), same capping.

    Soft cluster masses N_j = sum_i u_ij; per-cluster weight (N/N_j)^power
    clipped to [1/cap, cap] (mean-normalised); row weight = membership-
    weighted average of cluster weights, renormalised to mean 1.
    """
    U = np.asarray(U, dtype=np.float64)
    n = len(U)
    if n == 0 or U.ndim != 2 or U.shape[1] < 2:
        return np.ones(n, dtype=np.float64)
    masses = U.sum(axis=0)
    if np.any(masses <= 0) or not np.all(np.isfinite(masses)):
        return np.ones(n, dtype=np.float64)
    gw = (n / masses) ** float(power)
    gw = gw / gw.mean()
    gw = np.clip(gw, 1.0 / float(cap), float(cap))
    w = U @ gw
    return w / w.mean()
