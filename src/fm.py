"""Factorization Machine (FM) classifier in pure numpy.

An FM (Rendle, 2010; DeepFM, Guo et al. 2017) models every pairwise
feature interaction through a shared low-rank embedding: feature
``i`` gets a latent vector ``v_i`` and the pair weight is
``<v_i, v_j>``, so parameters grow as O(dk) instead of O(d^2) and
scoring is linear-time via the Rendle identity

    sum_{i<j} <v_i, v_j> x_i x_j
        = 0.5 * sum_f [ (sum_i v_{i,f} x_i)^2 - sum_i v_{i,f}^2 x_i^2 ].

Multiclass version here: per-class linear weights ``W``, per-class
embeddings ``V`` and biases, trained jointly with Adam on
class-balanced cross-entropy with label smoothing and early stopping
(mirroring ``src/dl.py`` conventions).  Inputs are robust-scaled
(median/IQR, clipped) with the statistics stored for packaging; the
package forward pass in ``submission/model.py`` is the same identity
in numpy, so per-row inference stays cheap and dependency-free.

Why this member: GBDTs must discover interactions from axis-aligned
splits, while an FM represents smooth pairwise interactions directly
-- a decorrelated inductive bias for the ensemble, and a natural fit
for dense numeric features where the interaction matrix is dense but
low-rank-ish.  See docs/FEATURE_EXTRACTION_PAPERS.md.
"""
from __future__ import annotations

import numpy as np


def _standardize(X, center, scale):
    Z = (np.asarray(X, dtype=np.float64) - center) / scale
    return np.clip(np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0), -8.0, 8.0)


def _logits(Z, W, V, b):
    S = np.einsum("ni,cif->ncf", Z, V)
    Q = np.einsum("ni,cif->ncf", Z * Z, V * V)
    return Z @ W.T + b + 0.5 * np.sum(S * S - Q, axis=2)


def _softmax(logits):
    m = logits.max(axis=1, keepdims=True)
    e = np.exp(logits - m)
    return e / e.sum(axis=1, keepdims=True)


class FactorizationMachineClassifier:
    """Multiclass FM: per-class linear + low-rank pairwise terms."""

    def __init__(self, n_factors=16, epochs=28, patience=6, batch_size=1024,
                 learning_rate=0.01, weight_decay=3e-4, label_smoothing=0.05,
                 val_frac=0.12, max_train_rows=None, seed=42, dro_eta=0.0):
        self.n_factors = int(n_factors)
        self.epochs = int(epochs)
        self.patience = int(patience)
        self.batch_size = int(batch_size)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.label_smoothing = float(label_smoothing)
        self.val_frac = float(val_frac)
        self.max_train_rows = max_train_rows
        self.seed = int(seed)
        # GroupDRO eta (>0 enables DRO when fit() receives group ids).
        self.dro_eta = float(dro_eta)

    def fit(self, X, y, sample_weight=None, groups=None):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        C = len(self.classes_)
        codes = np.searchsorted(self.classes_, y)
        rng = np.random.default_rng(self.seed)

        self.center_ = np.nanmedian(X, axis=0)
        q25, q75 = np.nanquantile(X, [0.25, 0.75], axis=0)
        scale = np.asarray(q75 - q25, dtype=np.float64)
        scale[~(scale > 0)] = 1.0
        self.scale_ = scale
        Z = _standardize(X, self.center_, self.scale_)

        # Stratified train/val split for early stopping.
        tr_parts, va_parts = [], []
        for c in range(C):
            pos = np.where(codes == c)[0]
            rng.shuffle(pos)
            cut = int(round(len(pos) * (1.0 - self.val_frac))) if len(pos) > 4 else len(pos)
            tr_parts.append(pos[:cut])
            va_parts.append(pos[cut:])
        tr = np.concatenate(tr_parts) if tr_parts else np.arange(len(y))
        va = np.concatenate(va_parts) if va_parts else tr
        if self.max_train_rows and len(tr) > int(self.max_train_rows):
            tr = rng.choice(tr, size=int(self.max_train_rows), replace=False)
        Ztr, ytr = Z[tr], codes[tr]

        # GroupDRO setup (active only if groups given and dro_eta > 0).
        dro_active = groups is not None and self.dro_eta > 0
        gtr = None
        n_groups_fm = 0
        if groups is not None:
            guniq, gcodes_all = np.unique(np.asarray(groups), return_inverse=True)
            gtr = np.asarray(gcodes_all).ravel()[tr]
            n_groups_fm = len(guniq)
        dro_log_q = np.zeros(n_groups_fm) if dro_active else None
        self.dro_q_ = None
        Zva, yva = Z[va], codes[va]

        cnt = np.bincount(ytr, minlength=C).astype(np.float64)
        cw = len(tr) / (C * np.maximum(cnt, 1.0))
        sw = cw[ytr]
        if sample_weight is not None:
            sw = sw * np.asarray(sample_weight, dtype=np.float64)[tr]
        ls = self.label_smoothing
        Ytr = np.full((len(tr), C), ls / max(C - 1, 1) if C > 1 else 0.0)
        Ytr[np.arange(len(tr)), ytr] = 1.0 - ls
        if C == 1:
            Ytr[:] = 1.0

        d = Z.shape[1]
        k = self.n_factors
        W = rng.normal(0.0, 0.01, size=(C, d))
        V = rng.normal(0.0, 0.05, size=(C, d, k))
        b = np.log(np.maximum(cnt, 1.0) / np.maximum(cnt.sum(), 1.0))
        params = [b, W, V]
        mom = [np.zeros_like(p) for p in params]
        vel = [np.zeros_like(p) for p in params]
        wd = self.weight_decay
        n_batches = max(1, int(np.ceil(len(tr) / self.batch_size)))
        total_steps = max(1, self.epochs * n_batches)
        step = 0
        best_ce, best_params, bad = np.inf, None, 0
        self.loss_history_ = []

        def _ce(Zx, yx):
            P = _softmax(_logits(Zx, W, V, b))
            ce = -np.log(np.clip(P[np.arange(len(yx)), yx], 1e-12, None))
            return float(np.mean([ce[yx == c].mean() if np.any(yx == c) else 0.0
                                  for c in range(C)]))

        for _ep in range(self.epochs):
            perm = rng.permutation(len(tr))
            for s in range(0, len(tr), self.batch_size):
                bi = perm[s:s + self.batch_size]
                Zb, Yb, wb = Ztr[bi], Ytr[bi], sw[bi]
                P = _softmax(_logits(Zb, W, V, b))
                if dro_active:
                    ce_b = -np.log(np.clip(
                        P[np.arange(len(bi)), ytr[bi]], 1e-12, None))
                    gb = gtr[bi]
                    gl = np.zeros(n_groups_fm)
                    present = np.zeros(n_groups_fm, dtype=bool)
                    for g in range(n_groups_fm):
                        m = gb == g
                        if m.any():
                            gl[g] = float(ce_b[m].mean()); present[g] = True
                    dro_log_q[present] += self.dro_eta * gl[present]
                    dro_log_q -= dro_log_q.max()
                    q = np.exp(dro_log_q); q /= q.sum()
                    self.dro_q_ = q.copy()
                    denom = np.zeros(n_groups_fm)
                    np.add.at(denom, gb, wb)
                    wb = wb * q[gb] / np.maximum(denom[gb], 1e-12)
                G = (P - Yb) * wb[:, None]
                G /= wb.sum()
                g_b = G.sum(axis=0)
                g_W = G.T @ Zb + wd * W
                S = np.einsum("ni,cif->ncf", Zb, V)
                g_V = (np.einsum("nc,ni,ncf->cif", G, Zb, S)
                       - V * np.einsum("nc,ni->ci", G, Zb * Zb)[:, :, None]
                       + wd * V)
                grads = [g_b, g_W, g_V]
                step += 1
                lr_t = self.learning_rate * (0.05 + 0.95 * 0.5 *
                                             (1.0 + np.cos(np.pi * step / total_steps)))
                for pi in range(3):
                    mom[pi] = 0.9 * mom[pi] + 0.1 * grads[pi]
                    vel[pi] = 0.999 * vel[pi] + 0.001 * grads[pi] ** 2
                    mh = mom[pi] / (1.0 - 0.9 ** step)
                    vh = vel[pi] / (1.0 - 0.999 ** step)
                    params[pi] -= lr_t * mh / (np.sqrt(vh) + 1e-8)
                b, W, V = params
            val_ce = _ce(Zva, yva) if len(va) else np.inf
            self.loss_history_.append(float(val_ce))
            if val_ce < best_ce - 1e-6:
                best_ce = val_ce
                best_params = [p.copy() for p in params]
                bad = 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_params is not None:
            b, W, V = best_params
        self.b_, self.W_, self.V_ = b, W, V
        self.val_loss_ = float(best_ce) if np.isfinite(best_ce) else float("nan")
        return self

    def predict_proba(self, X):
        Z = _standardize(X, self.center_, self.scale_)
        return _softmax(_logits(Z, self.W_, self.V_, self.b_))
