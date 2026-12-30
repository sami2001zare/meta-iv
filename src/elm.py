"""Extreme Learning Machine (ELM) classifier in pure numpy — soft-track pilot.

Faithful core (Huang, Zhu & Siew, Neurocomputing 70, 2006): a
single-hidden-layer feedforward network whose input weights/biases are
randomly assigned and frozen, with output weights determined analytically
from the hidden-layer output matrix H. Multiclass via one-hot targets and
softmax outputs (Huang, Zhou, Ding & Zhang, IEEE Trans. SMC-B, 2012).

Disclosed adaptations for this project (pilot v1):
  * activation tanh (the original theorem assumes infinitely
    differentiable activations; ReLU would be a beyond-theorem variant);
  * ridge-regularised, class-balanced, sample-weighted closed-form solve
        beta = (H^T W H + lam I)^-1 H^T W Y
    instead of the bare generalised inverse (needed for conditioning and
    class weighting); lam is chosen on an inner stratified split of the
    training rows given to fit() — never on outer validation rows;
  * input weights Gaussian with 1/sqrt(d) scaling (random-feature scaling)
    on robust-scaled (median/IQR, clip +-8) inputs, mirroring src/fm.py;
  * Gram matrices H^TWH / H^TWY are accumulated in row chunks, so the
    full hidden matrix is never materialised (memory O(H^2)).

Inference is two matmuls per row (pure numpy). `package_payload()` mirrors
the dlp/fm convention for a future package kind; nothing is wired into
the pipeline by this pilot module.
"""
from __future__ import annotations

import numpy as np

from .scoring_fast import fast_score_codes

_LAM_GRID = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0,
             10.0, 30.0, 100.0, 300.0, 1e3, 3e3, 1e4)


def _standardize(X, center, scale):
    Z = (np.asarray(X, dtype=np.float64) - center) / scale
    return np.clip(np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0), -8.0, 8.0)


def _softmax(logits):
    m = logits.max(axis=1, keepdims=True)
    e = np.exp(logits - m)
    return e / e.sum(axis=1, keepdims=True)


class NumpyELMClassifier:
    """Random-feature ELM: frozen tanh projection + ridge output solve."""

    def __init__(self, n_hidden=1024, lam_grid=_LAM_GRID, seed=42,
                 chunk_rows=8192, val_frac=0.2, lam_selection="grouped"):
        self.n_hidden = int(n_hidden)
        self.lam_grid = tuple(float(v) for v in lam_grid)
        self.seed = int(seed)
        self.chunk_rows = int(chunk_rows)
        self.val_frac = float(val_frac)
        # "grouped": lambda by pseudo-regime-grouped inner CV (pilot v2
        # pre-registration); "random": legacy stratified inner split.
        self.lam_selection = str(lam_selection)

    # -- internals ---------------------------------------------------------
    def _hidden(self, X):
        return np.tanh(_standardize(X, self.center_, self.scale_)
                       @ self.W_in_ + self.b_in_)

    def _gram(self, X, w, idx):
        """Accumulate (H^T W H, H^T W Y_onehot) over rows idx, in chunks."""
        H = self.n_hidden
        C = len(self.classes_)
        G = np.zeros((H, H), dtype=np.float64)
        B = np.zeros((H, C), dtype=np.float64)
        for s in range(0, len(idx), self.chunk_rows):
            part = idx[s:s + self.chunk_rows]
            Hc = self._hidden(X[part])
            wc = w[part]
            Hw = Hc * wc[:, None]
            G += Hc.T @ Hw
            Y = np.zeros((len(part), C), dtype=np.float64)
            Y[np.arange(len(part)), self._codes[part]] = 1.0
            B += Hw.T @ Y
        return G, B

    @staticmethod
    def _solve(G, B, lam):
        A = G + float(lam) * np.eye(G.shape[0])
        try:
            return np.linalg.solve(A, B)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(A, B, rcond=None)[0]

    def _select_lam_grouped(self, X, y, w):
        """Lambda by 3-fold pseudo-regime-grouped inner OOF official score.

        One eigendecomposition per fold Gram matrix makes the whole grid
        cheap: beta(lam) = Q diag(1/(ev+lam)) Q^T B. Returns
        (best_lam, best_score) or (None, None) to trigger random fallback.
        """
        from .combiner import regime_groups
        from .validation import grouped_kfold_splits
        try:
            groups = regime_groups(X, seed=self.seed, n_clusters=8)
            splits = grouped_kfold_splits(3, y, groups, seed=self.seed)
        except Exception:
            return None, None
        if len(splits) < 2:
            return None, None
        folds = []
        for tr, va in splits:
            G, B = self._gram(X, w, tr)
            ev, Q = np.linalg.eigh(G)
            folds.append((Q, ev, Q.T @ B, self._hidden(X[va]), va))
        best_lam, best_score = self.lam_grid[0], -np.inf
        for lam in self.lam_grid:
            oof_logits = np.zeros((len(y), len(self.classes_)))
            for Q, ev, QB, Hva, va in folds:
                beta = Q @ (QB / (ev + float(lam))[:, None])
                oof_logits[va] = Hva @ beta
            sc = fast_score_codes(self._codes,
                                  np.argmax(oof_logits, axis=1))["score"]
            if sc > best_score:
                best_score, best_lam = float(sc), float(lam)
        return best_lam, best_score

    # -- sklearn-style API ---------------------------------------------------
    def fit(self, X, y, sample_weight=None, groups=None):
        # groups accepted for fit_member compatibility; ELM pilot ignores them.
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        C = len(self.classes_)
        self._codes = np.searchsorted(self.classes_, y)
        rng = np.random.default_rng(self.seed)
        n, d = X.shape

        self.center_ = np.nanmedian(X, axis=0)
        q25, q75 = np.nanquantile(X, [0.25, 0.75], axis=0)
        scale = np.asarray(q75 - q25, dtype=np.float64)
        scale[~(scale > 0)] = 1.0
        self.scale_ = scale

        # Frozen random projection (seeded): Gaussian 1/sqrt(d), uniform bias.
        self.W_in_ = rng.normal(scale=1.0 / np.sqrt(d),
                                size=(d, self.n_hidden)).astype(np.float64)
        self.b_in_ = rng.uniform(-1.0, 1.0, size=self.n_hidden)

        # Class-balanced row weights x optional external sample weights.
        cnt = np.bincount(self._codes, minlength=C).astype(np.float64)
        cw = len(y) / (C * np.maximum(cnt, 1.0))
        w = cw[self._codes].copy()
        if sample_weight is not None:
            w = w * np.asarray(sample_weight, dtype=np.float64)
        w = w / w.mean()

        # Inner lambda selection by official hard score (never outer rows).
        best_lam, best_score = (self._select_lam_grouped(X, y, w)
                                if self.lam_selection == "grouped"
                                else (None, None))
        if best_lam is None:
            # Fallback (or lam_selection="random"): stratified inner split.
            tr_parts, va_parts = [], []
            for c in range(C):
                pos = np.where(self._codes == c)[0]
                rng.shuffle(pos)
                cut = int(round(len(pos) * (1.0 - self.val_frac))) if len(pos) > 4 else len(pos)
                tr_parts.append(pos[:cut])
                va_parts.append(pos[cut:])
            tr = np.concatenate(tr_parts) if tr_parts else np.arange(n)
            va = np.concatenate(va_parts) if va_parts else tr
            G_tr, B_tr = self._gram(X, w, tr)
            H_va = self._hidden(X[va]) if len(va) else np.zeros((0, self.n_hidden))
            best_lam, best_score = self.lam_grid[0], -np.inf
            for lam in self.lam_grid:
                beta = self._solve(G_tr, B_tr, lam)
                if len(va):
                    pred = np.argmax(H_va @ beta, axis=1)
                    sc = fast_score_codes(self._codes[va], pred)["score"]
                else:
                    sc = 0.0
                if sc > best_score:
                    best_score, best_lam = float(sc), float(lam)
        self.lam_ = float(best_lam)
        self.inner_val_score_ = float(best_score)

        G, B = self._gram(X, w, np.arange(n))
        self.beta_ = self._solve(G, B, self.lam_)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        out = np.zeros((len(X), len(self.classes_)), dtype=np.float64)
        for s in range(0, len(X), self.chunk_rows):
            part = X[s:s + self.chunk_rows]
            out[s:s + len(part)] = _softmax(self._hidden(part) @ self.beta_)
        return out

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def package_payload(self):
        return {
            "W_in": self.W_in_, "b_in": self.b_in_, "beta": self.beta_,
            "center": self.center_, "scale": self.scale_,
            "classes": self.classes_,
        }
