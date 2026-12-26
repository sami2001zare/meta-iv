"""Dependency-free tabular deep MLP (numpy training *and* inference).

Why hand-rolled instead of PyTorch?  The leaderboard server preinstalls
only numpy/pandas/sklearn/scipy/joblib on 2 CPU cores / 4 GB RAM, and a
torch CPU wheel is a heavy, slow install.  This trainer needs nothing
beyond numpy on both sides:

  - training (this module): minibatch AdamW, cosine LR decay, dropout,
    label smoothing, class-balanced sample weights, early stopping on
    an internal stratified split of the *training fold it was given*;
  - inference (submission/model.py, kind "numpy_mlp"): the same forward
    pass in pure numpy -- microseconds per row, no extra dependency.

Architecture: [Linear -> ReLU -> Dropout] x len(hidden_dims) -> Linear
-> softmax, on robustly scaled (median/IQR) inputs.  He initialization
for hidden layers.  Gradient correctness is unit-tested against
finite differences (tests/test_dl.py::test_gradient_check, also run
from tests/test_smoke.py via the parity tests).
"""
from __future__ import annotations

import numpy as np


class NumpyMLPClassifier:
    def __init__(
        self,
        hidden_dims=(256, 128),
        dropout=0.3,
        weight_decay=1e-4,
        learning_rate=1e-3,
        min_lr_ratio=0.02,
        epochs=40,
        patience=7,
        batch_size=512,
        label_smoothing=0.05,
        val_frac=0.1,
        max_train_rows=None,
        seed=42,
        dtype=np.float32,
    ):
        self.hidden_dims = tuple(hidden_dims)
        self.dropout = float(dropout)
        self.weight_decay = float(weight_decay)
        self.learning_rate = float(learning_rate)
        self.min_lr_ratio = float(min_lr_ratio)
        self.epochs = int(epochs)
        self.patience = int(patience)
        self.batch_size = int(batch_size)
        self.label_smoothing = float(label_smoothing)
        self.val_frac = float(val_frac)
        self.max_train_rows = max_train_rows
        self.seed = int(seed)
        self.dtype = dtype

    # -- setup ------------------------------------------------------------
    def _init_params(self, rng, dims):
        params = []
        for li in range(len(dims) - 1):
            fan_in, fan_out = dims[li], dims[li + 1]
            if li < len(dims) - 2:  # hidden layer: He init
                scale = np.sqrt(2.0 / fan_in)
            else:  # output layer: gentler init
                scale = np.sqrt(1.0 / fan_in)
            W = (rng.normal(0.0, scale, size=(fan_in, fan_out))).astype(self.dtype)
            b = np.zeros(fan_out, dtype=self.dtype)
            params.append([W, b])
        return params

    def _scale_fit(self, X):
        import warnings
        Xc = np.where(np.isfinite(X), X, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            center = np.nanmedian(Xc, axis=0)
            q25, q75 = np.nanquantile(Xc, [0.25, 0.75], axis=0)
        center = np.nan_to_num(center, nan=0.0)
        scale = q75 - q25
        bad = ~np.isfinite(scale) | (scale <= 1e-12)
        if bad.any():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                std = np.nanstd(Xc, axis=0)
            scale = np.where(bad, np.where(std > 1e-12, std, 1.0), scale)
        return center.astype(self.dtype), scale.astype(self.dtype)

    def _apply_scale(self, X):
        X = np.asarray(X, dtype=self.dtype)
        X = np.where(np.isfinite(X), X, self.center_)  # missing -> center (0 after scaling)
        Xs = (X - self.center_) / self.scale_
        return np.clip(Xs, -12.0, 12.0).astype(self.dtype)

    # -- forward / loss / backward ----------------------------------------
    def _forward(self, A, params, training, rng):
        caches = []
        a = A
        for W, b in params[:-1]:
            z = a @ W + b
            h = np.maximum(z, 0)
            if training and self.dropout > 0:
                mask = (rng.random(h.shape) > self.dropout).astype(self.dtype) / (
                    1.0 - self.dropout)
                a_next = h * mask
            else:
                mask = None
                a_next = h
            caches.append((a, z, mask))
            a = a_next
        W_last, b_last = params[-1]
        logits = a @ W_last + b_last
        caches.append((a, None, None))
        return logits, caches

    @staticmethod
    def _softmax(logits):
        m = logits.max(axis=1, keepdims=True)
        e = np.exp(logits - m)
        return e / e.sum(axis=1, keepdims=True)

    def _loss_and_grads(self, Xb, codes, weights, params, rng, training=True):
        n, k = len(codes), int(codes.max()) + 1 if len(codes) else 0
        # number of classes from params (robust even if a batch misses one)
        k = params[-1][1].shape[0]
        logits, caches = self._forward(Xb, params, training, rng)
        probs = self._softmax(logits)
        eps = self.label_smoothing if training else 0.0
        targets = np.full((n, k), eps / k, dtype=self.dtype)
        targets[np.arange(n), codes] += 1.0 - eps
        wsum = weights.sum()
        loss = -float(np.sum(weights[:, None] * targets * np.log(
            np.clip(probs, 1e-12, None))) / wsum)
        dZ = ((probs - targets) * (weights / wsum)[:, None]).astype(self.dtype)

        grads = [[None, None] for _ in params]
        # Output layer (last cache entry holds its input activations).
        a_in = caches[-1][0]
        W_last, _ = params[-1]
        grads[-1][0] = a_in.T @ dZ
        grads[-1][1] = dZ.sum(axis=0)
        dA = dZ @ W_last.T
        # Hidden layers, reversed.
        for li in range(len(params) - 2, -1, -1):
            a_prev, z, mask = caches[li]
            dH = dA if mask is None else dA * mask
            dZ_h = dH * (z > 0)
            W_l, _ = params[li]
            grads[li][0] = a_prev.T @ dZ_h
            grads[li][1] = dZ_h.sum(axis=0)
            if li > 0:
                dA = dZ_h @ W_l.T
        return loss, grads

    def _eval_loss(self, Xs, codes, weights):
        logits, _ = self._forward(Xs, self.weights_, training=False, rng=None)
        probs = self._softmax(logits)
        k = probs.shape[1]
        targets = np.zeros_like(probs)
        targets[np.arange(len(codes)), codes] = 1.0
        return -float(np.sum(weights[:, None] * targets * np.log(
            np.clip(probs, 1e-12, None))) / weights.sum())

    # -- training ----------------------------------------------------------
    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        k = len(self.classes_)
        codes_all = np.searchsorted(self.classes_, y)
        rng = np.random.default_rng(self.seed)

        if self.max_train_rows is not None and len(y) > self.max_train_rows:
            idx_parts = []
            for c in range(k):
                sub = np.where(codes_all == c)[0]
                take = int(round(self.max_train_rows * len(sub) / len(y)))
                idx_parts.append(rng.choice(sub, size=min(take, len(sub)),
                                            replace=False))
            keep = np.concatenate(idx_parts)
            rng.shuffle(keep)
            X, codes_all = X[keep], codes_all[keep]
            if sample_weight is not None:
                sample_weight = np.asarray(sample_weight)[keep]

        self.center_, self.scale_ = self._scale_fit(X)
        Xs_all = self._apply_scale(X)

        # Stratified internal split for early stopping (training data only).
        tr_parts, va_parts = [], []
        for c in range(k):
            sub = np.where(codes_all == c)[0].copy()
            rng.shuffle(sub)
            cut = int(round((1.0 - self.val_frac) * len(sub)))
            tr_parts.append(sub[:cut])
            va_parts.append(sub[cut:])
        tr_idx = np.concatenate(tr_parts)
        va_idx = np.concatenate(va_parts)
        if len(va_idx) == 0 or len(tr_idx) == 0:  # degenerate tiny data
            tr_idx, va_idx = np.arange(len(y)), np.arange(len(y))[:0]
        X_tr, y_tr = Xs_all[tr_idx], codes_all[tr_idx]
        X_va, y_va = Xs_all[va_idx], codes_all[va_idx]

        # Balanced class weights (from the inner training part).
        counts = np.bincount(y_tr, minlength=k).astype(np.float64)
        cw = len(y_tr) / np.maximum(counts * k, 1.0)
        w_tr = cw[y_tr].astype(self.dtype)
        if sample_weight is not None:
            w_tr = w_tr * np.asarray(sample_weight, dtype=self.dtype)[tr_idx]
        w_va = cw[y_va].astype(self.dtype) if len(y_va) else np.ones(0, self.dtype)

        dims = [X.shape[1], *self.hidden_dims, k]
        params = self._init_params(rng, dims)
        m_adam = [[np.zeros_like(W), np.zeros_like(b)] for W, b in params]
        v_adam = [[np.zeros_like(W), np.zeros_like(b)] for W, b in params]
        beta1, beta2, eps_adam = 0.9, 0.999, 1e-8
        step = 0
        best_loss, best_params, bad_epochs = np.inf, None, 0
        self.val_loss_history_ = []

        for epoch in range(self.epochs):
            lr = self.learning_rate * (
                self.min_lr_ratio
                + 0.5 * (1.0 - self.min_lr_ratio)
                * (1.0 + np.cos(np.pi * epoch / max(self.epochs, 1))))
            order = rng.permutation(len(y_tr))
            for start in range(0, len(y_tr), self.batch_size):
                bi = order[start:start + self.batch_size]
                _, grads = self._loss_and_grads(
                    X_tr[bi], y_tr[bi], w_tr[bi], params, rng, training=True)
                step += 1
                for li in range(len(params)):
                    for pi in (0, 1):
                        g = grads[li][pi]
                        m_adam[li][pi] = beta1 * m_adam[li][pi] + (1 - beta1) * g
                        v_adam[li][pi] = beta2 * v_adam[li][pi] + (1 - beta2) * g * g
                        m_hat = m_adam[li][pi] / (1 - beta1 ** step)
                        v_hat = v_adam[li][pi] / (1 - beta2 ** step)
                        update = m_hat / (np.sqrt(v_hat) + eps_adam)
                        if pi == 0:  # weight decay on weights only (AdamW)
                            update = update + self.weight_decay * params[li][pi]
                        params[li][pi] -= (lr * update).astype(self.dtype)
            if len(y_va):
                self.weights_ = params
                vloss = self._eval_loss(X_va, y_va, w_va)
            else:
                vloss = np.inf
            self.val_loss_history_.append(float(vloss))
            if vloss < best_loss - 1e-6:
                best_loss = vloss
                best_params = [[W.copy(), b.copy()] for W, b in params]
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    break
        self.weights_ = best_params if best_params is not None else params
        self.best_val_loss_ = float(best_loss) if np.isfinite(best_loss) else None
        self.n_epochs_run_ = len(self.val_loss_history_)
        return self

    # -- inference ---------------------------------------------------------
    def predict_proba(self, X):
        X = np.asarray(X)
        out = []
        for start in range(0, len(X), 8192):
            Xs = self._apply_scale(X[start:start + 8192])
            logits, _ = self._forward(Xs, self.weights_, training=False, rng=None)
            out.append(self._softmax(logits))
        return np.vstack(out).astype(np.float64) if out else np.zeros((0, 3))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
