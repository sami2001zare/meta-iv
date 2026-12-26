"""Benchmark 2 model package entrypoint: Model(artifacts_dir).update(...).

Self-contained: loads artifacts/bundle.joblib written by src/train.py.
The feature transform below mirrors src/features.transform_array exactly
(guarded by tests/test_smoke.py::test_package_transform_parity).

Prediction uses only the *last* row of the window plus fitted training
statistics, so this also behaves sensibly if handed a multi-row window.
update() never raises: any failure falls back to the bundle's majority
class (an exception, even in warm-up, would reject the submission).
"""
import os
import warnings

import joblib
import numpy as np

warnings.filterwarnings("ignore")

LABELS = [-1, 0, 1]
_EPS_DENOM = 1e-3
_PAIR_CLIP = 100.0


def _transform_array(X, params):
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    lo = np.asarray(params["clip_lo"], dtype=np.float32)
    hi = np.asarray(params["clip_hi"], dtype=np.float32)
    med = np.asarray(params["medians"], dtype=np.float32)

    Xc = np.where(np.isfinite(X), X, np.float32(np.nan))
    clipped = np.clip(Xc, lo, hi)
    base = np.where(np.isnan(clipped), med, clipped).astype(np.float32)

    blocks = [base]
    flags = params["flags"]

    missing_cols = params.get("missing_cols") or []
    if flags.get("use_missing_indicators") and missing_cols:
        blocks.append(np.isnan(Xc[:, missing_cols]).astype(np.float32))

    if flags.get("use_abs"):
        blocks.append(np.abs(base))

    skewed_cols = params.get("skewed_cols") or []
    if flags.get("use_signed_log") and skewed_cols:
        sub = base[:, skewed_cols]
        blocks.append((np.sign(sub) * np.log1p(np.abs(sub))).astype(np.float32))

    if flags.get("use_squares"):
        blocks.append((base * base).astype(np.float32))

    if flags.get("use_row_aggs"):
        qs = np.quantile(base, [0.25, 0.5, 0.75], axis=1)  # one call, same values
        aggs = np.column_stack(
            [
                base.mean(axis=1),
                base.std(axis=1),
                base.min(axis=1),
                base.max(axis=1),
                qs[1],
                qs[0],
                qs[2],
                (base > 0).mean(axis=1),
                np.abs(base).mean(axis=1),
            ]
        ).astype(np.float32)
        blocks.append(aggs)

    pairs = params.get("pairs") or []
    if pairs and flags.get("use_interactions"):
        prods = np.empty((X.shape[0], len(pairs)), dtype=np.float32)
        ratios = np.empty_like(prods)
        for k, (i, j) in enumerate(pairs):
            xi = base[:, i]
            xj = base[:, j]
            prods[:, k] = np.clip(xi * xj, -_PAIR_CLIP, _PAIR_CLIP)
            denom = np.sign(xj) * np.maximum(np.abs(xj), _EPS_DENOM)
            denom = np.where(denom == 0, _EPS_DENOM, denom)
            ratios[:, k] = np.clip(xi / denom, -_PAIR_CLIP, _PAIR_CLIP)
        blocks.append(np.nan_to_num(prods))
        blocks.append(np.nan_to_num(ratios))

    return np.concatenate(blocks, axis=1).astype(np.float32)


class Model:
    def __init__(self, artifacts_dir):
        bundle_path = os.path.join(str(artifacts_dir), "bundle.joblib")
        bundle = joblib.load(bundle_path)
        self.columns = list(bundle["columns"])
        self.feature_params = bundle["feature_params"]
        self.selected_idx = np.asarray(bundle["selected_idx"], dtype=np.int64)
        # members: list of (name, kind, payload, class_idx) where
        # class_idx[k] is the payload's probability column corresponding
        # to LABELS[k], or -1 if the member never saw that class.
        # kind "booster": LightGBM Booster (fast, no sklearn wrapper overhead)
        # kind "boosters": list of LightGBM Boosters (bagged boosting, averaged)
        # kind "xgbooster": XGBoost Booster (predict via DMatrix)
        # kind "adaboost": dict(forest=<forest payload>, weights=<AdaBoost estimator weights>)
        # kind "forest":  dict of raw tree arrays (manual traversal; sklearn
        #                 RandomForest.predict_proba costs ~24 ms/row due to
        #                 joblib dispatch, manual traversal ~1 ms and exact)
        # kind "sklearn": sklearn estimator/pipeline with predict_proba
        self.members = bundle["members"]
        self.weights = np.asarray(bundle["weights"], dtype=np.float64)
        _temps = bundle.get("temperatures")
        self.temperatures = (np.asarray(_temps, dtype=np.float64)
                             if _temps is not None
                             else np.ones(len(self.members)))
        self.offsets = np.asarray(bundle["offsets"], dtype=np.float64)
        self.fallback_label = int(bundle.get("fallback_label", 0))

    def reset(self, seed):
        # Stateless inference: nothing to clear, randomness is not used.
        pass

    def _row_features(self, window):
        # Preferred: select by stored column names (robust to ordering).
        try:
            row = window.iloc[-1]
            values = row.reindex(self.columns).to_numpy(dtype=np.float64)
        except Exception:
            values = np.asarray(window, dtype=np.float64)[-1]
        x = np.asarray(values, dtype=np.float32).reshape(1, -1)
        feats = _transform_array(x, self.feature_params)
        return feats[:, self.selected_idx]

    @staticmethod
    def _traverse(tree, x_row):
        cl, cr, feat, thr, val = tree
        node = 0
        while cl[node] != -1:
            node = cl[node] if x_row[feat[node]] <= thr[node] else cr[node]
        return val[node]

    def _forest_probs(self, payload, x_row):
        """Exact RandomForest/ExtraTrees predict_proba via raw traversal."""
        n_classes = int(payload["n_classes"])
        out = np.zeros(n_classes, dtype=np.float64)
        trees = payload["trees"]
        for tree in trees:
            out += self._traverse(tree, x_row)
        return (out / len(trees)).reshape(1, -1)

    def _adaboost_probs(self, payload, x_row):
        """Exact sklearn AdaBoost (SAMME) predict_proba.

        Each tree votes for its predicted class: +w for that class,
        -w/(K-1) for the others; decision is normalized by sum(w),
        then proba = softmax(decision / (K-1))  (Zhu et al. eq. 15,
        as implemented by sklearn's _compute_proba_from_decision).
        """
        forest = payload["forest"]
        weights = np.asarray(payload["weights"], dtype=np.float64)
        k = int(forest["n_classes"])
        decision = np.zeros(k, dtype=np.float64)
        for tree, w in zip(forest["trees"], weights):
            leaf = self._traverse(tree, x_row)
            decision += -float(w) / (k - 1)
            decision[int(np.argmax(leaf))] += float(w) * (1.0 + 1.0 / (k - 1))
        total = weights.sum()
        if total > 0:
            decision /= total
        decision = decision / (k - 1)
        decision = decision - decision.max()
        e = np.exp(decision)
        return (e / e.sum()).reshape(1, -1)

    def _numpy_mlp_probs(self, payload, X):
        """Deep MLP forward pass in pure numpy (mirrors src/dl.py eval)."""
        center = np.asarray(payload["center"], dtype=np.float32)
        scale = np.asarray(payload["scale"], dtype=np.float32)
        A = np.where(np.isfinite(X), X, center)
        A = np.clip((A - center) / scale, -12.0, 12.0).astype(np.float32)
        weights = payload["weights"]
        for W, b in weights[:-1]:
            A = np.maximum(A @ np.asarray(W, dtype=np.float32)
                           + np.asarray(b, dtype=np.float32), 0)
        W, b = weights[-1]
        logits = A @ np.asarray(W, dtype=np.float32) + np.asarray(b, dtype=np.float32)
        logits = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        return (e / e.sum(axis=1, keepdims=True)).astype(np.float64)

    def _member_probs(self, kind, payload, class_idx, X):
        if kind == "booster":
            proba = np.asarray(payload.predict(X), dtype=np.float64)
            if proba.ndim == 1:
                proba = proba.reshape(1, -1)
        elif kind == "boosters":
            # Bagged LightGBMs: average the raw booster probabilities.
            proba = None
            for booster in payload:
                p = np.asarray(booster.predict(X), dtype=np.float64)
                if p.ndim == 1:
                    p = p.reshape(1, -1)
                proba = p if proba is None else proba + p
            proba = proba / len(payload)
        elif kind == "xgbooster":
            import xgboost as _xgb

            proba = np.asarray(payload.predict(_xgb.DMatrix(X)), dtype=np.float64)
            if proba.ndim == 1:
                proba = proba.reshape(1, -1)
        elif kind == "numpy_mlp":
            proba = self._numpy_mlp_probs(payload, X)
        elif kind == "forest":
            proba = self._forest_probs(payload, X[0].astype(np.float64))
        elif kind == "adaboost":
            proba = self._adaboost_probs(payload, X[0].astype(np.float64))
        else:
            proba = np.asarray(payload.predict_proba(X), dtype=np.float64)
        out = np.zeros((X.shape[0], 3), dtype=np.float64)
        for k in range(3):
            src = int(class_idx[k])
            if src >= 0:
                out[:, k] = proba[:, src]
        s = out.sum()
        if s <= 0 or not np.isfinite(s):
            return np.full((X.shape[0], 3), 1.0 / 3.0)
        return out / out.sum(axis=1, keepdims=True)

    def update(self, window, now) -> int:
        try:
            X = self._row_features(window)
            combined = np.zeros((1, 3), dtype=np.float64)
            for (_, kind, payload, class_idx), w, temp in zip(
                    self.members, self.weights, self.temperatures):
                if w <= 0:
                    continue
                probs = self._member_probs(kind, payload, class_idx, X)
                if temp != 1.0:  # per-member temperature (fitted on OOF)
                    probs = np.clip(probs, 1e-12, None) ** (1.0 / float(temp))
                    probs = probs / probs.sum(axis=1, keepdims=True)
                combined += float(w) * probs
            adjusted = np.log(np.clip(combined, 1e-12, None)) + self.offsets
            return int(LABELS[int(np.argmax(adjusted))])
        except Exception:
            return int(self.fallback_label)
