"""Row-wise feature engineering (Cookbook-inspired, leakage-safe).

Recipes adapted from
https://github.com/solegalli/Python-Feature-Engineering-Cookbook-Third-Edition
to the Benchmark-2 contract (single shuffled row per prediction):

  ch01 missing data      -> median imputation (fitted) + missing indicators
  ch03 transformations   -> signed-log1p for strongly skewed columns
  ch05 outliers          -> winsorization: clip to fitted quantiles
  ch07 scaling           -> handled inside linear members (RobustScaler)
  ch08 feature creation  -> |x|, squares, row aggregates, pairwise
                            products/ratios screened by class separation

Every transform is a pure function of one row plus fitted training
statistics, so batch transform == row-by-row transform (tested).

The module-level :func:`transform_array` is intentionally dependency-light
(numpy only) and is mirrored verbatim in ``submission/model.py`` so the
packaged model needs no ``src`` import.  A parity test guards the mirror.
"""
from __future__ import annotations

import warnings

import numpy as np

LABELS = [-1, 0, 1]
EPS_DENOM = 1e-3
PAIR_CLIP = 100.0


def _as_float32(X) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def transform_array(X, params: dict) -> np.ndarray:
    """Apply fitted row-wise transforms. ``X``: (n, p) raw features."""
    X = _as_float32(X)
    lo = np.asarray(params["clip_lo"], dtype=np.float32)
    hi = np.asarray(params["clip_hi"], dtype=np.float32)
    med = np.asarray(params["medians"], dtype=np.float32)

    # inf -> NaN (then imputed); NaN survives np.clip, so clip first works.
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
            prods[:, k] = np.clip(xi * xj, -PAIR_CLIP, PAIR_CLIP)
            denom = np.sign(xj) * np.maximum(np.abs(xj), EPS_DENOM)
            denom = np.where(denom == 0, EPS_DENOM, denom)
            ratios[:, k] = np.clip(xi / denom, -PAIR_CLIP, PAIR_CLIP)
        blocks.append(np.nan_to_num(prods))
        blocks.append(np.nan_to_num(ratios))

    return np.concatenate(blocks, axis=1).astype(np.float32)


def _moment_skew(col: np.ndarray) -> float:
    c = col.astype(np.float64)
    m = c.mean()
    d = c - m
    m2 = float(np.mean(d * d))
    if m2 <= 0:
        return 0.0
    m3 = float(np.mean(d * d * d))
    return m3 / (m2 ** 1.5)


class RowFeatureBuilder:
    """Fits clipping/imputation statistics and interaction screen on train."""

    def __init__(
        self,
        clip_lo_q: float = 0.001,
        clip_hi_q: float = 0.999,
        skew_threshold: float = 1.0,
        use_missing_indicators: bool = True,
        use_abs: bool = True,
        use_signed_log: bool = True,
        use_squares: bool = False,
        use_row_aggs: bool = True,
        use_interactions: bool = True,
        n_interaction_pairs: int = 24,
        pair_screen_rows: int = 60_000,
        seed: int = 42,
    ):
        self.clip_lo_q = clip_lo_q
        self.clip_hi_q = clip_hi_q
        self.skew_threshold = skew_threshold
        self.use_missing_indicators = use_missing_indicators
        self.use_abs = use_abs
        self.use_signed_log = use_signed_log
        self.use_squares = use_squares
        self.use_row_aggs = use_row_aggs
        self.use_interactions = use_interactions
        self.n_interaction_pairs = n_interaction_pairs
        self.pair_screen_rows = pair_screen_rows
        self.seed = seed
        self.params_: dict | None = None

    # -- fitting ---------------------------------------------------------
    def fit(self, X, y=None, feature_names=None):
        X32 = _as_float32(X)
        n, p = X32.shape
        Xc = np.where(np.isfinite(X32), X32, np.float32(np.nan))

        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            medians = np.nanmedian(Xc, axis=0)
            lo = np.nanquantile(Xc, self.clip_lo_q, axis=0)
            hi = np.nanquantile(Xc, self.clip_hi_q, axis=0)
        medians = np.nan_to_num(medians.astype(np.float64), nan=0.0)
        lo = np.nan_to_num(lo.astype(np.float64), nan=-1e12)
        hi = np.nan_to_num(hi.astype(np.float64), nan=1e12)
        # Guard lo <= hi (degenerate columns).
        hi = np.maximum(hi, lo)

        clipped = np.clip(Xc, lo.astype(np.float32), hi.astype(np.float32))
        base = np.where(np.isnan(clipped), medians.astype(np.float32), clipped)

        skews = np.array([_moment_skew(base[:, j]) for j in range(p)])
        skewed_cols = [int(j) for j in np.where(np.abs(skews) > self.skew_threshold)[0]]
        missing_cols = [int(j) for j in np.where(np.isnan(Xc).any(axis=0))[0]]

        pairs: list[tuple[int, int]] = []
        if self.use_interactions and y is not None and self.n_interaction_pairs > 0 and p >= 2:
            pairs = self._screen_pairs(base, np.asarray(y), n)

        self.params_ = {
            "clip_lo": lo,
            "clip_hi": hi,
            "medians": medians,
            "missing_cols": missing_cols,
            "skewed_cols": skewed_cols,
            "pairs": [(int(i), int(j)) for i, j in pairs],
            "col_names": list(feature_names) if feature_names is not None else None,
            "flags": {
                "use_missing_indicators": bool(self.use_missing_indicators),
                "use_abs": bool(self.use_abs),
                "use_signed_log": bool(self.use_signed_log),
                "use_squares": bool(self.use_squares),
                "use_row_aggs": bool(self.use_row_aggs),
                "use_interactions": bool(self.use_interactions),
            },
            "skews": skews,
        }
        return self

    def _screen_pairs(self, base: np.ndarray, y: np.ndarray, n: int):
        """Rank i<j pairs by eta^2 of (x_i * x_j) across the 3 classes.

        Optimized with Gram matrices: the per-class sums of x_i*x_j are
        exactly the upper triangle of each class Gram matrix B_c^T B_c,
        and sum((x_i*x_j)^2) is the Gram of B^2.  A handful of BLAS
        matmuls replace ~p^2/2 Python-loop iterations (identical eta^2).
        """
        rng = np.random.default_rng(self.seed)
        if n > self.pair_screen_rows:
            idx = rng.choice(n, size=self.pair_screen_rows, replace=False)
            idx.sort()
            B = base[idx]
            yy = y[idx]
        else:
            B, yy = base, y
        codes = np.searchsorted(np.asarray(LABELS), yy)
        if codes.min() < 0 or codes.max() > 2:
            return []
        m, p = B.shape
        B64 = B.astype(np.float64)
        counts = np.bincount(codes, minlength=3).astype(np.float64)
        # Between-class SS for every pair at once:
        # between = sum_c S_c^2/count_c - S_total^2/m, with S_c the
        # class Gram matrices and S_total their sum.
        between = np.zeros((p, p), dtype=np.float64)
        total_sums = np.zeros((p, p), dtype=np.float64)
        for c in range(3):
            Bc = B64[codes == c]
            if len(Bc) == 0 or counts[c] == 0:
                continue
            gram_c = Bc.T @ Bc
            total_sums += gram_c
            between += (gram_c ** 2) / counts[c]
        between -= (total_sums ** 2) / m
        # Total SS: sum((x_i x_j)^2) - S_total^2/m, from the Gram of B^2.
        B2 = B64 * B64
        total_ss = (B2.T @ B2) - (total_sums ** 2) / m
        with np.errstate(divide="ignore", invalid="ignore"):
            eta2 = np.where(total_ss > 0, between / np.where(total_ss > 0, total_ss, 1.0), 0.0)
        iu = np.triu_indices(p, k=1)
        vals = eta2[iu]
        top = np.argsort(vals)[::-1][: self.n_interaction_pairs]
        return [(int(iu[0][t]), int(iu[1][t])) for t in top]

    def refit_values_only(self, X):
        """Refit lo/hi/medians on new data, freeze column structure.

        Used for the final full-data refit: freezing skewed/missing/pair
        structure keeps candidate-column layout (and therefore the GA
        feature mask) valid.
        """
        assert self.params_ is not None
        X32 = _as_float32(X)
        Xc = np.where(np.isfinite(X32), X32, np.float32(np.nan))
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            medians = np.nanmedian(Xc, axis=0)
            lo = np.nanquantile(Xc, self.clip_lo_q, axis=0)
            hi = np.nanquantile(Xc, self.clip_hi_q, axis=0)
        new = dict(self.params_)
        new["medians"] = np.nan_to_num(medians.astype(np.float64), nan=0.0)
        lo = np.nan_to_num(lo.astype(np.float64), nan=-1e12)
        hi = np.nan_to_num(hi.astype(np.float64), nan=1e12)
        new["clip_lo"] = lo
        new["clip_hi"] = np.maximum(hi, lo)
        self.params_ = new
        return self

    # -- transform / names ------------------------------------------------
    def transform(self, X) -> np.ndarray:
        assert self.params_ is not None, "builder not fitted"
        return transform_array(X, self.params_)

    def feature_names(self) -> list[str]:
        assert self.params_ is not None
        prm = self.params_
        names_src = prm.get("col_names") or []
        p = len(prm["medians"])
        base_names = [names_src[j] if j < len(names_src) else f"f{j}" for j in range(p)]
        names = list(base_names)
        if prm["flags"].get("use_missing_indicators") and prm.get("missing_cols"):
            names += [f"miss::{base_names[j]}" for j in prm["missing_cols"]]
        if prm["flags"].get("use_abs"):
            names += [f"abs::{b}" for b in base_names]
        if prm["flags"].get("use_signed_log") and prm.get("skewed_cols"):
            names += [f"slog::{base_names[j]}" for j in prm["skewed_cols"]]
        if prm["flags"].get("use_squares"):
            names += [f"sq::{b}" for b in base_names]
        if prm["flags"].get("use_row_aggs"):
            names += [
                "agg::row_mean", "agg::row_std", "agg::row_min", "agg::row_max",
                "agg::row_median", "agg::row_q25", "agg::row_q75",
                "agg::frac_positive", "agg::mean_abs",
            ]
        if prm.get("pairs") and prm["flags"].get("use_interactions"):
            names += [f"prod::{base_names[i]}*{base_names[j]}" for i, j in prm["pairs"]]
            names += [f"ratio::{base_names[i]}/{base_names[j]}" for i, j in prm["pairs"]]
        return names
