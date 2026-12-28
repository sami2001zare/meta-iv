"""Within-training distribution-shift diagnostics (no hidden data needed).

The hidden test is a separate period, but the training file itself
contains regime heterogeneity we can measure: cluster rows into
pseudo-regimes (src.combiner.regime_groups) and quantify, per feature
and per regime,

  * label prevalence per regime (label-shift exposure),
  * Population Stability Index (PSI) of each feature vs the pooled
    distribution (top unstable features per regime),
  * two-sample Kolmogorov-Smirnov statistic per feature,
  * standardized mean drift per feature,
  * feature-correlation stability (Frobenius distance between the
    pooled correlation matrix and each regime's, on a subsample).

Features that are unstable across *training* regimes are prime
suspects for brittleness in a future period; features whose
conditional relationship (per-regime univariate AUC) flips sign are
stronger suspects still.  This script only measures X-side and
prevalence stability -- conditional (concept) drift cannot be
measured without target-period labels, and pseudo-regimes are
proxies, not true periods.  Treat outputs as hypotheses ranked by
evidence strength, not proof.

Usage:
  python scripts/analyze_shift.py --data data/data_snappy.parquet
      [--out-dir reports] [--seed 42] [--n-clusters 16]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.combiner import regime_groups  # noqa: E402

LABELS = [-1, 0, 1]


def psi_score(expected, actual, quantiles=10, eps=1e-4):
    """Population Stability Index of actual vs expected (1-D)."""
    expected = np.asarray(expected, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    expected = expected[np.isfinite(expected)]
    actual = actual[np.isfinite(actual)]
    if len(expected) == 0 or len(actual) == 0:
        return 0.0
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, quantiles + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e_counts, _ = np.histogram(expected, bins=edges)
    a_counts, _ = np.histogram(actual, bins=edges)
    e_pct = (e_counts + eps) / (e_counts + eps).sum()
    a_pct = (a_counts + eps) / (a_counts + eps).sum()
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def _wasserstein(a, b):
    """1-Wasserstein distance on finite values (0.0 if either side empty)."""
    from scipy.stats import wasserstein_distance
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return 0.0
    return float(wasserstein_distance(a, b))


def _top_k(values, names, k=15):
    order = np.argsort(np.asarray(values))[::-1][:k]
    return [{"feature": str(names[i]), "value": float(values[i])} for i in order]


def analyze(X, y, feature_names, *, seed=42, n_clusters=16, ks_subsample=8000):
    from scipy.stats import ks_2samp

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    groups = regime_groups(X, seed=seed, n_clusters=n_clusters)
    uniq = sorted(np.unique(groups).tolist())
    d = X.shape[1]

    prevalence = {}
    for g in uniq:
        m = groups == g
        prevalence[str(int(g))] = {
            str(lab): float(np.mean(y[m] == lab)) for lab in LABELS}
        prevalence[str(int(g))]["n"] = int(m.sum())

    psi_max = np.zeros(d)
    ks_max = np.zeros(d)
    ws_max = np.zeros(d)
    drift_max = np.zeros(d)
    mu_all = np.nanmean(X, axis=0)
    sd_all = np.nanstd(X, axis=0)
    sd_all = np.where(sd_all > 0, sd_all, 1.0)
    for g in uniq:
        m = groups == g
        if m.sum() < 50:
            continue
        pos = np.where(m)[0]
        pos_s = rng.choice(pos, size=min(ks_subsample, len(pos)), replace=False)
        rest = np.setdiff1d(np.arange(len(X)), pos)
        rest_s = rng.choice(rest, size=min(ks_subsample, len(rest)), replace=False)
        for j in range(d):
            col_g = X[pos_s, j]
            psi_max[j] = max(psi_max[j], psi_score(X[:, j], col_g))
            ks_max[j] = max(ks_max[j], float(ks_2samp(
                col_g[np.isfinite(col_g)], X[rest_s, j][np.isfinite(X[rest_s, j])]).statistic))
            ws_max[j] = max(ws_max[j], _wasserstein(col_g, X[rest_s, j]))
            drift_max[j] = max(drift_max[j],
                               abs(float(np.nanmean(col_g) - mu_all[j])) / sd_all[j])

    # Correlation stability on a subsample (pooled vs per-regime).
    sub = rng.choice(len(X), size=min(20000, len(X)), replace=False)
    Xs = np.where(np.isfinite(X[sub]), X[sub], np.nan)
    med = np.nanmedian(Xs, axis=0)
    Xs = np.where(np.isfinite(Xs), Xs, med)
    corr_all = np.corrcoef(Xs, rowvar=False)
    corr_drift = {}
    g_sub = groups[sub]
    for g in uniq:
        m = g_sub == g
        if m.sum() < 200:
            continue
        cg = np.corrcoef(Xs[m], rowvar=False)
        diff = np.nan_to_num(cg - corr_all)
        corr_drift[str(int(g))] = float(np.sqrt(np.mean(diff ** 2)))

    return {
        "n_rows": int(len(X)), "n_features": int(d),
        "n_regimes": len(uniq),
        "label_prevalence_pooled": {
            str(lab): float(np.mean(y == lab)) for lab in LABELS},
        "label_prevalence_by_regime": prevalence,
        "psi_max_over_regimes_top": _top_k(psi_max, feature_names),
        "ks_max_over_regimes_top": _top_k(ks_max, feature_names),
        "mean_drift_max_over_regimes_top": _top_k(drift_max, feature_names),
        "correlation_rms_drift_by_regime": corr_drift,
        "psi_median_all_features": float(np.median(psi_max)),
        "ks_median_all_features": float(np.median(ks_max)),
        "wasserstein_max_over_regimes_top": _top_k(ws_max, feature_names),
        "wasserstein_median_all_features": float(np.median(ws_max)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=ROOT / "data/data_snappy.parquet")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "reports")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-clusters", type=int, default=16)
    args = ap.parse_args()

    if str(args.data).endswith(".parquet"):
        df = pd.read_parquet(args.data)
    else:
        df = pd.read_csv(args.data)
    cols = [c for c in df.columns if c != "label"]
    X = df[cols].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy(dtype=int)
    result = analyze(X, y, cols, seed=args.seed, n_clusters=args.n_clusters)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "shift_analysis.json").write_text(json.dumps(result, indent=2))
    lines = [
        "# Distribution-shift diagnostics (within training file)",
        "",
        f"- rows={result['n_rows']} features={result['n_features']} "
        f"pseudo-regimes={result['n_regimes']}",
        f"- pooled prevalence: {result['label_prevalence_pooled']}",
        f"- median max-PSI over features: {result['psi_median_all_features']:.3f}",
        f"- median max-KS over features: {result['ks_median_all_features']:.3f}",
        f"- median max-Wasserstein over features: "
        f"{result['wasserstein_median_all_features']:.3f}",
        "",
        "## Label prevalence by regime",
    ]
    for g, prev in result["label_prevalence_by_regime"].items():
        lines.append(f"- regime {g}: n={prev['n']} "
                     + " ".join(f"P(y={lab})={prev[lab]:.3f}" for lab in ("-1", "0", "1")))
    for title, key in [
        ("## Most PSI-unstable features (max over regimes)", "psi_max_over_regimes_top"),
        ("## Largest KS statistics (max over regimes)", "ks_max_over_regimes_top"),
        ("## Largest Wasserstein distances (max over regimes)",
         "wasserstein_max_over_regimes_top"),
        ("## Largest standardized mean drift (max over regimes)",
         "mean_drift_max_over_regimes_top"),
    ]:
        lines.append("")
        lines.append(title)
        for row in result[key]:
            lines.append(f"- {row['feature']}: {row['value']:.3f}")
    lines.append("")
    lines.append("## Correlation RMS drift by regime (vs pooled)")
    for g, v in result["correlation_rms_drift_by_regime"].items():
        lines.append(f"- regime {g}: {v:.4f}")
    (args.out_dir / "shift_analysis.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
