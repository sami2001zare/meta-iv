"""Lightweight EDA summary (JSON + markdown), safe on 300k x 118 frames."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def summarize_dataframe(df: pd.DataFrame, label_col="label") -> dict:
    feature_cols = [c for c in df.columns if c != label_col]
    summary: dict = {
        "n_rows": int(len(df)),
        "n_features": int(len(feature_cols)),
        "feature_columns_sample": feature_cols[:10],
    }
    if label_col in df.columns:
        vc = df[label_col].value_counts(dropna=False)
        summary["label_counts"] = {str(k): int(v) for k, v in vc.items()}
        total = float(vc.sum())
        summary["label_fractions"] = {
            str(k): float(v / total) if total > 0 else 0.0 for k, v in vc.items()
        }
    miss_frac = df[feature_cols].isna().mean()
    summary["cols_with_any_missing"] = int((miss_frac > 0).sum())
    summary["cols_with_gt5pct_missing"] = int((miss_frac > 0.05).sum())
    summary["mean_missing_frac"] = float(miss_frac.mean())
    summary["top_missing"] = {
        str(k): float(v) for k, v in miss_frac.sort_values(ascending=False).head(10).items()
    }
    inf_counts = {}
    const_cols = []
    for c in feature_cols:
        vals = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64)
        n_inf = int(np.isinf(vals).sum())
        if n_inf:
            inf_counts[str(c)] = n_inf
        finite = vals[np.isfinite(vals)]
        if len(finite) and float(np.std(finite)) == 0.0:
            const_cols.append(str(c))
    summary["cols_with_inf"] = inf_counts
    summary["constant_cols"] = const_cols
    desc = df[feature_cols].apply(pd.to_numeric, errors="coerce").describe().T
    summary["feature_scale_sample"] = {
        str(k): {
            "mean": float(desc.loc[k, "mean"]),
            "std": float(desc.loc[k, "std"]),
            "min": float(desc.loc[k, "min"]),
            "max": float(desc.loc[k, "max"]),
        }
        for k in list(desc.index[:5])
    }
    return summary


def write_eda(df, out_path) -> dict:
    summary = summarize_dataframe(df)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    md = [
        "# EDA summary", "",
        f"- Rows: {summary['n_rows']}; features: {summary['n_features']}",
        f"- Label counts: {summary.get('label_counts')}",
        f"- Columns with any missing: {summary['cols_with_any_missing']}; "
        f">5% missing: {summary['cols_with_gt5pct_missing']}; "
        f"mean missing frac {summary['mean_missing_frac']:.4f}",
        f"- Columns containing inf: {len(summary['cols_with_inf'])}",
        f"- Constant columns: {summary['constant_cols']}",
        "", "Top missing columns:", "",
    ]
    for k, v in summary["top_missing"].items():
        md.append(f"- `{k}`: {v:.3f}")
    (out_path.with_suffix(".md")).write_text("\n".join(md) + "\n")
    return summary
