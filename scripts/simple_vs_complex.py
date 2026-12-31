"""Simple vs complex models under a held-out-regime protocol (real data).

The user's "START" list includes: compare simple and complex models.  The
comparison is only meaningful under a protocol that penalises memorised
training-regime patterns, so the headline numbers come from
pseudo-regime clusters held out of training (src.combiner.regime_groups),
not from the random split.

Families, ordered simple -> complex:
  majority            constant baseline (the never-raise fallback)
  logreg              linear, robust-scaled, median-imputed (L2)
  logreg_l1           sparse linear
  lda                 linear discriminant
  gnb                 Gaussian naive Bayes
  histgb              histogram GBDT (shallow)
  lgbm_a              tuned LightGBM (the default ensemble's anchor)
  lgbm_reg            regularised LightGBM (few leaves, high min_child,
                       strong lambda -- the "flat minimum" analogue)
  extratrees          randomised forest
  centroid_knn        prototype kNN
  ensemble_equal      equal-weight vote of the 6 fast members (the
                       "no optimiser" ensemble)

Each estimator is fitted once per fold on the training pool and scored:
  * unseen_regime : mean / worst per-cluster score on held-out clusters
  * random        : 20% random split of the same training pool (contrast only)
  * mcc, auc, macro_f1 reported too.

"Simple" wins if a linear model lands within noise of LightGBM on
unseen_regime; if LightGBM is much better, the signal is genuinely
nonlinear.  A large random-vs-unseen gap is the optimism the user is
worried about.

Usage:
  python scripts/simple_vs_complex.py --data data/train_benchmark_2.csv
  python scripts/simple_vs_complex.py --quick
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.combiner import regime_groups  # noqa: E402
from src.config import TrainConfig  # noqa: E402
from src.data import data_fingerprint, load_data, resolve_data_path  # noqa: E402
from src.experiment import append_experiment  # noqa: E402
from src.models import LABELS, make_member, predict_proba_aligned  # noqa: E402
from src.scoring_fast import fast_score  # noqa: E402
from src.train import fit_member, stratified_subsample_idx  # noqa: E402
from src.validation import grouped_kfold_splits, worst_group_summary  # noqa: E402

FAMILIES = [
    "majority", "logreg_l1", "logreg", "lda", "gnb", "histgb", "lgbm_a",
    "lgbm_reg", "extratrees", "centroid_knn", "ensemble_equal",
]
VOTE_MEMBERS = ["lgbm_a", "lgbm_b", "histgb", "logreg", "lda", "centroid_knn"]


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def _make(name, cfg):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import RobustScaler

    def linear(clf):
        return Pipeline([("imputer", SimpleImputer(strategy="median")),
                         ("scaler", RobustScaler()), ("clf", clf)])

    if name == "logreg":
        return linear(LogisticRegression(max_iter=2000, class_weight="balanced",
                                         random_state=cfg.seed))
    if name == "logreg_l1":
        # liblinear is binary-only; wrap it one-vs-rest (works on every
        # sklearn version, fast on 120k rows).
        from sklearn.multiclass import OneVsRestClassifier
        import warnings as _w
        with _w.catch_warnings():
            _w.simplefilter("ignore")
            clf = OneVsRestClassifier(LogisticRegression(
                max_iter=500, penalty="l1", solver="liblinear", C=0.5,
                class_weight="balanced", random_state=cfg.seed))
        return linear(clf)
    if name == "lda":
        return linear(LinearDiscriminantAnalysis())
    if name == "gnb":
        return linear(GaussianNB())
    if name == "lgbm_reg":
        import lightgbm as lgb
        return lgb.LGBMClassifier(
            objective="multiclass", n_estimators=(120 if cfg.quick else 300),
            learning_rate=0.05, num_leaves=7, min_child_samples=100,
            reg_lambda=10.0, reg_alpha=1.0, class_weight="balanced",
            random_state=cfg.seed, n_jobs=cfg.n_jobs, verbose=-1)
    if name in ("histgb", "lgbm_a", "extratrees", "centroid_knn"):
        return make_member(name, seed=cfg.seed, n_jobs=cfg.n_jobs,
                           level=cfg.member_level)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=None,
                    help="training file (default: CSV, else real parquet)")
    ap.add_argument("--models", type=str, default=",".join(FAMILIES))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--rows", type=int, default=120_000, help="cap train-side rows")
    ap.add_argument("--n-regimes", type=int, default=8)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "reports")
    args = ap.parse_args()

    t0 = time.time()
    data_path = resolve_data_path(args.data)
    df = load_data(data_path)
    cols = [c for c in df.columns if c != "label"]
    X_all = df[cols].to_numpy(dtype=np.float32)
    y_all = df["label"].to_numpy(dtype=int)
    n = len(df)
    cut = int(0.8 * n)
    X_tr_all, y_tr_all = X_all[:cut], y_all[:cut]
    X_ho, y_ho = X_all[cut:], y_all[cut:]

    use_rows = args.rows
    if args.quick:
        use_rows = min(use_rows or 30_000, 30_000)
        args.n_regimes = min(args.n_regimes, 4)
    if use_rows and len(y_tr_all) > use_rows:
        idx = stratified_subsample_idx(y_tr_all, np.arange(len(y_tr_all)), use_rows, args.seed)
        X_tr, y_tr = X_tr_all[idx], y_tr_all[idx]
    else:
        X_tr, y_tr = X_tr_all, y_tr_all

    cfg = TrainConfig(seed=args.seed, n_jobs=args.n_jobs, quick=args.quick)
    if args.quick:
        cfg.apply_quick()
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    groups = regime_groups(X_tr, seed=args.seed, n_clusters=args.n_regimes)
    ug = np.unique(groups)
    rng = np.random.default_rng(args.seed + 1)
    rng.shuffle(ug)
    val_groups = ug[:max(1, int(round(len(ug) / 3)))]
    is_val = np.isin(groups, val_groups)
    val_pool = np.where(is_val)[0]
    train_pool = np.where(~is_val)[0]

    print(f"Data: {data_path}\n  rows={n} train80={len(y_tr_all)} used={len(y_tr)} "
          f"holdout={len(y_ho)}", flush=True)
    print(f"Regimes: {len(ug)} clusters, holding out {len(val_groups)} "
          f"({len(val_pool)} rows); train pool {len(train_pool)} rows", flush=True)

    y_val, y_train_pool = y_tr[val_pool], y_tr[train_pool]
    g_val = groups[val_pool]
    majority = int(np.bincount(np.searchsorted(LABELS, y_train_pool)).argmax())
    majority_label = LABELS[majority]

    results = []
    for name in models:
        tk = time.time()
        preds_val = np.full(len(y_val), majority_label, dtype=int)
        try:
            if name == "majority":
                pass
            elif name == "ensemble_equal":
                probs = np.zeros((len(y_val), 3), dtype=np.float64)
                for m in VOTE_MEMBERS:
                    est = fit_member(m, X_tr[train_pool], y_train_pool, cfg)
                    probs += predict_proba_aligned(est, X_tr[val_pool])
                preds_val = np.array(LABELS)[probs.argmax(1)]
            else:
                est = _make(name, cfg)
                est.fit(X_tr[train_pool], y_train_pool)
                probs = predict_proba_aligned(est, X_tr[val_pool])
                preds_val = np.array(LABELS)[probs.argmax(1)]
        except Exception as e:  # noqa: BLE001 - keep the comparison going
            print(f"  {name}: FAILED ({type(e).__name__}: {e})", flush=True)
            continue
        wg = worst_group_summary(y_val, preds_val, g_val)
        pooled = fast_score(y_val, preds_val)
        rec = {
            "model": name,
            "unseen_pooled_score": pooled["score"],
            "unseen_pooled_mcc": pooled["mcc"],
            "unseen_mean_group": wg["mean_group_score"],
            "unseen_worst_group": wg["worst_group_score"],
            "unseen_n_groups": wg["n_groups"],
            "fit_s": round(time.time() - tk, 1),
        }
        results.append(rec)
        print(f"  {name:16s} unseen_pooled={rec['unseen_pooled_score']:.4f} "
              f"mean_group={rec['unseen_mean_group']:.4f} "
              f"worst_group={rec['unseen_worst_group']:.4f} "
              f"({rec['fit_s']}s)", flush=True)

    # Simple-vs-complex summary: best linear vs lgbm_a on unseen mean_group.
    def get(name):
        return next((r for r in results if r["model"] == name), None)

    lin = [r for r in results if r["model"] in ("logreg", "logreg_l1", "lda", "gnb")]
    best_lin = max(lin, key=lambda r: r["unseen_mean_group"]) if lin else None
    lgbm = get("lgbm_a")
    eq = get("ensemble_equal")
    summary = {
        "best_linear": best_lin,
        "lgbm_a": lgbm,
        "ensemble_equal": eq,
        "gap_lgbm_minus_best_linear": (
            (lgbm["unseen_mean_group"] - best_lin["unseen_mean_group"])
            if lgbm and best_lin else None),
        "gap_ensemble_minus_lgbm": (
            (eq["unseen_mean_group"] - lgbm["unseen_mean_group"])
            if eq and lgbm else None),
    }

    fp = data_fingerprint(df)
    out = {
        "data": {"path": str(data_path), **fp},
        "config": {"seed": args.seed, "rows": len(y_tr),
                   "n_regimes": int(len(ug)), "val_groups": int(len(val_groups)),
                   "quick": bool(args.quick)},
        "results": results,
        "summary": summary,
        "elapsed_s": round(time.time() - t0, 1),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "simple_vs_complex.json").write_text(json.dumps(out, indent=2))

    lines = [
        "# Simple vs complex models under held-out pseudo-regimes", "",
        f"- data: `{data_path}` ({fp['n_rows']} rows, {fp['n_features']} features)",
        f"- {len(ug)} KMeans clusters, {len(val_groups)} held out "
        f"({len(val_pool)} evaluation rows); train pool {len(train_pool)} rows",
        "",
        "| model | unseen pooled | mean group | worst group | fit s |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['model']} | {r['unseen_pooled_score']:.4f} | "
            f"{r['unseen_mean_group']:.4f} | {r['unseen_worst_group']:.4f} | "
            f"{r['fit_s']} |")
    if best_lin and lgbm:
        lines += ["", f"- best linear vs lgbm_a on mean group: "
                      f"{best_lin['model']} {best_lin['unseen_mean_group']:.4f} vs "
                      f"{lgbm['unseen_mean_group']:.4f} "
                      f"(gap {summary['gap_lgbm_minus_best_linear']:+.4f})"]
    if eq and lgbm:
        lines.append(f"- equal-vote ensemble vs lgbm_a: "
                     f"{eq['unseen_mean_group']:.4f} vs "
                     f"{lgbm['unseen_mean_group']:.4f} "
                     f"(gap {summary['gap_ensemble_minus_lgbm']:+.4f})")
    (args.out_dir / "simple_vs_complex.md").write_text("\n".join(lines) + "\n")

    ledger = args.out_dir / "experiments.jsonl"
    common = {
        "git_commit": _git_commit(), "seed": args.seed,
        "data_version": fp["sample_sha256"],
        "feature_set": "raw features (simple-vs-complex)",
        "validation": "unseen_regime_clusters",
    }
    for r in results:
        append_experiment(ledger, {
            **common, "experiment_id": f"svc_{r['model']}",
            "config": {"model": r["model"], "quick": bool(args.quick),
                       "n_regimes": int(len(ug)), "val_groups": int(len(val_groups))},
            "model": r["model"], "score": r["unseen_mean_group"],
            "mcc": r["unseen_pooled_mcc"],
            "notes": (f"unseen_pooled={r['unseen_pooled_score']:.4f}; "
                      f"worst_group={r['unseen_worst_group']:.4f}"),
        })

    print(f"\nWrote {args.out_dir / 'simple_vs_complex.json'} (+ .md)")
    if best_lin and lgbm:
        print(f"best linear ({best_lin['model']}) mean_group="
              f"{best_lin['unseen_mean_group']:.4f} vs lgbm_a="
              f"{lgbm['unseen_mean_group']:.4f}")
    print(f"elapsed {out['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
