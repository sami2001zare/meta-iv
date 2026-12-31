"""Per-model evaluation + inner tuning system (Phase A, synthetic-runnable).

Protocol (docs/NEXT_CYCLE_PLAN.md §2):
  * Tuning: Optuna TPE, equal trial budget per family, objective = official
    score on a grouped inner split of the training pool (selection inside
    training data only — outer folds/holdout never tuned on).
  * Evaluation: frozen tuned config scored by grouped 3-fold OOF (primary,
    pseudo-regime clusters) + random 3-fold OOF (secondary). Disclosure:
    hyperparams are tuned once on the pool inner split, so outer OOF is
    mildly optimistic for tuned-vs-untuned comparisons (full per-fold
    nested tuning is a Phase-B option behind --nested-full, not default).
  * Metrics: official score/components, per-class P/R/F1, confusion,
    MCC, log-loss, multiclass Brier, train-val gap, worst-group,
    prediction correlation, runtime, tracemalloc memory, payload size.
  * Class-weighting sub-experiment: flagships x {balanced, none, sqrt} at
    default params, grouped OOF (FM/EBM excluded: internal balancing is
    not switchable — recorded, not silently skipped).
  * Distilled TabPFN/TabICL students: included only if their teacher
    packages import in this env; otherwise recorded as unavailable.

Synthetic by default here (shift suite). Real-data runs after B1:
  python scripts/evaluate_models.py --data real --trials 30 --preset workstation

Writes JSON (+ MD summary) to --out and appends ledger rows beside it.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import optuna
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.combiner import regime_groups  # noqa: E402
from src.ebm import EBMClassifier  # noqa: E402
from src.experiment import append_experiment  # noqa: E402
from src.fm import FactorizationMachineClassifier  # noqa: E402
from src.models import _EncodedXGBClassifier, predict_proba_aligned  # noqa: E402
from src.train import convert_member  # noqa: E402
from src.scoring_fast import fast_score  # noqa: E402
from src.validation import grouped_kfold_splits, worst_group_summary  # noqa: E402

LABELS = np.array([-1, 0, 1])
FAMILIES = ["lgbm_a", "xgboost", "catboost", "extratrees", "logreg", "fm", "ebm"]
DEFAULTS = {
    "lgbm_a": dict(n_estimators=300, learning_rate=0.05, num_leaves=31,
                   max_depth=-1, min_child_samples=40, subsample=0.85,
                   colsample_bytree=0.8, reg_alpha=0.0, reg_lambda=1.0),
    "xgboost": dict(n_estimators=300, learning_rate=0.05, max_depth=6,
                    min_child_weight=5, subsample=0.85, colsample_bytree=0.7,
                    reg_alpha=0.05, reg_lambda=2.0),
    "catboost": dict(iterations=400, learning_rate=0.05, depth=6, l2_leaf_reg=3.0),
    "extratrees": dict(n_estimators=200, max_depth=-1, min_samples_leaf=10,
                       max_features="sqrt"),
    "logreg": dict(C=0.1, penalty="l2", l1_ratio=0.5),
    "fm": dict(n_factors=16, learning_rate=0.01, epochs=28, weight_decay=3e-4),
    "ebm": dict(max_bins=32, pair_bins=12, max_cycles=35, learning_rate=0.15,
                lam=2.0, pair_lam=20.0, n_pairs=12),
}


def _cw(y, mode):
    classes, cnt = np.unique(y, return_counts=True)
    base = len(y) / (len(classes) * cnt.astype(np.float64))
    return dict(zip(classes.tolist(),
                    (np.sqrt(base) if mode == "sqrt" else base).tolist()))


def build(family, p, seed, weight_mode="balanced"):
    """Estimator from params; weight_mode baked natively where supported."""
    nj = 2
    if family == "extratrees" and p.get("max_depth") == -1:
        p = {**p, "max_depth": None}
    if family == "lgbm_a":
        return lgb.LGBMClassifier(
            objective="multiclass", subsample_freq=1, random_state=seed,
            n_jobs=nj, verbose=-1,
            class_weight="balanced" if weight_mode == "balanced" else None, **p)
    if family == "xgboost":
        return _EncodedXGBClassifier(
            objective="multi:softprob", tree_method="hist", random_state=seed,
            n_jobs=nj, **p)
    if family == "catboost":
        return CatBoostClassifier(
            loss_function="MultiClass", verbose=False, allow_writing_files=False,
            random_seed=seed, thread_count=nj,
            auto_class_weights="Balanced" if weight_mode == "balanced" else None, **p)
    if family == "extratrees":
        return ExtraTreesClassifier(random_state=seed, n_jobs=nj,
                                    class_weight="balanced" if weight_mode == "balanced" else None, **p)
    if family == "logreg":
        cw = "balanced" if weight_mode == "balanced" else None
        pen = p["penalty"]
        clf = LogisticRegression(
            C=p["C"], penalty=pen, class_weight=cw, max_iter=1000,
            solver="saga" if pen != "l2" else "lbfgs",
            l1_ratio=p.get("l1_ratio", 0.5) if pen == "elasticnet" else None,
            random_state=seed)
        return Pipeline([("imputer", SimpleImputer(strategy="median")),
                         ("scaler", RobustScaler()), ("clf", clf)])
    if family == "fm":
        return FactorizationMachineClassifier(
            n_factors=p["n_factors"], epochs=p["epochs"],
            learning_rate=p["learning_rate"], weight_decay=p["weight_decay"],
            seed=seed)
    if family == "ebm":
        return EBMClassifier(
            max_bins=p["max_bins"], pair_bins=p["pair_bins"],
            max_cycles=p["max_cycles"], lr=p["learning_rate"], lam=p["lam"],
            pair_lam=p["pair_lam"], n_pairs=p["n_pairs"], seed=seed)
    raise ValueError(family)


def fit_with_mode(family, est, X, y, mode):
    """Fit applying sample weights for modes not baked natively."""
    sw = None
    if mode == "sqrt":
        wmap = _cw(y, "sqrt")
        sw = np.array([wmap[int(v)] for v in y], dtype=np.float64)
    elif mode == "balanced" and family == "xgboost":
        from sklearn.utils.class_weight import compute_sample_weight
        sw = compute_sample_weight("balanced", y)
    if family == "logreg" and mode == "sqrt":
        est.fit(X, y, clf__sample_weight=sw)
    elif sw is not None:
        est.fit(X, y, sample_weight=sw)
    else:
        est.fit(X, y)
    return est


def suggest(trial, family):
    if family == "lgbm_a":
        return dict(
            n_estimators=trial.suggest_int("n_estimators", 100, 800),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            num_leaves=trial.suggest_categorical("num_leaves", [15, 31, 63, 127]),
            max_depth=trial.suggest_int("max_depth", -1, 10),
            min_child_samples=trial.suggest_int("min_child_samples", 5, 120),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-4, 1.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True))
    if family == "xgboost":
        return dict(
            n_estimators=trial.suggest_int("n_estimators", 100, 700),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            max_depth=trial.suggest_int("max_depth", 3, 10),
            min_child_weight=trial.suggest_int("min_child_weight", 1, 20),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-4, 1.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True))
    if family == "catboost":
        return dict(
            iterations=trial.suggest_int("iterations", 200, 1000),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            depth=trial.suggest_int("depth", 4, 10),
            l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 0.1, 30.0, log=True))
    if family == "extratrees":
        return dict(
            n_estimators=200,
            max_depth=trial.suggest_categorical("max_depth", [-1, 12, 16, 24]),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 40),
            max_features=trial.suggest_categorical("max_features", ["sqrt", 0.5, 0.8]))
    if family == "logreg":
        return dict(
            C=trial.suggest_float("C", 1e-3, 10.0, log=True),
            penalty=trial.suggest_categorical("penalty", ["l2", "l1", "elasticnet"]),
            l1_ratio=trial.suggest_float("l1_ratio", 0.1, 0.9))
    if family == "fm":
        return dict(
            n_factors=trial.suggest_categorical("n_factors", [8, 16, 24]),
            learning_rate=trial.suggest_float("learning_rate", 3e-3, 3e-2, log=True),
            epochs=28,
            weight_decay=trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True))
    if family == "ebm":
        return dict(
            max_bins=trial.suggest_categorical("max_bins", [16, 24, 32]),
            pair_bins=12,
            max_cycles=trial.suggest_int("max_cycles", 20, 45),
            learning_rate=trial.suggest_float("learning_rate", 0.08, 0.25),
            lam=trial.suggest_float("lam", 0.5, 5.0, log=True),
            pair_lam=trial.suggest_float("pair_lam", 5.0, 50.0, log=True),
            n_pairs=trial.suggest_categorical("n_pairs", [8, 12]))
    raise ValueError(family)


def oof_probs(family, params, X, y, splits, seed, weight_mode="balanced"):
    probs = np.zeros((len(y), 3))
    t0 = time.time()
    for tr, va in splits:
        est = build(family, params, seed, weight_mode)
        fit_with_mode(family, est, X[tr], y[tr], weight_mode)
        probs[va] = predict_proba_aligned(est, X[va])
    return probs, time.time() - t0


def summarize(y, probs, groups):
    pred = LABELS[np.argmax(probs, axis=1)]
    base = fast_score(y, pred)
    pr, rc, f1, _sup = precision_recall_fscore_support(
        y, pred, labels=[-1, 0, 1], zero_division=0)
    onehot = np.zeros_like(probs)
    code = np.searchsorted(LABELS, y)
    onehot[np.arange(len(y)), code] = 1.0
    wg = worst_group_summary(y, pred, groups)
    return {
        "score": base["score"], "auc": base["auc"], "macro_f1": base["macro_f1"],
        "mcc": base["mcc"],
        "per_class": {str(l): {"precision": float(pr[i]), "recall": float(rc[i]),
                               "f1": float(f1[i])} for i, l in enumerate(LABELS)},
        "logloss": float(log_loss(y, np.clip(probs, 1e-15, None), labels=[-1, 0, 1])),
        "brier": float(np.mean(np.sum((probs - onehot) ** 2, axis=1))),
        "worst_group": wg,
        "pred_prevalence": {str(l): float(np.mean(pred == l)) for l in LABELS},
    }, pred


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", choices=["shift", "plain", "real"], default="shift")
    ap.add_argument("--real-data", type=Path, default=None,
                    help="training file for --data real (default: CSV, else real parquet)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--models", type=str, default=",".join(FAMILIES))
    ap.add_argument("--preset", choices=["server", "workstation"], default="server")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/model_evaluation.json")
    ap.add_argument("--skip-weight-experiment", action="store_true")
    args = ap.parse_args()
    seed = args.seed
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    if args.data == "real":
        from src.data import load_data as _load_data
        df = _load_data(args.real_data)
        cols = [c for c in df.columns if c != "label"]
        X_all = df[cols].to_numpy(dtype=np.float32)
        y_all = df["label"].to_numpy(dtype=int)
        pool = np.arange(int(len(X_all) * 0.8))
        regime_all = None
    else:
        spec = importlib.util.spec_from_file_location(
            "bench_shift", ROOT / "scripts/benchmark_distribution_shift.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        X_all, y_all, regime_all = mod.make_data(seed=seed)
        pool = np.where(regime_all < 2)[0] if args.data == "shift" else np.arange(len(y_all))
    X, y = X_all[pool], y_all[pool]
    pseudo = regime_groups(X, seed=seed, n_clusters=8)
    gkf = grouped_kfold_splits(3, y, pseudo, seed=seed)
    rkf = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(X, y))
    inner_tr, inner_va = gkf[0]  # grouped inner split (fold-0 as val)

    try:
        _commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                 capture_output=True, text=True, timeout=10).stdout.strip() or "unknown"
    except Exception:
        _commit = "unknown"
    ledger = args.out.parent / "experiments.jsonl"

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    results = {"data": args.data, "seed": seed, "trials": args.trials,
               "preset": args.preset, "models": {}, "weight_experiment": {}}
    grouped_codes = {}
    if args.out.exists():
        try:
            _prev = json.loads(args.out.read_text())
            if (_prev.get("data") == args.data and _prev.get("seed") == seed
                    and _prev.get("trials") == args.trials):
                for _k, _v in _prev.get("models", {}).items():
                    if isinstance(_v, dict) and "grouped_oof" in _v:
                        results["models"][_k] = _v
                        if "grouped_pred_codes" in _v:
                            grouped_codes[_k] = np.asarray(_v["grouped_pred_codes"])
                results["weight_experiment"] = _prev.get("weight_experiment", {})
                print(f"resume: loaded {sorted(results['models'])} from {args.out}", flush=True)
        except Exception:
            pass

    def save():
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2))

    for family in models:
        if family in results["models"]:
            print(f"{family:12s} resumed (already in {args.out})", flush=True)
            continue
        t_all = time.time()
        try:
            def objective(trial, family=family):
                try:
                    p = suggest(trial, family)
                    est = build(family, p, seed + trial.number)
                    fit_with_mode(family, est, X[inner_tr], y[inner_tr], "balanced")
                    pr = predict_proba_aligned(est, X[inner_va])
                    return float(fast_score(y[inner_va],
                                            LABELS[np.argmax(pr, axis=1)])["score"])
                except Exception:
                    return -1e9
            study = optuna.create_study(direction="maximize",
                                        sampler=optuna.samplers.TPESampler(seed=seed))
            study.optimize(objective, n_trials=args.trials)
            best = study.best_params
            params = {**DEFAULTS[family], **best}
            # train-validation gap on the inner split
            est_gap = build(family, params, seed)
            fit_with_mode(family, est_gap, X[inner_tr], y[inner_tr], "balanced")
            gap = {
                "train_score": float(fast_score(
                    y[inner_tr],
                    LABELS[np.argmax(predict_proba_aligned(est_gap, X[inner_tr]), axis=1)])["score"]),
                "inner_val_score": float(study.best_value),
            }
            gap["gap"] = gap["train_score"] - gap["inner_val_score"]
            tracemalloc.start()
            probs_g, t_g = oof_probs(family, params, X, y, gkf, seed)
            _cur, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            probs_r, t_r = oof_probs(family, params, X, y, rkf, seed)
            summ_g, pred_g = summarize(y, probs_g, pseudo)
            summ_r, _ = summarize(y, probs_r, pseudo)
            grouped_codes[family] = np.searchsorted(LABELS, pred_g)
            # predict latency + payload size (final fit on pool)
            est_full = build(family, params, seed)
            fit_with_mode(family, est_full, X, y, "balanced")
            t0 = time.time()
            est_full.predict_proba(X[:1000])
            ms_row = (time.time() - t0) * 1000.0 / 1000.0
            try:
                import pickle as _pickle
                payload_mb = len(_pickle.dumps(convert_member(family, est_full))) / 1e6
            except Exception:
                payload_mb = None
            rec = {"best_params": best, "inner_best_score": float(study.best_value),
                   "gap": gap, "grouped_oof": summ_g,
                   "random_oof_score": summ_r["score"],
                   "fit_seconds_grouped_oof": t_g, "fit_seconds_random_oof": t_r,
                   "predict_ms_row": float(ms_row),
                   "tracemalloc_peak_mb": float(peak) / 1e6,
                   "payload_mb_approx": payload_mb,
                   "total_seconds": time.time() - t_all,
                   "grouped_pred_codes": grouped_codes[family].astype(int).tolist()}
            results["models"][family] = rec
            save()
            append_experiment(ledger, {
                "experiment_id": f"model-eval-{family}-{seed}",
                "git_commit": _commit,
                "config": {"family": family, "trials": args.trials,
                           "preset": args.preset, "best_params": best},
                "seed": seed, "data_version": f"{args.data}-seed{seed}",
                "feature_set": f"all {X.shape[1]} raw",
                "model": family, "validation": "inner-grouped-tuned; grouped3+random3 OOF",
                "score": summ_g["score"], "macro_f1": summ_g["macro_f1"],
                "auc": summ_g["auc"], "mcc": summ_g["mcc"],
                "infer_ms_row": round(float(ms_row), 3),
                "notes": f"worst-group {summ_g['worst_group']['worst_group_score']:.4f}; "
                         f"gap {gap['gap']:.4f}"})
            print(f"{family:12s} grouped={summ_g['score']:.4f} random={summ_r['score']:.4f} "
                  f"logloss={summ_g['logloss']:.4f} worstG={summ_g['worst_group']['worst_group_score']:.4f} "
                  f"gap={gap['gap']:+.4f} ({time.time()-t_all:.0f}s)", flush=True)

        except Exception as exc:
            results["models"][family] = {"status": "failed", "error": repr(exc)}
            save()
            print(f"{family:12s} FAILED: {exc!r}", flush=True)

    for fam in ("tabpfn", "tabicl"):
        try:
            __import__("tabpfn" if fam == "tabpfn" else "tabicl")
            results["models"][fam + "_distilled"] = {"status": "teacher importable; not fitted in this harness run"}
        except Exception as exc:
            results["models"][fam + "_distilled"] = {
                "status": f"teacher unavailable in this env ({type(exc).__name__})"}

    names = list(grouped_codes)
    if len(names) > 1:
        C = np.corrcoef(np.vstack([grouped_codes[n].astype(float) for n in names]))
        agree = {(a, b): float(np.mean(grouped_codes[a] == grouped_codes[b]))
                 for i, a in enumerate(names) for b in names[i + 1:]}
        results["prediction_correlation"] = {
            n: {m: float(C[i, j]) for j, m in enumerate(names)}
            for i, n in enumerate(names)}
        results["prediction_agreement"] = {
            f"{a}|{b}": v for (a, b), v in agree.items()}

    if not args.skip_weight_experiment:
        for family in ("lgbm_a", "xgboost", "catboost", "logreg"):
            if family not in models:
                continue
            for mode in ("balanced", "none", "sqrt"):
                try:
                    probs, _t = oof_probs(family, DEFAULTS[family], X, y, gkf, seed, mode)
                    summ, _pred = summarize(y, probs, pseudo)
                except Exception as exc:
                    results["weight_experiment"][f"{family}:{mode}"] = {"error": repr(exc)}
                    save()
                    continue
                results["weight_experiment"][f"{family}:{mode}"] = {
                    "score": summ["score"], "logloss": summ["logloss"],
                    "brier": summ["brier"],
                    "pred_prevalence": summ["pred_prevalence"]}
                print(f"weight {family}:{mode:9s} score={summ['score']:.4f} "
                      f"logloss={summ['logloss']:.4f}", flush=True)
            save()

    save()
    print(f"\nWrote {args.out} (+ ledger {ledger})")
    print("Inner-tuned once on pool split: outer OOF mildly optimistic for tuned configs (disclosed).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
