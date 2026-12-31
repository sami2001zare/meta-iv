"""Equal-budget feature-selection arena — synthetic gate (Phase A).

See docs/NEXT_CYCLE_PLAN.md §1. All iterative selectors share identical
INNER-A grouped partitions, proxy evaluator and unique-fit budget.
Finalists get ONE confirmation evaluation on untouched INNER-B plus a
downstream mini-ensemble grouped-OOF score. Synthetic data only
(spurious-reversal suite); real-data arena runs after B1.

Synthetic-gate scope reductions (disclosed): scalarisation arms
{(0,0),(.02,0),(0,.5)} are run for the memetic GA; DE/PSO/SA run the
combined penalised arm (a=.02, b=.5). Multi-seed stability is Phase B.

Usage:
  python scripts/benchmark_feature_arena.py [--seed 7] [--budget-fits 600]
      [--methods ga0,nsga2,...] [--outdir reports/feature_arena]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.combiner import regime_groups  # noqa: E402
from src.feature_arena import (MaskEvaluator, _key, boruta_mask, enet_mask,  # noqa: E402
                               mrmr_mask, pareto_filter, run_binary_de,
                               run_binary_pso, run_memetic_ga, run_nsga2,
                               run_sffs, run_simulated_annealing,
                               stability_masks)
from src.models import make_member, predict_proba_aligned  # noqa: E402
from src.scoring_fast import fast_score  # noqa: E402
from src.validation import grouped_kfold_splits  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

LABELS = np.array([-1, 0, 1])
ALL_METHODS = ["ga0", "ga_size", "ga_var", "nsga2", "bde", "bpso", "sa",
               "sffs", "mrmr", "boruta", "enet", "stability"]


def _subsample(rng, idx, cap):
    idx = np.asarray(idx)
    if len(idx) <= cap:
        return idx
    return np.sort(rng.choice(idx, size=cap, replace=False))


def _scores_of(evaluator, mask):
    sc = np.asarray(evaluator(np.asarray(mask, dtype=bool)), dtype=np.float64)
    return {"mean": float(sc.mean()), "std": float(sc.std()),
            "worst": float(sc.min()), "size": int(np.sum(mask))}


def _proxy_score(mask, Xtr, ytr, Xva, yva, seed):
    import lightgbm as lgb
    est = lgb.LGBMClassifier(
        objective="multiclass", n_estimators=80, learning_rate=0.1,
        num_leaves=31, min_child_samples=40, subsample=0.85,
        subsample_freq=1, colsample_bytree=0.8,
        class_weight="balanced", random_state=seed, n_jobs=2, verbose=-1)
    cols = np.where(mask)[0]
    est.fit(Xtr[:, cols], ytr)
    p = predict_proba_aligned(est, Xva[:, cols])
    return float(fast_score(yva, LABELS[np.argmax(p, axis=1)])["score"])


def _downstream_score(mask, X, y, splits, xt, yt, seed):
    cols = np.where(mask)[0]
    probs = np.zeros((len(y), 3))
    for tr, va in splits:
        ps = []
        for name in ("lgbm_a", "logreg", "extratrees"):
            est = make_member(name, seed=seed, n_jobs=2, level="fast")
            est.fit(X[tr][:, cols], y[tr])
            ps.append(predict_proba_aligned(est, X[va][:, cols]))
        probs[va] = np.mean(ps, axis=0)
    grouped = float(fast_score(y, LABELS[np.argmax(probs, axis=1)])["score"])
    ps = []
    for name in ("lgbm_a", "logreg", "extratrees"):
        est = make_member(name, seed=seed, n_jobs=2, level="fast")
        est.fit(X[:, cols], y)
        ps.append(predict_proba_aligned(est, xt[:, cols]))
    transfer = float(fast_score(yt, LABELS[np.argmax(np.mean(ps, axis=0), axis=1)])["score"])
    return grouped, transfer


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--budget-fits", type=int, default=450)
    ap.add_argument("--methods", type=str, default=",".join(ALL_METHODS))
    ap.add_argument("--outdir", type=Path, default=ROOT / "reports/feature_arena")
    args = ap.parse_args()
    seed = args.seed
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    args.outdir.mkdir(parents=True, exist_ok=True)

    spec = importlib.util.spec_from_file_location(
        "bench_shift", ROOT / "scripts/benchmark_distribution_shift.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    X_all, y_all, regime = mod.make_data(seed=seed)
    pool = np.where(regime < 2)[0]
    trans = np.where(regime == 2)[0]
    X, y = X_all[pool], y_all[pool]
    Xt, yt = X_all[trans], y_all[trans]
    d = X.shape[1]
    rng = np.random.default_rng(seed + 31337)

    pseudo = regime_groups(X, seed=seed, n_clusters=8)
    folds4 = list(StratifiedGroupKFold(4, shuffle=True,
                                       random_state=seed + 999).split(X, y, pseudo))
    parts_a = [(_subsample(rng, tr, 4000), _subsample(rng, va, 2000))
               for tr, va in folds4[:3]]
    b_tr, b_va = folds4[3]
    b_tr, b_va = _subsample(rng, b_tr, 4000), _subsample(rng, b_va, 2000)
    gkf3 = grouped_kfold_splits(3, y, pseudo, seed=seed)

    def _proxy():
        # Common lightweight proxy for ALL methods (fairness, not fidelity):
        # 80-tree LightGBM; the real arena (Phase B) uses the same for all.
        import lightgbm as lgb
        return lgb.LGBMClassifier(
            objective="multiclass", n_estimators=80, learning_rate=0.1,
            num_leaves=31, min_child_samples=40, subsample=0.85,
            subsample_freq=1, colsample_bytree=0.8,
            class_weight="balanced", random_state=seed, n_jobs=2, verbose=-1)

    def new_evaluator(budget):
        return MaskEvaluator(X, y, parts_a, _proxy, budget)

    incumbent_size = d
    ga0_path = args.outdir / "ga0.json"
    if ga0_path.exists():
        try:
            incumbent_size = int(json.loads(ga0_path.read_text())["finalist"]["size"])
        except Exception:
            pass

    def finalist_from(evaluator):
        best, best_mean = None, -np.inf
        for mask, _scores in evaluator.cache.values():
            if int(mask.sum()) > incumbent_size:
                continue
            mean = float(np.mean(_scores))
            if mean > best_mean:
                best_mean, best = mean, mask
        if best is None:  # fall back to overall best evaluated
            best_mask, _v = max(evaluator.cache.values(),
                                key=lambda kv: float(np.mean(kv[1])))
            best = best_mask
        return best

    def record(method, evaluator, seconds, extra_masks=None):
        fin = finalist_from(evaluator)
        inner_a = _scores_of(evaluator, fin)
        # Pareto front over evaluated masks (minimise -mean, size, std)
        masks = [m for m, _ in evaluator.cache.values()]
        objs = []
        for m in masks:
            sc = np.asarray(evaluator.cache[_key(m)][1], dtype=np.float64)
            objs.append([-sc.mean(), float(m.sum()), sc.std()])
        objs = np.array(objs)
        front_idx = np.where(pareto_filter(objs))[0] if len(objs) else np.array([], dtype=int)
        front = [{"mean": float(-objs[i][0]), "size": int(objs[i][1]),
                  "std": float(objs[i][2])} for i in front_idx]
        inner_b = _proxy_score(fin, X[b_tr], y[b_tr], X[b_va], y[b_va], seed)
        grouped_ds, transfer_ds = _downstream_score(fin, X, y, gkf3, Xt, yt, seed)
        rec = {"method": method, "seconds": float(seconds),
               "fits_used": int(evaluator.fits_used),
               "masks_evaluated": int(len(evaluator.cache)),
               "incumbent_size_cap": int(incumbent_size),
               "finalist": {**inner_a, "innerB_proxy": float(inner_b),
                            "downstream_grouped": float(grouped_ds),
                            "downstream_transfer": float(transfer_ds)},
               "pareto_front_size": int(len(front)),
               "pareto_front": front}
        if extra_masks:
            rec["extra_finalists"] = extra_masks
        (args.outdir / f"{method}.json").write_text(json.dumps(rec, indent=2))
        print(f"{method:10s} size={inner_a['size']:3d} innerA={inner_a['mean']:.4f} "
              f"innerB={inner_b:.4f} downstreamG={grouped_ds:.4f} "
              f"transferDS={transfer_ds:.4f} fits={evaluator.fits_used} "
              f"pareto={len(front)} ({seconds:.0f}s)", flush=True)
        return rec

    for method in methods:
        t0 = time.time()
        if method in ("ga0", "ga_size", "ga_var"):
            a, b = {"ga0": (0.0, 0.0), "ga_size": (0.02, 0.0),
                    "ga_var": (0.0, 0.5)}[method]
            ev = new_evaluator(args.budget_fits)
            run_memetic_ga(ev, d, seed=seed, a=a, b=b)
            rec = record(method, ev, time.time() - t0)
            if method == "ga0":
                incumbent_size = int(rec["finalist"]["size"])
                print(f"  [incumbent GA0 size cap := {incumbent_size}]", flush=True)
        elif method == "nsga2":
            ev = new_evaluator(args.budget_fits)
            run_nsga2(ev, d, seed=seed)
            record(method, ev, time.time() - t0)
        elif method == "bde":
            ev = new_evaluator(args.budget_fits)
            run_binary_de(ev, d, seed=seed, a=0.02, b=0.5)
            record(method, ev, time.time() - t0)
        elif method == "bpso":
            ev = new_evaluator(args.budget_fits)
            run_binary_pso(ev, d, seed=seed, a=0.02, b=0.5)
            record(method, ev, time.time() - t0)
        elif method == "sa":
            ev = new_evaluator(args.budget_fits)
            run_simulated_annealing(ev, d, seed=seed, a=0.02, b=0.5)
            record(method, ev, time.time() - t0)
        elif method == "sffs":
            ev = new_evaluator(args.budget_fits)
            run_sffs(ev, d, seed=seed)
            record(method, ev, time.time() - t0)
        elif method in ("mrmr", "boruta", "enet", "stability"):
            ev = new_evaluator(10 ** 9)  # deterministic: charged seconds, not fits
            if method == "mrmr":
                cand = {f"k{k}": mrmr_mask(X, y, k, seed=seed)
                        for k in (20, 45, d)}
            elif method == "boruta":
                cand = {"boruta": boruta_mask(X, y, seed=seed)}
            elif method == "enet":
                cand = {"enet": enet_mask(X, y, seed=seed)}
            else:
                smasks, _freq = stability_masks(X, y, seed=seed)
                cand = {f"thr{thr}": m for thr, m in smasks.items()}
            for m in cand.values():
                ev(m)
            rec = record(method, ev, time.time() - t0,
                         extra_masks={k: _scores_of(ev, v) for k, v in cand.items()})
        else:
            print(f"unknown method {method}", flush=True)

    print(f"\nPer-method JSON in {args.outdir}. Synthetic gate only — "
          "real arena after B1 under identical protocol/budget rules.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
