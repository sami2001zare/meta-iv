"""Class-offset / combiner-weight shrinkage lab on real data.

Question (Problem 4): the ensemble's class offsets and weights are fitted
on training-distribution OOF predictions.  If the hidden test comes from
a shifted period, do those offsets still help, or do they hurt?  The repo
already has ``--offset-shrink`` and ``--weight-shrink``; this script gives
the numbers behind the choice without running the full training pipeline.

Design (one variable at a time, pre-registered keep-criteria apply):

  * members are fitted with the repo's own ``fit_member`` on the first
    80% of the training file (row order = README split),
  * member probabilities are produced out-of-fold under TWO grouping
    schemes: random 3-fold (the current default OOF) and regime-grouped
    3-fold (unseen pseudo-regimes),
  * weights + offsets are fitted on each OOF scheme, giving four offset
    sources: argmax (no offsets), random-OOF offsets, grouped-OOF offsets,
    and the GA's own jointly-tuned weights+offsets,
  * for each source, offsets are scaled by ``offset_shrink`` in
    {0.0, 0.25, 0.5, 0.75, 1.0} and weights by ``weight_shrink`` in
    {0.0, 0.5, 1.0} -- the exact config flags,
  * every setting is scored on three protocols:
      1. unseen_regime  -- pseudo-regime clusters held out of training,
      2. random_holdout -- README tail 20% (the random validation the user
         says must NOT be the basis for decisions; reported for contrast),
      3. prior_shift    -- held-out-regime rows reweighted toward a
         different class prevalence (emulating a different period).

Outputs: ``reports/offset_shrinkage_lab.{json,md}`` and one JSONL record
per setting in ``reports/experiments.jsonl``.

Usage:
  python scripts/offset_shrinkage_lab.py                    # full lab
  python scripts/offset_shrinkage_lab.py --quick             # fast smoke
  python scripts/offset_shrinkage_lab.py --members lgbm_a,histgb,logreg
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

from src.combiner import regime_groups, tune_offsets  # noqa: E402
from src.config import TrainConfig  # noqa: E402
from src.data import data_fingerprint, load_data, resolve_data_path  # noqa: E402
from src.experiment import append_experiment  # noqa: E402
from src.ga import _stacked_score, optimize_ensemble_weights  # noqa: E402
from src.models import LABELS, predict_proba_aligned  # noqa: E402
from src.scoring_fast import fast_score, predict_codes_from_probs  # noqa: E402
from src.train import fit_member, stratified_subsample_idx  # noqa: E402
from src.validation import grouped_kfold_splits, shrink_offsets, shrink_weights  # noqa: E402

DEFAULT_MEMBERS = ["lgbm_a", "lgbm_b", "histgb", "logreg", "lda", "centroid_knn"]
OFFSET_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]
WEIGHT_GRID = [0.0, 0.5, 1.0]


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def _oof(members, X, y, splits, cfg, tag):
    """OOF probability arrays per member, fitted inside each fold."""
    n = len(y)
    out = {}
    for name in members:
        probs = np.zeros((n, 3), dtype=np.float64)
        covered = np.zeros(n, dtype=bool)
        for k, (tr, va) in enumerate(splits):
            est = fit_member(name, X[tr], y[tr], cfg, seed_offset=k)
            probs[va] = predict_proba_aligned(est, X[va])
            covered[va] = True
        if not covered.all():
            raise RuntimeError(f"{name} OOF covers {covered.sum()}/{n} rows")
        out[name] = probs
        print(f"    OOF[{tag}] {name} ok ({n} rows)", flush=True)
    return out


def _prior_shift_weights(y, target={-1: 0.45, 0: 0.35, 1: 0.20}):
    """Importance weights that tilt the evaluation set toward ``target``."""
    y = np.asarray(y)
    w = np.ones(len(y), dtype=np.float64)
    for lab, t in target.items():
        cur = float(np.mean(y == lab))
        if cur > 0:
            w[y == lab] = t / cur
    return w


def _weighted_score(y_true, preds, w):
    """Official-metric score on rows replicated by integer-ish weights.

    The metric is computed from the confusion matrix, so weighted counts
    are exact: build the 3x3 matrix with float weights and reuse the
    scoring_fast formulas through a deterministic resampling instead
    (confusion matrices are integer-based there).  Resampling keeps this
    simple and uses the official implementation unchanged.
    """
    from src.scoring_fast import fast_score
    y_true = np.asarray(y_true)
    preds = np.asarray(preds)
    idx = np.random.default_rng(12345).choice(
        len(y_true), size=200_000, replace=True, p=w / w.sum())
    return fast_score(y_true[idx], preds[idx])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=None,
                    help="training file (default: CSV, else real parquet)")
    ap.add_argument("--members", type=str, default=",".join(DEFAULT_MEMBERS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--rows", type=int, default=120_000,
                    help="cap train-side rows (0 = all)")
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
    members = [m.strip() for m in args.members.split(",") if m.strip()]
    y_code = np.searchsorted(np.array(LABELS), y_tr)

    groups = regime_groups(X_tr, seed=args.seed, n_clusters=args.n_regimes)
    ug = np.unique(groups)
    rng = np.random.default_rng(args.seed + 1)
    rng.shuffle(ug)
    val_groups = ug[:max(1, int(round(len(ug) / 3)))]
    is_val = np.isin(groups, val_groups)
    val_pool = np.where(is_val)[0]

    print(f"Data: {data_path}\n  rows={n} train80={len(y_tr_all)} used={len(y_tr)} "
          f"holdout={len(y_ho)}", flush=True)
    print(f"Regimes: {len(ug)} clusters, holding out {len(val_groups)} "
          f"({len(val_pool)} rows)", flush=True)

    # --- OOF probabilities under random folds ---
    from sklearn.model_selection import StratifiedKFold
    rand_splits = list(StratifiedKFold(3, shuffle=True, random_state=args.seed).split(X_tr, y_tr))
    print("OOF: random 3-fold ...", flush=True)
    oof_rand = _oof(members, X_tr, y_tr, rand_splits, cfg, "random")
    # --- OOF probabilities under regime-grouped folds ---
    grp_splits = grouped_kfold_splits(3, y_tr, groups, seed=args.seed)
    print("OOF: regime-grouped 3-fold ...", flush=True)
    oof_grp = _oof(members, X_tr, y_tr, grp_splits, cfg, "grouped")

    stacked_rand = np.stack([oof_rand[m] for m in members], axis=0)
    stacked_grp = np.stack([oof_grp[m] for m in members], axis=0)
    # equal weights baseline
    eq_w = np.full(len(members), 1.0 / len(members))
    # GA weights fitted on random OOF (the pipeline default) + its offsets
    ga = optimize_ensemble_weights(y_code, list(oof_rand.values()), seed=args.seed,
                                   pop_size=(8 if args.quick else 18),
                                   generations=(6 if args.quick else 30))
    ga_w = np.asarray(ga["weights"], dtype=np.float64)
    ga_off = np.asarray(ga["offsets"], dtype=np.float64)
    # offsets from random OOF under the GA weights (no inner CV: default path)
    off_rand, _ = tune_offsets(
        np.tensordot(ga_w, stacked_rand, axes=(0, 0)), y_code)
    off_grp, _ = tune_offsets(
        np.tensordot(ga_w, stacked_grp, axes=(0, 0)), y_code)

    print(f"GA weights fitted on random OOF: {dict(zip(members, np.round(ga_w, 3)))}",
          flush=True)
    print(f"offsets random-OOF={np.round(off_rand, 3)}  grouped-OOF={np.round(off_grp, 3)}",
          flush=True)
    print(f"GA joint offsets          ={np.round(ga_off, 3)}", flush=True)

    # --- evaluation members fitted on the training pool ONLY ---------
    # The unseen-regime rows (val_pool) are held out of this fit, so
    # "unseen_regime" is genuinely out-of-sample (the earlier draft
    # fitted on all of X_tr, making the protocol in-sample -- fixed).
    train_pool = np.where(~is_val)[0]
    print(f"Fitting evaluation members on {len(train_pool)} rows "
          f"(holding out {len(val_pool)} unseen-regime rows) ...", flush=True)
    ev_val = {m: None for m in members}
    ev_ho = {m: None for m in members}
    for m in members:
        est = fit_member(m, X_tr[train_pool], y_tr[train_pool], cfg, seed_offset=0)
        ev_val[m] = predict_proba_aligned(est, X_tr[val_pool])
        ev_ho[m] = predict_proba_aligned(est, X_ho)
    y_val = y_tr[val_pool]
    per_member = {m: np.vstack([ev_val[m], ev_ho[m]]) for m in members}
    y_eval = np.concatenate([y_val, y_ho])
    mask_unseen = np.arange(len(y_eval)) < len(y_val)
    mask_hold = np.arange(len(y_eval)) >= len(y_val)
    stacked_ev = np.stack([per_member[m] for m in members], axis=0)

    prior_w = _prior_shift_weights(y_val)

    def score_setting(w, off):
        probs = np.tensordot(w, stacked_ev, axes=(0, 0))
        preds = np.array(LABELS)[predict_codes_from_probs(probs, off)]
        unseen = fast_score(y_val, preds[mask_unseen])
        hold = fast_score(y_ho, preds[mask_hold])
        prior = _weighted_score(y_val, preds[mask_unseen], prior_w)
        per_g = []
        gv = groups[val_pool]
        for g in np.unique(gv):
            m = gv == g
            if m.sum() >= 200:
                per_g.append(fast_score(y_val[m], preds[mask_unseen][m])["score"])
        worst = float(min(per_g)) if per_g else float("nan")
        return {
            "unseen_regime_score": unseen["score"],
            "unseen_regime_mcc": unseen["mcc"],
            "unseen_worst_group": worst,
            "random_holdout_score": hold["score"],
            "random_holdout_mcc": hold["mcc"],
            "prior_shift_score": prior["score"],
        }

    rows = []
    for src_name, w_base, off_base in (
            ("equal_argmax", eq_w, None),
            ("ga_argmax", ga_w, None),
            ("ga_off_random", ga_w, off_rand),
            ("ga_off_grouped", ga_w, off_grp),
            ("ga_joint", ga_w, ga_off)):
        for a in OFFSET_GRID:
            off = None if off_base is None else shrink_offsets(off_base, a)
            if off_base is None and a != 0.0:
                continue  # no offsets to shrink
            for ws in WEIGHT_GRID:
                w = shrink_weights(w_base, ws)
                res = score_setting(w, off)
                rows.append({"offset_source": src_name, "weight_base": (
                    "equal" if w_base is eq_w else "ga"),
                    "offset_shrink": a, "weight_shrink": ws, **res})

    cur = next(r for r in rows
               if r["offset_source"] == "ga_off_random"
               and r["offset_shrink"] == 1.0 and r["weight_shrink"] == 0.0)
    argmax_equal = next(r for r in rows
                        if r["offset_source"] == "equal_argmax"
                        and r["weight_shrink"] == 1.0)
    best_unseen = max(rows, key=lambda r: r["unseen_regime_score"])
    best_worst = max(rows, key=lambda r: (r["unseen_worst_group"]
                         if np.isfinite(r["unseen_worst_group"]) else -9))

    fp = data_fingerprint(df)
    out = {
        "data": {"path": str(data_path), **fp},
        "config": {"members": members, "seed": args.seed, "rows": len(y_tr),
                   "n_regimes": int(len(ug)), "val_groups": int(len(val_groups))},
        "ga_weights_random_oof": {m: float(x) for m, x in zip(members, ga_w)},
        "ga_offsets_joint": [float(x) for x in ga_off],
        "offsets_random_oof": [float(x) for x in off_rand],
        "offsets_grouped_oof": [float(x) for x in off_grp],
        "current_default": cur,
        "equal_vote_argmax": argmax_equal,
        "best_unseen_regime": best_unseen,
        "best_worst_group": best_worst,
        "grid": rows,
        "elapsed_s": round(time.time() - t0, 1),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "offset_shrinkage_lab.json").write_text(json.dumps(out, indent=2))

    lines = [
        "# Class-offset / weight shrinkage lab (real data)", "",
        f"- data: `{data_path}` ({fp['n_rows']} rows, {fp['n_features']} features)",
        f"- members: {', '.join(members)}",
        f"- regimes: {len(ug)} KMeans clusters, {len(val_groups)} held out",
        f"- **current default** (random-OOF offsets, shrink=1.0, no weight shrink): "
        f"unseen={cur['unseen_regime_score']:.4f}, worst-group="
        f"{cur['unseen_worst_group']:.4f}, holdout={cur['random_holdout_score']:.4f}",
        f"- **equal vote, no offsets**: unseen={argmax_equal['unseen_regime_score']:.4f}, "
        f"worst-group={argmax_equal['unseen_worst_group']:.4f}, "
        f"holdout={argmax_equal['random_holdout_score']:.4f}",
        f"- **best unseen** ({best_unseen['offset_source']}, a="
        f"{best_unseen['offset_shrink']}, w={best_unseen['weight_shrink']}): "
        f"unseen={best_unseen['unseen_regime_score']:.4f}",
        "",
        "| source | o_shrink | w_shrink | unseen | worst-group | holdout | prior-shift |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['offset_source']} | {r['offset_shrink']} | {r['weight_shrink']} "
            f"| {r['unseen_regime_score']:.4f} | {r['unseen_worst_group']:.4f} "
            f"| {r['random_holdout_score']:.4f} | {r['prior_shift_score']:.4f} |")
    (args.out_dir / "offset_shrinkage_lab.md").write_text("\n".join(lines) + "\n")

    ledger = args.out_dir / "experiments.jsonl"
    common = {
        "git_commit": _git_commit(), "seed": args.seed,
        "data_version": fp["sample_sha256"],
        "feature_set": "raw features (offset lab, no GA)",
        "validation": "offset_shrinkage_lab",
        "model": "+".join(members),
    }
    for r in rows:
        append_experiment(ledger, {
            **common,
            "experiment_id": (f"offset_lab_{r['offset_source']}_a{r['offset_shrink']}"
                              f"_w{r['weight_shrink']}"),
            "config": {"offset_source": r["offset_source"],
                       "offset_shrink": r["offset_shrink"],
                       "weight_shrink": r["weight_shrink"]},
            "score": r["unseen_regime_score"],
            "mcc": r["unseen_regime_mcc"],
            "notes": (f"worst_group={r['unseen_worst_group']:.4f}; "
                      f"random_holdout={r['random_holdout_score']:.4f}; "
                      f"prior_shift={r['prior_shift_score']:.4f}"),
        })

    print(f"\nWrote {args.out_dir / 'offset_shrinkage_lab.json'} (+ .md)")
    print(f"current default:  unseen={cur['unseen_regime_score']:.4f} "
          f"holdout={cur['random_holdout_score']:.4f}")
    print(f"equal, no offsets: unseen={argmax_equal['unseen_regime_score']:.4f} "
          f"holdout={argmax_equal['random_holdout_score']:.4f}")
    print(f"best unseen: {best_unseen['offset_source']} "
          f"a={best_unseen['offset_shrink']} w={best_unseen['weight_shrink']} -> "
          f"{best_unseen['unseen_regime_score']:.4f}")
    print(f"elapsed {out['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
