"""Step-by-step, resumable pipeline with on-disk checkpoints.

The monolithic runner (src/train.py) recomputes everything on every
invocation.  The GA feature selection in particular is the long step,
so this module splits the work into stages that each store their
result in a work directory; later stages load earlier checkpoints
instead of recomputing them, and a stage is skipped automatically
when its inputs (fingerprinted) have not changed:

  step 1  EDA                 scripts/eda.py                  (existing)
  step 2  features            scripts/step2_build_features.py
          -> work/meta.json, builder.joblib,
             X_train_candidates.npy, y_train.npy
  step 3  feature selection   scripts/step3_feature_selection.py
          -> work/feature_selection.json      <-- run once, reuse forever
  step 4  OOF + disagreement  scripts/step4_oof_disagreement.py
          -> work/oof_probs.npz, work/oof_meta.json
  step 5  ensemble weights    scripts/step5_ensemble_weights.py
          -> work/ensemble_weights.json
  step 6  final fit + package scripts/step6_final_package.py
          -> work/holdout_eval.json, submission package

Or run everything (with checkpoint reuse) in one go:
  python -m src.pipeline all --data data/train_benchmark_2.csv

Re-run a stage from scratch with --force.  Changing a relevant option
(e.g. --members, --quick, GA sizes, --seed) changes the stage
fingerprint and forces recomputation of that stage and downstream
stages that depend on it.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ea_sdk.metrics import evaluate as sdk_evaluate  # noqa: E402
from src.calibration import fit_temperatures, temper_member_probs, temper_probs  # noqa: E402
from src.combiner import (  # noqa: E402
    apply_combiner, choose_combiner, equal_voting_spec, evaluate_combiners,
    expanded_weights, fit_combiner, regime_groups, with_tuned_offsets,
)
from src.config import TrainConfig  # noqa: E402
from src.shift import compute_shift_groups, compute_shift_weights  # noqa: E402
from src.validation import grouped_kfold_splits, shrink_offsets, shrink_weights  # noqa: E402
from src.disagreement import disagreement_report, format_markdown  # noqa: E402
from src.features import RowFeatureBuilder  # noqa: E402
from src.ga import FEATURE_GA_VERSION, optimize_ensemble_weights, optimize_feature_mask  # noqa: E402
from src.models import LABELS, make_member, predict_proba_aligned  # noqa: E402
from src.naming import (  # noqa: E402
    append_run_registry, ensure_catboost_requirement, fingerprint_of,
    submission_run_name, write_submission_zip,
)
from src.outliers import extreme_row_mask, fit_robust_z, isolation_row_mask  # noqa: E402
from src.scoring_fast import (  # noqa: E402
    combine_probs, fast_score, predict_codes_from_probs, to_codes,
)
from src.data import resolve_data_path  # noqa: E402
from src.train import (  # noqa: E402
    build_bundle, fit_member, load_data, stratified_subsample_idx,
    write_bundle_within_size,
)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class StageError(RuntimeError):
    pass


# ----------------------------------------------------------------------
# Config / fingerprints / checkpoint IO
# ----------------------------------------------------------------------
def build_cfg(args) -> TrainConfig:
    cfg = TrainConfig(seed=getattr(args, "seed", 42),
                      n_jobs=getattr(args, "n_jobs", 2),
                      final_fit=getattr(args, "final_fit", "full"),
                      combiner=getattr(args, "combiner", "auto"))
    cfg.apply_preset(getattr(args, "preset", "server"))
    cfg.skip_ga_features = getattr(args, "no_ga_features", False)
    cfg.skip_ga_weights = getattr(args, "no_ga_weights", False)
    cfg.drop_extreme_rows = getattr(args, "drop_extreme_rows", False)
    cfg.isolation_filter = getattr(args, "isolation_filter", False)
    members = getattr(args, "members", "") or ""
    if members:
        cfg.members = tuple(m.strip() for m in members.split(",") if m.strip())
    if getattr(args, "quick", False):
        cfg.apply_quick()
    # Explicit GA budget overrides preset/quick (also fingerprint inputs).
    if getattr(args, "ga_feature_pop", None) is not None:
        cfg.ga_feature_pop = int(args.ga_feature_pop)
    if getattr(args, "ga_feature_gens", None) is not None:
        cfg.ga_feature_gens = int(args.ga_feature_gens)
    if getattr(args, "ga_parsimony", None) is not None:
        cfg.ga_parsimony = float(args.ga_parsimony)
    if getattr(args, "ga_polish_evals", None) is not None:
        cfg.ga_polish_evals = int(args.ga_polish_evals)
    if getattr(args, "max_submission_mb", None) is not None:
        cfg.max_submission_mb = float(args.max_submission_mb)
    cfg.shift_weighting = getattr(args, "shift_weighting", "none") or "none"
    if getattr(args, "shift_upweight", None) is not None:
        cfg.shift_upweight = float(args.shift_upweight)
    if getattr(args, "shift_dro_eta", None) is not None:
        cfg.shift_dro_eta = float(args.shift_dro_eta)
    cfg.oof_grouped = bool(getattr(args, "oof_grouped", False))
    cfg.ga_regime_grouped = bool(getattr(args, "ga_regime_grouped", False))
    if getattr(args, "offset_shrink", None) is not None:
        cfg.offset_shrink = float(args.offset_shrink)
    if getattr(args, "weight_shrink", None) is not None:
        cfg.weight_shrink = float(args.weight_shrink)
    return cfg


def add_common_arguments(parser):
    parser.add_argument("--data", type=Path, default=None,
                        help="training file (default: data/train_benchmark_2.csv, "
                             "falling back to a real data/data_snappy.parquet)")
    parser.add_argument("--work-dir", type=Path, default=Path("work"))
    parser.add_argument("--reports", type=Path, default=ROOT / "reports")
    parser.add_argument("--out", type=Path, default=ROOT / "submission")
    parser.add_argument("--quick", action="store_true", help="tiny configs for smoke runs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=2)
    parser.add_argument("--final-fit", choices=["full", "train80"], default="full")
    parser.add_argument("--members", type=str, default="",
                        help="comma list subset of ensemble members")
    parser.add_argument("--no-ga-features", action="store_true")
    parser.add_argument("--ga-feature-pop", type=int, default=None,
                        help="feature-GA population size (default: preset-dependent)")
    parser.add_argument("--ga-feature-gens", type=int, default=None,
                        help="feature-GA generations (default: preset-dependent)")
    parser.add_argument("--ga-parsimony", type=float, default=None,
                        help="proxy-fitness penalty per selected feature")
    parser.add_argument("--ga-polish-evals", type=int, default=None,
                        help="memetic polish budget: unique-mask proxy fits after the GA (0=off)")
    parser.add_argument("--no-ga-weights", action="store_true")
    parser.add_argument("--drop-extreme-rows", action="store_true")
    parser.add_argument("--isolation-filter", action="store_true")
    parser.add_argument("--combiner", choices=["auto", "ga_voting", "grouped_voting",
                                               "stacking_lr", "stacking_lgbm"],
                        default="auto", help="ensemble combiner (auto = meta-CV picks)")
    parser.add_argument("--preset", choices=["server", "workstation"], default="server",
                        help="workstation = all cores + larger caps (i9/32GB)")
    parser.add_argument("--max-submission-mb", type=float, default=None,
                        help="hard cap for the final submission ZIP (default: 50 MB)")
    parser.add_argument("--shift-weighting", choices=["none", "balance", "jtt", "dro"],
                        default="none",
                        help="distribution-shift sample weighting for member "
                             "training (none=ERM, balance=pseudo-regime "
                             "inverse-frequency, jtt=Just-Train-Twice errors)")
    parser.add_argument("--shift-upweight", type=float, default=None,
                        help="JTT error-row upweight factor (default: 8)")
    parser.add_argument("--shift-dro-eta", type=float, default=None,
                        help="GroupDRO step size for dlp/fm in dro mode (default: 0.01)")
    parser.add_argument("--oof-grouped", action="store_true",
                        help="stage-4 OOF folds grouped by pseudo-regime "
                             "(unseen-regime estimates instead of random folds)")
    parser.add_argument("--ga-regime-grouped", action="store_true",
                        help="stage-3 GA fitness on held-out regime clusters "
                             "(score - 0.5*per-cluster std - parsimony)")
    parser.add_argument("--offset-shrink", type=float, default=None,
                        help="scale OOF-tuned class offsets by this factor in [0,1] "
                             "(default 1.0; 0.0 = plain argmax)")
    parser.add_argument("--weight-shrink", type=float, default=None,
                        help="shrink combiner weights toward equal by alpha in [0,1] "
                             "(default 0.0; 1.0 = equal weights)")
    parser.add_argument("--zip-dir", type=Path, default=ROOT / "submissions",
                        help="directory for versioned submission ZIPs")
    parser.add_argument("--no-zip", action="store_true", help="skip versioned ZIP + registry")
    parser.add_argument("--force", action="store_true",
                        help="recompute this stage even if a checkpoint exists")
    return parser


def _hash_obj(obj) -> str:
    blob = json.dumps(obj, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def _sample_hash(X_raw: np.ndarray) -> str:
    step = max(1, len(X_raw) // 1000)
    sample = np.ascontiguousarray(X_raw[::step])
    return hashlib.sha256(sample.tobytes()).hexdigest()[:16]


def _save_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str))


def _load_json(path: Path):
    return json.loads(Path(path).read_text())


def _builder_cfg_dict(cfg: TrainConfig) -> dict:
    return {
        "clip_lo_q": cfg.clip_lo_q, "clip_hi_q": cfg.clip_hi_q,
        "skew_threshold": cfg.skew_threshold,
        "use_missing_indicators": cfg.use_missing_indicators,
        "use_abs": cfg.use_abs, "use_signed_log": cfg.use_signed_log,
        "use_squares": cfg.use_squares, "use_row_aggs": cfg.use_row_aggs,
        "use_interactions": cfg.use_interactions,
        "n_interaction_pairs": cfg.n_interaction_pairs,
        "pair_screen_rows": cfg.pair_screen_rows, "seed": cfg.seed,
    }


def _make_builder(cfg: TrainConfig) -> RowFeatureBuilder:
    d = _builder_cfg_dict(cfg)
    return RowFeatureBuilder(**d)


def _builder_from_params(params, cfg: TrainConfig) -> RowFeatureBuilder:
    b = _make_builder(cfg)
    b.params_ = params
    return b


def _meta_fingerprint(cfg, columns, n, val_start, sample_hash) -> str:
    return _hash_obj({
        "builder": _builder_cfg_dict(cfg),
        "columns": list(columns), "n": int(n), "val_start": int(val_start),
        "sample_hash": sample_hash, "val_frac": cfg.val_frac,
        "drop_extreme_rows": cfg.drop_extreme_rows,
        "isolation_filter": cfg.isolation_filter,
    })


def _load_meta(work: Path) -> dict:
    meta_path = work / "meta.json"
    if not meta_path.exists():
        raise StageError(
            f"No checkpoint meta in {work}. Run step 2 first:\n"
            "  python scripts/step2_build_features.py")
    return _load_json(meta_path)


def _load_builder(work: Path, cfg: TrainConfig) -> RowFeatureBuilder:
    ckpt = joblib.load(work / "builder.joblib")
    return _builder_from_params(ckpt["params"], cfg)


def _load_selection(work: Path) -> dict:
    path = work / "feature_selection.json"
    if not path.exists():
        raise StageError(
            f"No feature selection in {work}. Run step 3 first:\n"
            "  python scripts/step3_feature_selection.py")
    sel = _load_json(path)
    meta = _load_meta(work)
    if sel.get("meta_fingerprint") != meta["fingerprint"]:
        raise StageError(
            "Stored feature selection was made for different data/config "
            "(meta fingerprint mismatch). Re-run step 3 with --force.")
    return sel


# ----------------------------------------------------------------------
# Step 2: build candidate features (fit builder, cache matrices)
# ----------------------------------------------------------------------
def stage_features(args) -> dict:
    cfg = build_cfg(args)
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    data_path = resolve_data_path(args.data)
    log(f"Loading {data_path} (for fingerprint + builder fit) ...")
    df = load_data(data_path)
    columns = [c for c in df.columns if c != "label"]
    y_all = df["label"].to_numpy(dtype=int)
    X_raw = df[columns].to_numpy(dtype=np.float32)
    n = len(df)
    val_start = int(n * (1 - cfg.val_frac))
    fp = _meta_fingerprint(cfg, columns, n, val_start, _sample_hash(X_raw))

    meta_path = work / "meta.json"
    needed = [meta_path, work / "builder.joblib",
              work / "X_train_candidates.npy", work / "y_train.npy"]
    if (not args.force and meta_path.exists()
            and all(p.exists() for p in needed)
            and _load_json(meta_path).get("fingerprint") == fp):
        log("Stage 2 checkpoint valid -- skipping feature building "
            "(use --force to rebuild).")
        return _load_json(meta_path)

    log(f"Fitting feature builder on first {val_start} rows ...")
    builder = _make_builder(cfg)
    builder.fit(X_raw[:val_start], y_all[:val_start], feature_names=columns)
    cand_names = builder.feature_names()
    X_cand = builder.transform(X_raw[:val_start])
    y_tr = y_all[:val_start]
    assert X_cand.shape[1] == len(cand_names)

    keep = np.ones(val_start, dtype=bool)
    if cfg.drop_extreme_rows:
        med, iqr = fit_robust_z(X_raw[:val_start])
        keep &= ~extreme_row_mask(X_raw[:val_start], med, iqr, cfg.extreme_z)
    if cfg.isolation_filter:
        keep &= ~isolation_row_mask(X_raw[:val_start], X_raw[:val_start],
                                    seed=cfg.seed,
                                    contamination=cfg.isolation_contamination)
    dropped = int((~keep).sum())
    if dropped:
        X_cand, y_tr = X_cand[keep], y_tr[keep]
        log(f"Outlier filter dropped {dropped} training rows "
            "(holdout is never filtered)")

    np.save(work / "X_train_candidates.npy", X_cand.astype(np.float32))
    np.save(work / "y_train.npy", y_tr.astype(np.int64))
    joblib.dump({"params": builder.params_, "config": _builder_cfg_dict(cfg),
                 "fingerprint": fp}, work / "builder.joblib", compress=3)
    meta = {
        "fingerprint": fp,
        "sample_hash": _sample_hash(X_raw),
        "columns": columns, "n_rows": int(n), "val_start": int(val_start),
        "n_train_cached": int(len(y_tr)), "n_candidates": int(X_cand.shape[1]),
        "candidate_names": cand_names,
        "dropped_train_rows": dropped,
        "builder_config": _builder_cfg_dict(cfg),
        "drop_extreme_rows": bool(cfg.drop_extreme_rows),
        "isolation_filter": bool(cfg.isolation_filter),
    }
    _save_json(meta_path, meta)
    # Downstream checkpoints were computed against the old meta: clear them.
    for stale in ("feature_selection.json", "oof_probs.npz",
                  "oof_meta.json", "ensemble_weights.json", "combiner.joblib", "holdout_eval.json"):
        p = work / stale
        if p.exists():
            p.unlink()
    log(f"Step 2 done: {X_cand.shape[1]} candidate features x {len(y_tr)} rows "
        f"cached in {work}. Next: step 3 feature selection.")
    return meta


# ----------------------------------------------------------------------
# Step 3: GA feature selection (the long step -- result is stored)
# ----------------------------------------------------------------------
def _ga_fingerprint(meta_fp, cfg) -> str:
    return _hash_obj({
        "meta": meta_fp, "skip": cfg.skip_ga_features,
        "pop": cfg.ga_feature_pop, "gens": cfg.ga_feature_gens,
        "parsimony": cfg.ga_parsimony, "algorithm": FEATURE_GA_VERSION,
        "polish_evals": cfg.ga_polish_evals,
        "eval_train_rows": cfg.ga_eval_train_rows,
        "eval_val_rows": cfg.ga_eval_val_rows,
        "min_features": cfg.ga_min_features, "seed": cfg.seed,
        "quick": cfg.quick, "ga_regime_grouped": cfg.ga_regime_grouped,
    })


def stage_select(args) -> dict:
    cfg = build_cfg(args)
    work = Path(args.work_dir)
    meta = _load_meta(work)
    sel_path = work / "feature_selection.json"
    ga_fp = _ga_fingerprint(meta["fingerprint"], cfg)
    if not args.force and sel_path.exists():
        sel = _load_json(sel_path)
        if sel.get("ga_fingerprint") == ga_fp:
            log(f"Step 3 checkpoint valid -- {len(sel['selected_idx'])} features "
                "already selected (use --force to rerun the GA).")
            return sel

    cand_names = meta["candidate_names"]
    y = np.load(work / "y_train.npy")
    # Materialize only the GA evaluation rows in RAM (candidates stay memmap).
    rng = np.random.default_rng(cfg.seed)
    tr_parts, va_parts = [], []
    for lab in LABELS:
        sub = np.where(y == lab)[0]
        rng.shuffle(sub)
        cut = int(0.8 * len(sub))
        tr_parts.append(sub[:cut])
        va_parts.append(sub[cut:])
    ga_tr = stratified_subsample_idx(y, np.concatenate(tr_parts),
                                     cfg.ga_eval_train_rows, cfg.seed)
    ga_va = stratified_subsample_idx(y, np.concatenate(va_parts),
                                     cfg.ga_eval_val_rows, cfg.seed + 1)
    X_cand = np.load(work / "X_train_candidates.npy", mmap_mode="r")
    X_ga_tr = np.asarray(X_cand[ga_tr])
    X_ga_va = np.asarray(X_cand[ga_va])
    y_ga_tr, y_ga_va = y[ga_tr], y[ga_va]
    log(f"GA rows: train={len(ga_tr)}, val={len(ga_va)}; "
        f"candidates={X_cand.shape[1]}")

    if cfg.skip_ga_features:
        selected_idx = np.arange(X_cand.shape[1])
        sel = {
            "meta_fingerprint": meta["fingerprint"], "ga_fingerprint": ga_fp,
            "method": "all candidates (--no-ga-features)",
            "n_candidates": int(X_cand.shape[1]),
            "selected_idx": [int(i) for i in selected_idx],
            "selected_names": [cand_names[i] for i in selected_idx],
        }
        log("Skipping GA: keeping all candidate features.")
    else:
        if cfg.ga_regime_grouped:
            _Xpool = np.vstack([X_ga_tr, X_ga_va])
            _ypool = np.concatenate([y_ga_tr, y_ga_va])
            _gpool = regime_groups(_Xpool, seed=cfg.seed)
            _ug = np.unique(_gpool)
            _rng_g = np.random.default_rng(cfg.seed + 777)
            _rng_g.shuffle(_ug)
            _val_groups = _ug[:max(1, int(round(0.4 * len(_ug))))]
            _is_va = np.isin(_gpool, _val_groups)
            _tri = stratified_subsample_idx(
                _ypool, np.where(~_is_va)[0], cfg.ga_eval_train_rows, cfg.seed)
            _vai = stratified_subsample_idx(
                _ypool, np.where(_is_va)[0], cfg.ga_eval_val_rows, cfg.seed + 1)
            X_gtr, y_gtr = _Xpool[_tri], _ypool[_tri]
            X_gva, y_gva, g_gva = _Xpool[_vai], _ypool[_vai], _gpool[_vai]
            del _Xpool
            log(f"GA regime-grouped fitness: train clusters="
                f"{len(_ug) - len(_val_groups)}, val clusters={len(_val_groups)}, "
                f"rows={len(_tri)}/{len(_vai)}")

        def fitness(mask):
            if cfg.ga_regime_grouped:
                est = make_member("lgbm_a", seed=cfg.seed, n_jobs=cfg.n_jobs,
                                  level="fast")
                est.fit(X_gtr[:, mask], y_gtr)
                proba = predict_proba_aligned(est, X_gva[:, mask])
                pred = np.array(LABELS)[np.argmax(proba, axis=1)]
                base = fast_score(y_gva, pred)["score"]
                per_g = [fast_score(y_gva[g_gva == gv], pred[g_gva == gv])["score"]
                         for gv in np.unique(g_gva) if (g_gva == gv).sum() >= 200]
                spread = float(np.std(per_g)) if len(per_g) >= 3 else 0.0
                return base - 0.5 * spread - cfg.ga_parsimony * int(mask.sum())
            est = make_member("lgbm_a", seed=cfg.seed, n_jobs=cfg.n_jobs, level="fast")
            est.fit(X_ga_tr[:, mask], y_ga_tr)
            proba = predict_proba_aligned(est, X_ga_va[:, mask])
            pred = np.array(LABELS)[np.argmax(proba, axis=1)]
            return fast_score(y_ga_va, pred)["score"] - cfg.ga_parsimony * int(mask.sum())

        mask, ga_fit, ga_hist = optimize_feature_mask(
            fitness, X_cand.shape[1], seed=cfg.seed,
            pop_size=cfg.ga_feature_pop, generations=cfg.ga_feature_gens,
            min_features=min(cfg.ga_min_features, X_cand.shape[1]),
            polish_max_evals=cfg.ga_polish_evals)
        selected_idx = np.where(mask)[0]
        sel = {
            "meta_fingerprint": meta["fingerprint"], "ga_fingerprint": ga_fp,
            "method": f"GA binary mask ({FEATURE_GA_VERSION}), fast-LGBM proxy fitness",
            "ga_best_fitness": ga_fit, "ga_history_best": ga_hist,
            "ga_population": cfg.ga_feature_pop, "ga_generations": cfg.ga_feature_gens,
            "ga_parsimony": cfg.ga_parsimony, "ga_algorithm": FEATURE_GA_VERSION,
            "n_candidates": int(X_cand.shape[1]),
            "selected_idx": [int(i) for i in selected_idx],
            "selected_names": [cand_names[i] for i in selected_idx],
        }
        log(f"GA selected {len(selected_idx)}/{X_cand.shape[1]} features "
            f"(proxy fitness {ga_fit:.4f}). Stored in {sel_path} -- "
            "rerunning later steps will reuse it.")
    _save_json(sel_path, sel)
    # OOF/weights/holdout depend on the selection: invalidate them.
    for stale in ("oof_probs.npz", "oof_meta.json",
                  "ensemble_weights.json", "combiner.joblib", "holdout_eval.json"):
        p = work / stale
        if p.exists():
            p.unlink()
    log("Step 3 done. Next: step 4 OOF.")
    return sel


# ----------------------------------------------------------------------
# Step 4: OOF probabilities + disagreement (on selected features)
# ----------------------------------------------------------------------
def _oof_fingerprint(meta, sel, cfg) -> str:
    return _hash_obj({
        "meta": meta["fingerprint"],
        "selection": sel.get("ga_fingerprint"),
        "selected_idx": sel["selected_idx"],
        "members": list(cfg.members), "oof_splits": cfg.oof_splits,
        "member_level": cfg.member_level, "seed": cfg.seed,
        "rf_max_rows": cfg.rf_max_rows,
        "shift_weighting": cfg.shift_weighting,
        "shift_upweight": cfg.shift_upweight,
        "shift_dro_eta": cfg.shift_dro_eta,
        "oof_grouped": cfg.oof_grouped,
    })


def stage_oof(args) -> dict:
    cfg = build_cfg(args)
    work = Path(args.work_dir)
    reports = Path(args.reports)
    reports.mkdir(parents=True, exist_ok=True)
    meta = _load_meta(work)
    sel = _load_selection(work)
    oof_fp = _oof_fingerprint(meta, sel, cfg)
    npz_path, meta_path = work / "oof_probs.npz", work / "oof_meta.json"

    if not args.force and npz_path.exists() and meta_path.exists():
        om = _load_json(meta_path)
        if om.get("fingerprint") == oof_fp:
            log("Step 4 checkpoint valid -- OOF probabilities already stored.")
            return om

    y = np.load(work / "y_train.npy")
    X_cand = np.load(work / "X_train_candidates.npy", mmap_mode="r")
    X_sel = np.asarray(X_cand[:, np.asarray(sel["selected_idx"])])
    log(f"OOF: {cfg.oof_splits} folds x {list(cfg.members)} on "
        f"{X_sel.shape} selected features ...")
    from sklearn.model_selection import StratifiedKFold
    probs = {name: np.zeros((len(y), 3), dtype=np.float32) for name in cfg.members}
    if cfg.oof_grouped:
        _oof_groups = regime_groups(X_sel, seed=cfg.seed)
        oof_splits_list = grouped_kfold_splits(
            cfg.oof_splits, y, _oof_groups, seed=cfg.seed)
        log(f"OOF folds grouped by {len(np.unique(_oof_groups))} pseudo-regimes "
            "(unseen-regime validation)")
    else:
        skf = StratifiedKFold(n_splits=cfg.oof_splits, shuffle=True,
                              random_state=cfg.seed)
        oof_splits_list = list(skf.split(X_sel, y))
    for fold, (f_tr, f_va) in enumerate(oof_splits_list):
        w_fold = compute_shift_weights(X_sel[f_tr], y[f_tr], cfg)
        groups_fold = compute_shift_groups(X_sel[f_tr], cfg)
        for name in cfg.members:
            t0 = time.time()
            est = fit_member(name, X_sel[f_tr], y[f_tr], cfg, seed_offset=fold,
                             sample_weight=w_fold, groups=groups_fold)
            probs[name][f_va] = predict_proba_aligned(est, X_sel[f_va]).astype(np.float32)
            log(f"  fold {fold} {name}: {time.time()-t0:.1f}s")
    np.savez(npz_path, **probs)
    om = {"fingerprint": oof_fp, "members": list(cfg.members),
          "meta_fingerprint": meta["fingerprint"],
          "selection_ga_fingerprint": sel.get("ga_fingerprint")}
    _save_json(meta_path, om)
    dis = disagreement_report({k: v.astype(np.float64) for k, v in probs.items()}, y)
    (reports / "disagreement.json").write_text(json.dumps(dis, indent=2))
    (reports / "disagreement.md").write_text(format_markdown(dis))
    log(f"Step 4 done. Disagreement: mean pairwise="
        f"{dis['mean_pairwise_disagreement']:.3f}, oracle="
        f"{dis['oracle_any_member_correct']['score']:.4f}, best member="
        f"{dis['best_member']} ({dis['best_member_score']:.4f}). "
        "Next: step 5 weights.")
    return om


# ----------------------------------------------------------------------
# Step 5: GA ensemble weights + class offsets (from stored OOF)
# ----------------------------------------------------------------------
def stage_weights(args) -> dict:
    cfg = build_cfg(args)
    work = Path(args.work_dir)
    reports = Path(args.reports)
    reports.mkdir(parents=True, exist_ok=True)
    meta_path = work / "oof_meta.json"
    if not meta_path.exists():
        raise StageError("No OOF checkpoint. Run step 4 first:\n"
                         "  python scripts/step4_oof_disagreement.py")
    om = _load_json(meta_path)
    meta = _load_meta(work)
    if om.get("meta_fingerprint") != meta["fingerprint"]:
        raise StageError("OOF checkpoint is stale vs step-2 meta. "
                         "Re-run steps 3-4 (or use --force).")
    members = om["members"]
    w_fp = _hash_obj({"oof": om["fingerprint"], "skip": cfg.skip_ga_weights,
                      "pop": cfg.ga_weight_pop, "gens": cfg.ga_weight_gens,
                      "combiner": cfg.combiner, "combiner_cv": "regime-grouped-v2-greedy-offsets",
                      "quick": cfg.quick, "seed": cfg.seed,
                      "offset_shrink": cfg.offset_shrink,
                      "weight_shrink": cfg.weight_shrink})
    w_path = work / "ensemble_weights.json"
    if not args.force and w_path.exists() and (work / "combiner.joblib").exists():
        w = _load_json(w_path)
        if w.get("fingerprint") == w_fp:
            log("Step 5 checkpoint valid -- combiner already stored.")
            return w

    y = np.load(work / "y_train.npy")
    with np.load(work / "oof_probs.npz") as z:
        probs = {k: z[k].astype(np.float64) for k in members}
    # Per-member temperature calibration on OOF, then temper probs.
    temperatures_map = fit_temperatures(probs, y)
    probs = temper_member_probs(probs, temperatures_map)
    log(f"Temperatures: { {k: round(float(v),2) for k,v in temperatures_map.items()} }")
    temps_payload = {k: float(v) for k, v in temperatures_map.items()}
    plist = [probs[k] for k in members]
    if cfg.skip_ga_weights:
        combiner_spec = equal_voting_spec(members)
        weights = expanded_weights(combiner_spec, members)
        offsets = np.zeros(3)
        evals = {}
        offset_info = {}
        method = "equal weights (--no-ga-weights)"
    else:
        log(f"Evaluating combiners by regime-grouped meta-CV on OOF (mode={cfg.combiner}) ...")
        _sel_idx = np.asarray(_load_selection(work)["selected_idx"], dtype=int)
        _Xcand = np.load(work / "X_train_candidates.npy", mmap_mode="r")
        _Xsel = np.asarray(_Xcand[:, _sel_idx], dtype=np.float32)
        del _Xcand
        _groups = regime_groups(_Xsel, seed=cfg.seed)
        del _Xsel
        log(f"Regime groups for combiner CV: {len(np.unique(_groups))} clusters")
        evals = evaluate_combiners(
            plist, y, members, seed=cfg.seed, n_jobs=cfg.n_jobs, groups=_groups,
            ga_pop=min(cfg.ga_weight_pop, 12), ga_gens=min(cfg.ga_weight_gens, 15))
        if cfg.combiner == "auto":
            chosen = choose_combiner(evals)
        else:
            chosen = cfg.combiner
        log("Combiner meta-CV: " + ", ".join(
            f"{k}={v['cv_score']:.4f}" for k, v in evals.items()) + f" -> {chosen}")
        combiner_spec = fit_combiner(
            chosen, plist, y, members, seed=cfg.seed, n_jobs=cfg.n_jobs,
            ga_pop=cfg.ga_weight_pop, ga_gens=cfg.ga_weight_gens, refine=True)
        combiner_spec, offset_info = with_tuned_offsets(combiner_spec, plist, y)
        log(f"Class-offset tuning on OOF: {offset_info['score_before']:.4f} "
            f"-> {offset_info['score_after']:.4f}")
        if cfg.weight_shrink > 0 and combiner_spec.get("weights") is not None:
            combiner_spec = dict(combiner_spec)
            combiner_spec["weights"] = [
                float(x) for x in shrink_weights(combiner_spec["weights"],
                                                 cfg.weight_shrink)]
            log(f"Combiner weights shrunk toward equal (alpha={cfg.weight_shrink})")
        if cfg.offset_shrink != 1.0 and combiner_spec.get("offsets") is not None:
            combiner_spec = dict(combiner_spec)
            combiner_spec["offsets"] = [
                float(x) for x in shrink_offsets(combiner_spec["offsets"],
                                                 cfg.offset_shrink)]
            log(f"Class offsets shrunk by factor {cfg.offset_shrink}: "
                f"{combiner_spec['offsets']}")
        weights = expanded_weights(combiner_spec, members)
        offsets = np.asarray(combiner_spec.get("offsets", [0.0, 0.0, 0.0]),
                             dtype=np.float64)
        method = f"combiner={combiner_spec['kind']} (mode={cfg.combiner})"
    joblib.dump({"spec": combiner_spec, "fingerprint": w_fp},
                work / "combiner.joblib", compress=3)
    payload = {"fingerprint": w_fp, "members": members, "method": method,
               "combiner_kind": combiner_spec["kind"],
               "combiner_evaluation": evals, "offset_tuning": offset_info,
               "weights": {k: float(x) for k, x in zip(members, weights)},
               "temperatures": temps_payload,
               "offsets": [float(x) for x in offsets]}
    log(f"Combiner={combiner_spec['kind']} weights="
        f"{ {k: round(float(x),3) for k,x in payload['weights'].items()} }")
    _save_json(w_path, payload)
    for stale in ("holdout_eval.json",):
        p = work / stale
        if p.exists():
            p.unlink()
    _dw = weights if combiner_spec["kind"] in ("ga_voting", "grouped_voting") else None
    dis = disagreement_report(probs, y, weights=_dw,
                              offsets=offsets if _dw is not None else None)
    (reports / "disagreement.json").write_text(json.dumps(dis, indent=2))
    (reports / "disagreement.md").write_text(format_markdown(dis))
    log("Step 5 done. Next: step 6 final fit + package.")
    return payload


# ----------------------------------------------------------------------
# Step 6: final fits, single holdout check, package writing
# ----------------------------------------------------------------------
def stage_final(args) -> dict:
    cfg = build_cfg(args)
    work = Path(args.work_dir)
    reports = Path(args.reports)
    reports.mkdir(parents=True, exist_ok=True)
    out = Path(args.out)
    artifacts = out / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)

    meta = _load_meta(work)
    sel = _load_selection(work)
    w_path = work / "ensemble_weights.json"
    if not w_path.exists():
        log("No step-5 checkpoint yet -- running it now.")
        stage_weights(args)
    wpayload = _load_json(w_path)
    members = list(wpayload["members"])
    # Rebuild cfg restricted to the checkpointed member set/order.
    cfg.members = tuple(members)
    weights = np.array([wpayload["weights"][k] for k in members], dtype=np.float64)
    temps_map = wpayload.get("temperatures") or {}
    temperatures = np.array([float(temps_map.get(k, 1.0)) for k in members])
    offsets = np.array(wpayload["offsets"], dtype=np.float64)
    _comb_path = work / "combiner.joblib"
    if _comb_path.exists():
        combiner_spec = joblib.load(_comb_path)["spec"]
    else:  # legacy checkpoint without combiner spec: flat voting
        combiner_spec = {"kind": "ga_voting", "members": members,
                         "weights": [float(weights[i]) for i in range(len(members))],
                         "offsets": [float(x) for x in offsets]}
    selected_idx = np.asarray(sel["selected_idx"], dtype=np.int64)
    final_fp = _hash_obj({
        "meta": meta["fingerprint"], "selection": sel.get("ga_fingerprint"),
        "weights": wpayload.get("fingerprint"), "members": members,
        "final_fit": cfg.final_fit, "member_level": cfg.member_level,
        "seed": cfg.seed, "rf_max_rows": cfg.rf_max_rows,
        "shift_weighting": cfg.shift_weighting,
        "shift_upweight": cfg.shift_upweight,
        "shift_dro_eta": cfg.shift_dro_eta,
        "offset_shrink": cfg.offset_shrink,
        "weight_shrink": cfg.weight_shrink,
        "oof_grouped": cfg.oof_grouped,
        "ga_regime_grouped": cfg.ga_regime_grouped,
    })

    data_path = resolve_data_path(args.data)
    log(f"Loading {data_path} for final fits (fingerprint check) ...")
    df = load_data(data_path)
    columns = meta["columns"]
    y_all = df["label"].to_numpy(dtype=int)
    X_raw = df[columns].to_numpy(dtype=np.float32)
    if _sample_hash(X_raw) != meta["sample_hash"]:
        raise StageError("Data file content differs from step-2 checkpoint "
                         "(sample hash mismatch). Re-run from step 2.")

    builder = _load_builder(work, cfg)
    y_tr_cache = np.load(work / "y_train.npy")
    X_tr_sel = None

    def load_train_selected():
        X_cand = np.load(work / "X_train_candidates.npy", mmap_mode="r")
        return np.asarray(X_cand[:, selected_idx])

    ho_path = work / "holdout_eval.json"
    holdout_eval = None
    if ho_path.exists() and not args.force:
        cached = _load_json(ho_path)
        if cached.get("fingerprint") == final_fp:
            holdout_eval = cached
            log(f"Step 6 holdout checkpoint valid -- cached holdout score "
                f"{cached['ensemble']['score']:.4f} (not re-evaluated; "
                "--force to re-evaluate).")

    fitted80 = None
    if holdout_eval is None:
        log("Fitting members on cached train80 selected features and "
            "evaluating ONCE on the last-20% holdout ...")
        X_tr_sel = load_train_selected()
        val_start = int(meta["val_start"])
        y_ho = y_all[val_start:]
        X_ho = builder.transform(X_raw[val_start:])[:, selected_idx]
        fitted80, ho_probs = [], {}
        w80 = compute_shift_weights(X_tr_sel, y_tr_cache, cfg)
        groups80 = compute_shift_groups(X_tr_sel, cfg)
        for name in members:
            t0 = time.time()
            est = fit_member(name, X_tr_sel, y_tr_cache, cfg, seed_offset=99,
                             sample_weight=w80, groups=groups80)
            fitted80.append((name, est))
            ho_probs[name] = predict_proba_aligned(est, X_ho)
            log(f"  fit {name} on train80: {time.time()-t0:.1f}s")
        ho_probs = temper_member_probs(ho_probs, temps_map)
        ens, _offs = apply_combiner(combiner_spec, [ho_probs[k] for k in members])
        pred = np.array(LABELS)[predict_codes_from_probs(
            ens, _offs if _offs is not None else offsets)]
        ev = sdk_evaluate(y_ho, pred)
        holdout_eval = {
            "fingerprint": final_fp,
            "ensemble": ev,
            "per_member_scores": {
                k: sdk_evaluate(y_ho, np.array(LABELS)[np.argmax(v, axis=1)])["score"]
                for k, v in ho_probs.items()},
            "constant0_baseline_score": sdk_evaluate(y_ho, np.full(len(y_ho), 0))["score"],
        }
        _save_json(ho_path, holdout_eval)
        log(f"HOLDOUT score={ev['score']:.4f} AUC={ev['auc']:.4f} "
            f"MacroF1={ev['macro_f1']:.4f} MCC={ev['mcc']:.4f} "
            f"(constant-0={holdout_eval['constant0_baseline_score']:.4f})")

    fallback_label = int(pd.Series(y_all).mode().iloc[0])
    if cfg.final_fit == "full":
        log("Refitting builder values + members on 100% of data "
            "(structure/mask/weights frozen) ...")
        builder_final = RowFeatureBuilder(seed=cfg.seed,
                                          clip_lo_q=cfg.clip_lo_q,
                                          clip_hi_q=cfg.clip_hi_q)
        builder_final.params_ = dict(builder.params_)
        builder_final.refit_values_only(X_raw)
        X_full = builder_final.transform(X_raw)[:, selected_idx]
        y_full = y_all
        if cfg.drop_extreme_rows or cfg.isolation_filter:
            keep = np.ones(len(y_full), dtype=bool)
            if cfg.drop_extreme_rows:
                med, iqr = fit_robust_z(X_raw)
                keep &= ~extreme_row_mask(X_raw, med, iqr, cfg.extreme_z)
            if cfg.isolation_filter:
                keep &= ~isolation_row_mask(X_raw, X_raw, seed=cfg.seed,
                                            contamination=cfg.isolation_contamination)
            X_full, y_full = X_full[keep], y_full[keep]
        w_full = compute_shift_weights(X_full, y_full, cfg)
        groups_full = compute_shift_groups(X_full, cfg)
        fitted_final = []
        for name in members:
            t0 = time.time()
            est = fit_member(name, X_full, y_full, cfg, seed_offset=7,
                             sample_weight=w_full, groups=groups_full)
            fitted_final.append((name, est))
            log(f"  full-fit {name}: {time.time()-t0:.1f}s")
        del X_full
        bundle_builder = builder_final
    else:
        if fitted80 is None:
            log("Final fit = train80 (holdout cached; refitting members "
                "for the bundle without re-evaluating) ...")
            if X_tr_sel is None:
                X_tr_sel = load_train_selected()
            w80 = compute_shift_weights(X_tr_sel, y_tr_cache, cfg)
            groups80 = compute_shift_groups(X_tr_sel, cfg)
            fitted80 = [(name, fit_member(name, X_tr_sel, y_tr_cache, cfg,
                                          seed_offset=99,
                                          sample_weight=w80,
                                          groups=groups80)) for name in members]
        fitted_final = fitted80
        bundle_builder = builder

    # Prune near-zero-weight members (flat GA voting only; stacking /
    # grouped specs index every member).
    keep_mask = weights >= 0.005
    if combiner_spec["kind"] != "ga_voting":
        keep_mask[:] = True
    if keep_mask.sum() == 0:
        keep_mask[int(np.argmax(weights))] = True
    pruned = [members[i] for i in range(len(members)) if not keep_mask[i]]
    if pruned:
        log(f"Pruning near-zero-weight members from package: {pruned}")
        fitted_final = [m for m, k in zip(fitted_final, keep_mask) if k]
        weights = weights[keep_mask]
        weights = weights / weights.sum()
        temperatures = temperatures[keep_mask]

    template = ROOT / "submission"
    for fname in ("model.py", "manifest.json", "requirements.txt"):
        src_f, dst_f = template / fname, out / fname
        if src_f.resolve() != dst_f.resolve():
            shutil.copyfile(src_f, dst_f)
    def _oof_loader():
        # Tempered OOF probs for a possible stacking refit during size pruning.
        y_oof = np.load(work / "y_train.npy")
        with np.load(work / "oof_probs.npz") as _z:
            raw = {k: _z[k].astype(np.float64) for k in members}
        return ({k: temper_probs(v, float(temps_map.get(k, 1.0)))
                 for k, v in raw.items()}, y_oof)

    bundle_path = artifacts / "bundle.joblib"
    _size_info = write_bundle_within_size(
        bundle_path, columns=columns, builder=bundle_builder,
        selected_idx=selected_idx, fitted_members=fitted_final,
        weights=weights, offsets=offsets, fallback_label=fallback_label,
        temperatures=temperatures, combiner_spec=combiner_spec,
        max_submission_mb=cfg.max_submission_mb, oof_loader=_oof_loader,
        seed=cfg.seed, n_jobs=cfg.n_jobs)
    fitted_final = _size_info["fitted_members"]
    weights = _size_info["weights"]
    temperatures = _size_info["temperatures"]
    offsets = _size_info["offsets"]
    combiner_spec = _size_info["combiner_spec"]
    size_mb = _size_info["size_mb"]
    pruned = pruned + _size_info["pruned_members"]
    for _act in _size_info["actions"]:
        log(f"Size cap ({cfg.max_submission_mb:.0f} MB): {_act}")
    if ensure_catboost_requirement(out, [n for n, _ in fitted_final]):
        log("Added catboost pin to package requirements.txt")
    log(f"Package written to {out} (bundle {size_mb:.1f} MB)")

    # Per-row parity + latency through the packaged Model.
    spec = importlib.util.spec_from_file_location("submission_model_check", out / "model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    pkg = mod.Model(str(artifacts))
    pkg.reset(cfg.seed)
    val_start = int(meta["val_start"])
    check_n = min(200, len(df) - val_start)
    ref_X = bundle_builder.transform(X_raw[val_start:val_start + check_n])[:, selected_idx]
    _ref_mp = [temper_probs(predict_proba_aligned(est, ref_X), t)
               for (_, est), t in zip(fitted_final, temperatures)]
    if combiner_spec["kind"] == "ga_voting":
        ref_probs = combine_probs(_ref_mp, weights)
        ref_pred = np.array(LABELS)[predict_codes_from_probs(ref_probs, offsets)]
    else:
        ref_probs, _ro = apply_combiner(combiner_spec, _ref_mp)
        ref_pred = np.array(LABELS)[predict_codes_from_probs(
            ref_probs, _ro if _ro is not None else offsets)]
    t0 = time.time()
    pkg_pred = []
    for i in range(check_n):
        window = df[columns].iloc[val_start + i:val_start + i + 1].copy(deep=True).reset_index(drop=True)
        pkg_pred.append(pkg.update(window, i))
    latency_ms = (time.time() - t0) / check_n * 1000.0
    parity = float(np.mean(np.array(pkg_pred) == ref_pred))
    package_info = {
        "fingerprint": final_fp, "bundle_size_mb": size_mb,
        "max_submission_mb": cfg.max_submission_mb,
        "bundle_compress": str(_size_info["compress"]),
        "size_actions": _size_info["actions"],
        "label_parity_vs_inmemory": parity,
        "mean_latency_ms_per_row": latency_ms,
        "estimated_52908_row_latency_s": latency_ms * 52908 / 1000.0,
        "pruned_members": pruned,
    }
    _save_json(work / "package_info.json", package_info)
    if not getattr(args, "no_zip", False):
        run_name = submission_run_name(
            seed=cfg.seed, final_fit=cfg.final_fit,
            n_members=len(fitted_final), combiner_kind=combiner_spec["kind"],
            fingerprint=final_fp)
        zip_dir = Path(getattr(args, "zip_dir", ROOT / "submissions"))
        zip_path = write_submission_zip(out, zip_dir / f"{run_name}.zip",
                                        max_mb=cfg.max_submission_mb)
        zip_size_mb = zip_path.stat().st_size / 1e6
        package_info["submission_zip_size_mb"] = zip_size_mb
        append_run_registry(zip_dir, {
            "run_name": run_name,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "zip_name": zip_path.name,
            "zip_size_mb": round(zip_size_mb, 2),
            "combiner": combiner_spec["kind"],
            "preset": cfg.preset,
            "n_members": len(fitted_final),
            "members": [n for n, _ in fitted_final],
            "holdout_score": (holdout_eval or {}).get("ensemble", {}).get("score"),
            "bundle_size_mb": round(size_mb, 1),
            "mean_latency_ms_per_row": round(latency_ms, 2),
            "seed": cfg.seed, "final_fit": cfg.final_fit,
        })
        package_info["submission_zip"] = str(zip_path)
        package_info["run_name"] = run_name
        log(f"Versioned submission ZIP: {zip_path} (registered in {zip_dir}/INDEX.md)")
    final_summary = {
        "meta_fingerprint": meta["fingerprint"],
        "n_candidates": meta["n_candidates"], "n_selected": int(len(selected_idx)),
        "selected_names": sel["selected_names"],
        "members": members, "weights": wpayload["weights"],
        "combiner_kind": combiner_spec["kind"],
        "combiner_evaluation": wpayload.get("combiner_evaluation"),
        "temperatures": wpayload.get("temperatures"),
        "offsets": wpayload["offsets"],
        "holdout": holdout_eval, "package": package_info,
        "config": vars(cfg),
    }
    _save_json(reports / "final_summary.json", final_summary)
    try:
        import subprocess as _sp
        from src.experiment import append_experiment
        _commit = _sp.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                          capture_output=True, text=True, timeout=10)
        _ens = (holdout_eval or {}).get("ensemble", {}) or {}
        append_experiment(reports / "experiments.jsonl", {
            "experiment_id": f"stepwise-{final_fp}",
            "git_commit": (_commit.stdout.strip() or "unknown")
            if _commit.returncode == 0 else "unknown",
            "config": {"preset": cfg.preset, "quick": cfg.quick,
                       "combiner": cfg.combiner,
                       "combiner_kind": combiner_spec["kind"],
                       "shift_weighting": cfg.shift_weighting,
                       "oof_grouped": cfg.oof_grouped,
                       "ga_regime_grouped": cfg.ga_regime_grouped,
                       "offset_shrink": cfg.offset_shrink,
                       "weight_shrink": cfg.weight_shrink,
                       "member_level": cfg.member_level,
                       "final_fit": cfg.final_fit},
            "seed": cfg.seed,
            "data_version": meta.get("sample_hash", "unknown"),
            "feature_set": f"selected {len(selected_idx)}/{meta['n_candidates']}",
            "model": "+".join(members),
            "validation": ("grouped_oof+grouped_metaCV+random_holdout"
                           if cfg.oof_grouped else
                           "random_oof+grouped_metaCV+random_holdout"),
            "score": _ens.get("score"),
            "macro_f1": _ens.get("macro_f1"), "auc": _ens.get("auc"),
            "mcc": _ens.get("mcc"),
            "infer_ms_row": round(float(latency_ms), 3),
            "size_mb": round(float(package_info.get("submission_zip_size_mb")
                                   or size_mb), 3),
            "notes": f"parity={parity:.3f} run={package_info.get('run_name')}",
        })
    except Exception as exc:
        # Fail loud in training (audit W11): a run without a ledger record
        # is not reproducible evidence. Package/ZIP are already written;
        # the exception marks this run as NOT recorded.
        raise RuntimeError(
            f"experiment ledger append failed ({exc!r}); run is NOT "
            f"recorded in {reports / 'experiments.jsonl'}") from exc
    log(f"Step 6 done. Parity={parity:.3f}, latency={latency_ms:.1f} ms/row "
        f"(~{latency_ms * 52908 / 1000:.0f}s / 52,908 rows).")
    log("To submit: upload the versioned ZIP from submissions/ "
        "(also registered in submissions/INDEX.md).")
    return final_summary


def run_all(args):
    from .step_logging import step_log
    _logs = Path(args.reports) / "logs"
    with step_log("features", _logs):
        stage_features(args)
    with step_log("select", _logs):
        stage_select(args)
    with step_log("oof", _logs):
        stage_oof(args)
    with step_log("weights", _logs):
        stage_weights(args)
    with step_log("final", _logs):
        return stage_final(args)


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def main(argv=None):
    common = argparse.ArgumentParser(add_help=False)
    add_common_arguments(common)
    parser = argparse.ArgumentParser(
        description="Step-by-step resumable Benchmark-2 pipeline "
                    "(see src/pipeline.py docstring).")
    sub = parser.add_subparsers(dest="stage", required=True)
    for name in ("features", "select", "oof", "weights", "final", "all"):
        sub.add_parser(name, parents=[common])
    args = parser.parse_args(argv)
    fn = {"features": stage_features, "select": stage_select,
          "oof": stage_oof, "weights": stage_weights,
          "final": stage_final, "all": run_all}[args.stage]
    try:
        if args.stage == "all":
            fn(args)  # run_all logs each stage separately
        else:
            from .step_logging import step_log
            with step_log(args.stage, Path(args.reports) / "logs"):
                fn(args)
    except StageError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
