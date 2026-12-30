"""End-to-end training pipeline for Benchmark 2.

Stages (all preprocessing fitted on training sections only):
  1. Load parquet/csv; README split = first 80% train / last 20% holdout
     (file order is shuffled; holdout is touched exactly once, at stage 6).
  2. Row-wise feature builder fitted on train80 (winsorize + median
     impute + missing indicators + |x| + signed-log + row aggregates +
     screened interaction pairs).
  3. Optional extreme-row dropping for *training rows only* (off default).
  4. GA feature selection (fast LightGBM proxy, internal split of train80),
     or univariate fallback with --no-ga-features.
  5. Stratified OOF (3-fold) for every ensemble member on train80;
     disagreement report; GA weights + class offsets on OOF + pattern search.
  6. Fit members on train80, evaluate ONCE on the untouched last-20%
     holdout with ea_sdk.metrics.evaluate (official score definition).
  7. Refit builder values + members on 100% of the data (structure, mask,
     weights, offsets frozen from stages 4-5) unless --final-fit train80.
  8. Write submission package (bundle.joblib) and verify per-row parity
     and latency through the packaged Model.

Examples:
  python -m src.train --data data/data_snappy.parquet --out submission
  python -m src.train --data data/data_snappy.parquet --quick   # smoke run
  python -m src.train --data data/data_snappy.parquet --eda-only
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
import time
from pathlib import Path

import warnings

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")
warnings.filterwarnings("ignore", message=".*did not converge.*")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ea_sdk.metrics import evaluate as sdk_evaluate  # noqa: E402
from src.calibration import fit_temperatures, temper_member_probs, temper_probs  # noqa: E402
from src.combiner import apply_combiner, choose_combiner, equal_voting_spec, evaluate_combiners, expanded_weights, fit_combiner, regime_groups, with_tuned_offsets  # noqa: E402
from src.config import TrainConfig  # noqa: E402
from src.shift import compute_shift_groups, compute_shift_weights  # noqa: E402
from src.validation import grouped_kfold_splits, shrink_offsets, shrink_weights  # noqa: E402
from src.disagreement import disagreement_report, format_markdown  # noqa: E402
from src.eda import write_eda  # noqa: E402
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


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def stratified_subsample_idx(y, idx, max_n, seed):
    idx = np.asarray(idx)
    if max_n is None or len(idx) <= max_n:
        return idx
    rng = np.random.default_rng(seed)
    parts = []
    per_class = max_n - 2  # leave slack, trim at end
    for lab in LABELS:
        sub = idx[y[idx] == lab]
        take = int(round(per_class * len(sub) / len(idx)))
        take = min(take, len(sub))
        parts.append(rng.choice(sub, size=take, replace=False))
    out = np.concatenate(parts)
    rng.shuffle(out)
    return out[:max_n]


def load_data(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        df = pd.read_parquet(path, dtype_backend="pyarrow", engine="pyarrow")
        # pyarrow-backed frame -> plain numpy-backed float32 features.
        out = {}
        for c in df.columns:
            if c == "label":
                out[c] = df[c].to_numpy()
            else:
                out[c] = pd.to_numeric(df[c].to_numpy(), errors="coerce").astype(np.float32)
        df = pd.DataFrame(out)
    elif suffix in (".csv",):
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported data suffix: {suffix}")
    if "label" not in df.columns:
        raise ValueError("Missing target column 'label'")
    df = df[df["label"].notna()].copy()
    df["label"] = df["label"].astype(int)
    if not set(np.unique(df["label"])) <= set(LABELS):
        raise ValueError(f"Labels must be subset of {LABELS}, got {np.unique(df['label'])}")
    return df


def _fit_weighted(est, X, y, sample_weight=None, groups=None):
    """Fit with optional per-row weights / DRO groups (src/shift.py).

    GroupDRO members (dlp/fm with dro_eta set by fit_member) receive
    ``groups``; pipelines need ``<last-step>__sample_weight`` routing;
    members that accept neither (distilled-teacher students, LDA)
    fall back to a plain fit.
    """
    if groups is not None and hasattr(est, "dro_eta"):
        try:
            est.fit(X, y, sample_weight=sample_weight, groups=groups)
            return est
        except TypeError:
            pass
    if sample_weight is None:
        est.fit(X, y)
        return est
    try:
        from sklearn.pipeline import Pipeline
        if isinstance(est, Pipeline):
            step = est.steps[-1][0]
            est.fit(X, y, **{f"{step}__sample_weight": sample_weight})
        else:
            est.fit(X, y, sample_weight=sample_weight)
    except (TypeError, ValueError):
        est.fit(X, y)
    return est


def fit_member(name, X, y, cfg: TrainConfig, seed_offset=0, sample_weight=None,
               groups=None):
    """Fit one member.

    Subsample-trained members (forests, AdaBoost, MLP) fit on a
    stratified subsample capped at cfg.rf_max_rows rows; XGBoost gets
    balanced sample weights (it has no class_weight parameter).
    ``sample_weight`` (optional) multiplies the built-in balancing.
    """
    from src.models import SUBSAMPLE_MEMBERS
    if name in SUBSAMPLE_MEMBERS and len(y) > cfg.rf_max_rows:
        idx = stratified_subsample_idx(y, np.arange(len(y)), cfg.rf_max_rows,
                                       cfg.seed + seed_offset)
        est = make_member(name, seed=cfg.seed + seed_offset, n_jobs=cfg.n_jobs,
                          level=cfg.member_level)
        if groups is not None and hasattr(est, "dro_eta"):
            est.dro_eta = float(getattr(cfg, "shift_dro_eta", 0.01))
        _fit_weighted(est, X[idx], y[idx],
                      None if sample_weight is None else sample_weight[idx],
                      None if groups is None else groups[idx])
        return est
    est = make_member(name, seed=cfg.seed + seed_offset, n_jobs=cfg.n_jobs,
                      level=cfg.member_level)
    if groups is not None and hasattr(est, "dro_eta"):
        est.dro_eta = float(getattr(cfg, "shift_dro_eta", 0.01))
    if name == "xgboost":
        from sklearn.utils.class_weight import compute_sample_weight
        w = compute_sample_weight("balanced", y)
        if sample_weight is not None:
            w = w * np.asarray(sample_weight, dtype=np.float64)
        est.fit(X, y, sample_weight=w)
    else:
        _fit_weighted(est, X, y, sample_weight, groups=groups)
    return est


def member_class_idx(est):
    classes = getattr(est, "classes_", None)
    if classes is None:
        classes = est[-1].classes_
    classes = np.asarray(classes)
    idx = []
    for lab in LABELS:
        hits = np.where(classes == lab)[0]
        idx.append(int(hits[0]) if len(hits) else -1)
    return idx


def _forest_payload(est):
    """Raw tree arrays for exact, fast manual RandomForest traversal."""
    classes = np.asarray(est.classes_)
    trees = []
    for tree_est in est.estimators_:
        t = tree_est.tree_
        values = np.asarray(t.value[:, 0, :], dtype=np.float64)  # (nodes, tree classes)
        sums = values.sum(axis=1, keepdims=True)
        values = np.divide(values, sums, out=np.zeros_like(values), where=sums > 0)
        # expand tree-class columns to the forest's class order
        full = np.zeros((values.shape[0], len(classes)), dtype=np.float64)
        tree_classes = np.asarray(tree_est.classes_)
        # Forest trees store classes as positional codes 0..K-1 into the
        # forest classes_ order (e.g. [0,1,2] for labels [-1,0,1]); detect
        # that by checking whether every tree class is a forest label.
        use_positional = not set(tree_classes.tolist()) <= set(classes.tolist())
        for tc, lab in enumerate(tree_classes):
            if use_positional:
                idx = int(lab)
                if 0 <= idx < len(classes):
                    full[:, idx] = values[:, tc]
            else:
                hits = np.where(classes == lab)[0]
                if len(hits):
                    full[:, hits[0]] = values[:, tc]
        # Size compaction (exact): node indices/features fit in int32,
        # and internal-node class values are never read by traversal
        # (only leaves are returned), so zero them out -- this compresses
        # far better than storing dense probabilities for every node.
        full[np.asarray(t.children_left) != -1] = 0.0
        trees.append((
            np.asarray(t.children_left, dtype=np.int32),
            np.asarray(t.children_right, dtype=np.int32),
            np.asarray(t.feature, dtype=np.int32),
            np.asarray(t.threshold, dtype=np.float64),
            full,
        ))
    return {"trees": trees, "n_classes": int(len(classes))}


def convert_member(name, est):
    """Bundle representation: (name, kind, payload, class_idx)."""
    if name in ("lgbm_a", "lgbm_b", "lgbm_goss", "lgbm_dart"):
        # Booster columns follow sorted-class order == est.classes_ order.
        return (name, "booster", est.booster_, member_class_idx(est))
    if name in ("lgbm_bagged", "lgbm_ms"):
        # Averaged LightGBMs (bagged or multi-seed) -> average raw boosters.
        boosters = [e.booster_ for e in est.estimators_]
        return (name, "boosters", boosters, member_class_idx(est))
    if name == "xgboost":
        return (name, "xgbooster", est.get_booster(), member_class_idx(est))
    if name == "adaboost":
        payload = {"forest": _forest_payload(est),
                   "weights": np.asarray(est.estimator_weights_, dtype=np.float64)}
        return (name, "adaboost", payload, member_class_idx(est))
    if name in ("tabpfn", "tabicl"):
        # Ship only the distilled student; the foundation-model teacher,
        # its context and torch runtime never enter bundle/requirements.
        payload = {"student": est.student_}
        return (name, "tabpfn_distilled", payload, member_class_idx(est))
    if name == "centroid_knn":
        payload = {"prototypes": np.asarray(est.prototypes_, dtype=np.float32),
                   "proto_codes": np.asarray(est.proto_codes_, dtype=np.int32),
                   "center": np.asarray(est.center_, dtype=np.float64),
                   "scale": np.asarray(est.scale_, dtype=np.float64),
                   "n_neighbors": int(est.n_neighbors_),
                   "n_classes": int(len(est.classes_))}
        return (name, "centroid_knn", payload, member_class_idx(est))
    if name in ("dlp", "dlp_scarf"):
        # The package forward pass casts these to float32 anyway; store
        # them in float32 to avoid paying float64 size in the bundle.
        payload = {"weights": [(np.asarray(W, dtype=np.float32),
                                 np.asarray(b, dtype=np.float32))
                                for W, b in est.weights_],
                   "center": np.asarray(est.center_, dtype=np.float32),
                   "scale": np.asarray(est.scale_, dtype=np.float32)}
        return (name, "numpy_mlp", payload, member_class_idx(est))
    if name == "fm":
        # Factorization Machine: closed-form numpy forward in the package.
        payload = {"b": np.asarray(est.b_, dtype=np.float64),
                   "W": np.asarray(est.W_, dtype=np.float64),
                   "V": np.asarray(est.V_, dtype=np.float64),
                   "center": np.asarray(est.center_, dtype=np.float64),
                   "scale": np.asarray(est.scale_, dtype=np.float64)}
        return (name, "fm", payload, member_class_idx(est))
    if name == "ebm":
        # EBM/GA^2M lookup tables; package forward is binning + table sums.
        return (name, "ebm", est.package_payload(), member_class_idx(est))
    if name in ("random_forest", "extratrees"):
        return (name, "forest", _forest_payload(est), member_class_idx(est))
    # histgb, logreg, lda, gnb, mlp: plain sklearn estimators/pipelines.
    return (name, "sklearn", est, member_class_idx(est))


def build_bundle(columns, builder, selected_idx, fitted_members, weights,
                 offsets, fallback_label, temperatures=None, combiner=None):
    members = [convert_member(name, est) for name, est in fitted_members]
    return {
        "columns": list(columns),
        "feature_params": builder.params_,
        "selected_idx": np.asarray(selected_idx, dtype=np.int64),
        "members": members,
        "weights": np.asarray(weights, dtype=np.float64),
        "temperatures": (np.asarray(temperatures, dtype=np.float64)
                         if temperatures is not None
                         else np.ones(len(fitted_members))),
        "offsets": np.asarray(offsets, dtype=np.float64),
        "fallback_label": int(fallback_label),
        "combiner": combiner,
        "labels": list(LABELS),
    }


def _bundle_dump_size(obj, compress) -> int:
    buf = io.BytesIO()
    joblib.dump(obj, buf, compress=compress)
    return int(buf.tell())


def _member_dump_sizes(bundle) -> np.ndarray:
    return np.array([_bundle_dump_size(m, 3) for m in bundle["members"]],
                    dtype=np.float64)


def _spec_without_member(spec, current_names, drop_idx, remaining_weights,
                         oof_loader, seed, n_jobs, actions):
    """Combiner spec for the remaining members after dropping one member."""
    remaining = [n for i, n in enumerate(current_names) if i != drop_idx]
    if spec is None or len(spec.get("members", [])) != len(current_names):
        # Spec may be stale after zero-weight pruning (GA voting): rebuild
        # a consistent flat-voting spec from the remaining bundle weights.
        w = np.asarray(remaining_weights, dtype=np.float64)
        w = w / w.sum() if w.sum() > 0 else np.full(len(remaining), 1.0 / len(remaining))
        return {"kind": "ga_voting", "members": remaining,
                "weights": [float(x) for x in w],
                "offsets": [float(x) for x in spec.get("offsets", [0.0, 0.0, 0.0])] if spec else [0.0, 0.0, 0.0]}
    kind = spec.get("kind")
    keep = [i for i in range(len(current_names)) if i != drop_idx]
    if kind == "ga_voting":
        w = np.asarray(spec["weights"], dtype=np.float64)[keep]
        w = w / w.sum() if w.sum() > 0 else np.full(len(keep), 1.0 / len(keep))
        return {"kind": kind, "members": remaining,
                "weights": [float(x) for x in w],
                "offsets": [float(x) for x in spec.get("offsets", [0.0, 0.0, 0.0])]}
    if kind == "grouped_voting":
        mapping = {old: new for new, old in enumerate(keep)}
        families, fam_names, fam_weights = [], [], []
        for idx, fname, fw in zip(spec["families"], spec.get("family_names", [None] * len(spec["families"])),
                                  spec["weights"]):
            new_idx = [mapping[i] for i in idx if i != drop_idx]
            if new_idx:
                families.append(new_idx)
                fam_names.append(fname)
                fam_weights.append(float(fw))
        fam_weights = np.asarray(fam_weights, dtype=np.float64)
        if fam_weights.sum() > 0:
            fam_weights = fam_weights / fam_weights.sum()
        return {"kind": kind, "members": remaining, "families": families,
                "family_names": fam_names,
                "weights": [float(x) for x in fam_weights],
                "offsets": [float(x) for x in spec.get("offsets", [0.0, 0.0, 0.0])]}
    if kind in ("stacking_lr", "stacking_lgbm"):
        if oof_loader is not None:
            try:
                oof_by_name, oof_y = oof_loader()
                plist = [oof_by_name[n] for n in remaining]
                actions.append(f"refit {kind} combiner without {current_names[drop_idx]}")
                return fit_combiner(kind, plist, oof_y, remaining,
                                    seed=seed, n_jobs=n_jobs, refine=False)
            except Exception as exc:  # never fail packaging for a refit issue
                actions.append(f"stacking refit failed ({exc}); "
                               f"falling back to flat voting for the pruned ensemble")
        else:
            actions.append(f"no OOF loader for stacking refit; "
                           f"falling back to flat voting for the pruned ensemble")
        w = np.asarray(remaining_weights, dtype=np.float64)
        w = w / w.sum() if w.sum() > 0 else np.full(len(remaining), 1.0 / len(remaining))
        return {"kind": "ga_voting", "members": remaining,
                "weights": [float(x) for x in w], "offsets": [0.0, 0.0, 0.0]}
    return equal_voting_spec(remaining)


def write_bundle_within_size(bundle_path, *, columns, builder, selected_idx,
                             fitted_members, weights, offsets, fallback_label,
                             temperatures=None, combiner_spec=None,
                             max_submission_mb=50.0, oof_loader=None,
                             seed=42, n_jobs=2):
    """Build the bundle and dump it so the final ZIP can stay <= the cap.

    Order of fallbacks (only as far as needed):
      1. exact forest/DLP compaction already applied at conversion;
      2. stronger LZMA bundle compression;
      3. drop the lowest weight-per-MB member and repeat (stacking
         combiners are refit on OOF when an ``oof_loader`` is supplied,
         otherwise the pruned ensemble falls back to flat voting);
      4. if a single retained member is still too large, keep only the
         smallest original member.  Raises if even that cannot fit.

    Returns a dict with the (possibly pruned) fitted members, weights,
    temperatures, offsets, combiner spec, bundle, size and actions taken.
    The bundle is written to ``bundle_path``.
    """
    bundle_path = Path(bundle_path)
    max_bytes_total = int(float(max_submission_mb) * 1e6)
    if max_bytes_total <= 0:
        raise ValueError("max_submission_mb must be positive")
    margin = min(2_000_000, int(0.04 * max_bytes_total))
    target_bytes = max(1, max_bytes_total - margin)

    fitted = list(fitted_members)
    if not fitted:
        raise ValueError("Cannot write a bundle with no fitted members")
    weights = (np.ones(len(fitted), dtype=np.float64) if weights is None
               else np.asarray(weights, dtype=np.float64).copy())
    temperatures = (np.ones(len(fitted), dtype=np.float64) if temperatures is None
                    else np.asarray(temperatures, dtype=np.float64).copy())
    offsets = np.asarray(offsets, dtype=np.float64).copy()
    spec = combiner_spec
    original = {name: (est, float(temperatures[i]))
                for i, (name, est) in enumerate(fitted)}
    actions, pruned = [], []
    compress_used, size_bytes, bundle = 3, None, None
    used_smallest_fallback = False

    for _attempt in range(len(fitted) + 3):
        bundle = build_bundle(columns, builder, selected_idx, fitted, weights,
                              offsets, fallback_label,
                              temperatures=temperatures, combiner=spec)
        size3 = _bundle_dump_size(bundle, 3)
        if size3 <= target_bytes:
            compress_used, size_bytes = 3, size3
            break
        size_lzma = None
        if size3 <= 1.6 * target_bytes:  # LZMA: worth trying when close
            size_lzma = _bundle_dump_size(bundle, ("lzma", 6))
            if size_lzma <= target_bytes:
                compress_used, size_bytes = ("lzma", 6), size_lzma
                actions.append(
                    f"LZMA bundle compression used ({size3 / 1e6:.1f} -> "
                    f"{size_lzma / 1e6:.1f} MB) to meet the size cap")
                break
        over_mb = (size_lzma if size_lzma is not None else size3) / 1e6

        if len(fitted) == 1:
            if used_smallest_fallback:
                raise RuntimeError(
                    f"Single-member bundle {fitted[0][0]} is still "
                    f"{over_mb:.1f} MB > {target_bytes / 1e6:.1f} MB target. "
                    f"Reduce that member (fewer estimators/depth) or raise "
                    f"--max-submission-mb.")
            # Last resort: keep only the smallest original member.
            orig_sizes = {name: _bundle_dump_size(convert_member(name, est), 3)
                          for name, (est, _t) in original.items()}
            smallest = min(orig_sizes, key=orig_sizes.get)
            if smallest == fitted[0][0]:
                raise RuntimeError(
                    f"Smallest member {smallest} still gives a "
                    f"{over_mb:.1f} MB bundle > {target_bytes / 1e6:.1f} MB "
                    f"target. Reduce member size or raise --max-submission-mb.")
            used_smallest_fallback = True
            est, temp = original[smallest]
            actions.append(
                f"retained only smallest member {smallest} to meet the size cap")
            pruned.extend(n for n in original if n != smallest and n not in pruned)
            fitted = [(smallest, est)]
            weights = np.ones(1, dtype=np.float64)
            temperatures = np.array([temp], dtype=np.float64)
            offsets = np.zeros(3, dtype=np.float64)
            spec = equal_voting_spec([smallest])
            continue

        names = [n for n, _ in fitted]
        try:
            importance = np.asarray(expanded_weights(spec, names), dtype=np.float64)
        except Exception:
            importance = weights.copy()
        if importance.shape != (len(names),) or not np.isfinite(importance).all():
            importance = weights.copy()
        sizes = _member_dump_sizes(bundle)
        density = importance / (sizes / 1e6 + 0.05)  # value per MB
        drop = int(np.argmin(density))
        keep = [i for i in range(len(names)) if i != drop]
        remaining_names = [names[i] for i in keep]
        remaining_weights = weights[keep].copy()
        if remaining_weights.sum() > 0:
            remaining_weights = remaining_weights / remaining_weights.sum()
        new_spec = _spec_without_member(spec, names, drop, remaining_weights,
                                        oof_loader, seed, n_jobs, actions)
        actions.append(
            f"dropped member {names[drop]} for the {float(max_submission_mb):.0f} MB "
            f"cap (bundle was {over_mb:.1f} MB; member ~{sizes[drop] / 1e6:.1f} MB)")
        pruned.append(names[drop])
        fitted = [fitted[i] for i in keep]
        temperatures = temperatures[keep]
        weights = remaining_weights
        spec = new_spec
        if spec.get("kind") in ("ga_voting", "grouped_voting"):
            ew = np.asarray(expanded_weights(spec, remaining_names), dtype=np.float64)
            if ew.sum() > 0:
                weights = ew / ew.sum()
            offsets = np.asarray(spec.get("offsets", offsets), dtype=np.float64)
        elif spec.get("kind") in ("stacking_lr", "stacking_lgbm"):
            weights = np.full(len(remaining_names), 1.0 / len(remaining_names))
            offsets = np.zeros(3, dtype=np.float64)
    else:
        raise RuntimeError("Could not fit the bundle under the size cap")

    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, bundle_path, compress=compress_used)
    size_bytes = int(bundle_path.stat().st_size)
    if size_bytes > target_bytes:
        raise RuntimeError(
            f"Written bundle {bundle_path} is {size_bytes / 1e6:.1f} MB, above "
            f"the {target_bytes / 1e6:.1f} MB target for a "
            f"{float(max_submission_mb):.1f} MB submission ZIP")
    return {
        "bundle": bundle,
        "fitted_members": fitted,
        "weights": weights,
        "temperatures": temperatures,
        "offsets": offsets,
        "combiner_spec": spec,
        "size_mb": size_bytes / 1e6,
        "compress": compress_used,
        "actions": actions,
        "pruned_members": pruned,
        "target_mb": target_bytes / 1e6,
    }


def main():
    """Monolith entry point: tee all output to a per-run step log.

    The training body lives in _run_monolith(); this wrapper only adds
    logging (see src/step_logging.py). --reports is pre-parsed (known
    args only) so the log lands in the same reports dir the run uses.
    """
    _pre = argparse.ArgumentParser(add_help=False)
    _pre.add_argument("--reports", type=Path, default=ROOT / "reports")
    _known, _ = _pre.parse_known_args()
    from src.step_logging import step_log
    with step_log("train_monolith", _known.reports / "logs"):
        _run_monolith()


def _run_monolith():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=ROOT / "data/data_snappy.parquet")
    ap.add_argument("--out", type=Path, default=ROOT / "submission")
    ap.add_argument("--reports", type=Path, default=ROOT / "reports")
    ap.add_argument("--quick", action="store_true", help="tiny configs for smoke runs")
    ap.add_argument("--eda-only", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--final-fit", choices=["full", "train80"], default="full")
    ap.add_argument("--no-ga-features", action="store_true")
    ap.add_argument("--ga-feature-pop", type=int, default=None,
                    help="feature-GA population size (default: preset-dependent)")
    ap.add_argument("--ga-feature-gens", type=int, default=None,
                    help="feature-GA generations (default: preset-dependent)")
    ap.add_argument("--ga-parsimony", type=float, default=None,
                    help="proxy-fitness penalty per selected feature")
    ap.add_argument("--ga-polish-evals", type=int, default=None,
                    help="memetic polish budget: unique-mask proxy fits after the GA (0=off)")
    ap.add_argument("--no-ga-weights", action="store_true")
    ap.add_argument("--drop-extreme-rows", action="store_true")
    ap.add_argument("--isolation-filter", action="store_true")
    ap.add_argument("--members", type=str, default="",
                    help="comma list subset of ensemble members (see src/models.py)")
    ap.add_argument("--combiner", choices=["auto", "ga_voting", "grouped_voting",
                                           "stacking_lr", "stacking_lgbm"],
                    default="auto", help="ensemble combiner (auto = meta-CV picks)")
    ap.add_argument("--preset", choices=["server", "workstation"], default="server",
                    help="workstation = all cores + larger caps (i9/32GB); server = 2-core budget")
    ap.add_argument("--max-submission-mb", type=float, default=None,
                    help="hard cap for the final submission ZIP (default: 50 MB)")
    ap.add_argument("--shift-weighting", choices=["none", "balance", "jtt", "dro"],
                    default="none", help="distribution-shift sample weighting")
    ap.add_argument("--shift-upweight", type=float, default=None,
                    help="JTT error-row upweight factor (default: 8)")
    ap.add_argument("--shift-dro-eta", type=float, default=None,
                    help="GroupDRO step size for dlp/fm in dro mode (default: 0.01)")
    ap.add_argument("--oof-grouped", action="store_true",
                    help="OOF folds grouped by pseudo-regime (unseen-regime estimates)")
    ap.add_argument("--ga-regime-grouped", action="store_true",
                    help="feature-GA fitness on held-out regime clusters")
    ap.add_argument("--offset-shrink", type=float, default=None,
                    help="scale OOF-tuned class offsets by this factor in [0,1]")
    ap.add_argument("--weight-shrink", type=float, default=None,
                    help="shrink combiner weights toward equal by alpha in [0,1]")
    ap.add_argument("--zip-dir", type=Path, default=ROOT / "submissions",
                    help="directory for versioned submission ZIPs")
    ap.add_argument("--no-zip", action="store_true", help="skip versioned ZIP + registry")
    args = ap.parse_args()

    cfg = TrainConfig(seed=args.seed, n_jobs=args.n_jobs, final_fit=args.final_fit,
                      combiner=args.combiner)
    cfg.apply_preset(args.preset)
    cfg.skip_ga_features = args.no_ga_features
    cfg.skip_ga_weights = args.no_ga_weights
    cfg.drop_extreme_rows = args.drop_extreme_rows
    cfg.isolation_filter = args.isolation_filter
    if args.members:
        cfg.members = tuple(m.strip() for m in args.members.split(",") if m.strip())
    if args.quick:
        cfg.apply_quick()
    if args.ga_feature_pop is not None:
        cfg.ga_feature_pop = int(args.ga_feature_pop)
    if args.ga_feature_gens is not None:
        cfg.ga_feature_gens = int(args.ga_feature_gens)
    if args.ga_parsimony is not None:
        cfg.ga_parsimony = float(args.ga_parsimony)
    if args.ga_polish_evals is not None:
        cfg.ga_polish_evals = int(args.ga_polish_evals)
    if args.max_submission_mb is not None:
        cfg.max_submission_mb = float(args.max_submission_mb)
    cfg.shift_weighting = args.shift_weighting or "none"
    if args.shift_upweight is not None:
        cfg.shift_upweight = float(args.shift_upweight)
    if args.shift_dro_eta is not None:
        cfg.shift_dro_eta = float(args.shift_dro_eta)
    cfg.oof_grouped = bool(args.oof_grouped)
    cfg.ga_regime_grouped = bool(args.ga_regime_grouped)
    if args.offset_shrink is not None:
        cfg.offset_shrink = float(args.offset_shrink)
    if args.weight_shrink is not None:
        cfg.weight_shrink = float(args.weight_shrink)
    t_start = time.time()
    args.reports.mkdir(parents=True, exist_ok=True)
    summary = {"config": vars(cfg), "members": list(cfg.members)}

    # ---------------- Stage 1: load + README split ----------------
    log(f"Loading {args.data}")
    df = load_data(args.data)
    columns = [c for c in df.columns if c != "label"]
    y_all = df["label"].to_numpy(dtype=int)
    X_all_raw = df[columns].to_numpy(dtype=np.float32)
    log(f"Loaded shape={df.shape}, class counts={ {int(k): int(v) for k, v in zip(*np.unique(y_all, return_counts=True))} }")

    if args.eda_only:
        summ = write_eda(df, args.reports / "eda.json")
        log(f"EDA written: {summ['n_rows']} rows, {summ['n_features']} features")
        return

    n = len(df)
    val_start = int(n * (1 - cfg.val_frac))
    tr_idx = np.arange(val_start)
    ho_idx = np.arange(val_start, n)
    y_tr, y_ho = y_all[tr_idx], y_all[ho_idx]
    log(f"train80={len(tr_idx)} rows, holdout(last 20%)={len(ho_idx)} rows (untouched until stage 6)")

    # ---------------- Stage 2: feature builder on train80 ----------------
    log("Fitting row-wise feature builder on train80 ...")
    builder = RowFeatureBuilder(
        clip_lo_q=cfg.clip_lo_q, clip_hi_q=cfg.clip_hi_q,
        skew_threshold=cfg.skew_threshold,
        use_missing_indicators=cfg.use_missing_indicators,
        use_abs=cfg.use_abs, use_signed_log=cfg.use_signed_log,
        use_squares=cfg.use_squares, use_row_aggs=cfg.use_row_aggs,
        use_interactions=cfg.use_interactions,
        n_interaction_pairs=cfg.n_interaction_pairs,
        pair_screen_rows=cfg.pair_screen_rows, seed=cfg.seed,
    )
    builder.fit(X_all_raw[tr_idx], y_tr, feature_names=columns)
    cand_names = builder.feature_names()
    X_tr_cand = builder.transform(X_all_raw[tr_idx])
    log(f"Candidate features: {X_tr_cand.shape[1]} "
        f"(missing={builder.params_['missing_cols'].__len__()} cols, "
        f"skewed={len(builder.params_['skewed_cols'])}, "
        f"pairs={len(builder.params_['pairs'])})")
    assert X_tr_cand.shape[1] == len(cand_names)

    # ---------------- Stage 3: optional training-row outlier removal ----
    keep_tr = np.ones(len(tr_idx), dtype=bool)
    if cfg.drop_extreme_rows:
        med, iqr = fit_robust_z(X_all_raw[tr_idx])
        keep_tr &= ~extreme_row_mask(X_all_raw[tr_idx], med, iqr, cfg.extreme_z)
    if cfg.isolation_filter:
        keep_tr &= ~isolation_row_mask(X_all_raw[tr_idx], X_all_raw[tr_idx],
                                       seed=cfg.seed,
                                       contamination=cfg.isolation_contamination)
    if not keep_tr.all():
        dropped_by_class = {
            str(int(lab)): int((~keep_tr & (y_tr == lab)).sum()) for lab in LABELS
        }
        log(f"WARNING outlier filter dropped {(~keep_tr).sum()} train rows "
            f"by class {dropped_by_class}; holdout is never filtered")
        summary["dropped_train_rows_by_class"] = dropped_by_class
    # apply to training views from here on
    X_tr_cand = X_tr_cand[keep_tr]
    y_tr_fit = y_tr[keep_tr]
    tr_fit_idx = tr_idx[keep_tr]
    log(f"Training rows after optional outlier filter: {len(y_tr_fit)}")

    # ---------------- Stage 4: GA feature selection ----------------------
    if cfg.skip_ga_features:
        selected_idx = np.arange(X_tr_cand.shape[1])
        summary["feature_selection"] = "all candidates (--no-ga-features)"
        log("Skipping GA feature selection: keeping all candidates")
    else:
        log("GA feature selection (fast LightGBM proxy, internal split of train80) ...")
        rng = np.random.default_rng(cfg.seed)
        perm_by_class = []
        ga_val_parts = []
        for lab in LABELS:
            sub = np.where(y_tr_fit == lab)[0]
            rng.shuffle(sub)
            cut = int(0.8 * len(sub))
            perm_by_class.append(sub[:cut])
            ga_val_parts.append(sub[cut:])
        ga_tr_pos = np.concatenate(perm_by_class)
        ga_va_pos = np.concatenate(ga_val_parts)
        ga_tr_pos = stratified_subsample_idx(y_tr_fit, ga_tr_pos,
                                             cfg.ga_eval_train_rows, cfg.seed)
        ga_va_pos = stratified_subsample_idx(y_tr_fit, ga_va_pos,
                                             cfg.ga_eval_val_rows, cfg.seed + 1)
        y_ga_va = y_tr_fit[ga_va_pos]
        y_ga_va_code = to_codes(y_ga_va)

        # Materialize eval matrices once (fitness then only slices columns).
        X_ga_tr_full = X_tr_cand[ga_tr_pos]
        X_ga_va_full = X_tr_cand[ga_va_pos]

        if cfg.ga_regime_grouped:
            _Xpool = np.vstack([X_ga_tr_full, X_ga_va_full])
            _ypool = np.concatenate([y_tr_fit[ga_tr_pos], y_ga_va])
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

        def ga_fitness(mask):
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
            est.fit(X_ga_tr_full[:, mask], y_tr_fit[ga_tr_pos])
            proba = predict_proba_aligned(est, X_ga_va_full[:, mask])
            pred_code = np.argmax(proba, axis=1)
            sc = fast_score(y_ga_va, np.array(LABELS)[pred_code])["score"]
            return sc - cfg.ga_parsimony * int(mask.sum())  # parsimony pressure

        mask, ga_fit, ga_hist = optimize_feature_mask(
            ga_fitness, X_tr_cand.shape[1], seed=cfg.seed,
            pop_size=cfg.ga_feature_pop, generations=cfg.ga_feature_gens,
            min_features=min(cfg.ga_min_features, X_tr_cand.shape[1]),
            polish_max_evals=cfg.ga_polish_evals)
        selected_idx = np.where(mask)[0]
        summary["feature_selection"] = {
            "method": f"GA binary mask ({FEATURE_GA_VERSION}), fast-LGBM proxy fitness",
            "ga_best_fitness": ga_fit,
            "ga_history_best": ga_hist,
            "ga_population": cfg.ga_feature_pop,
            "ga_generations": cfg.ga_feature_gens,
            "ga_parsimony": cfg.ga_parsimony,
            "ga_algorithm": FEATURE_GA_VERSION,
            "n_candidates": int(X_tr_cand.shape[1]),
            "n_selected": int(len(selected_idx)),
            "selected_names": [cand_names[i] for i in selected_idx],
        }
        log(f"GA selected {len(selected_idx)}/{X_tr_cand.shape[1]} features "
            f"(proxy fitness {ga_fit:.4f})")
    X_tr = X_tr_cand[:, selected_idx]
    del X_tr_cand
    log(f"Selected feature matrix (train80): {X_tr.shape}")

    # ---------------- Stage 5: OOF + disagreement + GA weights -----------
    from sklearn.model_selection import StratifiedKFold
    log(f"Generating {cfg.oof_splits}-fold OOF probabilities for {list(cfg.members)} ...")
    oof_probs = {name: np.zeros((len(y_tr_fit), 3)) for name in cfg.members}
    if cfg.oof_grouped:
        _oof_groups = regime_groups(X_tr, seed=cfg.seed)
        _splits = grouped_kfold_splits(cfg.oof_splits, y_tr_fit, _oof_groups,
                                       seed=cfg.seed)
        log(f"OOF folds grouped by {len(np.unique(_oof_groups))} pseudo-regimes")
    else:
        skf = StratifiedKFold(n_splits=cfg.oof_splits, shuffle=True,
                              random_state=cfg.seed)
        _splits = list(skf.split(X_tr, y_tr_fit))
    for fold, (f_tr, f_va) in enumerate(_splits):
        w_fold = compute_shift_weights(X_tr[f_tr], y_tr_fit[f_tr], cfg)
        groups_fold = compute_shift_groups(X_tr[f_tr], cfg)
        for name in cfg.members:
            t0 = time.time()
            est = fit_member(name, X_tr[f_tr], y_tr_fit[f_tr], cfg,
                             seed_offset=fold, sample_weight=w_fold,
                             groups=groups_fold)
            oof_probs[name][f_va] = predict_proba_aligned(est, X_tr[f_va])
            log(f"  fold {fold} {name}: {time.time()-t0:.1f}s")

    # Per-member temperature calibration on OOF (NLL-optimal scaling);
    # per-member argmax is unchanged, ensemble combination improves.
    temperatures_map = fit_temperatures(oof_probs, y_tr_fit)
    temperatures = np.array([temperatures_map[k] for k in cfg.members])
    oof_probs = temper_member_probs(oof_probs, temperatures_map)
    summary["temperatures"] = {k: float(v) for k, v in temperatures_map.items()}
    log(f"Temperatures: { {k: round(float(v),2) for k,v in temperatures_map.items()} }")

    # Combiner selection: evaluate voting/grouped/stacking candidates by
    # meta-CV over OOF rows (or use the requested kind), then fit on all OOF.
    plist_oof = [oof_probs[k] for k in cfg.members]
    if cfg.skip_ga_weights:
        from src.combiner import equal_voting_spec
        combiner_spec = equal_voting_spec(cfg.members)
        weights = expanded_weights(combiner_spec, cfg.members)
        offsets = np.zeros(3)
        summary["combiner"] = {"kind": "equal_voting", "skipped": True}
    else:
        log(f"Evaluating combiners by regime-grouped meta-CV on OOF (mode={cfg.combiner}) ...")
        _groups = regime_groups(X_tr, seed=cfg.seed)
        log(f"Regime groups for combiner CV: {len(np.unique(_groups))} clusters")
        evals = evaluate_combiners(
            plist_oof, y_tr_fit, list(cfg.members), seed=cfg.seed,
            n_jobs=cfg.n_jobs, groups=_groups,
            ga_pop=min(cfg.ga_weight_pop, 12), ga_gens=min(cfg.ga_weight_gens, 15))
        if cfg.combiner == "auto":
            chosen = choose_combiner(evals)
        else:
            chosen = cfg.combiner
        log("Combiner meta-CV: " + ", ".join(
            f"{k}={v['cv_score']:.4f}" for k, v in evals.items()) + f" -> {chosen}")
        combiner_spec = fit_combiner(
            chosen, plist_oof, y_tr_fit, list(cfg.members), seed=cfg.seed,
            n_jobs=cfg.n_jobs, ga_pop=cfg.ga_weight_pop,
            ga_gens=cfg.ga_weight_gens, refine=True)
        combiner_spec, offset_info = with_tuned_offsets(
            combiner_spec, plist_oof, y_tr_fit)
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
        weights = expanded_weights(combiner_spec, cfg.members)
        offsets = np.asarray(combiner_spec.get("offsets", [0.0, 0.0, 0.0]),
                             dtype=np.float64)
        summary["combiner"] = {
            "kind": combiner_spec["kind"], "evaluation": evals,
            "expanded_weights": {k: float(w) for k, w in zip(cfg.members, weights)},
            "offsets": [float(x) for x in offsets],
            "offset_tuning": offset_info,
        }
        if combiner_spec["kind"] == "ga_voting":
            summary["ga_weights"] = summary["combiner"]

    # Disagreement report: flat weights only when they represent the combiner.
    _dis_weights = weights if combiner_spec["kind"] in ("ga_voting", "grouped_voting") else None
    dis = disagreement_report(oof_probs, y_tr_fit, weights=_dis_weights,
                              offsets=offsets if _dis_weights is not None else None)
    (args.reports / "disagreement.json").write_text(json.dumps(dis, indent=2))
    (args.reports / "disagreement.md").write_text(format_markdown(dis))
    summary["disagreement"] = dis
    log(f"Disagreement: mean pairwise={dis['mean_pairwise_disagreement']:.3f}, "
        f"unanimous={dis['unanimous_fraction']:.3f}, "
        f"oracle score={dis['oracle_any_member_correct']['score']:.4f}, "
        f"ensemble={dis.get('ensemble',{}).get('score', float('nan')):.4f} "
        f"vs best member={dis['best_member_score']:.4f}")

    # ---------------- Stage 6: single untouched-holdout check ------------
    log("Fitting members on train80 and evaluating ONCE on last-20% holdout ...")
    fitted80 = []
    ho_probs = {}
    w80 = compute_shift_weights(X_tr, y_tr_fit, cfg)
    groups80 = compute_shift_groups(X_tr, cfg)
    X_ho_cand = builder.transform(X_all_raw[ho_idx])
    X_ho = X_ho_cand[:, selected_idx]
    del X_ho_cand
    for name in cfg.members:
        t0 = time.time()
        est = fit_member(name, X_tr, y_tr_fit, cfg, seed_offset=99,
                         sample_weight=w80, groups=groups80)
        fitted80.append((name, est))
        ho_probs[name] = predict_proba_aligned(est, X_ho)
        log(f"  fit {name} on train80: {time.time()-t0:.1f}s")
    ho_probs = temper_member_probs(ho_probs, temperatures_map)
    ens_ho_probs, _offs = apply_combiner(
        combiner_spec, [ho_probs[k] for k in cfg.members])
    ens_ho_pred = np.array(LABELS)[predict_codes_from_probs(
        ens_ho_probs, _offs if _offs is not None else offsets)]
    holdout_eval = sdk_evaluate(y_ho, ens_ho_pred)
    per_member_ho = {
        k: sdk_evaluate(y_ho, np.array(LABELS)[np.argmax(v, axis=1)])["score"]
        for k, v in ho_probs.items()
    }
    const_eval = sdk_evaluate(y_ho, np.full(len(y_ho), 0))
    summary["holdout_last20"] = {
        "ensemble_train80fit": holdout_eval,
        "per_member_scores": per_member_ho,
        "constant0_baseline_score": const_eval["score"],
    }
    log(f"HOLDOUT ensemble score={holdout_eval['score']:.4f} "
        f"AUC={holdout_eval['auc']:.4f} MacroF1={holdout_eval['macro_f1']:.4f} "
        f"MCC={holdout_eval['mcc']:.4f} | constant-0 score={const_eval['score']:.4f}")
    log(f"HOLDOUT per-member scores: {per_member_ho}")

    # ---------------- Stage 7: final fit ---------------------------------
    fallback_label = int(pd.Series(y_all).mode().iloc[0])
    if cfg.final_fit == "full":
        log("Refitting builder values + members on 100% of data "
            "(structure/mask/weights/offsets frozen) ...")
        builder_final = RowFeatureBuilder(seed=cfg.seed,
                                          clip_lo_q=cfg.clip_lo_q, clip_hi_q=cfg.clip_hi_q)
        builder_final.params_ = dict(builder.params_)
        builder_final.refit_values_only(X_all_raw)
        X_full = builder_final.transform(X_all_raw)[:, selected_idx]
        y_full = y_all
        if cfg.drop_extreme_rows or cfg.isolation_filter:
            keep = np.ones(len(y_full), dtype=bool)
            if cfg.drop_extreme_rows:
                med, iqr = fit_robust_z(X_all_raw)
                keep &= ~extreme_row_mask(X_all_raw, med, iqr, cfg.extreme_z)
            if cfg.isolation_filter:
                keep &= ~isolation_row_mask(X_all_raw, X_all_raw, seed=cfg.seed,
                                            contamination=cfg.isolation_contamination)
            X_full, y_full = X_full[keep], y_full[keep]
            log(f"Full-fit rows after outlier filter: {len(y_full)}")
        w_full = compute_shift_weights(X_full, y_full, cfg)
        groups_full = compute_shift_groups(X_full, cfg)
        fitted_final = []
        for name in cfg.members:
            t0 = time.time()
            est = fit_member(name, X_full, y_full, cfg, seed_offset=7,
                             sample_weight=w_full, groups=groups_full)
            fitted_final.append((name, est))
            log(f"  full-fit {name}: {time.time()-t0:.1f}s")
        bundle_builder = builder_final
        del X_full
    else:
        log("Final fit = train80 members (holdout rows excluded).")
        fitted_final = fitted80
        bundle_builder = builder

    # ---------------- Stage 8: write package + verify --------------------
    out = Path(args.out)
    artifacts = out / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    template = ROOT / "submission"
    for fname in ("model.py", "manifest.json", "requirements.txt"):
        src_f = template / fname
        dst_f = out / fname
        if src_f.resolve() != dst_f.resolve():
            shutil.copyfile(src_f, dst_f)
    # Prune (near-)zero-weight members -- only for flat GA voting, whose
    # weights renormalize cleanly.  Stacking/grouped specs index every
    # member, so pruning is skipped for them.
    weights_arr = np.asarray(weights, dtype=np.float64)
    keep_mask = weights_arr >= 0.005
    if combiner_spec["kind"] != "ga_voting":
        keep_mask[:] = True
    if keep_mask.sum() == 0:
        keep_mask[np.argmax(weights_arr)] = True
    if not keep_mask.all():
        pruned = [cfg.members[i] for i in range(len(cfg.members)) if not keep_mask[i]]
        log(f"Pruning near-zero-weight members from package: {pruned}")
        summary["pruned_members"] = pruned
        fitted_final = [m for m, k in zip(fitted_final, keep_mask) if k]
        weights = weights_arr[keep_mask]
        weights = weights / weights.sum()
        temperatures = temperatures[keep_mask]
    bundle_path = artifacts / "bundle.joblib"
    _size_info = write_bundle_within_size(
        bundle_path, columns=columns, builder=bundle_builder,
        selected_idx=selected_idx, fitted_members=fitted_final,
        weights=weights, offsets=offsets, fallback_label=fallback_label,
        temperatures=temperatures, combiner_spec=combiner_spec,
        max_submission_mb=cfg.max_submission_mb,
        oof_loader=(lambda: (oof_probs, y_tr_fit)),
        seed=cfg.seed, n_jobs=cfg.n_jobs)
    fitted_final = _size_info["fitted_members"]
    weights = _size_info["weights"]
    temperatures = _size_info["temperatures"]
    offsets = _size_info["offsets"]
    combiner_spec = _size_info["combiner_spec"]
    size_mb = _size_info["size_mb"]
    if _size_info["pruned_members"]:
        _prev_pruned = list(summary.get("pruned_members", []))
        summary["pruned_members"] = _prev_pruned + _size_info["pruned_members"]
    summary["size_enforcement"] = {
        "max_submission_mb": cfg.max_submission_mb,
        "bundle_size_mb": size_mb,
        "bundle_compress": str(_size_info["compress"]),
        "actions": _size_info["actions"],
        "pruned_members": _size_info["pruned_members"],
    }
    for _act in _size_info["actions"]:
        log(f"Size cap ({cfg.max_submission_mb:.0f} MB): {_act}")
    if ensure_catboost_requirement(out, [n for n, _ in fitted_final]):
        log("Added catboost pin to package requirements.txt")
    log(f"Package written to {out} (bundle {size_mb:.1f} MB)")

    # Per-row parity + latency through the packaged Model.
    import importlib.util
    spec = importlib.util.spec_from_file_location("submission_model_check", out / "model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    pkg_model = mod.Model(str(artifacts))
    pkg_model.reset(cfg.seed)
    check_n = min(200, len(ho_idx))
    # In-memory reference for the same rows with the FINAL fitted members.
    ref_X = bundle_builder.transform(X_all_raw[ho_idx[:check_n]])[:, selected_idx]
    _ref_member_probs = [temper_probs(predict_proba_aligned(est, ref_X), t)
                         for (_, est), t in zip(fitted_final, temperatures)]
    if combiner_spec["kind"] == "ga_voting":
        ref_probs = combine_probs(_ref_member_probs, weights)
        ref_pred = np.array(LABELS)[predict_codes_from_probs(ref_probs, offsets)]
    else:
        ref_probs, _ro = apply_combiner(
            combiner_spec, [p for p in _ref_member_probs])
        ref_pred = np.array(LABELS)[predict_codes_from_probs(
            ref_probs, _ro if _ro is not None else offsets)]
    t0 = time.time()
    pkg_pred = []
    for i in range(check_n):
        window = df[columns].iloc[ho_idx[i]:ho_idx[i] + 1].copy(deep=True).reset_index(drop=True)
        pkg_pred.append(pkg_model.update(window, i))
    latency_ms = (time.time() - t0) / check_n * 1000.0
    parity = float(np.mean(np.array(pkg_pred) == ref_pred))
    summary["package_check"] = {
        "n_checked_rows": int(check_n),
        "label_parity_vs_inmemory": parity,
        "mean_latency_ms_per_row": latency_ms,
        "bundle_size_mb": size_mb,
        "estimated_52908_row_latency_s": latency_ms * 52908 / 1000.0,
    }
    log(f"Package parity={parity:.3f} on {check_n} rows, "
        f"latency={latency_ms:.1f} ms/row "
        f"(~{latency_ms * 52908 / 1000:.0f}s for 52,908 hidden rows)")

    # Versioned submission ZIP + run registry (unique name per run).
    if not args.no_zip:
        run_fp = fingerprint_of({
            "config": {k: str(v) for k, v in vars(cfg).items()},
            "holdout_score": holdout_eval["score"],
            "members": [n for n, _ in fitted_final],
        })
        run_name = submission_run_name(
            seed=cfg.seed, final_fit=cfg.final_fit,
            n_members=len(fitted_final), combiner_kind=combiner_spec["kind"],
            fingerprint=run_fp)
        zip_dir = Path(args.zip_dir)
        zip_path = write_submission_zip(out, zip_dir / f"{run_name}.zip",
                                        max_mb=cfg.max_submission_mb)
        zip_size_mb = zip_path.stat().st_size / 1e6
        summary["submission_zip_size_mb"] = zip_size_mb
        append_run_registry(zip_dir, {
            "run_name": run_name,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "zip_name": zip_path.name,
            "zip_size_mb": round(zip_size_mb, 2),
            "combiner": combiner_spec["kind"],
            "preset": cfg.preset,
            "n_members": len(fitted_final),
            "members": [n for n, _ in fitted_final],
            "holdout_score": holdout_eval["score"],
            "bundle_size_mb": round(size_mb, 1),
            "mean_latency_ms_per_row": round(latency_ms, 2),
            "seed": cfg.seed, "final_fit": cfg.final_fit,
        })
        summary["submission_zip"] = str(zip_path)
        summary["run_name"] = run_name
        log(f"Versioned submission ZIP: {zip_path} (registered in {zip_dir}/INDEX.md)")

    summary["total_seconds"] = time.time() - t_start
    (args.reports / "train_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    try:
        import subprocess as _sp
        from src.experiment import append_experiment
        _commit = _sp.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                          capture_output=True, text=True, timeout=10)
        _ens = (summary.get("holdout_last20") or {}).get(
            "ensemble_train80fit") or {}
        append_experiment(args.reports / "experiments.jsonl", {
            "experiment_id": f"monolith-{int(time.time())}",
            "git_commit": (_commit.stdout.strip() or "unknown")
            if _commit.returncode == 0 else "unknown",
            "config": {"preset": cfg.preset, "quick": cfg.quick,
                       "combiner": cfg.combiner,
                       "shift_weighting": cfg.shift_weighting,
                       "oof_grouped": cfg.oof_grouped,
                       "ga_regime_grouped": cfg.ga_regime_grouped,
                       "offset_shrink": cfg.offset_shrink,
                       "weight_shrink": cfg.weight_shrink,
                       "member_level": cfg.member_level,
                       "final_fit": cfg.final_fit},
            "seed": cfg.seed,
            "data_version": str(args.data),
            "feature_set": (f"selected {len(selected_idx)}/"
                            f"{(summary.get('feature_selection') or {}).get('n_candidates', '?')}"),
            "model": "+".join(cfg.members),
            "validation": ("grouped_oof+grouped_metaCV+random_holdout"
                           if cfg.oof_grouped else
                           "random_oof+grouped_metaCV+random_holdout"),
            "score": _ens.get("score"), "macro_f1": _ens.get("macro_f1"),
            "auc": _ens.get("auc"), "mcc": _ens.get("mcc"),
            "notes": "monolithic src.train run",
        })
    except Exception as exc:
        # Fail loud in training (audit W11): a run without a ledger record
        # is not reproducible evidence. Package/ZIP are already written;
        # the exception marks this run as NOT recorded.
        raise RuntimeError(
            f"experiment ledger append failed ({exc!r}); run is NOT "
            f"recorded in {args.reports / 'experiments.jsonl'}") from exc
    write_run_report(args.reports / "summary.md", summary)
    log(f"Done in {summary['total_seconds']:.0f}s. Reports in {args.reports}")


def write_run_report(path, summary):
    ho = summary.get("holdout_last20", {})
    ev = ho.get("ensemble_train80fit", {})
    lines = [
        "# Training run summary", "",
        f"- Members: {summary.get('members')}",
        f"- Feature selection: {json.dumps(summary.get('feature_selection', {}))[:400]}",
        f"- Final fit: {summary.get('config', {}).get('final_fit')}",
        "",
        "## Untouched holdout (last 20% of file, train80-fit members)",
        "",
        f"- Ensemble score={ev.get('score')} AUC={ev.get('auc')} "
        f"Macro-F1={ev.get('macro_f1')} MCC={ev.get('mcc')}",
        f"- Constant-0 baseline score={ho.get('constant0_baseline_score')}",
        f"- Per-member scores: {ho.get('per_member_scores')}",
        "",
        "## Package check",
        "",
        f"```json\n{json.dumps(summary.get('package_check', {}), indent=2)}\n```",
        "",
        "See `disagreement.md` for OOF disagreement analysis and "
        "`train_summary.json` for full detail (GA histories, weights, offsets).",
        "",
        "> Local holdout numbers are NOT leaderboard scores: rows are shuffled "
        "with overlapping label horizons, and the hidden test is a separate "
        "time period (Benchmark 2 README).",
    ]
    Path(path).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
