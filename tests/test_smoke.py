"""Smoke/unit tests. Run: python tests/test_smoke.py  (or under pytest)."""
import importlib.util
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ea_sdk.metrics import evaluate as sdk_evaluate  # noqa: E402
from src.features import RowFeatureBuilder, transform_array  # noqa: E402
from src.ga import optimize_ensemble_weights  # noqa: E402
from src.scoring_fast import fast_score, fast_score_codes, to_codes  # noqa: E402


def make_synthetic(n=8000, p=30, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    X[:, 5] = np.exp(rng.normal(0, 0.7, size=n)).astype(np.float32)  # skewed
    X[:, 6] *= 0.01  # tiny-scale feature
    latent = (1.3 * X[:, 0] + 0.9 * X[:, 1] * X[:, 2] - 0.6 * X[:, 3] ** 2
              + 0.8 * np.abs(X[:, 4]) + rng.normal(0, 1.1, size=n))
    y = np.where(latent > 0.9, 1, np.where(latent < -0.9, -1, 0)).astype(int)
    X[rng.random((n, p)) < 0.02] = np.nan
    out_idx = rng.random(n) < 0.005
    X[out_idx, 0] *= 40  # gross outliers
    cols = [f"f{i}" for i in range(p)]
    df = pd.DataFrame(X, columns=cols)
    df.insert(0, "label", y)
    return df


def test_fast_score_matches_sdk():
    rng = np.random.default_rng(1)
    for trial in range(5):
        yt = rng.choice([-1, 0, 1], size=3000)
        yp = rng.choice([-1, 0, 1], size=3000)
        fast = fast_score(yt, yp)
        sdk = sdk_evaluate(yt, yp)
        for k in ("score", "auc", "macro_f1", "mcc"):
            assert abs(fast[k] - sdk[k]) < 1e-9, (k, fast, sdk)
    # absent-class edge cases
    assert abs(fast_score([-1, 0, 1], [0, 0, 0])["score"]
               - sdk_evaluate([-1, 0, 1], [0, 0, 0])["score"]) < 1e-9
    assert abs(fast_score([0, 0, 0], [0, 0, 0])["score"]
               - sdk_evaluate([0, 0, 0], [0, 0, 0])["score"]) < 1e-9


def test_builder_row_parity_and_clipping():
    df = make_synthetic(n=600, p=12, seed=3)
    cols = [c for c in df.columns if c != "label"]
    X = df[cols].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy()
    b = RowFeatureBuilder(n_interaction_pairs=4, use_squares=True)
    b.fit(X, y, feature_names=cols)
    Z = b.transform(X)
    assert Z.shape[1] == len(b.feature_names())
    assert np.isfinite(Z).all()
    for i in (0, 5, 599):
        assert np.allclose(Z[i], b.transform(X[i:i + 1])[0])
    # gross outliers are clipped to fitted hi/lo bounds on the base block
    lo, hi = b.params_["clip_lo"], b.params_["clip_hi"]
    assert Z[:, :len(cols)].max() <= np.max(hi) + 1e-6
    assert Z[:, :len(cols)].min() >= np.min(lo) - 1e-6


def test_package_transform_parity():
    df = make_synthetic(n=400, p=10, seed=4)
    cols = [c for c in df.columns if c != "label"]
    X = df[cols].to_numpy(dtype=np.float32)
    b = RowFeatureBuilder(n_interaction_pairs=3, use_squares=True)
    b.fit(X, df["label"].to_numpy(), feature_names=cols)
    spec = importlib.util.spec_from_file_location(
        "pkg_model", ROOT / "submission/model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert np.allclose(b.transform(X), mod._transform_array(X, b.params_))
    assert np.allclose(transform_array(X, b.params_),
                       mod._transform_array(X, b.params_))


def test_ga_weights_improve_oof():
    rng = np.random.default_rng(5)
    n = 3000
    y = rng.choice([-1, 0, 1], size=n, p=[0.25, 0.5, 0.25])
    probs = []
    for skill in (0.55, 0.45):  # two noisy members with different skill
        logits = rng.normal(0, 1, size=(n, 3))
        logits[np.arange(n), to_codes(y)] += skill * 3
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs.append(e / e.sum(axis=1, keepdims=True))
    opt = optimize_ensemble_weights(to_codes(y), probs, seed=5,
                                    pop_size=10, generations=8)
    equal = fast_score_codes(to_codes(y),
                             np.argmax((probs[0] + probs[1]) / 2, axis=1))["score"]
    assert opt["oof_score"] >= equal - 1e-9
    assert abs(opt["weights"].sum() - 1.0) < 1e-9


def test_forest_payload_parity():
    """Manual forest traversal in the package == sklearn predict_proba."""
    import warnings
    warnings.filterwarnings("ignore")
    from src.models import make_member, predict_proba_aligned
    from src.train import convert_member
    df = make_synthetic(n=2000, p=12, seed=11)
    cols = [c for c in df.columns if c != "label"]
    X = df[cols].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy()
    b = RowFeatureBuilder(n_interaction_pairs=0, use_interactions=False)
    b.fit(X, y, feature_names=cols)
    Z = b.transform(X)
    est = make_member("random_forest", seed=3, n_jobs=2, level="fast")
    est.fit(Z, y)
    ref = predict_proba_aligned(est, Z[:200])
    _, kind, payload, cidx = convert_member("random_forest", est)
    spec = importlib.util.spec_from_file_location(
        "pkg_model_forest", ROOT / "submission/model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    m = mod.Model.__new__(mod.Model)
    outs = np.array([m._member_probs(kind, payload, cidx, Z[i:i + 1])[0]
                     for i in range(200)])
    assert np.max(np.abs(outs - ref)) < 1e-9


def test_boosting_bagging_members_parity():
    """Bagged-boosting boosters + ExtraTrees payload == sklearn probs."""
    import warnings
    warnings.filterwarnings("ignore")
    from src.models import make_member, predict_proba_aligned
    from src.train import convert_member
    df = make_synthetic(n=2000, p=12, seed=13)
    cols = [c for c in df.columns if c != "label"]
    X = df[cols].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy()
    b = RowFeatureBuilder(n_interaction_pairs=0, use_interactions=False)
    b.fit(X, y, feature_names=cols)
    Z = b.transform(X)
    spec = importlib.util.spec_from_file_location(
        "pkg_model_bag", ROOT / "submission/model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    m = mod.Model.__new__(mod.Model)
    for name in ("lgbm_bagged", "extratrees"):
        est = make_member(name, seed=3, n_jobs=2, level="fast")
        est.fit(Z, y)
        ref = predict_proba_aligned(est, Z[:100])
        _, kind, payload, cidx = convert_member(name, est)
        outs = np.array([m._member_probs(kind, payload, cidx, Z[i:i + 1])[0]
                         for i in range(100)])
        assert np.max(np.abs(outs - ref)) < 1e-9, name


def test_other_algorithms_parity():
    """New boosting/other members: package path == sklearn predict_proba."""
    import warnings
    warnings.filterwarnings("ignore")
    from src.models import make_member, predict_proba_aligned
    from src.train import convert_member
    df = make_synthetic(n=2000, p=12, seed=19)
    cols = [c for c in df.columns if c != "label"]
    X = df[cols].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy()
    b = RowFeatureBuilder(n_interaction_pairs=0, use_interactions=False)
    b.fit(X, y, feature_names=cols)
    Z = b.transform(X)
    spec = importlib.util.spec_from_file_location(
        "pkg_model_other", ROOT / "submission/model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    m = mod.Model.__new__(mod.Model)
    for name in ("xgboost", "histgb", "lgbm_goss", "lgbm_dart",
                 "adaboost", "gnb", "mlp"):
        est = make_member(name, seed=3, n_jobs=2, level="fast")
        est.fit(Z, y)
        ref = predict_proba_aligned(est, Z[:100])
        _, kind, payload, cidx = convert_member(name, est)
        outs = np.array([m._member_probs(kind, payload, cidx, Z[i:i + 1])[0]
                         for i in range(100)])
        print(f"  {name} ({kind}): maxdiff={np.max(np.abs(outs - ref)):.2e}")
        # MLP matmul reduction order differs batch-vs-single-row (~1e-7).
        tol = 1e-6 if name == "mlp" else 1e-9
        assert np.max(np.abs(outs - ref)) < tol, name


def test_dl_gradient_check_and_parity():
    """DL: analytic gradients == finite differences; package == estimator."""
    import warnings
    warnings.filterwarnings("ignore")
    from src.dl import NumpyMLPClassifier
    from src.models import make_member, predict_proba_aligned
    from src.train import convert_member

    # Gradient check on a tiny float64 net (dropout off).
    rng = np.random.default_rng(0)
    clf = NumpyMLPClassifier(hidden_dims=(6,), dropout=0.0,
                             label_smoothing=0.0, dtype=np.float64)
    params = clf._init_params(rng, [5, 6, 3])
    X = rng.normal(size=(9, 5))
    codes = rng.integers(0, 3, 9)
    w = np.ones(9)
    _, grads = clf._loss_and_grads(X, codes, w, params,
                                   np.random.default_rng(1), training=True)
    maxerr = 0.0
    for li, (W, b) in enumerate(params):
        for arr, garr in [(W, grads[li][0]), (b, grads[li][1])]:
            it = np.nditer(arr, flags=["multi_index"])
            while not it.finished:
                idx = it.multi_index
                orig = arr[idx]
                arr[idx] = orig + 1e-6
                lp, _ = clf._loss_and_grads(X, codes, w, params,
                                            np.random.default_rng(1), training=True)
                arr[idx] = orig - 1e-6
                lm, _ = clf._loss_and_grads(X, codes, w, params,
                                            np.random.default_rng(1), training=True)
                arr[idx] = orig
                maxerr = max(maxerr, abs((lp - lm) / 2e-6 - garr[idx]))
                it.iternext()
    assert maxerr < 1e-6, maxerr

    # Fit parity: estimator batch probs vs package per-row numpy forward.
    df = make_synthetic(n=2000, p=12, seed=23)
    cols = [c for c in df.columns if c != "label"]
    Xraw = df[cols].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy()
    b = RowFeatureBuilder(n_interaction_pairs=0, use_interactions=False)
    b.fit(Xraw, y, feature_names=cols)
    Z = b.transform(Xraw)
    est = make_member("dlp", seed=3, n_jobs=2, level="fast")
    est.fit(Z, y)
    ref = predict_proba_aligned(est, Z[:100])
    _, kind, payload, cidx = convert_member("dlp", est)
    spec = importlib.util.spec_from_file_location(
        "pkg_model_dl", ROOT / "submission/model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    m = mod.Model.__new__(mod.Model)
    outs = np.array([m._member_probs(kind, payload, cidx, Z[i:i + 1])[0]
                     for i in range(100)])
    assert np.max(np.abs(outs - ref)) < 1e-6


def test_temperature_scaling_improves_nll():
    from src.calibration import _nll, fit_temperature
    from src.scoring_fast import to_codes
    rng = np.random.default_rng(4)
    n = 4000
    y = rng.choice([-1, 0, 1], size=n, p=[0.25, 0.5, 0.25])
    logits = rng.normal(0, 1, size=(n, 3))
    logits[np.arange(n), to_codes(y)] += 1.2
    logits *= 3.0  # overconfident
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = e / e.sum(axis=1, keepdims=True)
    T = fit_temperature(probs, y)
    assert T > 1.0
    assert _nll(probs, to_codes(y), T) < _nll(probs, to_codes(y), 1.0)


def test_pair_screening_planted_interaction():
    rng = np.random.default_rng(2)
    n, p = 3000, 14
    X = rng.normal(size=(n, p)).astype(np.float32)
    lat = X[:, 2] * X[:, 3] + rng.normal(0, 0.3, n)
    y = np.where(lat > 0.7, 1, np.where(lat < -0.7, -1, 0))
    b = RowFeatureBuilder(n_interaction_pairs=5, pair_screen_rows=100_000)
    b.fit(X, y)
    assert (2, 3) in b.params_["pairs"]


def test_stepwise_pipeline_checkpoint_reuse():
    """Stepwise stages cache results; reruns skip recomputation."""
    df = make_synthetic(n=4000, p=20, seed=17)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        data_csv = tmp / "synthetic.csv"
        df.to_csv(data_csv, index=False)
        work = tmp / "work"
        out_pkg = tmp / "submission"
        reports = tmp / "reports"
        common = [sys.executable, "-m", "src.pipeline", "all",
                  "--data", str(data_csv), "--work-dir", str(work),
                  "--reports", str(reports), "--out", str(out_pkg),
                  "--quick", "--seed", "17",
                  "--members", "lgbm_a,lgbm_bagged,extratrees,logreg"]
        t0 = time.time()
        res = subprocess.run(common, cwd=ROOT, capture_output=True,
                             text=True, timeout=1200)
        print(res.stdout[-2500:])
        if res.returncode != 0:
            print(res.stderr[-2500:])
        assert res.returncode == 0, "stepwise pipeline failed"
        for fname in ("meta.json", "builder.joblib", "X_train_candidates.npy",
                      "feature_selection.json", "oof_probs.npz",
                      "ensemble_weights.json", "holdout_eval.json"):
            assert (work / fname).exists(), fname
        first_s = time.time() - t0

        # Second run: checkpoints reused (selection GA + OOF skipped,
        # holdout not re-evaluated).
        res2 = subprocess.run(common, cwd=ROOT, capture_output=True,
                              text=True, timeout=1200)
        print(res2.stdout[-1500:])
        assert res2.returncode == 0, "stepwise pipeline rerun failed"
        assert "already selected" in res2.stdout
        assert "OOF probabilities already stored" in res2.stdout
        assert "not re-evaluated" in res2.stdout

        # Package loads and predicts per-row like the harness.
        from ea_sdk.replay import run_self_contained_section, validate_manifest
        validate_manifest(out_pkg)
        spec = importlib.util.spec_from_file_location(
            "pkg_model_step", out_pkg / "model.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        model = mod.Model(str(out_pkg / "artifacts"))
        model.reset(0)
        features = df.drop(columns=["label"])
        scored = run_self_contained_section(
            model, features, int(0.8 * len(df)), int(0.8 * len(df)) + 100)
        preds = [p for _, p in scored]
        assert all(p in (-1, 0, 1) and isinstance(p, int) for p in preds)
        print(f"Stepwise ok: first={first_s:.0f}s, "
              f"selected={len(json.loads((work / 'feature_selection.json').read_text())['selected_idx'])} features")


def test_end_to_end_quick_package():
    df = make_synthetic(n=8000, p=30, seed=7)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        data_csv = tmp / "synthetic.csv"
        df.to_csv(data_csv, index=False)
        out_pkg = tmp / "submission"
        reports = tmp / "reports"
        t0 = time.time()
        res = subprocess.run(
            [sys.executable, "-m", "src.train", "--data", str(data_csv),
             "--out", str(out_pkg), "--reports", str(reports), "--quick",
             "--seed", "7"],
            cwd=ROOT, capture_output=True, text=True, timeout=1200)
        print(res.stdout[-3000:])
        if res.returncode != 0:
            print(res.stderr[-3000:])
        assert res.returncode == 0, "training pipeline failed"
        summary = json.loads((reports / "train_summary.json").read_text())
        ho = summary["holdout_last20"]["ensemble_train80fit"]["score"]
        const = summary["holdout_last20"]["constant0_baseline_score"]
        assert ho > const + 0.02, (ho, const)
        assert summary["package_check"]["label_parity_vs_inmemory"] == 1.0
        assert (out_pkg / "artifacts/bundle.joblib").stat().st_size < 200e6
        # replay-style per-row inference through the packaged Model
        from ea_sdk.replay import run_self_contained_section, validate_manifest
        validate_manifest(out_pkg)
        spec = importlib.util.spec_from_file_location(
            "pkg_model_e2e", out_pkg / "model.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        model = mod.Model(str(out_pkg / "artifacts"))
        model.reset(0)
        features = df.drop(columns=["label"])
        scored = run_self_contained_section(model, features, int(0.8 * len(df)),
                                            int(0.8 * len(df)) + 300)
        preds = [p for _, p in scored]
        assert all(p in (-1, 0, 1) and isinstance(p, int) for p in preds)
        print(f"E2E ok in {time.time()-t0:.0f}s: holdout score={ho:.4f} "
              f"(constant-0={const:.4f}), latency="
              f"{summary['package_check']['mean_latency_ms_per_row']:.1f} ms/row")


ALL = [
    test_fast_score_matches_sdk,
    test_builder_row_parity_and_clipping,
    test_package_transform_parity,
    test_ga_weights_improve_oof,
    test_forest_payload_parity,
    test_boosting_bagging_members_parity,
    test_other_algorithms_parity,
    test_dl_gradient_check_and_parity,
    test_temperature_scaling_improves_nll,
    test_pair_screening_planted_interaction,
    test_stepwise_pipeline_checkpoint_reuse,
    test_end_to_end_quick_package,
]

if __name__ == "__main__":
    selected = sys.argv[1:] or None
    for fn in ALL:
        if selected and fn.__name__ not in selected:
            continue
        print(f"=== {fn.__name__} ===", flush=True)
        fn()
        print(f"PASS {fn.__name__}", flush=True)
    print("ALL SELECTED TESTS PASSED")
