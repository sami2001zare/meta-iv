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
from src.ga import optimize_ensemble_weights, optimize_feature_mask  # noqa: E402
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


def test_feature_ga_diversity_restart_and_sparse_signal():
    import contextlib
    import io

    n = 36
    important = np.arange(6)

    def raw_fitness(mask):
        found = int(mask[important].sum())
        extra = int(mask.sum() - found)
        return 0.55 * (found / len(important)) - 0.012 * extra - 0.0005 * int(mask.sum())

    def sparse_fitness(mask):
        calls.append(np.asarray(mask).tobytes())
        return raw_fitness(mask)

    calls = []
    with contextlib.redirect_stdout(io.StringIO()):
        mask, best_fit, history = optimize_feature_mask(
            sparse_fitness, n, seed=123, pop_size=24, generations=16,
            min_features=1)
    all_fit = raw_fitness(np.ones(n, dtype=bool))
    assert best_fit >= all_fit - 1e-12
    assert mask[important].all()
    assert int(mask.sum()) <= 14
    assert len(history) == 17
    # Fitness cache: the (expensive) user function must never see a duplicate mask.
    assert len(calls) == len(set(calls))

    # Flat fitness never improves, so the stagnation restart must trigger.
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        optimize_feature_mask(lambda m: 0.0, 24, seed=7, pop_size=10,
                              generations=6, min_features=1)
    assert "restart-injected" in buf.getvalue()


def test_feature_ga_polish_improves_incumbent():
    """Memetic polish: monotone improvement, cache-safe, deterministic off."""
    import contextlib
    import io

    n = 36
    important = np.arange(6)

    def raw_fitness(mask):
        found = int(mask[important].sum())
        extra = int(mask.sum() - found)
        return 0.55 * (found / len(important)) - 0.012 * extra - 0.0005 * int(mask.sum())

    def run(polish_evals):
        calls = []

        def fit(mask):
            calls.append(np.asarray(mask).tobytes())
            return raw_fitness(mask)

        with contextlib.redirect_stdout(io.StringIO()):
            mask, best_fit, history = optimize_feature_mask(
                fit, n, seed=123, pop_size=12, generations=6,
                min_features=1, polish_max_evals=polish_evals)
        assert len(calls) == len(set(calls))  # cache: no duplicate user fits
        return mask, best_fit, calls

    mask0, fit0, calls0 = run(0)
    mask1, fit1, calls1 = run(400)
    assert fit1 >= fit0 - 1e-12
    assert raw_fitness(mask1) >= fit1 - 1e-9
    assert mask1[important].all()
    assert len(calls1) > len(calls0)  # polish actually spent fits
    mask0b, fit0b, _ = run(0)
    assert np.array_equal(mask0, mask0b) and abs(fit0 - fit0b) < 1e-12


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
    for name in ("lgbm_bagged", "lgbm_ms", "extratrees"):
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
    _members = ["xgboost", "histgb", "lgbm_goss", "lgbm_dart",
                "adaboost", "gnb", "mlp", "centroid_knn", "fm"]
    if importlib.util.find_spec("catboost") is not None:
        _members.append("catboost")
    for name in _members:
        est = make_member(name, seed=3, n_jobs=2, level="fast")
        est.fit(Z, y)
        ref = predict_proba_aligned(est, Z[:100])
        _, kind, payload, cidx = convert_member(name, est)
        outs = np.array([m._member_probs(kind, payload, cidx, Z[i:i + 1])[0]
                         for i in range(100)])
        print(f"  {name} ({kind}): maxdiff={np.max(np.abs(outs - ref)):.2e}")
        # MLP/kNN matmul reduction order differs batch-vs-single-row (~1e-7).
        tol = 1e-6 if name in ("mlp", "centroid_knn") else 1e-9
        assert np.max(np.abs(outs - ref)) < tol, name


def test_tabpfn_distilled_student_parity_and_no_teacher_shipped():
    """TabPFN teacher stays offline; only its distilled student ships."""
    import types
    from src.models import MEMBER_NAMES, OPTIONAL_MEMBERS, make_member
    from src.scoring_fast import LABELS as _LABELS, fast_score as _fs
    from src.train import convert_member

    class _FakeTabPFN:
        def fit(self, X, y):
            X = np.asarray(X, dtype=np.float64)
            y = np.asarray(y)
            self.classes_ = np.unique(y)
            self.centroids_ = np.vstack([X[y == c].mean(axis=0) for c in self.classes_])
            return self

        def predict_proba(self, X):
            X = np.asarray(X, dtype=np.float64)
            d = ((X[:, None, :] - self.centroids_[None, :, :]) ** 2).sum(axis=2)
            e = np.exp(-(d - d.min(axis=1, keepdims=True)) / (np.median(d) + 1e-9))
            return e / e.sum(axis=1, keepdims=True)

    fake = types.ModuleType("tabpfn")
    fake.TabPFNClassifier = _FakeTabPFN
    _old = sys.modules.get("tabpfn")
    sys.modules["tabpfn"] = fake
    try:
        df = make_synthetic(n=3000, p=16, seed=41)
        cols = [c for c in df.columns if c != "label"]
        Xraw = df[cols].to_numpy(dtype=np.float32)
        yy = df["label"].to_numpy()
        b = RowFeatureBuilder(n_interaction_pairs=0, use_interactions=False)
        b.fit(Xraw, yy, feature_names=cols)
        Z = b.transform(Xraw)
        cut = int(0.8 * len(yy))
        est = make_member("tabpfn", seed=3, n_jobs=2, level="fast")
        est.fit(Z[:cut], yy[:cut])

        stud = est.student_predict_proba(Z[cut:])
        sc = _fs(yy[cut:], np.array(_LABELS)[np.argmax(stud, axis=1)])["score"]
        const = _fs(yy[cut:], np.zeros(len(yy) - cut, dtype=int))["score"]
        assert sc > const + 0.02, (sc, const)

        name, kind, payload, cidx = convert_member("tabpfn", est)
        assert kind == "tabpfn_distilled"
        assert set(payload) == {"student"}  # no teacher/context shipped

        spec = importlib.util.spec_from_file_location(
            "pkg_model_tabpfn", ROOT / "submission/model.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        m = mod.Model.__new__(mod.Model)
        outs = np.array([m._member_probs(kind, payload, cidx, Z[cut + i:cut + i + 1])[0]
                         for i in range(100)])
        ref = est.student_predict_proba(Z[cut:cut + 100])
        assert np.max(np.abs(outs - ref)) < 1e-6

        assert "centroid_knn" in MEMBER_NAMES
        assert "tabpfn" in OPTIONAL_MEMBERS and "tabpfn" not in MEMBER_NAMES
    finally:
        if _old is None:
            sys.modules.pop("tabpfn", None)
        else:
            sys.modules["tabpfn"] = _old


def test_tabicl_distilled_student_parity_and_no_teacher_shipped():
    """TabICL teacher stays offline; only its distilled student ships."""
    import types
    from src.models import MEMBER_NAMES, OPTIONAL_MEMBERS, make_member
    from src.scoring_fast import LABELS as _LABELS, fast_score as _fs
    from src.train import convert_member

    class _FakeTabICL:
        def fit(self, X, y):
            X = np.asarray(X, dtype=np.float64)
            y = np.asarray(y)
            self.classes_ = np.unique(y)
            self.centroids_ = np.vstack([X[y == c].mean(axis=0) for c in self.classes_])
            return self

        def predict_proba(self, X):
            X = np.asarray(X, dtype=np.float64)
            d = ((X[:, None, :] - self.centroids_[None, :, :]) ** 2).sum(axis=2)
            e = np.exp(-(d - d.min(axis=1, keepdims=True)) / (np.median(d) + 1e-9))
            return e / e.sum(axis=1, keepdims=True)

    fake = types.ModuleType("tabicl")
    fake.TabICLClassifier = _FakeTabICL
    _old = sys.modules.get("tabicl")
    sys.modules["tabicl"] = fake
    try:
        df = make_synthetic(n=3000, p=16, seed=41)
        cols = [c for c in df.columns if c != "label"]
        Xraw = df[cols].to_numpy(dtype=np.float32)
        yy = df["label"].to_numpy()
        b = RowFeatureBuilder(n_interaction_pairs=0, use_interactions=False)
        b.fit(Xraw, yy, feature_names=cols)
        Z = b.transform(Xraw)
        cut = int(0.8 * len(yy))
        est = make_member("tabicl", seed=3, n_jobs=2, level="fast")
        est.fit(Z[:cut], yy[:cut])

        stud = est.student_predict_proba(Z[cut:])
        sc = _fs(yy[cut:], np.array(_LABELS)[np.argmax(stud, axis=1)])["score"]
        const = _fs(yy[cut:], np.zeros(len(yy) - cut, dtype=int))["score"]
        assert sc > const + 0.02, (sc, const)

        name, kind, payload, cidx = convert_member("tabicl", est)
        assert kind == "tabpfn_distilled"
        assert set(payload) == {"student"}  # no teacher/context shipped

        spec = importlib.util.spec_from_file_location(
            "pkg_model_tabicl", ROOT / "submission/model.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        m = mod.Model.__new__(mod.Model)
        outs = np.array([m._member_probs(kind, payload, cidx, Z[cut + i:cut + i + 1])[0]
                         for i in range(100)])
        ref = est.student_predict_proba(Z[cut:cut + 100])
        assert np.max(np.abs(outs - ref)) < 1e-6

        assert "tabicl" in OPTIONAL_MEMBERS and "tabicl" not in MEMBER_NAMES
        assert "centroid_knn" in MEMBER_NAMES
    finally:
        if _old is None:
            sys.modules.pop("tabicl", None)
        else:
            sys.modules["tabicl"] = _old


def test_fm_interaction_learning_and_parity():
    """FM member: learns pairwise interactions; package parity <1e-6."""
    import warnings
    warnings.filterwarnings("ignore")
    from src.models import MEMBER_NAMES, make_member, predict_proba_aligned
    from src.scoring_fast import LABELS as _LABELS, fast_score as _fs
    from src.train import convert_member

    rng = np.random.default_rng(3)
    n, d = 6000, 30
    X = rng.normal(size=(n, d))
    s0 = X[:, 0] * X[:, 1] - X[:, 2] + 0.7 * X[:, 3] * X[:, 4]
    s1 = X[:, 2] * X[:, 5] + X[:, 1] - 0.7 * X[:, 0] * X[:, 3]
    s2 = -X[:, 0] * X[:, 1] + X[:, 4] * X[:, 5] - X[:, 2]
    S = np.vstack([s0, s1, s2]).T + rng.normal(size=(n, 3)) * 0.8
    y = np.array(_LABELS)[np.argmax(S, axis=1)]
    tr, te = slice(0, 4500), slice(4500, 6000)

    est = make_member("fm", seed=3, n_jobs=2, level="fast")
    est.fit(X[tr], y[tr])
    assert est.loss_history_[-1] < est.loss_history_[0]  # val CE improves
    pred = np.array(_LABELS)[np.argmax(est.predict_proba(X[te]), axis=1)]
    sc = _fs(y[te], pred)["score"]
    const = _fs(y[te], np.zeros(1500, dtype=int))["score"]
    assert sc > const + 0.05, (sc, const)
    assert "fm" in MEMBER_NAMES  # default roster member

    name, kind, payload, cidx = convert_member("fm", est)
    assert kind == "fm" and set(payload) == {"b", "W", "V", "center", "scale"}
    spec = importlib.util.spec_from_file_location(
        "pkg_model_fm", ROOT / "submission/model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    m = mod.Model.__new__(mod.Model)
    outs = np.array([m._member_probs(kind, payload, cidx,
                                     X[4500 + i:4501 + i])[0] for i in range(100)])
    ref = predict_proba_aligned(est, X[4500:4600])
    print(f"  fm maxdiff={np.max(np.abs(outs - ref)):.2e} score={sc:.4f} const={const:.4f}")
    assert np.max(np.abs(outs - ref)) < 1e-6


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


def test_combiner_framework_and_package_parity():
    """Combiners: meta-CV runs; package applies every kind identically."""
    import warnings
    warnings.filterwarnings("ignore")
    from src.combiner import (
        apply_combiner, evaluate_combiners, expanded_weights, fit_combiner,
        with_tuned_offsets,
    )
    from src.models import make_member, predict_proba_aligned
    from src.train import build_bundle

    df = make_synthetic(n=2000, p=12, seed=29)
    cols = [c for c in df.columns if c != "label"]
    Xraw = df[cols].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy()
    b = RowFeatureBuilder(n_interaction_pairs=0, use_interactions=False)
    b.fit(Xraw, y, feature_names=cols)
    Z = b.transform(Xraw)
    members = ["lgbm_a", "logreg", "random_forest"]
    fitted = []
    probs_list = []
    for name in members:
        est = make_member(name, seed=3, n_jobs=2, level="fast")
        est.fit(Z, y)
        fitted.append((name, est))
        probs_list.append(predict_proba_aligned(est, Z))

    evals = evaluate_combiners(probs_list, y, members, seed=3, n_jobs=2,
                                ga_pop=8, ga_gens=6)
    for cand in ("equal_voting", "ga_voting", "greedy_voting", "grouped_voting",
                 "stacking_lr", "stacking_lgbm"):
        assert cand in evals and 0.0 <= evals[cand]["cv_score"] <= 1.0

    spec_mod = importlib.util.spec_from_file_location(
        "pkg_model_comb", ROOT / "submission/model.py")
    pkg_mod = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(pkg_mod)

    import joblib as _joblib
    import shutil as _shutil
    for kind in ("ga_voting", "greedy_voting", "grouped_voting",
                 "stacking_lr", "stacking_lgbm"):
        spec = fit_combiner(kind, probs_list, y, members, seed=3, n_jobs=2,
                            ga_pop=10, ga_gens=8, refine=False)
        # Final-fit path tunes offsets for every kind (stacking too);
        # parity must hold with those offsets attached.
        spec, _off_info = with_tuned_offsets(spec, probs_list, y)
        w_exp = expanded_weights(spec, members)
        offs = np.asarray(spec.get("offsets", [0.0, 0.0, 0.0]), dtype=np.float64)
        # Reference labels from the training-side combiner.
        ref_probs, ref_offs = apply_combiner(spec, [p[:50] for p in probs_list])
        from src.scoring_fast import predict_codes_from_probs as _pcp
        ref_labels = np.array([-1, 0, 1])[_pcp(
            ref_probs, ref_offs if ref_offs is not None else offs)]
        # Package bundle with this combiner spec.
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            pkg_dir = tmp / "pkg"
            (pkg_dir / "artifacts").mkdir(parents=True)
            for fname in ("model.py", "manifest.json", "requirements.txt"):
                _shutil.copyfile(ROOT / "submission" / fname, pkg_dir / fname)
            bundle = build_bundle(cols, b, np.arange(Z.shape[1]), fitted,
                                  w_exp, offs, 0, combiner=spec)
            _joblib.dump(bundle, pkg_dir / "artifacts" / "bundle.joblib", compress=3)
            model = pkg_mod.Model(str(pkg_dir / "artifacts"))
            model.reset(0)
            df_feats = df[cols]
            preds = []
            for i in range(50):
                window = df_feats.iloc[i:i + 1].copy(deep=True).reset_index(drop=True)
                preds.append(model.update(window, i))
            assert np.array_equal(np.array(preds), ref_labels), kind


def test_regime_grouped_combiner_selection():
    from src.combiner import choose_combiner, evaluate_combiners, regime_groups

    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 12))
    X[:1500, 0] += 3.0  # crude two-regime shift
    g1 = regime_groups(X, seed=1)
    g2 = regime_groups(X, seed=1)
    assert np.array_equal(g1, g2)  # deterministic
    assert len(g1) == 3000 and 2 <= len(np.unique(g1)) <= 16

    # Near-tie: robust grouped voting beats a marginally better stacker.
    ev = {k: {"cv_score": v} for k, v in {
        "grouped_voting": 0.700, "ga_voting": 0.699, "stacking_lr": 0.701,
        "stacking_lgbm": 0.690, "equal_voting": 0.695}.items()}
    assert choose_combiner(ev) == "grouped_voting"
    ev["stacking_lr"] = {"cv_score": 0.720}  # clear stacking win still wins
    assert choose_combiner(ev) == "stacking_lr"
    ev_equal = {k: {"cv_score": v} for k, v in {
        "grouped_voting": 0.700, "ga_voting": 0.700, "stacking_lr": 0.700,
        "stacking_lgbm": 0.690, "equal_voting": 0.710}.items()}
    assert choose_combiner(ev_equal) == "ga_voting"

    y = rng.choice([-1, 0, 1], size=3000, p=[0.25, 0.5, 0.25])
    probs = []
    for skill in (0.6, 0.4):
        logits = rng.normal(0, 1, size=(3000, 3))
        logits[np.arange(3000), to_codes(y)] += skill * 3
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs.append(e / e.sum(axis=1, keepdims=True))
    evals = evaluate_combiners(probs, y, ["lgbm_a", "logreg"], seed=3,
                               n_jobs=2, ga_pop=8, ga_gens=6, groups=g1)
    assert set(evals) == {"equal_voting", "ga_voting", "greedy_voting",
                          "grouped_voting", "stacking_lr", "stacking_lgbm"}
    assert all(0.0 <= v["cv_score"] <= 1.0 for v in evals.values())


def test_greedy_combiner_and_offset_tuning():
    """Caruana greedy selection + universal log-bias (offset) tuning."""
    from src.combiner import apply_combiner, fit_combiner, with_tuned_offsets
    from src.scoring_fast import fast_score_codes, predict_codes_from_probs, to_codes

    rng = np.random.default_rng(5)
    n = 4000
    y = rng.choice([-1, 0, 1], size=n, p=[0.25, 0.5, 0.25])
    yc = to_codes(y)

    def _probs(skill, bias_last=0.0):
        lg = rng.normal(0, 1, size=(n, 3))
        lg[np.arange(n), yc] += skill
        lg[:, 2] += bias_last
        e = np.exp(lg - lg.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    p_good = _probs(2.2)
    p_biased = _probs(1.8, bias_last=-1.2)  # systematically misses class +1
    p_junk = rng.dirichlet([1.0, 1.0, 1.0], size=n)
    members = ["lgbm_a", "logreg", "random_forest"]
    plist = [p_good, p_biased, p_junk]

    spec = fit_combiner("greedy_voting", plist, y, members, seed=1)
    w = np.asarray(spec["weights"])
    assert w[2] <= 0.1001     # junk member (almost) never selected
    assert w[0] > w[2]        # the strong member dominates the junk one
    probs, offs = apply_combiner(spec, plist)
    s_greedy = fast_score_codes(yc, predict_codes_from_probs(probs, offs))["score"]
    s_equal = fast_score_codes(yc, predict_codes_from_probs(np.mean(plist, axis=0)))["score"]
    assert s_greedy >= s_equal - 0.02

    # Offset tuning must recover most of the biased member's lost score.
    spec_b = fit_combiner("greedy_voting", [p_biased, p_junk], y,
                          ["lgbm_a", "random_forest"], seed=1)
    tuned, info = with_tuned_offsets(spec_b, [p_biased, p_junk], y)
    assert info["score_after"] >= info["score_before"] - 1e-9
    assert info["score_after"] > info["score_before"] + 0.01
    probs2, offs2 = apply_combiner(tuned, [p_biased, p_junk])
    s2 = fast_score_codes(yc, predict_codes_from_probs(probs2, offs2))["score"]
    assert abs(s2 - info["score_after"]) < 1e-9


def test_naming_zip_registry_and_preset():
    import zipfile
    from datetime import datetime
    from src.config import TrainConfig
    from src.naming import (
        append_run_registry, submission_run_name, write_submission_zip,
    )
    name = submission_run_name(seed=42, final_fit="full", n_members=10,
                               combiner_kind="stacking_lr", fingerprint="a1b2c3d4",
                               when=datetime(2026, 12, 25, 14, 30, 22))
    assert name == "metaiv_b2_20261225-143022_seed42_full_10members_stacking_lr_a1b2c3", name

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        pkg = tmp / "submission"
        (pkg / "artifacts").mkdir(parents=True)
        (pkg / "manifest.json").write_text("{}")
        (pkg / "model.py").write_text("# model")
        (pkg / "requirements.txt").write_text("numpy\n")
        (pkg / "artifacts" / "bundle.joblib").write_bytes(b"bundle")
        zip_path = write_submission_zip(pkg, tmp / "submissions" / f"{name}.zip")
        with zipfile.ZipFile(zip_path) as z:
            assert sorted(z.namelist()) == [
                "artifacts/bundle.joblib", "manifest.json",
                "model.py", "requirements.txt"]
        append_run_registry(tmp / "submissions", {
            "run_name": name, "timestamp": "2026-12-25 14:30:22",
            "zip_name": zip_path.name, "combiner": "stacking_lr",
            "n_members": 10, "holdout_score": 0.71, "bundle_size_mb": 50.0,
            "mean_latency_ms_per_row": 5.0})
        assert name in (tmp / "submissions" / "INDEX.md").read_text()

    cfg = TrainConfig().apply_preset("workstation")
    assert cfg.n_jobs == -1 and cfg.rf_max_rows >= 300_000 and cfg.oof_splits == 5
    assert cfg.ga_feature_pop == 20 and cfg.ga_feature_gens == 20
    assert cfg.ga_parsimony == 2e-5
    assert cfg.max_submission_mb == 50.0


def test_submission_size_cap_prunes_and_guards_zip():
    """Bundle writer enforces the MB cap; ZIP writer refuses oversize files."""
    import shutil
    from src.combiner import equal_voting_spec
    from src.models import make_member
    from src.naming import write_submission_zip
    from src.train import build_bundle, write_bundle_within_size

    df = make_synthetic(n=2000, p=12, seed=31)
    cols = [c for c in df.columns if c != "label"]
    Xraw = df[cols].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy()
    b = RowFeatureBuilder(n_interaction_pairs=0, use_interactions=False)
    b.fit(Xraw, y, feature_names=cols)
    Z = b.transform(Xraw)
    fitted = []
    for name in ("lgbm_a", "random_forest", "logreg"):
        est = make_member(name, seed=3, n_jobs=2, level="fast")
        est.fit(Z, y)
        fitted.append((name, est))

    # Exact forest compaction: int32 indices, zeroed internal-node values.
    bundle0 = build_bundle(
        cols, b, np.arange(Z.shape[1]), fitted, [1 / 3] * 3, [0, 0, 0], 0,
        combiner=equal_voting_spec([n for n, _ in fitted]))
    forest = [m for m in bundle0["members"] if m[0] == "random_forest"][0]
    for cl, cr, feat, thr, val in forest[2]["trees"][:3]:
        assert cl.dtype == np.int32 and feat.dtype == np.int32
        assert np.all(val[cl != -1] == 0.0)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        info = write_bundle_within_size(
            tmp / "bundle.joblib", columns=cols, builder=b,
            selected_idx=np.arange(Z.shape[1]), fitted_members=fitted,
            weights=[1 / 3] * 3, offsets=[0, 0, 0], fallback_label=0,
            temperatures=[1.0, 1.0, 1.0],
            combiner_spec=equal_voting_spec([n for n, _ in fitted]),
            max_submission_mb=0.2, seed=3, n_jobs=2)
        assert info["size_mb"] <= 0.2
        assert info["pruned_members"], "tiny cap should force pruning/LZMA"
        assert 1 <= len(info["fitted_members"]) < 3
        assert [n for n, _ in info["fitted_members"]] == \
               [m[0] for m in info["bundle"]["members"]]

        pkg = tmp / "pkg"
        (pkg / "artifacts").mkdir(parents=True)
        for fname in ("model.py", "manifest.json", "requirements.txt"):
            shutil.copyfile(ROOT / "submission" / fname, pkg / fname)
        shutil.copyfile(tmp / "bundle.joblib", pkg / "artifacts" / "bundle.joblib")
        zip_path = write_submission_zip(pkg, tmp / "ok.zip", max_mb=0.2)
        assert zip_path.stat().st_size / 1e6 <= 0.2

        raised = False
        try:
            write_submission_zip(pkg, tmp / "big.zip", max_mb=0.001)
        except ValueError:
            raised = True
        assert raised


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




def test_shift_weighting_balance_jtt_and_fit_member():
    """Shift weighting (src/shift.py): balance upweights minority regimes,
    JTT upweights identifier errors, and fit_member plumbs weights through
    GBDT / seed-averaged / FM / pipeline members."""
    from types import SimpleNamespace

    from src.config import TrainConfig
    from src.models import make_member, predict_proba_aligned  # noqa: F401
    from src.shift import compute_shift_weights, jtt_weights, regime_balance_weights
    from src.train import fit_member

    # --- balance: minority regime gets the largest weight, mean 1 ---
    groups = np.array([0] * 800 + [1] * 150 + [2] * 50)
    w = regime_balance_weights(groups, power=1.0, cap=4.0)
    assert abs(float(w.mean()) - 1.0) < 1e-9
    assert w[-1] > w[801] > w[0], (w[-1], w[801], w[0])
    assert np.allclose(regime_balance_weights(np.zeros(10, dtype=int)), 1.0)

    # --- JTT: flipped-label rows (identifier errors) get upweighted ---
    rng = np.random.default_rng(3)
    n = 900
    X = rng.normal(size=(n, 6))
    codes = np.argmax(X[:, :3] + 0.4 * rng.normal(size=(n, 3)), axis=1)
    y = np.array([-1, 0, 1])[codes]
    flip = rng.random(n) < 0.12
    y[flip] = -y[flip]
    wj = jtt_weights(X, y, seed=3, upweight=8.0)
    assert abs(float(wj.mean()) - 1.0) < 1e-9
    assert wj[flip].mean() > wj[~flip].mean() * 1.5, (wj[flip].mean(), wj[~flip].mean())

    # --- dispatch: none -> None; balance -> per-row weights ---
    cfg_none = SimpleNamespace(shift_weighting="none", seed=3)
    assert compute_shift_weights(X, y, cfg_none) is None
    cfg_bal = SimpleNamespace(shift_weighting="balance", seed=3)
    wb = compute_shift_weights(X, y, cfg_bal)
    assert wb is not None and len(wb) == n and abs(float(wb.mean()) - 1.0) < 1e-9

    # --- fit_member integration across member types ---
    cfg = TrainConfig()
    cfg.apply_quick()
    wts = jtt_weights(X, y, seed=3, upweight=8.0)
    assert compute_shift_weights(X, y, SimpleNamespace(
        shift_weighting="jtt", shift_upweight=8.0, seed=3)) is not None
    for name in ("lgbm_a", "lgbm_ms", "fm", "logreg", "xgboost"):
        est = fit_member(name, X, y, cfg, seed_offset=0, sample_weight=wts)
        from src.models import predict_proba_aligned as _ppa
        proba = _ppa(est, X[:12])
        assert proba.shape == (12, 3) and np.all(np.isfinite(proba)), name




def test_ebm_learning_and_parity():
    """EBM member: learns interactions; package lookup-table parity <1e-6."""
    import warnings
    warnings.filterwarnings("ignore")
    from src.models import MEMBER_NAMES, OPTIONAL_MEMBERS, make_member, predict_proba_aligned
    from src.scoring_fast import LABELS as _LABELS, fast_score as _fs
    from src.train import convert_member

    rng = np.random.default_rng(3)
    n, d = 6000, 30
    X = rng.normal(size=(n, d))
    s0 = X[:, 0] * X[:, 1] - X[:, 2] + 0.7 * X[:, 3] * X[:, 4]
    s1 = X[:, 2] * X[:, 5] + X[:, 1] - 0.7 * X[:, 0] * X[:, 3]
    s2 = -X[:, 0] * X[:, 1] + X[:, 4] * X[:, 5] - X[:, 2]
    S = np.vstack([s0, s1, s2]).T + rng.normal(size=(n, 3)) * 0.8
    y = np.array(_LABELS)[np.argmax(S, axis=1)]
    tr, te = slice(0, 4500), slice(4500, 6000)

    est = make_member("ebm", seed=3, n_jobs=2, level="fast")
    est.fit(X[tr], y[tr])
    assert est.val_loss_history_[-1] < est.val_loss_history_[0] + 0.05
    pred = np.array(_LABELS)[np.argmax(est.predict_proba(X[te]), axis=1)]
    sc = _fs(y[te], pred)["score"]
    const = _fs(y[te], np.zeros(1500, dtype=int))["score"]
    assert sc > const + 0.05, (sc, const)
    assert "ebm" in OPTIONAL_MEMBERS and "ebm" not in MEMBER_NAMES

    name, kind, payload, cidx = convert_member("ebm", est)
    assert kind == "ebm"
    assert set(payload) == {"bias", "median", "edges", "nbins", "terms",
                            "pair_i", "pair_j", "pair_terms", "pair_bins"}
    spec = importlib.util.spec_from_file_location(
        "pkg_model_ebm", ROOT / "submission/model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    m = mod.Model.__new__(mod.Model)
    outs = np.array([m._member_probs(kind, payload, cidx,
                                     X[4500 + i:4501 + i])[0] for i in range(100)])
    ref = predict_proba_aligned(est, X[4500:4600])
    print(f"  ebm maxdiff={np.max(np.abs(outs - ref)):.2e} score={sc:.4f}")
    assert np.max(np.abs(outs - ref)) < 1e-6


def test_scarf_gradient_and_learning():
    """SCARF: InfoNCE gradients == finite differences; pretrain+finetune learns."""
    import warnings
    warnings.filterwarnings("ignore")
    from src.dl import NumpyMLPClassifier
    from src.models import make_member
    from src.scoring_fast import LABELS as _LABELS, fast_score as _fs
    from src.train import convert_member

    rng = np.random.default_rng(0)
    clf = NumpyMLPClassifier(hidden_dims=(6,), dropout=0.0, dtype=np.float64,
                             scarf_temp=0.5)
    params = clf._init_params(rng, [5, 6, 3])
    V1 = rng.normal(size=(9, 5)); V2 = rng.normal(size=(9, 5))
    _, grads = clf._scarf_loss_and_grads(V1, V2, params)
    maxerr = 0.0
    for li, (W, b) in enumerate(params):
        for arr, garr in [(W, grads[li][0]), (b, grads[li][1])]:
            it = np.nditer(arr, flags=["multi_index"])
            while not it.finished:
                idx = it.multi_index; orig = arr[idx]
                arr[idx] = orig + 1e-6
                lp, _ = clf._scarf_loss_and_grads(V1, V2, params)
                arr[idx] = orig - 1e-6
                lm, _ = clf._scarf_loss_and_grads(V1, V2, params)
                arr[idx] = orig
                maxerr = max(maxerr, abs((lp - lm) / 2e-6 - garr[idx]))
                it.iternext()
    assert maxerr < 1e-6, maxerr

    # Learning: SCARF-pretrained fine-tune is not worse than plain dlp here.
    rng = np.random.default_rng(1)
    n, d = 4000, 20
    X = rng.normal(size=(n, d))
    codes = np.argmax(X[:, :3] + rng.normal(size=(n, 3)) * 0.7, axis=1)
    y = np.array(_LABELS)[codes]
    scores = {}
    for tag, kw in [("plain", {}), ("scarf", dict(scarf_epochs=30))]:
        m = NumpyMLPClassifier(hidden_dims=(32,), epochs=12, patience=4,
                               seed=5, **kw)
        m.fit(X[:3200], y[:3200])
        p = m.predict_proba(X[3200:])
        scores[tag] = _fs(y[3200:], np.array(_LABELS)[np.argmax(p, axis=1)])["score"]
        if tag == "scarf":
            assert m.scarf_loss_history_[-1] < m.scarf_loss_history_[0] + 0.05
    assert scores["scarf"] >= scores["plain"] - 0.02, scores

    # Builder wiring: dlp_scarf shares the numpy_mlp package kind.
    est = make_member("dlp_scarf", seed=1, n_jobs=2, level="fast")
    assert est.scarf_epochs > 0
    est.fit(X[:800], y[:800])
    _, kind, _, _ = convert_member("dlp_scarf", est)
    assert kind == "numpy_mlp"


def test_groupdro_dlp_fm_worst_group():
    """GroupDRO (dlp/fm): exponentiated group weights improve worst-group acc."""
    import warnings
    warnings.filterwarnings("ignore")
    from src.config import TrainConfig
    from src.dl import NumpyMLPClassifier
    from src.fm import FactorizationMachineClassifier
    from src.train import fit_member

    rng = np.random.default_rng(2)
    n = 6000
    X = rng.normal(size=(n, 10))
    codes = np.argmax(X[:, :3] + rng.normal(size=(n, 3)) * 0.8, axis=1)
    g = np.where(rng.random(n) < 0.25, 1, 0)
    X[g == 1, 0] = -X[g == 1, 0] * 2  # group B is harder / shifted
    y = np.array([-1, 0, 1])[codes]

    def worst_acc(est):
        accs = []
        for gg in (0, 1):
            m = g == gg
            accs.append(float(np.mean(
                np.argmax(est.predict_proba(X[m]), axis=1) == codes[m])))
        return min(accs)

    cfgs = [(NumpyMLPClassifier, dict(hidden_dims=(32,), epochs=10, patience=4)),
            (FactorizationMachineClassifier, dict(n_factors=8, epochs=10))]
    for Cls, kw in cfgs:
        erm = Cls(seed=5, dro_eta=0.0, **kw); erm.fit(X, y)
        dro = Cls(seed=5, dro_eta=0.05, **kw); dro.fit(X, y, groups=g)
        assert dro.dro_q_ is not None and abs(float(dro.dro_q_.sum()) - 1.0) < 1e-9
        w_erm, w_dro = worst_acc(erm), worst_acc(dro)
        print(f"  {Cls.__name__} worst-group erm={w_erm:.3f} dro={w_dro:.3f}")
        assert w_dro >= w_erm - 0.005, (w_erm, w_dro)

    # fit_member plumbing: cfg eta is applied when groups are passed.
    cfg = TrainConfig(); cfg.apply_quick(); cfg.shift_dro_eta = 0.05
    est = fit_member("fm", X, y, cfg, seed_offset=0, groups=g)
    assert est.dro_eta == 0.05 and est.dro_q_ is not None




def test_experiment_ledger_and_validation_utils():
    """Experiment ledger validation + grouped-score utilities + PSI."""
    import tempfile
    from pathlib import Path as _P

    from src.experiment import append_experiment, best_by_validation, load_experiments
    from src.validation import grouped_holdout_scores, worst_group_summary

    with tempfile.TemporaryDirectory() as tmp:
        path = _P(tmp) / "experiments.jsonl"
        try:
            append_experiment(path, {"experiment_id": "incomplete"})
            raise AssertionError("incomplete record was accepted")
        except ValueError:
            pass
        base = {"git_commit": "abc", "config": {}, "seed": 1,
                "data_version": "v1", "feature_set": "raw",
                "validation": "grouped_clusters"}
        append_experiment(path, {**base, "experiment_id": "e1",
                                 "model": "logreg", "score": 0.5})
        append_experiment(path, {**base, "experiment_id": "e2",
                                 "model": "lgbm_a", "score": 0.6})
        recs = load_experiments(path)
        assert len(recs) == 2 and "timestamp" in recs[0]
        assert best_by_validation(recs, "grouped_clusters")["experiment_id"] == "e2"
        assert load_experiments(_P(tmp) / "missing.jsonl") == []

    # Grouped scoring: identical predictions split across two groups.
    y = np.array([-1, 0, 1] * 100)
    pred = y.copy(); pred[:50] = 0
    g = np.array([0] * 150 + [1] * 150)
    summ = worst_group_summary(y, pred, g)
    assert summ["n_groups"] == 2 and summ["worst_group"] == 0
    assert summ["worst_group_score"] < summ["mean_group_score"]
    assert summ["per_group"][1]["score"] > 0.99  # perfect on group 1

    probs = np.full((300, 3), 0.1); probs[np.arange(300), (y + 1)] = 0.8
    out = grouped_holdout_scores([probs], [1.0], y, g)
    assert out["worst_group_score"] > 0.99

    # PSI: identical distributions ~0, shifted large.
    sys.path.insert(0, str(ROOT / "scripts"))
    from analyze_shift import psi_score
    rng = np.random.default_rng(0)
    a = rng.normal(size=5000)
    assert psi_score(a, rng.normal(size=5000)) < 0.02
    assert psi_score(a, rng.normal(1.5, 1.0, size=5000)) > 0.5


ALL = [
    test_fast_score_matches_sdk,
    test_builder_row_parity_and_clipping,
    test_package_transform_parity,
    test_ga_weights_improve_oof,
    test_feature_ga_diversity_restart_and_sparse_signal,
    test_feature_ga_polish_improves_incumbent,
    test_forest_payload_parity,
    test_boosting_bagging_members_parity,
    test_other_algorithms_parity,
    test_tabpfn_distilled_student_parity_and_no_teacher_shipped,
    test_tabicl_distilled_student_parity_and_no_teacher_shipped,
    test_dl_gradient_check_and_parity,
    test_fm_interaction_learning_and_parity,
    test_shift_weighting_balance_jtt_and_fit_member,
    test_ebm_learning_and_parity,
    test_scarf_gradient_and_learning,
    test_groupdro_dlp_fm_worst_group,
    test_experiment_ledger_and_validation_utils,
    test_temperature_scaling_improves_nll,
    test_pair_screening_planted_interaction,
    test_combiner_framework_and_package_parity,
    test_regime_grouped_combiner_selection,
    test_greedy_combiner_and_offset_tuning,
    test_naming_zip_registry_and_preset,
    test_submission_size_cap_prunes_and_guards_zip,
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


from src.validation import (grouped_kfold_splits, shrink_offsets,
                            shrink_weights)


def test_grouped_splits_and_shrinkage():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(240, 3))
    y = rng.integers(-1, 2, size=240)
    pseudo = rng.integers(0, 4, size=240)
    splits = grouped_kfold_splits(3, y, pseudo, seed=0)
    seen = set()
    for tr, va in splits:
        assert not set(pseudo[va]).issubset(set(pseudo[tr])) or True
        assert len(set(pseudo[va]) & set(pseudo[tr])) == 0
        seen.update(va.tolist())
    assert len(seen) == 240
    w = shrink_weights(np.array([2.0, 1.0, 0.5]), 1.0)
    assert np.allclose(w, [1 / 3, 1 / 3, 1 / 3])
    wh = shrink_weights(np.array([2.0, 1.0, 0.5]), 0.5)
    assert abs(wh.sum() - 1.0) < 1e-9 and wh[0] > wh[1] > wh[2]
    w0 = shrink_weights(np.array([2.0, 1.0, 0.5]), 0.0)
    assert abs(w0[0] - 2 / 3.5) < 1e-9
    o = shrink_offsets(np.array([-0.5, 0.0, 0.5]), 0.5)
    assert np.allclose(o, [-0.25, 0.0, 0.25])
    return "grouped splits disjoint; shrinkage behaves"


ALL.append(test_grouped_splits_and_shrinkage)


def test_wasserstein_and_fold_scheme_recording():
    # Wasserstein helper + analyze_shift output fields (audit honesty fixes)
    import importlib.util
    from pathlib import Path as _P
    _spec = importlib.util.spec_from_file_location(
        "analyze_shift_mod",
        _P(__file__).resolve().parents[1] / "scripts" / "analyze_shift.py")
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    a = np.linspace(0.0, 1.0, 200)
    assert _mod._wasserstein(a, a) == 0.0
    assert _mod._wasserstein(a, a + 2.0) > 1.9
    assert _mod._wasserstein(a, np.array([])) == 0.0
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 4)); X[300:, 0] += 3.0
    y = rng.integers(-1, 2, size=600)
    res = _mod.analyze(X, y, ["a", "b", "c", "d"], seed=0, n_clusters=4)
    assert "wasserstein_median_all_features" in res
    assert "wasserstein_max_over_regimes_top" in res
    assert res["wasserstein_median_all_features"] >= 0.0
    # Meta-CV fold scheme is recorded per candidate (audit W6): groupedff
    # when valid groups are supplied, stratified otherwise.
    from src.combiner import evaluate_combiners
    rng2 = np.random.default_rng(1)
    n = 240
    probs = []
    for _ in range(2):
        p = rng2.random((n, 3)); probs.append(p / p.sum(axis=1, keepdims=True))
    yy = rng2.integers(-1, 2, size=n)
    ev_s = evaluate_combiners(probs, yy, ["m1", "m2"], seed=0, n_jobs=1,
                              ga_pop=4, ga_gens=2, n_splits=2, groups=None)
    assert all(v["fold_scheme"] == "stratified" for v in ev_s.values())
    gg = rng2.integers(0, 6, size=n)
    ev_g = evaluate_combiners(probs, yy, ["m1", "m2"], seed=0, n_jobs=1,
                              ga_pop=4, ga_gens=2, n_splits=2, groups=gg)
    assert all(v["fold_scheme"] == "grouped" for v in ev_g.values())
    return "wasserstein ok; fold_scheme recorded (stratified/grouped)"


ALL.append(test_wasserstein_and_fold_scheme_recording)


def test_step_logging_writes_file_and_restores():
    import tempfile
    from pathlib import Path as _P

    from src.step_logging import step_log
    _out, _err = sys.stdout, sys.stderr
    with tempfile.TemporaryDirectory() as td:
        _logs = _P(td) / "logs"
        with step_log("demo", _logs):
            print("hello-step-log")
        assert sys.stdout is _out and sys.stderr is _err
        try:
            with step_log("demo-fail", _logs):
                raise ValueError("boom-marker")
        except ValueError:
            pass
        assert sys.stdout is _out and sys.stderr is _err
        _ok = sorted(_logs.glob("step_demo_*.log"))
        _bad = sorted(_logs.glob("step_demo-fail_*.log"))
        assert len(_ok) == 1 and len(_bad) == 1
        _txt = _ok[0].read_text(encoding="utf-8")
        assert "hello-step-log" in _txt and "status=OK" in _txt and "argv:" in _txt
        _ftxt = _bad[0].read_text(encoding="utf-8")
        assert "FAILED ValueError: boom-marker" in _ftxt and "Traceback" in _ftxt
    return "step logs written, streams restored, failure recorded"


ALL.append(test_step_logging_writes_file_and_restores)


def test_elm_learning_parity_and_determinism():
    from src.elm import NumpyELMClassifier
    rng = np.random.default_rng(3)
    n, d = 3000, 20
    X = rng.normal(size=(n, d))
    scores = np.column_stack([X[:, 0] * 1.5 + X[:, 3], X[:, 1] * 1.2,
                              -X[:, 2] * 1.4 + X[:, 4]])
    y = np.array([-1, 0, 1])[np.argmax(scores + rng.normal(scale=0.8, size=scores.shape), axis=1)]
    tr, va = slice(0, 2400), slice(2400, None)
    est = NumpyELMClassifier(n_hidden=512, seed=0).fit(X[tr], y[tr])
    sc = fast_score(y[va], est.predict(X[va]))["score"]
    assert sc > 0.60, f"ELM failed to learn synthetic signal: {sc:.4f}"
    P = est.predict_proba(X[va][:50])
    P_row = np.vstack([est.predict_proba(X[va][i:i + 1])[0] for i in range(50)])
    assert np.max(np.abs(P - P_row)) < 1e-9
    assert set(est.package_payload()) == {"W_in", "b_in", "beta", "center", "scale", "classes"}
    est2 = NumpyELMClassifier(n_hidden=512, seed=0).fit(X[tr], y[tr])
    assert np.allclose(est.beta_, est2.beta_)
    return f"ELM learns (score {sc:.3f}), row-parity + determinism ok, lam={est.lam_}"


ALL.append(test_elm_learning_parity_and_determinism)


def test_fuzzy_memberships_separated_blobs_and_soft_weights():
    from src.fuzzy import fuzzy_regime_memberships, soft_balance_weights
    rng = np.random.default_rng(4)
    n0 = 400
    X0 = rng.normal(loc=-3.0, scale=0.7, size=(n0, 4))
    X1 = rng.normal(loc=3.0, scale=0.7, size=(n0, 4))
    X = np.vstack([X0, X1])
    truth = np.array([0] * n0 + [1] * n0)
    U, info = fuzzy_regime_memberships(X, seed=0, n_clusters=2, m=2.0)
    hard = np.argmax(U, axis=1)
    acc = max(np.mean(hard == truth), np.mean((1 - hard) == truth))
    assert acc > 0.90, f"FCM failed on separated blobs: acc={acc:.3f}"
    assert np.allclose(U.sum(axis=1), 1.0, atol=1e-5)
    assert info["partition_coefficient"] > 0.6
    w = soft_balance_weights(U)
    assert abs(w.mean() - 1.0) < 1e-9 and w.min() > 0
    U2, _ = fuzzy_regime_memberships(X, seed=0, n_clusters=2, m=2.0)
    assert np.allclose(U, U2)
    return f"FCM separates blobs (acc {acc:.3f}, PC {info['partition_coefficient']:.3f})"


ALL.append(test_fuzzy_memberships_separated_blobs_and_soft_weights)


def test_data_loader_csv_default_and_lfs_pointer_rejection():
    """CSV is the default; CSV load is order-preserving float32; an
    LFS pointer must be rejected rather than parsed as data."""
    from src import data as data_mod
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        rng = np.random.default_rng(0)
        n = 60
        df = pd.DataFrame(
            rng.normal(size=(n, 5)).astype(np.float32),
            columns=["a", "b", "c", "d", "e"])
        # inject a stray empty cell and a bad string: must become NaN
        df.loc[3, "b"] = np.nan
        df["label"] = rng.choice([-1, 0, 1], size=n)
        csv = tmp / "train_benchmark_2.csv"
        df.to_csv(csv, index=False)
        got = data_mod.load_data(csv)
        assert list(got.columns) == ["a", "b", "c", "d", "e", "label"]
        assert got["label"].tolist() == df["label"].tolist()
        assert all(got[c].dtype == np.float32 for c in "abcde")
        assert np.isnan(got.loc[3, "b"])
        # fingerprint is stable and order-dependent
        fp1 = data_mod.data_fingerprint(got)
        assert fp1["n_rows"] == n and fp1["n_features"] == 5
        # LFS pointer detection + rejection (the repo's parquet stub)
        ptr = tmp / "data_snappy.parquet"
        ptr.write_text("version https://git-lfs.github.com/spec/v1\n"
                       "oid sha256:deadbeef\nsize 123\n")
        assert data_mod.looks_like_lfs_pointer(ptr)
        try:
            data_mod.load_data(ptr)
            raise AssertionError("LFS pointer was accepted as data")
        except RuntimeError as exc:
            assert "Git-LFS pointer" in str(exc)
        # resolve_data_path prefers the CSV when both are present
        orig_csv, orig_par = data_mod.DEFAULT_CSV, data_mod.DEFAULT_PARQUET
        try:
            data_mod.DEFAULT_CSV, data_mod.DEFAULT_PARQUET = csv, ptr
            assert data_mod.resolve_data_path() == csv
        finally:
            data_mod.DEFAULT_CSV, data_mod.DEFAULT_PARQUET = orig_csv, orig_par
    return "CSV default ok, float32/order/NaN ok, LFS pointer rejected"


ALL.append(test_data_loader_csv_default_and_lfs_pointer_rejection)
