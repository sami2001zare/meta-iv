"""Ensemble member factories.

Boosting members (gradient boosting -- bias reduction):
  lgbm_a        LightGBM, balanced class weights, colsample 0.8
  lgbm_b        LightGBM multiclassova, natural priors, colsample 0.65
                (different objective/geometry -> decorrelated errors)
  lgbm_bagged   Bagging (bootstrap aggregating) of 5 smaller LightGBMs:
                variance reduction on top of boosting -- the classic
                "bagged boosting" combination.
  lgbm_ms       Multi-seed lgbm_a: 3 full-size LightGBMs fitted with
                different seeds on all rows, probabilities averaged
                (seed averaging -- the standard variance-reduction
                step in winning tabular solutions; lgbm_a row/col
                subsampling makes the seeds genuinely different).
  xgboost       XGBoost hist, depth-wise growth, reg_lambda/alpha --
                a second GBDT implementation with different split
                finding and regularization than LightGBM.
  histgb        sklearn HistGradientBoosting (binned features,
                leaf-wise growth) -- third GBDT implementation,
                no extra dependency beyond the preinstalled sklearn.
  lgbm_goss     [opt-in] LightGBM GOSS: gradient-based one-side
                sampling (fast boosting variant).
  lgbm_dart     [opt-in] LightGBM DART: dropout boosting (slower to
                train, different regularization path).
  adaboost      [opt-in] classic AdaBoost (SAMME) with depth-3 trees
                on a row subsample.  Off by default: boosting's
                reweighting chases label noise, which barrier-hit
                labels have plenty of -- enable with --members to
                test it against the holdout.

Bagging members (bootstrap aggregating / randomized trees):
  random_forest sklearn RandomForest (capped depth/rows for size+speed)
  extratrees    ExtraTrees: bagged trees with random split thresholds
                (randomization decorrelates trees further than RF)

Linear / probabilistic members:
  logreg        multinomial logistic regression on RobustScaler pipeline
  lda           LDA (second, very different linear rule; cheap)
  gnb           [opt-in] Gaussian naive Bayes (generative; near-free)
  mlp           [opt-in] sklearn MLP (one hidden layer) on a row
                subsample -- smooth nonlinear boundary unlike trees.
  dlp           Deep MLP (numpy-trained, src/dl.py): 2 hidden layers,
                dropout + AdamW + cosine LR + early stopping.
                Exported to the package as pure-numpy weights, so
                inference needs no DL framework on the server.

MEMBER_NAMES are the *default* ensemble (curated for the training-time
and per-row-latency budgets); opt-in members are enabled by adding
them to --members, e.g. --members lgbm_a,xgboost,adaboost,mlp,gnb.

`level` = "full" | "fast" (GA proxy / quick mode).
All members expose predict_proba; use predict_proba_aligned() to reorder
columns to LABELS = [-1, 0, 1].
"""
from __future__ import annotations

import numpy as np
import lightgbm as lgb
import xgboost as xgb
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier,
    HistGradientBoostingClassifier, RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.tree import DecisionTreeClassifier

LABELS = [-1, 0, 1]
# Default ensemble (see module docstring for opt-in members).
MEMBER_NAMES = ["lgbm_a", "lgbm_b", "lgbm_bagged", "lgbm_ms", "xgboost", "histgb", "dlp", "fm",
                "random_forest", "extratrees", "logreg", "lda", "centroid_knn"]
OPTIONAL_MEMBERS = ["lgbm_goss", "lgbm_dart", "adaboost", "mlp", "gnb", "catboost",
                    "tabpfn", "tabicl", "ebm", "dlp_scarf"]
ALL_MEMBERS = MEMBER_NAMES + OPTIONAL_MEMBERS
# Members trained on a stratified row subsample (fit_member handles cap).
SUBSAMPLE_MEMBERS = ("random_forest", "extratrees", "adaboost", "mlp", "centroid_knn",
                     "tabpfn", "tabicl")


def make_lgbm_a(seed=42, n_jobs=2, level="full"):
    if level == "fast":
        params = dict(n_estimators=180, learning_rate=0.08, num_leaves=31,
                      min_child_samples=40)
    else:
        params = dict(n_estimators=650, learning_rate=0.05, num_leaves=63,
                      min_child_samples=40)
    return lgb.LGBMClassifier(
        objective="multiclass",
        subsample=0.85, subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        class_weight="balanced",
        random_state=seed,
        n_jobs=n_jobs,
        verbose=-1,
        **params,
    )


def make_lgbm_b(seed=42, n_jobs=2, level="full"):
    if level == "fast":
        params = dict(n_estimators=160, learning_rate=0.08, num_leaves=31,
                      min_child_samples=30)
    else:
        params = dict(n_estimators=500, learning_rate=0.06, num_leaves=31,
                      min_child_samples=30)
    return lgb.LGBMClassifier(
        objective="multiclassova",
        subsample=0.9, subsample_freq=1,
        colsample_bytree=0.65,
        reg_alpha=0.1,
        reg_lambda=1.0,
        class_weight=None,
        random_state=seed + 101,
        n_jobs=n_jobs,
        verbose=-1,
        **params,
    )


def make_lgbm_bagged(seed=42, n_jobs=2, level="full"):
    """Bagging of LightGBMs: bootstrap-aggregated boosting.

    Each bag is a smaller LightGBM on a 70% bootstrap sample; averaging
    bags reduces the variance of boosting without giving up its bias
    advantage.  Package conversion stores the raw boosters (see
    src/train.convert_member) so per-row inference stays fast.
    """
    if level == "fast":
        n_bags, n_est, lr = 3, 120, 0.08
    else:
        n_bags, n_est, lr = 5, 220, 0.07
    # Inner estimators single-threaded: parallelism happens across bags
    # (BaggingClassifier n_jobs), avoiding nested thread thrash.
    base = lgb.LGBMClassifier(
        objective="multiclass",
        n_estimators=n_est, learning_rate=lr, num_leaves=31,
        min_child_samples=40, subsample=0.9, subsample_freq=1,
        colsample_bytree=0.8, class_weight="balanced",
        random_state=seed + 303, n_jobs=1, verbose=-1,
    )
    return BaggingClassifier(
        estimator=base, n_estimators=n_bags, max_samples=0.7,
        bootstrap=True, random_state=seed + 404, n_jobs=n_jobs,
    )


class SeedAveragedClassifier:
    """Same learner fitted with several seeds; probabilities averaged.

    Seed averaging is the most consistently cited variance-reduction
    trick in winning tabular solutions (top solutions average 5-20
    seeds per GBDT).  It only helps when the learner is stochastic --
    lgbm_a is (row subsample 0.85 + colsample 0.8 per tree), so each
    seed yields a genuinely different booster.  Distinct from
    lgbm_bagged: full-size models trained on all rows, no bootstrap,
    so lower bias than the smaller bagged models.
    """

    def __init__(self, factory, seeds, **kwargs):
        self.factory = factory
        self.seeds = tuple(int(s) for s in seeds)
        self.kwargs = dict(kwargs)

    def fit(self, X, y, sample_weight=None):
        self.classes_ = np.unique(np.asarray(y))
        self.estimators_ = []
        for s in self.seeds:
            est = self.factory(s, **self.kwargs)
            if sample_weight is None:
                est.fit(X, y)
            else:
                est.fit(X, y, sample_weight=sample_weight)
            self.estimators_.append(est)
        return self

    def predict_proba(self, X):
        X = np.asarray(X)
        out = np.zeros((len(X), len(self.classes_)), dtype=np.float64)
        for est in self.estimators_:
            p = np.asarray(est.predict_proba(X), dtype=np.float64)
            for j, c in enumerate(np.asarray(est.classes_)):
                hit = np.where(self.classes_ == c)[0]
                if len(hit):
                    out[:, int(hit[0])] += p[:, j]
        return out / len(self.estimators_)


def make_lgbm_ms(seed=42, n_jobs=2, level="full"):
    """Multi-seed lgbm_a: 3 full-size LightGBMs (2 at fast level)
    fitted with different seeds on all rows, probabilities averaged."""
    n_seeds = 2 if level == "fast" else 3
    seeds = [seed + 1111 * i for i in range(n_seeds)]
    return SeedAveragedClassifier(make_lgbm_a, seeds,
                                  n_jobs=n_jobs, level=level)


def make_extratrees(seed=42, n_jobs=2, level="full"):
    if level == "fast":
        return ExtraTreesClassifier(
            n_estimators=50, max_depth=12, min_samples_leaf=10,
            max_features="sqrt", class_weight="balanced",
            random_state=seed + 505, n_jobs=n_jobs)
    return ExtraTreesClassifier(
        n_estimators=140, max_depth=15, min_samples_leaf=10,
        max_features="sqrt", class_weight="balanced",
        random_state=seed + 505, n_jobs=n_jobs)


def make_random_forest(seed=42, n_jobs=2, level="full"):
    if level == "fast":
        return RandomForestClassifier(
            n_estimators=50, max_depth=12, min_samples_leaf=10,
            max_features="sqrt", class_weight="balanced_subsample",
            random_state=seed + 202, n_jobs=n_jobs)
    return RandomForestClassifier(
        n_estimators=120, max_depth=15, min_samples_leaf=10,
        max_features="sqrt", class_weight="balanced_subsample",
        random_state=seed + 202, n_jobs=n_jobs)


def make_logreg(seed=42, n_jobs=2, level="full"):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
        ("clf", LogisticRegression(
            C=0.1, max_iter=600 if level == "full" else 300,
            class_weight="balanced", random_state=seed)),
    ])


def make_lda(seed=42, n_jobs=2, level="full"):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
        ("clf", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
    ])


class _EncodedXGBClassifier(xgb.XGBClassifier):
    """XGBClassifier accepting arbitrary labels (e.g. -1/0/1).

    XGBoost >= 3.0 requires classes encoded as 0..K-1.  We encode
    internally (sorted-label order, which is also the booster column
    order) and expose the true labels via classes_, so the rest of the
    pipeline (probability alignment, package conversion) is unchanged.
    """

    @property
    def classes_(self):
        override = self.__dict__.get("_classes_override")
        if override is not None:
            return override
        return xgb.XGBClassifier.classes_.fget(self)

    @classes_.setter
    def classes_(self, value):
        self.__dict__["_classes_override"] = np.asarray(value)

    def fit(self, X, y, sample_weight=None, **kwargs):
        classes = np.unique(y)
        codes = np.searchsorted(classes, y)
        super().fit(X, codes, sample_weight=sample_weight, **kwargs)
        self.__dict__["_classes_override"] = classes
        return self


def make_xgboost(seed=42, n_jobs=2, level="full"):
    """XGBoost (hist): depth-wise GBDT, different from LightGBM's leaf-wise.

    Class balancing is applied via sample weights in fit_member
    (XGBClassifier has no class_weight parameter).
    """
    if level == "fast":
        params = dict(n_estimators=200, learning_rate=0.08, max_depth=6)
    else:
        params = dict(n_estimators=500, learning_rate=0.05, max_depth=7)
    return _EncodedXGBClassifier(
        objective="multi:softprob",
        tree_method="hist",
        subsample=0.85, colsample_bytree=0.7,
        reg_lambda=2.0, reg_alpha=0.05, min_child_weight=5,
        random_state=seed + 606, n_jobs=n_jobs,
        **params,
    )


def make_histgb(seed=42, n_jobs=2, level="full"):
    """sklearn HistGradientBoosting: binned, leaf-wise GBDT (no extra dep)."""
    if level == "fast":
        params = dict(max_iter=150, learning_rate=0.08)
    else:
        params = dict(max_iter=350, learning_rate=0.06)
    return HistGradientBoostingClassifier(
        loss="log_loss",
        max_leaf_nodes=31, min_samples_leaf=40,
        l2_regularization=1.0, max_features=0.8,
        class_weight="balanced", early_stopping=False,
        random_state=seed + 707,
        **params,
    )


def make_lgbm_goss(seed=42, n_jobs=2, level="full"):
    """LightGBM GOSS boosting: gradient-based one-side sampling."""
    if level == "fast":
        params = dict(n_estimators=180, learning_rate=0.08, num_leaves=31)
    else:
        params = dict(n_estimators=650, learning_rate=0.05, num_leaves=63)
    return lgb.LGBMClassifier(
        boosting_type="goss", top_rate=0.2, other_rate=0.1,
        objective="multiclass", colsample_bytree=0.8,
        min_child_samples=40, reg_lambda=1.0, class_weight="balanced",
        random_state=seed + 808, n_jobs=n_jobs, verbose=-1, **params,
    )


def make_lgbm_dart(seed=42, n_jobs=2, level="full"):
    """LightGBM DART boosting: dropout trees (slower training, opt-in)."""
    if level == "fast":
        params = dict(n_estimators=120, learning_rate=0.08, num_leaves=31)
    else:
        params = dict(n_estimators=350, learning_rate=0.06, num_leaves=31)
    return lgb.LGBMClassifier(
        boosting_type="dart", drop_rate=0.1, skip_drop=0.5,
        objective="multiclass", colsample_bytree=0.8,
        subsample=0.9, subsample_freq=1,
        min_child_samples=40, reg_lambda=1.0, class_weight="balanced",
        random_state=seed + 909, n_jobs=n_jobs, verbose=-1, **params,
    )


def make_adaboost(seed=42, n_jobs=2, level="full"):
    """Classic AdaBoost (SAMME in sklearn >= 1.6) with depth-3 trees.

    Opt-in: trained on a row subsample by fit_member.  AdaBoost's
    reweighting amplifies label noise, so it is not in the default
    ensemble -- enable it with --members to A/B it on the holdout.
    Package conversion stores raw tree arrays + estimator weights for
    exact manual traversal (see src/train.convert_member).
    """
    base = DecisionTreeClassifier(
        max_depth=3, min_samples_leaf=20, random_state=seed + 111)
    return AdaBoostClassifier(
        estimator=base,
        n_estimators=60 if level == "fast" else 150,
        learning_rate=0.8, random_state=seed + 222)


def make_mlp(seed=42, n_jobs=2, level="full"):
    """One-hidden-layer MLP on a RobustScaler pipeline (opt-in).

    Trained on a row subsample by fit_member; smooth decision boundary
    diversity vs the tree ensemble.  Inference is a small matmul.
    """
    if level == "fast":
        hidden, iters = (64,), 12
    else:
        hidden, iters = (128,), 30
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
        ("clf", MLPClassifier(
            hidden_layer_sizes=hidden, activation="relu", alpha=0.001,
            batch_size=256, learning_rate_init=0.001, max_iter=iters,
            early_stopping=False, random_state=seed + 333)),
    ])


def make_dlp(seed=42, n_jobs=2, level="full"):
    """Deep tabular MLP trained in pure numpy (src/dl.py)."""
    from src.dl import NumpyMLPClassifier
    if level == "fast":
        return NumpyMLPClassifier(
            hidden_dims=(128, 64), epochs=15, patience=5,
            batch_size=512, max_train_rows=40_000, seed=seed + 444)
    return NumpyMLPClassifier(
        hidden_dims=(256, 128), epochs=40, patience=7,
        batch_size=512, max_train_rows=None, seed=seed + 444)


def make_fm(seed=42, n_jobs=2, level="full"):
    """Factorization Machine: pairwise interactions via low-rank
    embeddings, pure numpy (src/fm.py).  Smooth interaction bias that
    decorrelates from the GBDT bloc; ships as small float arrays."""
    from src.fm import FactorizationMachineClassifier
    if level == "fast":
        return FactorizationMachineClassifier(
            n_factors=8, epochs=14, patience=4, batch_size=1024,
            max_train_rows=40_000, seed=seed + 707)
    return FactorizationMachineClassifier(
        n_factors=16, epochs=28, patience=6, batch_size=1024,
        max_train_rows=None, seed=seed + 707)


def make_ebm(seed=42, n_jobs=2, level="full"):
    """EBM/GA^2M additive model (src/ebm.py) -- opt-in diversity member.

    Cyclic binned boosting with screened pairwise surfaces; ships as
    lookup tables (kind "ebm").  Slower per fit than the linear family
    (cyclic over all features), hence opt-in.
    """
    from src.ebm import EBMClassifier
    if level == "fast":
        return EBMClassifier(max_bins=24, pair_bins=10, max_cycles=28,
                             n_pairs=8, max_train_rows=60_000, seed=seed + 999)
    return EBMClassifier(max_bins=32, pair_bins=12, max_cycles=35,
                         n_pairs=12, seed=seed + 999)


def make_dlp_scarf(seed=42, n_jobs=2, level="full"):
    """dlp with SCARF contrastive pretraining (src/dl.py) -- opt-in.

    Same architecture/package kind ("numpy_mlp") as dlp; only training
    differs: InfoNCE pretraining on corrupted views, then fine-tune.
    """
    from src.dl import NumpyMLPClassifier
    if level == "fast":
        return NumpyMLPClassifier(
            hidden_dims=(128, 64), epochs=15, patience=5, batch_size=512,
            max_train_rows=40_000, seed=seed + 444, scarf_epochs=20)
    return NumpyMLPClassifier(
        hidden_dims=(256, 128), epochs=40, patience=7, batch_size=512,
        max_train_rows=None, seed=seed + 444, scarf_epochs=25)


def make_catboost(seed=42, n_jobs=2, level="full"):
    """CatBoost (oblivious trees) -- opt-in heavyweight GBDT.

    Lazy import: CatBoost is only needed when this member is selected,
    and the package requirements pin is added dynamically at packaging
    time (src/naming.ensure_catboost_requirement).
    """
    from catboost import CatBoostClassifier
    if level == "fast":
        iterations, lr = 250, 0.06
    else:
        iterations, lr = 800, 0.05
    return CatBoostClassifier(
        iterations=iterations, depth=6, learning_rate=lr,
        loss_function="MultiClass", auto_class_weights="Balanced",
        random_seed=seed + 1212,
        thread_count=n_jobs if n_jobs and n_jobs > 0 else -1,
        verbose=False, allow_writing_files=False)


def make_gnb(seed=42, n_jobs=2, level="full"):
    """Gaussian naive Bayes (opt-in): generative, near-zero cost."""
    return GaussianNB(var_smoothing=1e-8)


class CentroidKnnClassifier:
    """Prototype kNN member: Kaggle-style neighbourhood signal, leakage-safe.

    A robust (median/IQR) scaling is fitted on the training rows passed to
    ``fit`` -- inside each OOF fold by ``fit_member`` -- and a stratified
    subsample of scaled training rows is stored as prototypes.  Prediction
    probabilities are Laplace-smoothed kNN class fractions among those
    prototypes.  This is the fold-safe analogue of Kaggle winners'
    "pseudo-labels as columns"/kNN features: the information comes only
    from fitted training assets plus the current row.  Package conversion
    lives in ``src/train.convert_member`` / ``submission/model.py``.
    """

    def __init__(self, n_prototypes=4000, n_neighbors=25, seed=42):
        self.n_prototypes = int(n_prototypes)
        self.n_neighbors = int(n_neighbors)
        self.seed = int(seed)

    def _impute(self, X, fit=False):
        X = np.asarray(X, dtype=np.float64)
        if fit:
            with np.errstate(all="ignore"):
                med = np.nanmedian(np.where(np.isfinite(X), X, np.nan), axis=0)
            med = np.where(np.isfinite(med), med, 0.0)
            self._col_median = med
        return np.where(np.isfinite(X), X, self._col_median)

    def fit(self, X, y, sample_weight=None):
        # sample_weight accepted for interface uniformity but unused:
        # prototypes are drawn class-proportionally and neighbour
        # votes are unweighted counts in the package mirror.
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        codes = np.searchsorted(self.classes_, y)
        Xi = self._impute(X, fit=True)
        self.center_ = np.median(Xi, axis=0)
        q25, q75 = np.quantile(Xi, [0.25, 0.75], axis=0)
        scale = np.asarray(q75 - q25, dtype=np.float64)
        scale[~(scale > 0)] = 1.0
        self.scale_ = scale
        Xs = (Xi - self.center_) / self.scale_

        rng = np.random.default_rng(self.seed)
        chosen_parts = []
        for c, nc in zip(*np.unique(codes, return_counts=True)):
            pos = np.where(codes == c)[0]
            rng.shuffle(pos)
            take = int(max(1, round(self.n_prototypes * nc / len(y))))
            chosen_parts.append(pos[:take])
        chosen = np.concatenate(chosen_parts) if chosen_parts else np.array([], dtype=int)
        if len(chosen) > self.n_prototypes:
            chosen = rng.choice(chosen, size=self.n_prototypes, replace=False)
        elif len(chosen) < self.n_prototypes and len(chosen) < len(y):
            rest = np.setdiff1d(np.arange(len(y)), chosen)
            extra = rng.choice(rest, size=min(self.n_prototypes - len(chosen), len(rest)),
                               replace=False)
            chosen = np.concatenate([chosen, extra])
        self.prototypes_ = np.asarray(Xs[chosen], dtype=np.float32)
        self.proto_codes_ = np.asarray(codes[chosen], dtype=np.int32)
        self.n_neighbors_ = int(min(self.n_neighbors, len(chosen)))
        return self

    def predict_proba(self, X):
        Xi = self._impute(X, fit=False)
        Xs = (Xi - self.center_) / self.scale_
        P = np.asarray(self.prototypes_, dtype=np.float64)
        p_norm = np.sum(P * P, axis=1)
        n_classes = len(self.classes_)
        k = int(self.n_neighbors_)
        out = np.empty((len(Xs), n_classes), dtype=np.float64)
        for s in range(0, len(Xs), 512):
            xb = Xs[s:s + 512]
            d2 = (np.sum(xb * xb, axis=1, keepdims=True) + p_norm[None, :]
                  - 2.0 * (xb @ P.T))
            np.maximum(d2, 0.0, out=d2)
            if k >= P.shape[0]:
                idx = np.tile(np.arange(P.shape[0]), (len(xb), 1))
            else:
                idx = np.argpartition(d2, kth=k - 1, axis=1)[:, :k]
            sel = self.proto_codes_[idx]
            counts = np.zeros((len(xb), n_classes), dtype=np.float64)
            for i, row in enumerate(sel):
                counts[i] = np.bincount(row, minlength=n_classes)
            out[s:s + len(xb)] = (counts + 1.0) / (k + n_classes)
        return out


def make_centroid_knn(seed=42, n_jobs=2, level="full"):
    """Prototype kNN (opt-in): local/neighbourhood diversity member."""
    if level == "fast":
        return CentroidKnnClassifier(n_prototypes=1500, n_neighbors=15, seed=seed + 6060)
    return CentroidKnnClassifier(n_prototypes=4000, n_neighbors=25, seed=seed + 6060)


def make_tabpfn(seed=42, n_jobs=2, level="full"):
    """TabPFN teacher distilled to a deployable student (opt-in, training-only teacher).

    See src/tabpfn_teacher.py: the package ships the HistGB student, never
    the teacher/torch runtime.  Requires `pip install tabpfn` locally.
    """
    from src.tabpfn_teacher import TabPFNDistilledClassifier
    if level == "fast":
        return TabPFNDistilledClassifier(max_context_rows=3000, distill_rows=15000,
                                         student_iters=150, seed=seed + 7777)
    return TabPFNDistilledClassifier(max_context_rows=8000, distill_rows=40000,
                                     student_iters=250, seed=seed + 7777)


def make_tabicl(seed=42, n_jobs=2, level="full"):
    """TabICL teacher distilled to a deployable student (opt-in, training-only teacher).

    See src/tabicl_teacher.py: a second, diverse foundation-model
    teacher next to TabPFN; the package ships the HistGB student.
    Requires `pip install tabicl` locally.
    """
    from src.tabicl_teacher import TabICLDistilledClassifier
    if level == "fast":
        return TabICLDistilledClassifier(max_context_rows=3000, distill_rows=15000,
                                         student_iters=150, seed=seed + 8888)
    return TabICLDistilledClassifier(max_context_rows=8000, distill_rows=40000,
                                     student_iters=250, seed=seed + 8888)


BUILDERS = {
    "lgbm_a": make_lgbm_a,
    "lgbm_b": make_lgbm_b,
    "lgbm_bagged": make_lgbm_bagged,
    "lgbm_ms": make_lgbm_ms,
    "lgbm_goss": make_lgbm_goss,
    "lgbm_dart": make_lgbm_dart,
    "xgboost": make_xgboost,
    "histgb": make_histgb,
    "random_forest": make_random_forest,
    "extratrees": make_extratrees,
    "adaboost": make_adaboost,
    "logreg": make_logreg,
    "lda": make_lda,
    "gnb": make_gnb,
    "mlp": make_mlp,
    "dlp": make_dlp,
    "fm": make_fm,
    "ebm": make_ebm,
    "dlp_scarf": make_dlp_scarf,
    "catboost": make_catboost,
    "centroid_knn": make_centroid_knn,
    "tabpfn": make_tabpfn,
    "tabicl": make_tabicl,
}


def make_member(name: str, seed=42, n_jobs=2, level="full"):
    return BUILDERS[name](seed=seed, n_jobs=n_jobs, level=level)


def _member_classes(est):
    classes = getattr(est, "classes_", None)
    if classes is None:  # sklearn Pipeline before fit-proxy safety
        classes = est[-1].classes_
    return np.asarray(classes)


def predict_proba_aligned(est, X) -> np.ndarray:
    """predict_proba with columns reordered to LABELS order [-1, 0, 1]."""
    proba = np.asarray(est.predict_proba(X), dtype=np.float64)
    classes = _member_classes(est)
    out = np.zeros((proba.shape[0], 3), dtype=np.float64)
    for k, lab in enumerate(LABELS):
        hits = np.where(classes == lab)[0]
        if len(hits):
            out[:, k] = proba[:, hits[0]]
    row_sums = out.sum(axis=1, keepdims=True)
    bad = (row_sums[:, 0] <= 0) | ~np.isfinite(row_sums[:, 0])
    if bad.any():
        out[bad] = 1.0 / 3.0
        row_sums = out.sum(axis=1, keepdims=True)
    return out / row_sums
