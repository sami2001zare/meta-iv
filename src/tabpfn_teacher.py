"""TabPFN-teacher member with a deployable distilled student.

TabPFN (Prior Labs, hosted on the Hugging Face Hub) is an in-context
tabular foundation model: it predicts by attending over a labelled
context table.  That makes it valuable *offline* during training, but
not shippable in our server package -- per-row inference would re-attend
over the context for every one of the 52,908 hidden rows on 2 CPUs, and
the weights + deep-learning runtime do not fit the <=50 MB ZIP /
pinned-requirements budget (newer TabPFN weights also carry
non-commercial licence terms for direct use).

Proper use here is therefore **teacher -> student distillation**:

1. ``fit`` fits the teacher on a stratified context subsample of the
   training rows it is given (inside each OOF fold, so no leakage).
   ``predict_proba`` (used for OOF/holdout scoring on the training
   machine) queries the teacher in chunks.
2. The same ``fit`` generates teacher soft probabilities for training
   rows *outside* the context subsample and trains a deployable student
   (multi-output HistGradientBoosting regressors, one per class
   probability) to reproduce them from the features alone.
3. Packaging ships only the student (see ``src/train.convert_member``);
   the teacher, its context and the ``tabpfn``/torch runtime never enter
   the submission ZIP or its requirements.

Enabling this member is training-only and opt-in::

    pip install tabpfn        # pulls torch; only needed on the training machine
    ... --members ...,tabpfn

TabPFN CPU inference can be slow; on CPU-only machines prefer the
``fast`` level or reduce ``max_context_rows``/``distill_rows``.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor


def _stratified_take(rng, codes, want, pool=None):
    """Proportional stratified subsample of ``pool`` indices (by code)."""
    if pool is None:
        pool = np.arange(len(codes))
    pool = np.asarray(pool)
    if len(pool) <= want:
        return pool.copy()
    parts = []
    for c, nc in zip(*np.unique(codes[pool], return_counts=True)):
        pos = pool[codes[pool] == c].copy()
        rng.shuffle(pos)
        take = int(max(1, round(want * nc / len(pool))))
        parts.append(pos[:take])
    chosen = np.concatenate(parts) if parts else np.array([], dtype=int)
    if len(chosen) > want:
        chosen = rng.choice(chosen, size=want, replace=False)
    elif len(chosen) < want:
        rest = np.setdiff1d(pool, chosen)
        extra = rng.choice(rest, size=min(want - len(chosen), len(rest)), replace=False)
        chosen = np.concatenate([chosen, extra])
    return chosen


class TabPFNDistilledClassifier:
    """Offline TabPFN teacher + deployable HistGB student (see module doc)."""

    def __init__(self, max_context_rows=8000, distill_rows=40000,
                 student_iters=250, seed=42, chunk_size=1024):
        self.max_context_rows = int(max_context_rows)
        self.distill_rows = int(distill_rows)
        self.student_iters = int(student_iters)
        self.seed = int(seed)
        self.chunk_size = int(chunk_size)

    # -- teacher plumbing -------------------------------------------------
    def _new_teacher(self):
        try:
            from tabpfn import TabPFNClassifier
        except Exception as exc:  # training-only dependency
            raise RuntimeError(
                "The 'tabpfn' member needs the training-only `tabpfn` package "
                "(pip install tabpfn; pulls torch). The teacher is never "
                "shipped in the submission package -- only its distilled "
                "student is. Omit 'tabpfn' from --members to run without it."
            ) from exc
        try:
            return TabPFNClassifier()
        except TypeError:
            return TabPFNClassifier(device="cpu")

    def _teacher_predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        n_classes = len(self.classes_)
        out = np.empty((len(X), n_classes), dtype=np.float64)
        tcls = np.asarray(getattr(self.teacher_, "classes_", np.arange(n_classes)))
        for s in range(0, len(X), self.chunk_size):
            proba = np.asarray(self.teacher_.predict_proba(X[s:s + self.chunk_size]),
                               dtype=np.float64)
            if proba.ndim == 1:
                proba = proba.reshape(-1, 1)
            blk = np.full((proba.shape[0], n_classes), 1.0 / n_classes)
            for code in range(n_classes):
                hits = np.where(tcls == code)[0]
                col = int(hits[0]) if len(hits) else -1
                if 0 <= col < proba.shape[1]:
                    blk[:, code] = proba[:, col]
            out[s:s + len(blk)] = blk
        row_sums = out.sum(axis=1, keepdims=True)
        return np.divide(out, row_sums, out=np.full_like(out, 1.0 / n_classes),
                         where=row_sums > 0)

    # -- sklearn-like API ---------------------------------------------------
    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        codes = np.searchsorted(self.classes_, y)
        rng = np.random.default_rng(self.seed)

        ctx_idx = _stratified_take(rng, codes, self.max_context_rows)
        # Current TabPFN releases cap CPU context at ~5,000 rows; keep
        # the teacher feasible on CPU-only training machines (a GPU,
        # when present, is unaffected and may use the full context).
        try:
            import torch
            _on_gpu = bool(torch.cuda.is_available())
        except Exception:
            _on_gpu = False
        if not _on_gpu and len(ctx_idx) > 5000:
            ctx_idx = _stratified_take(rng, codes, 5000, pool=ctx_idx)
        self.teacher_ = self._new_teacher()
        self.teacher_.fit(X[ctx_idx], codes[ctx_idx])

        # Distillation targets: teacher probabilities for rows *outside* the
        # context, so the student learns the teacher's generalization, not
        # memorized context labels.  Fall back to all rows if the context
        # happened to cover (nearly) everything.
        in_ctx = np.zeros(len(y), dtype=bool)
        in_ctx[ctx_idx] = True
        pool = np.where(~in_ctx)[0]
        if len(pool) < 1000:
            pool = np.arange(len(y))
        distill_idx = _stratified_take(rng, codes, self.distill_rows, pool=pool)
        targets = self._teacher_predict_proba(X[distill_idx])

        student = MultiOutputRegressor(HistGradientBoostingRegressor(
            loss="squared_error", learning_rate=0.06,
            max_iter=self.student_iters, max_leaf_nodes=31,
            min_samples_leaf=40, l2_regularization=1.0,
            early_stopping=False, random_state=self.seed))
        student.fit(X[distill_idx], targets)
        self.student_ = student
        return self

    def predict_proba(self, X):
        """Teacher probabilities (offline training-machine use only)."""
        return self._teacher_predict_proba(X)

    def student_predict_proba(self, X):
        """Deployable student probabilities (what the package ships)."""
        raw = np.asarray(self.student_.predict(np.asarray(X, dtype=np.float64)),
                         dtype=np.float64)
        raw = np.clip(raw, 0.0, None)
        row_sums = raw.sum(axis=1, keepdims=True)
        n_classes = raw.shape[1]
        return np.divide(raw, row_sums, out=np.full_like(raw, 1.0 / n_classes),
                         where=row_sums > 0)
