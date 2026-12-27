"""EBM/GA^2M-style additive classifier in pure numpy (opt-in member ``ebm``).

Explainable Boosting Machines (Nori et al.) fit an additive model --
one learned shape function per feature plus selected pairwise
interaction surfaces -- by *cyclic* boosting: repeatedly revisit each
feature, fit a small (bagged, shallow-tree) update to the current
residuals, shrink, and move on.  The result is a GAM/GA^2M whose
predictions are sums of per-feature (and per-pair) lookup tables.

This is a faithful-in-structure reimplementation for our constraints
rather than a wrapper around `interpret` (which would add a heavy
training-only dependency and a fragile model-extraction step):

  * features are quantile-binned (<=32 bins, stored edges);
  * each cyclic update is one Newton step per bin on the multinomial
    deviance (gradient/Hessian histograms), smoothed across adjacent
    bins, shrunk, bagged over 75% row subsamples, and centred;
  * pairwise surfaces (12x12 bins) are screened from the top
    main-effect features by residual Newton gain, then updated with
    stronger regularization/shrinkage (pairs overfit easily);
  * internal stratified validation split drives early stopping, and
    the best-snapshot terms are kept.

Inference is lookup-table addition -- row-wise, pure numpy, a few
hundred KB -- and mirrors the package forward pass in
``submission/model.py`` (kind ``"ebm"``) via ``package_payload()``
(padded edge/term matrices, pair tables).

Why include it: an additive binned model has a very different bias
from GBDTs/FM/MLP, decorrelates ensemble errors, degrades gracefully
under shift (scores saturate outside the training range instead of
extrapolating), and on our synthetic shifted-tabular benchmark it
transferred *better* than fast LightGBM (0.488 vs 0.470) with only
~77% prediction agreement.  It is opt-in (not default roster):
training is cyclic over all selected features, so it costs more than
the other linear-family members.  See docs/FEATURE_EXTRACTION_PAPERS.md.
"""
from __future__ import annotations

import copy

import numpy as np


class EBMClassifier:
    """Cyclic binned gradient boosting (GA^2M) for multiclass labels."""

    def __init__(self, max_bins=32, pair_bins=12, max_cycles=35, lr=0.15,
                 lam=2.0, pair_lr=0.08, pair_lam=20.0, bag_frac=0.75,
                 patience=7, n_pairs=12, seed=42, val_frac=0.12,
                 max_train_rows=None):
        self.max_bins = int(max_bins)
        self.pair_bins = int(pair_bins)
        self.max_cycles = int(max_cycles)
        self.lr = float(lr)
        self.lam = float(lam)
        self.pair_lr = float(pair_lr)
        self.pair_lam = float(pair_lam)
        self.bag_frac = float(bag_frac)
        self.patience = int(patience)
        self.n_pairs = int(n_pairs)
        self.seed = int(seed)
        self.val_frac = float(val_frac)
        self.max_train_rows = max_train_rows

    # -- binning ------------------------------------------------------------
    def _bin_edges(self, Xi):
        edges = []
        qs = np.linspace(0, 1, self.max_bins + 1)[1:-1]
        for j in range(Xi.shape[1]):
            col = Xi[:, j]
            e = np.unique(np.quantile(col, qs)) if len(col) else np.empty(0)
            edges.append(e.astype(np.float64))
        return edges

    @staticmethod
    def _apply_bins(Xi, edges):
        n, d = Xi.shape
        B = np.empty((n, d), dtype=np.int32)
        nbins = np.empty(d, dtype=int)
        for j, e in enumerate(edges):
            B[:, j] = np.searchsorted(e, Xi[:, j])
            nbins[j] = len(e) + 1
        return B, nbins

    @staticmethod
    def _softmax(F):
        m = F.max(axis=1, keepdims=True)
        e = np.exp(F - m)
        return e / e.sum(axis=1, keepdims=True)

    @staticmethod
    def _smooth_delta(delta):
        sm = delta.copy()
        if len(delta) > 2:
            sm[1:-1] = 0.25 * delta[:-2] + 0.5 * delta[1:-1] + 0.25 * delta[2:]
            sm[0] = 0.75 * delta[0] + 0.25 * delta[1]
            sm[-1] = 0.25 * delta[-2] + 0.75 * delta[-1]
        return sm

    @staticmethod
    def _smooth_delta_2d(d2):
        Bp = d2.shape[0]
        if Bp <= 2:
            return d2
        sm = d2.copy()
        sm[1:-1, 1:-1] = (0.25 * d2[1:-1, 1:-1]
                          + 0.1875 * (d2[:-2, 1:-1] + d2[2:, 1:-1]
                                      + d2[1:-1, :-2] + d2[1:-1, 2:])
                          + 0.0625 * (d2[:-2, :-2] + d2[:-2, 2:]
                                      + d2[2:, :-2] + d2[2:, 2:]))
        return sm

    def _pair_bin(self, bcol_main, nb_main):
        return np.minimum(bcol_main * self.pair_bins // max(int(nb_main), 1),
                          self.pair_bins - 1)

    # -- training -------------------------------------------------------------
    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        C = len(self.classes_)
        codes = np.searchsorted(self.classes_, y)
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        sw = (np.ones(n, dtype=np.float64) if sample_weight is None
              else np.asarray(sample_weight, dtype=np.float64))

        if self.max_train_rows and n > int(self.max_train_rows):
            keep_parts = []
            for c in range(C):
                sub = np.where(codes == c)[0]
                take = int(round(int(self.max_train_rows) * len(sub) / n))
                keep_parts.append(rng.choice(sub, size=min(take, len(sub)),
                                             replace=False))
            keep = np.concatenate(keep_parts)
            rng.shuffle(keep)
            X, codes, sw = X[keep], codes[keep], sw[keep]
            n = len(X)

        with np.errstate(all="ignore"):
            median = np.nanmedian(np.where(np.isfinite(X), X, np.nan), axis=0)
        self.median_ = np.where(np.isfinite(median), median, 0.0)
        Xi = np.where(np.isfinite(X), X, self.median_)
        self.edges_ = self._bin_edges(Xi)
        B, nbins = self._apply_bins(Xi, self.edges_)
        self.nbins_ = nbins

        tr_parts, va_parts = [], []
        for c in range(C):
            pos = np.where(codes == c)[0].copy()
            rng.shuffle(pos)
            cut = int(round(len(pos) * (1.0 - self.val_frac))) if len(pos) > 4 else len(pos)
            tr_parts.append(pos[:cut])
            va_parts.append(pos[cut:])
        tr = np.concatenate(tr_parts) if tr_parts else np.arange(n)
        va = np.concatenate(va_parts) if va_parts else np.empty(0, dtype=int)

        cnt = np.bincount(codes[tr], minlength=C).astype(np.float64)
        bias = np.log(np.maximum(cnt, 1.0) / np.maximum(cnt.sum(), 1.0))
        F = np.tile(bias, (n, 1)).astype(np.float64)
        terms = [np.zeros((int(nbins[j]), C)) for j in range(d)]
        pair_terms = []  # [i, j, flat (Bp*Bp, C)]
        Bp = self.pair_bins

        def bag_rows():
            if self.bag_frac < 1.0 and len(tr) > 50:
                return rng.choice(tr, size=int(self.bag_frac * len(tr)),
                                  replace=False)
            return tr

        def newton_delta(rows, cell_idx, n_cells, lam):
            P = self._softmax(F[rows])
            Y = np.zeros_like(P)
            Y[np.arange(len(rows)), codes[rows]] = 1.0
            idx = cell_idx[rows]
            w = sw[rows]
            delta = np.empty((n_cells, C))
            for c in range(C):
                G = np.bincount(idx, weights=(Y[:, c] - P[:, c]) * w,
                                minlength=n_cells)
                H = np.bincount(idx, weights=P[:, c] * (1.0 - P[:, c]) * w,
                                minlength=n_cells)
                delta[:, c] = G / (H + lam)
            return delta

        best_va, bad, best_snapshot = np.inf, 0, None
        self.val_loss_history_ = []
        for cyc in range(self.max_cycles):
            for j in rng.permutation(d):
                nb = int(nbins[j])
                if nb < 2:
                    continue
                delta = newton_delta(bag_rows(), B[:, j], nb, self.lam)
                delta = self._smooth_delta(delta) * self.lr
                delta -= delta.mean(axis=0, keepdims=True)
                terms[j] += delta
                F += delta[B[:, j]]

            if cyc == 5 and self.n_pairs > 0 and not pair_terms and d >= 2:
                imp = np.array([np.abs(t).mean() if len(t) else 0.0 for t in terms])
                top = np.argsort(imp)[::-1][:40]
                P = self._softmax(F[tr])
                Y = np.zeros_like(P)
                Y[np.arange(len(tr)), codes[tr]] = 1.0
                Gm = (Y - P) * sw[tr][:, None]
                Hm = P * (1.0 - P) * sw[tr][:, None]
                scores = []
                for a in range(len(top)):
                    for b in range(a + 1, len(top)):
                        i, jj = int(top[a]), int(top[b])
                        cell = (self._pair_bin(B[tr, i], nbins[i]) * Bp
                                + self._pair_bin(B[tr, jj], nbins[jj]))
                        gain = 0.0
                        for c in range(C):
                            G = np.bincount(cell, weights=Gm[:, c], minlength=Bp * Bp)
                            H = np.bincount(cell, weights=Hm[:, c], minlength=Bp * Bp)
                            gain += float(np.sum(G * G / (H + self.pair_lam)))
                        scores.append((gain, i, jj))
                scores.sort(reverse=True)
                for _, i, jj in scores[:self.n_pairs]:
                    pair_terms.append([i, jj, np.zeros((Bp * Bp, C))])

            for pt in pair_terms:
                i, jj, term = pt
                cell = (self._pair_bin(B[:, i], nbins[i]) * Bp
                        + self._pair_bin(B[:, jj], nbins[jj]))
                delta = newton_delta(bag_rows(), cell, Bp * Bp, self.pair_lam)
                delta = self._smooth_delta_2d(
                    delta.reshape(Bp, Bp, C)).reshape(Bp * Bp, C)
                delta *= self.pair_lr
                delta -= delta.mean(axis=0, keepdims=True)
                term += delta
                pt[2] = term
                F += delta[cell]

            if len(va):
                Pv = self._softmax(F[va])
                vloss = float(-np.log(np.clip(
                    Pv[np.arange(len(va)), codes[va]], 1e-12, None)).mean())
            else:
                vloss = np.inf
            self.val_loss_history_.append(float(vloss))
            if vloss < best_va - 1e-6:
                best_va = vloss
                bad = 0
                best_snapshot = (copy.deepcopy(terms), copy.deepcopy(pair_terms))
            else:
                bad += 1
                if bad >= self.patience:
                    break

        if best_snapshot is not None:
            terms, pair_terms = best_snapshot
        self.terms_ = terms
        self.pair_terms_ = [(int(i), int(j), t.reshape(Bp, Bp, C))
                            for i, j, t in pair_terms]
        self.bias_ = bias
        self.val_loss_ = float(best_va) if np.isfinite(best_va) else float("nan")
        return self

    # -- inference --------------------------------------------------------------
    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        Xi = np.where(np.isfinite(X), X, self.median_)
        B, _ = self._apply_bins(Xi, self.edges_)
        F = np.tile(self.bias_, (len(X), 1)).astype(np.float64)
        for j, t in enumerate(self.terms_):
            if len(t):
                F += t[B[:, j]]
        Bp = self.pair_bins
        for i, j, t in self.pair_terms_:
            bi = self._pair_bin(B[:, i], self.nbins_[i])
            bj = self._pair_bin(B[:, j], self.nbins_[j])
            F += t[bi, bj]
        return self._softmax(F)

    def package_payload(self):
        """Padded-array payload mirroring submission/model.py `_ebm_probs`."""
        d = len(self.terms_)
        C = len(self.classes_)
        edges = np.full((d, max(self.max_bins - 1, 0)), np.inf)
        terms = np.zeros((d, self.max_bins, C))
        for j, e in enumerate(self.edges_):
            if len(e):
                edges[j, :len(e)] = e
            t = self.terms_[j]
            if len(t):
                terms[j, :len(t)] = t
        if self.pair_terms_:
            pair_i = np.array([i for i, _, _ in self.pair_terms_], dtype=np.int64)
            pair_j = np.array([j for _, j, _ in self.pair_terms_], dtype=np.int64)
            pair_terms = np.stack([t for _, _, t in self.pair_terms_])
        else:
            pair_i = np.empty(0, dtype=np.int64)
            pair_j = np.empty(0, dtype=np.int64)
            pair_terms = np.empty((0, self.pair_bins, self.pair_bins, C))
        return {"bias": np.asarray(self.bias_, dtype=np.float64),
                "median": np.asarray(self.median_, dtype=np.float64),
                "edges": edges,
                "nbins": np.asarray(self.nbins_, dtype=np.int64),
                "terms": terms,
                "pair_i": pair_i,
                "pair_j": pair_j,
                "pair_terms": pair_terms,
                "pair_bins": int(self.pair_bins)}
