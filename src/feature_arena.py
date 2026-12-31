"""Equal-budget feature-selection arena core (next-cycle plan §1).

All selectors here are evaluated through one shared contract:
  * identical INNER-A grouped partitions (fixed train/val row indices),
  * identical proxy evaluator (fit on masked columns, official hard score),
  * identical budget of *unique-mask proxy fits* (cache-counted),
  * outcomes per mask: (mean score, std across partitions, worst partition).

Multi-objective form minimises (-mean, size, std); scalarised arms use
`scalarize(mean, std, size_frac, a, b)`. Finalist selection and the
untouched confirmation split live in scripts/benchmark_feature_arena.py.
Disclosure: Boruta here is a simplified shadow-feature procedure (no
binomial test), binary DE is threshold-decoded continuous DE, and SFFS is
budget-capped — deviations from textbook forms are deliberate and recorded.
"""
from __future__ import annotations

import numpy as np

from .models import predict_proba_aligned
from .scoring_fast import fast_score

LABELS = np.array([-1, 0, 1])


class BudgetExhausted(Exception):
    """Raised by MaskEvaluator when the unique-fit budget is spent."""


def _key(mask):
    return np.packbits(np.asarray(mask, dtype=bool)).tobytes()


def _repair(mask, rng, min_features):
    mask = np.asarray(mask, dtype=bool).copy()
    need = int(min_features) - int(mask.sum())
    if need > 0:
        off = np.where(~mask)[0]
        if len(off):
            mask[rng.choice(off, size=min(need, len(off)), replace=False)] = True
    return mask


class MaskEvaluator:
    """Proxy-fit evaluator with unique-mask cache and hard fit budget."""

    def __init__(self, X, y, partitions, proxy_factory, budget):
        self.X = np.asarray(X)
        self.y = np.asarray(y)
        self.partitions = [(np.asarray(tr), np.asarray(va)) for tr, va in partitions]
        self.proxy_factory = proxy_factory
        self.budget = int(budget)
        self.fits_used = 0
        self.cache = {}  # key -> (mask, scores tuple)

    def __call__(self, mask):
        mask = np.asarray(mask, dtype=bool)
        key = _key(mask)
        if key in self.cache:
            return self.cache[key][1]
        if self.fits_used + len(self.partitions) > self.budget:
            raise BudgetExhausted(f"budget {self.budget} spent ({self.fits_used} fits)")
        cols = np.where(mask)[0]
        scores = []
        for tr, va in self.partitions:
            est = self.proxy_factory()
            est.fit(self.X[tr][:, cols], self.y[tr])
            p = predict_proba_aligned(est, self.X[va][:, cols])
            scores.append(float(fast_score(
                self.y[va], LABELS[np.argmax(p, axis=1)])["score"]))
        self.fits_used += len(self.partitions)
        scores = tuple(scores)
        self.cache[key] = (mask.copy(), scores)
        return scores

    def objectives(self, mask):
        """(mean, std, worst, size) for a mask."""
        sc = np.asarray(self(mask), dtype=np.float64)
        return float(sc.mean()), float(sc.std()), float(sc.min()), int(np.sum(mask))

    def objectives_min(self, mask):
        """Minimisation form for Pareto work: (-mean, size, std)."""
        mean, std, _worst, size = self.objectives(mask)
        return np.array([-mean, float(size), std], dtype=np.float64)

    def evaluated_masks(self):
        return [m for m, _ in self.cache.values()]


def scalarize(mean, std, size_frac, a=0.0, b=0.0):
    return float(mean) - float(a) * float(size_frac) - float(b) * float(std)


# ----------------------------------------------------------------------
# Pareto helpers (minimisation)
# ----------------------------------------------------------------------

def pareto_filter(objs):
    """Boolean mask of nondominated rows (minimisation)."""
    O = np.asarray(objs, dtype=np.float64)
    n = len(O)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        dom = np.all(O <= O[i], axis=1) & np.any(O < O[i], axis=1)
        dom[i] = False
        if dom.any():
            keep[i] = False
    return keep


def crowding_distance(objs):
    O = np.asarray(objs, dtype=np.float64)
    n, m = O.shape
    dist = np.zeros(n, dtype=np.float64)
    if n == 0:
        return dist
    for j in range(m):
        order = np.argsort(O[:, j])
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf
        span = O[order[-1], j] - O[order[0], j]
        if span <= 0:
            continue
        for t in range(1, n - 1):
            dist[order[t]] += (O[order[t + 1], j] - O[order[t - 1], j]) / span
    return dist


def _nondominated_sort(objs):
    O = np.asarray(objs, dtype=np.float64)
    remaining = set(range(len(O)))
    fronts = []
    while remaining:
        idx = sorted(remaining)
        sub = O[idx]
        nd = pareto_filter(sub)
        front = [idx[i] for i in np.where(nd)[0]]
        fronts.append(front)
        remaining -= set(front)
    return fronts


def _density_init(rng, pop, d):
    cycle = np.array([1.0, 0.9, 0.8, 0.65, 0.5, 0.35, 0.25, 0.75])
    init = np.vstack([(rng.random(d) < cycle[(i + 1) % len(cycle)])
                      for i in range(pop)]).astype(bool)
    if pop:
        init[0] = True
    return init


# ----------------------------------------------------------------------
# Iterative selectors (budget-capped through the evaluator)
# ----------------------------------------------------------------------

def _track_best(evaluator, a, b, min_features):
    """Best scalarised mask among everything the evaluator has cached."""
    d = evaluator.X.shape[1]
    best_mask, best_val = None, -np.inf
    for mask, scores in evaluator.cache.values():
        sc = np.asarray(scores, dtype=np.float64)
        v = scalarize(sc.mean(), sc.std(), mask.mean(), a, b)
        if v > best_val:
            best_val, best_mask = v, mask
    return best_mask, float(best_val)


def run_memetic_ga(evaluator, d, seed=42, a=0.0, b=0.0, min_features=5,
                   pop=14, polish_max_evals=150):
    """Incumbent GA v3 (src.ga) driven through the arena evaluator."""
    from .ga import optimize_feature_mask

    def fitness(mask):
        mean, std, _w, size = evaluator.objectives(mask)
        return scalarize(mean, std, size / d, a, b)

    try:
        optimize_feature_mask(
            fitness, d, seed=seed, pop_size=pop, generations=10_000,
            min_features=min_features, polish_max_evals=polish_max_evals)
    except BudgetExhausted:
        pass
    mask, val = _track_best(evaluator, a, b, min_features)
    return mask, {"scalar_fitness": val}


def run_nsga2(evaluator, d, seed=42, pop=24, min_features=5, mutation_rate=0.01):
    rng = np.random.default_rng(seed)
    pop_masks = _density_init(rng, pop, d)
    pop_masks = np.vstack([_repair(m, rng, min_features) for m in pop_masks])

    def evaluate_pop(masks):
        objs = []
        for m in masks:
            try:
                objs.append(evaluator.objectives_min(m))
            except BudgetExhausted:
                return np.array(objs) if objs else np.empty((0, 3)), False
        return np.array(objs), True

    objs, ok = evaluate_pop(pop_masks)
    gen = 0
    while ok and gen < 10_000:
        gen += 1
        fronts = _nondominated_sort(objs)
        rank = np.empty(len(pop_masks), dtype=int)
        crowd = np.zeros(len(pop_masks))
        for r, front in enumerate(fronts):
            rank[front] = r
            crowd[front] = crowding_distance(objs[front]) if len(front) > 1 else np.inf

        def tourney():
            i, j = rng.integers(0, len(pop_masks), size=2)
            if rank[i] != rank[j]:
                return i if rank[i] < rank[j] else j
            return i if crowd[i] >= crowd[j] else j

        children = []
        while len(children) < pop:
            p1, p2 = pop_masks[tourney()], pop_masks[tourney()]
            child = np.where(rng.random(d) < 0.5, p1, p2)
            flips = rng.random(d) < mutation_rate
            child = child.copy()
            child[flips] = ~child[flips]
            children.append(_repair(child, rng, min_features))
        children = np.array(children)
        c_objs, ok = evaluate_pop(children)
        if not ok and len(c_objs) == 0:
            break
        all_masks = np.vstack([pop_masks, children[:len(c_objs)]])
        all_objs = np.vstack([objs, c_objs])
        fronts = _nondominated_sort(all_objs)
        chosen = []
        for front in fronts:
            if len(chosen) + len(front) <= pop:
                chosen.extend(front)
            else:
                cd = crowding_distance(all_objs[front])
                order = np.argsort(cd)[::-1]
                chosen.extend([front[i] for i in order[:pop - len(chosen)]])
                break
        pop_masks = all_masks[chosen]
        objs = all_objs[chosen]
        if not ok:
            break
    best_mask, val = _track_best(evaluator, 0.0, 0.0, min_features)
    return best_mask, {"generations": gen, "archive_size": int(len(pop_masks))}


def run_binary_de(evaluator, d, seed=42, pop=20, F=0.7, CR=0.9, a=0.0, b=0.0,
                  min_features=5):
    rng = np.random.default_rng(seed)
    pop_x = _density_init(rng, pop, d).astype(np.float64)
    pop_x[0] = 1.0

    def fitness_of(x):
        mask = _repair(x > 0.5, rng, min_features)
        mean, std, _w, size = evaluator.objectives(mask)
        return scalarize(mean, std, size / d, a, b), mask

    try:
        fits = np.empty(pop, dtype=np.float64)
        masks = []
        for i in range(pop):
            f_i, m_i = fitness_of(pop_x[i])
            fits[i] = f_i
            masks.append(m_i)
        masks = np.array(masks)
        gen = 0
        while gen < 10_000:
            gen += 1
            for i in range(pop):
                cand_idx = [j for j in range(pop) if j != i]
                r1, r2, r3 = rng.choice(cand_idx, size=3, replace=False)
                mutant = np.clip(pop_x[r1] + F * (pop_x[r2] - pop_x[r3]), 0.0, 1.0)
                cross = rng.random(d) < CR
                cross[rng.integers(0, d)] = True
                trial = np.where(cross, mutant, pop_x[i])
                f_trial, m_trial = fitness_of(trial)
                if f_trial >= fits[i]:
                    pop_x[i], fits[i], masks[i] = trial, f_trial, m_trial
    except BudgetExhausted:
        pass
    mask, val = _track_best(evaluator, a, b, min_features)
    return mask, {"scalar_fitness": val}


def run_binary_pso(evaluator, d, seed=42, pop=20, w=0.7, c1=1.5, c2=1.5,
                   a=0.0, b=0.0, min_features=5):
    rng = np.random.default_rng(seed)
    x = _density_init(rng, pop, d).astype(np.float64)
    x[0] = 1.0
    v = np.zeros((pop, d))

    def fitness_of(mask):
        mean, std, _w, size = evaluator.objectives(mask)
        return scalarize(mean, std, size / d, a, b)

    try:
        fits = np.array([fitness_of(_repair(x[i] > 0.5, rng, min_features))
                         for i in range(pop)])
        pbest_x, pbest_f = x.copy(), fits.copy()
        gbest = int(np.argmax(fits))
        gen = 0
        while gen < 10_000:
            gen += 1
            for i in range(pop):
                v[i] = np.clip(w * v[i]
                               + c1 * rng.random(d) * (pbest_x[i] - x[i])
                               + c2 * rng.random(d) * (x[gbest] - x[i]), -6.0, 6.0)
                prob = 1.0 / (1.0 + np.exp(-v[i]))
                x[i] = (rng.random(d) < prob).astype(np.float64)
                m = _repair(x[i] > 0.5, rng, min_features)
                f = fitness_of(m)
                if f >= pbest_f[i]:
                    pbest_x[i], pbest_f[i] = x[i].copy(), f
                    if f > pbest_f[gbest]:
                        gbest = i
    except BudgetExhausted:
        pass
    mask, val = _track_best(evaluator, a, b, min_features)
    return mask, {"scalar_fitness": val}


def run_simulated_annealing(evaluator, d, seed=42, a=0.0, b=0.0,
                            min_features=5, T0=0.02, Tend=1e-4):
    rng = np.random.default_rng(seed)

    def fitness_of(mask):
        mean, std, _w, size = evaluator.objectives(mask)
        return scalarize(mean, std, size / d, a, b)

    cur = np.ones(d, dtype=bool)
    try:
        cur_f = fitness_of(cur)
        while True:
            frac = evaluator.fits_used / max(evaluator.budget, 1)
            T = T0 * (Tend / T0) ** min(frac, 1.0)
            cand = cur.copy()
            k = 1 + int(rng.random() < 0.3) + int(rng.random() < 0.1)
            flip = rng.choice(d, size=min(k, d), replace=False)
            cand[flip] = ~cand[flip]
            cand = _repair(cand, rng, min_features)
            f = fitness_of(cand)
            if f >= cur_f or rng.random() < float(np.exp((f - cur_f) / max(T, 1e-12))):
                cur, cur_f = cand, f
    except BudgetExhausted:
        pass
    mask, val = _track_best(evaluator, a, b, min_features)
    return mask, {"scalar_fitness": val}


def run_sffs(evaluator, d, seed=42, min_features=1):
    """Sequential forward floating selection on mean score (budget-capped).

    At d≈374 and budget 2,000 fits this completes only a few forward
    steps (each step tries every remaining feature) — reported honestly
    by the harness via fits_used; the returned path mask is the best
    evaluated so far.
    """
    rng = np.random.default_rng(seed)
    current = np.zeros(d, dtype=bool)
    try:
        cur_score = -np.inf
        improved = True
        while improved:
            improved = False
            best_j, best_sc = None, cur_score
            for j in np.where(~current)[0]:
                cand = current.copy()
                cand[j] = True
                sc = float(np.mean(evaluator(cand)))
                if sc > best_sc:
                    best_sc, best_j = sc, int(j)
            if best_j is not None:
                current[best_j] = True
                cur_score = best_sc
                improved = True
                # floating backward pass
                while current.sum() > max(min_features, 1):
                    removed = False
                    for j in np.where(current)[0]:
                        cand = current.copy()
                        cand[j] = False
                        if cand.sum() < min_features:
                            continue
                        sc = float(np.mean(evaluator(cand)))
                        if sc > cur_score:
                            current, cur_score, removed = cand, sc, True
                            break
                    if not removed:
                        break
    except BudgetExhausted:
        pass
    mask, val = _track_best(evaluator, 0.0, 0.0, min_features)
    if mask is None:
        mask = _repair(current, rng, min_features)
    return mask, {"scalar_fitness": float(val)}


# ----------------------------------------------------------------------
# Deterministic / embedded selectors (no proxy-fit budget consumed)
# ----------------------------------------------------------------------

def mrmr_mask(X, y, k, seed=42, max_rows=20000):
    """Greedy mRMR: MI relevance minus mean |corr| redundancy."""
    from sklearn.feature_selection import mutual_info_classif

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    n, d = X.shape
    idx = rng.choice(n, size=min(max_rows, n), replace=False) if n > max_rows else np.arange(n)
    Xs, ys = X[idx], y[idx]
    rel = mutual_info_classif(Xs, ys, random_state=seed)
    rel = rel / (rel.max() if rel.max() > 0 else 1.0)
    sub = rng.choice(len(idx), size=min(5000, len(idx)), replace=False)
    med = np.nanmedian(Xs[sub], axis=0)
    q25, q75 = np.nanquantile(Xs[sub], [0.25, 0.75], axis=0)
    sc = np.where((q75 - q25) > 0, q75 - q25, 1.0)
    Z = np.clip(np.nan_to_num((Xs[sub] - med) / sc, nan=0.0), -8, 8)
    C = np.abs(np.corrcoef(Z, rowvar=False))
    C = np.nan_to_num(C, nan=0.0)
    np.fill_diagonal(C, 0.0)
    selected = [int(np.argmax(rel))]
    while len(selected) < min(int(k), d):
        red = C[:, selected].mean(axis=1)
        score = rel - red
        score[selected] = -np.inf
        selected.append(int(np.argmax(score)))
    mask = np.zeros(d, dtype=bool)
    mask[selected] = True
    return mask


def boruta_mask(X, y, seed=42, n_iter=10, max_rows=30000):
    """Simplified Boruta: shadow-feature ExtraTrees importance vote.

    Disclosed simplification: confirmation = importance beats the max
    shadow importance in > half the iterations (no binomial test).
    Empty confirmation falls back to the top quartile by mean importance.
    """
    from sklearn.ensemble import ExtraTreesClassifier

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    n, d = X.shape
    idx = rng.choice(n, size=min(max_rows, n), replace=False) if n > max_rows else np.arange(n)
    Xs, ys = X[idx], y[idx]
    hits = np.zeros(d)
    imp_sum = np.zeros(d)
    for it in range(int(n_iter)):
        shadow = np.column_stack([rng.permutation(Xs[:, j]) for j in range(d)])
        Xa = np.hstack([Xs, shadow])
        est = ExtraTreesClassifier(n_estimators=200, n_jobs=2,
                                   random_state=seed + it).fit(Xa, ys)
        imp = est.feature_importances_
        thr = float(imp[d:].max()) if d else 0.0
        hits += (imp[:d] > thr).astype(np.float64)
        imp_sum += imp[:d]
    confirmed = hits > (n_iter / 2.0)
    if confirmed.sum() == 0:
        keep = max(1, d // 4)
        confirmed[np.argsort(imp_sum)[::-1][:keep]] = True
    return confirmed


def enet_mask(X, y, seed=42, l1_ratio=0.7, max_rows=20000):
    """Elastic-net logistic embedded mask (nonzero coefficients)."""
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.preprocessing import RobustScaler

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    n, d = X.shape
    idx = rng.choice(n, size=min(max_rows, n), replace=False) if n > max_rows else np.arange(n)
    Xs, ys = X[idx], y[idx]
    Xs = RobustScaler().fit_transform(np.nan_to_num(Xs, nan=0.0))
    clf = LogisticRegressionCV(
        Cs=[0.01, 0.03, 0.1, 0.3, 1.0], cv=3, penalty="elasticnet",
        solver="saga", l1_ratios=[float(l1_ratio)], max_iter=2000,
        n_jobs=2, random_state=seed)
    clf.fit(Xs, ys)
    mask = np.any(np.abs(clf.coef_) > 1e-8, axis=0)
    if mask.sum() == 0:
        top = np.argmax(np.max(np.abs(clf.coef_), axis=0))
        mask = np.zeros(d, dtype=bool)
        mask[top] = True
    return mask


def stability_masks(X, y, seed=42, reps=60, thresholds=(0.6, 0.8),
                    subsample_frac=0.5, max_sub_rows=5000):
    """Stability selection: L1 logistic on row subsamples, frequency masks."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import RobustScaler

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    n, d = X.shape
    Z = RobustScaler().fit_transform(np.nan_to_num(X, nan=0.0))
    freq = np.zeros(d, dtype=np.float64)
    classes = np.unique(y)
    for _ in range(int(reps)):
        parts = []
        for c in classes:
            pos = np.where(y == c)[0]
            take = rng.choice(pos, size=max(10, int(len(pos) * subsample_frac)),
                              replace=False)
            parts.append(take)
        idx = np.concatenate(parts)
        if len(idx) > max_sub_rows:
            idx = rng.choice(idx, size=max_sub_rows, replace=False)
        clf = LogisticRegression(penalty="l1", solver="saga", C=0.1,
                                 max_iter=600, random_state=int(rng.integers(1 << 30)))
        clf.fit(Z[idx], y[idx])
        freq += np.any(np.abs(clf.coef_) > 1e-8, axis=0).astype(np.float64)
    freq /= float(reps)
    out = {}
    for thr in thresholds:
        m = freq >= float(thr)
        if m.sum() == 0:
            m = np.zeros(d, dtype=bool)
            m[int(np.argmax(freq))] = True
        out[float(thr)] = m
    return out, freq
