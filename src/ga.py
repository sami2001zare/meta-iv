"""Small deterministic genetic algorithm (numpy only).

Two uses in this project (course = Evolutionary Algorithms):

1. Feature selection: binary mask over engineered candidate columns.
   Fitness = fast LightGBM on a fixed internal split of the *training*
   section, scored with the official hard-label score.  The all-features
   mask is seeded into generation 0 so the GA can never do worse than
   "keep everything" on its own fitness.
2. Ensemble weights + per-class log-offsets: continuous genes decoded to
   softmax-free simplex weights and offsets for classes {0, 1} (class -1
   offset fixed at 0; only relative offsets matter).  Fitness = official
   score of the combined OOF probabilities.  Followed by a deterministic
   pattern-search refinement.

All randomness flows from an explicit seed for reproducibility.
"""
from __future__ import annotations

import numpy as np

from .scoring_fast import fast_score_codes, predict_codes_from_probs


# ----------------------------------------------------------------------
# Generic GA core: genes are floats in [0, 1]; `decode` maps to candidates
# ----------------------------------------------------------------------
def _tournament(rng, fitness, size=3):
    idx = rng.integers(0, len(fitness), size=size)
    return idx[np.argmax(fitness[idx])]


def _unique_count(pop):
    return int(len(np.unique(np.round(np.asarray(pop, dtype=np.float64), 10), axis=0)))


def _run_ga(fitness_fn, dim, *, pop_size, generations, seed, mutate, init_pop=None,
            elite=2, log_prefix="GA", tournament_size=3, stagnation_limit=None,
            immigrant_fn=None, log_unique=False):
    rng = np.random.default_rng(seed)
    if init_pop is None:
        pop = rng.random((pop_size, dim))
    else:
        pop = np.array(init_pop, dtype=np.float64)
        pop_size = pop.shape[0]
    fitness = np.array([fitness_fn(ind) for ind in pop], dtype=np.float64)
    history = [float(fitness.max())]
    suffix = f" uniq={_unique_count(pop)}/{pop_size}" if log_unique else ""
    print(f"[{log_prefix}] gen 0 best={history[-1]:.5f}{suffix}", flush=True)
    stagnation = 0
    for gen in range(1, generations + 1):
        order = np.argsort(fitness)[::-1]
        new_pop = [pop[i].copy() for i in order[:elite]]
        while len(new_pop) < pop_size:
            p1 = pop[_tournament(rng, fitness, size=tournament_size)]
            p2 = pop[_tournament(rng, fitness, size=tournament_size)]
            mask = rng.random(dim) < 0.5
            child = np.where(mask, p1, p2)
            child = mutate(rng, child)
            new_pop.append(child)
        pop = np.vstack(new_pop)
        fitness = np.array([fitness_fn(ind) for ind in pop], dtype=np.float64)

        gen_best = float(fitness.max())
        if gen_best > history[-1] + 1e-12:
            stagnation = 0
        else:
            stagnation += 1

        restarted = False
        if (immigrant_fn is not None and stagnation_limit is not None
                and stagnation >= stagnation_limit and gen < generations):
            best_i = int(np.argmax(fitness))
            immigrants = np.asarray(
                immigrant_fn(rng, pop, fitness, pop[best_i]), dtype=np.float64)
            if immigrants.ndim == 1:
                immigrants = immigrants[None, :]
            if len(immigrants):
                # Replace the worst non-elite individuals.  Immigrants are
                # evaluated immediately (and, for feature masks, usually hit
                # the fitness cache if they duplicate an earlier mask).
                ranked = np.argsort(fitness)[::-1]
                replace_idx = ranked[elite:elite + len(immigrants)]
                if len(replace_idx) < len(immigrants):
                    replace_idx = ranked[-len(immigrants):]
                m = int(min(len(replace_idx), len(immigrants)))
                replace_idx = replace_idx[:m]
                immigrants = immigrants[:m]
                pop[replace_idx] = immigrants
                fitness[replace_idx] = [fitness_fn(ind) for ind in immigrants]
                gen_best = float(fitness.max())
                restarted = True
                stagnation = 0

        history.append(gen_best)
        suffix = f" uniq={_unique_count(pop)}/{pop_size}" if log_unique else ""
        if restarted:
            suffix += " restart-injected"
        print(f"[{log_prefix}] gen {gen} best={gen_best:.5f}{suffix}", flush=True)
    best_i = int(np.argmax(fitness))
    return pop[best_i], float(fitness[best_i]), history


# ----------------------------------------------------------------------
# 1) Feature-mask GA
# ----------------------------------------------------------------------
FEATURE_GA_VERSION = "v3-diversity-restart-cache-polish"


def optimize_feature_mask(fitness_fn, n_features, *, seed=42, pop_size=14,
                          generations=14, init_keep_prob=0.75, min_features=10,
                          mutation_rate=0.01, stagnation_limit=4,
                          polish_max_evals: int = 0, tournament_size=2):
    """Binary feature-mask GA with diversity safeguards.

    The previous version used a small population, tournament size 3,
    uniform-density initial masks and no stagnation handling; on a few
    hundred candidate features it could converge to a dense local optimum
    very quickly (best fitness flat for many generations).  This version:

    * seeds initial masks at several densities (dense *and* sparse);
    * uses gentler tournament selection and lower per-gene mutation;
    * caches fitness by mask, so cloned/elite masks are not refit;
    * injects immigrants after ``stagnation_limit`` non-improving
      generations: perturbations of the incumbent at several flip rates
      plus fresh sparse/dense random masks;
    * logs the number of unique masks each generation so premature
      convergence is visible instead of inferred from a flat best curve;
    * optional memetic polish (``polish_max_evals``): greedy single-flip
      hill climbing from the GA incumbent under the same cached fitness
      (benchmark-validated; see docs/FEATURE_SELECTION_METAHEURISTICS.md).
    """
    rng = np.random.default_rng(seed + 777)
    dim = int(n_features)
    pop_size = int(pop_size)
    generations = int(generations)
    min_features = int(max(0, min(min_features, dim)))

    keep_cycle = np.array([1.0, 0.90, 0.80, 0.65, 0.50, 0.35, 0.25,
                           float(init_keep_prob)], dtype=np.float64)
    keep_cycle = np.clip(keep_cycle, 0.01, 1.0)
    init = np.vstack([
        (rng.random(dim) < keep_cycle[(i + 1) % len(keep_cycle)]).astype(np.float64)
        for i in range(pop_size)
    ]) if pop_size else np.empty((0, dim), dtype=np.float64)
    if pop_size:
        init[0] = 1.0  # all-features baseline candidate

    cache = {}

    def mutate(r, child):
        flips = r.random(child.shape) < float(mutation_rate)
        child = child.copy()
        child[flips] = 1.0 - child[flips]
        return child

    def wrapped(genes):
        mask = np.asarray(genes > 0.5)
        if int(mask.sum()) < min_features:  # repair degenerate masks
            off = np.where(~mask)[0]
            r = np.random.default_rng(int(rng.integers(1 << 30)))
            add = r.choice(off, size=min_features - int(mask.sum()), replace=False)
            mask[add] = True
        key = np.packbits(mask).tobytes()
        if key not in cache:
            cache[key] = float(fitness_fn(mask.copy()))
        return cache[key]

    def immigrants(r, pop, fitness, best_genes):
        # Replace roughly the worst third of the population with a mix of
        # incumbent perturbations (several radii) and fresh random masks.
        n_replace = max(2, int(np.ceil(pop_size / 3)))
        n_replace = min(n_replace, pop_size)
        best_mask = np.asarray(best_genes > 0.5)
        flip_cycle = [0.02, 0.06, 0.12, 0.22, 0.35]
        fresh_probs = [0.30, 0.50, 0.70]
        out = []
        for i in range(n_replace):
            if i % 3 == 2:
                keep_p = fresh_probs[(i // 3) % len(fresh_probs)]
                mask = r.random(dim) < keep_p
            else:
                mask = best_mask.copy()
                flips = r.random(dim) < flip_cycle[i % len(flip_cycle)]
                mask[flips] = ~mask[flips]
            out.append(mask.astype(np.float64))
        return np.vstack(out) if out else np.empty((0, dim), dtype=np.float64)

    best_genes, best_fit, history = _run_ga(
        wrapped, dim, pop_size=pop_size, generations=generations,
        seed=seed, mutate=mutate, init_pop=init, log_prefix="GA-features",
        tournament_size=int(tournament_size),
        stagnation_limit=(None if stagnation_limit is None else int(stagnation_limit)),
        immigrant_fn=immigrants, log_unique=True,
    )
    mask = np.asarray(best_genes > 0.5)
    if int(mask.sum()) < min_features:
        off = np.where(~mask)[0]
        mask[rng.choice(off, size=min_features - int(mask.sum()), replace=False)] = True
    if polish_max_evals and int(polish_max_evals) > 0:
        # Memetic polish: greedy single-flip hill climbing from the
        # incumbent under the same cached fitness.  Only strict
        # improvements are accepted, so the result is never worse
        # than the pure-GA mask; the budget counts unique-mask fits.
        cache0 = len(cache)
        improved = True
        while improved and len(cache) - cache0 < int(polish_max_evals):
            improved = False
            for j in rng.permutation(dim):
                if len(cache) - cache0 >= int(polish_max_evals):
                    break
                if mask[j] and int(mask.sum()) <= min_features:
                    continue
                cand = mask.copy()
                cand[j] = ~cand[j]
                s = float(wrapped(cand.astype(np.float64)))
                if s > best_fit + 1e-9:
                    mask, best_fit, improved = cand, s, True
        history = list(history) + [float(best_fit)]
    return mask, best_fit, history


# ----------------------------------------------------------------------
# 2) Ensemble weights + class offsets GA
# ----------------------------------------------------------------------
def _decode_weight_genes(genes, n_members):
    w = np.clip(np.asarray(genes[:n_members], dtype=np.float64), 0, None)
    if w.sum() <= 0:
        w = np.ones(n_members)
    return w / w.sum()


def _decode_offsets(genes, n_members):
    # offsets for classes codes 1 and 2; code 0 fixed at 0 (identifiability)
    off12 = (np.asarray(genes[n_members:n_members + 2], dtype=np.float64) - 0.5) * 3.0
    return np.array([0.0, off12[0], off12[1]])


def _stacked_score(y_code, stacked, w, off):
    """Score a weight vector against pre-stacked (M, n, 3) probs (fast path)."""
    probs = np.tensordot(np.asarray(w, dtype=np.float64), stacked, axes=(0, 0))
    pred = predict_codes_from_probs(probs, off)
    return fast_score_codes(y_code, pred)["score"]


def optimize_ensemble_weights(y_code, member_probs, *, seed=42, pop_size=18,
                              generations=30, refine=True):
    """member_probs: list of aligned (n,3) OOF arrays in LABELS order."""
    n_members = len(member_probs)
    dim = n_members + 2
    rng = np.random.default_rng(seed + 999)
    init = rng.random((pop_size, dim)) * 0.8 + 0.1
    init[0] = 0.5  # equal weights, zero offsets baseline
    stacked = np.stack([np.asarray(p, dtype=np.float64) for p in member_probs])

    def fitness(genes):
        w = _decode_weight_genes(genes, n_members)
        off = _decode_offsets(genes, n_members)
        return _stacked_score(y_code, stacked, w, off)

    def mutate(r, child):
        child = child.copy()
        hit = r.random(child.shape) < 0.15
        child[hit] += r.normal(0, 0.12, size=int(hit.sum()))
        return np.clip(child, 0.0, 1.0)

    best_genes, best_fit, history = _run_ga(
        fitness, dim, pop_size=pop_size, generations=generations,
        seed=seed + 1, mutate=mutate, init_pop=init, log_prefix="GA-weights",
    )
    weights = _decode_weight_genes(best_genes, n_members)
    offsets = _decode_offsets(best_genes, n_members)

    if refine:
        weights, offsets, best_fit = _pattern_refine(
            y_code, stacked, weights, offsets, best_fit)

    return {
        "weights": np.asarray(weights, dtype=np.float64),
        "offsets": np.asarray(offsets, dtype=np.float64),
        "oof_score": float(best_fit),
        "history": history,
    }


def _pattern_refine(y_code, stacked, weights, offsets, best_fit):
    def score(w, off):
        return _stacked_score(y_code, stacked, w, off)

    w = np.array(weights, dtype=np.float64)
    off = np.array(offsets, dtype=np.float64)
    for step in (0.20, 0.10, 0.05, 0.025):
        improved = True
        guard = 0
        while improved and guard < 60:
            improved = False
            guard += 1
            # offset moves (codes 1 and 2)
            for k in (1, 2):
                for sgn in (+1, -1):
                    cand = off.copy()
                    cand[k] += sgn * step
                    sc = score(w, cand)
                    if sc > best_fit + 1e-12:
                        off, best_fit, improved = cand, sc, True
            # weight moves: shift mass between pairs
            m = len(w)
            for i in range(m):
                for j in range(m):
                    if i == j:
                        continue
                    cand = w.copy()
                    move = min(step * 0.5, cand[j])
                    if move <= 0:
                        continue
                    cand[j] -= move
                    cand[i] += move
                    sc = score(w=cand, off=off)
                    if sc > best_fit + 1e-12:
                        w, best_fit, improved = cand, sc, True
    return w, off, best_fit
