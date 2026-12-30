# ELM Pilot v2 — Fresh Pre-registration (user-approved after v1 gate FAIL)

**Status: PRE-REGISTERED before any v2 result was computed.**
**User decisions:** ELM continues as pilot v2 (v1 gate FAIL stands as
recorded in `ELM_FCM_PROPOSALS.md`); FCM line killed.

## What was wrong with v1 (diagnosed, not bar-moving)
1. λ grid upper edge (1e2) was chosen even on trivial synthetic unit data —
   grid too narrow.
2. λ selected on a *random* inner split — same-mixture-biased under shift.
3. H=1024 underpowered vs exploratory H=2048 probe (0.4956, post-hoc).

## v2 changes (only these three)
- λ grid extended log-spaced to 1e4: {1e-4 … 1e4} (17 values).
- λ selection by **grouped inner CV**: pseudo-regime clusters
  (`regime_groups`, 8 clusters, unsupervised) over the rows given to
  `fit()`; 3-fold grouped OOF official score pooled over all rows;
  λ = argmax. Random inner split retained only as non-default option.
- Pilot config H=2048, tanh, 3-seed averaged (estimator default H stays
  1024; no other estimator changes).

## Gate (identical to v1 — bar NOT moved)
Dataset/protocols identical to `benchmark_soft_pilots.py`, seed 7,
spurious-reversal synthetic: **PASS iff elm_v2 transfer ≥ dlp transfer
− 0.005** (dlp recomputed in the same run, fast level, same protocols).
Secondary reporting (non-gating): random/grouped OOF diffs vs dlp, chosen
λ per seed, runtime. **FAIL ⇒ ELM line stops** (no v3 without a new user
decision). PASS ⇒ next step is a *separate* integration proposal (opt-in
member + parity tests), still approval-gated; real-data verdict requires
B1 + grouped A/B on the real file regardless of synthetic outcome.

## Implementation notes for reproducibility
- Grouped-λ search uses one symmetric eigendecomposition of each fold Gram
  matrix (`β(λ)=Q diag(1/(ev+λ)) QᵀB`) so the 17-value grid is cheap;
  mathematically identical to per-λ solves.
- Regime clusters for inner grouping are unsupervised (labels unused for
  clustering) and fitted only on rows passed to `fit()` — consistent with
  the transductive-definition convention disclosed for `regime_groups`.

## Gate result (executed, synthetic seed 7 — `scripts/benchmark_elm_v2.py`)

**ELM_V2_GATE: FAIL.** elm_v2 (H=2048, tanh, 3-seed avg, λ≤1e4 by grouped
inner CV): transfer 0.4866, random 0.9358, grouped 0.9299 (161 s for all
protocols). dlp reference recomputed identically: transfer 0.4969,
random 0.9232, grouped 0.9157. Diff on transfer −0.0103 (bar −0.005).
Chosen λ = 3000 for all three seeds (interior of extended grid — the v1
edge pathology is fixed; grouped selection prefers stronger shrinkage).

Interpretation, stated plainly: ELM is the *strongest grouped-OOF* model
here yet consistently the weakest of the three on true unseen-regime
transfer across both v1 and v2 configs (v1: 0.4896). Grouped inner-λ
selection did not rescue transfer (exploratory random-λ H=2048 probe:
0.4956 — disclosed post-hoc in v1 record). logreg transfer (0.5307)
dominates both. **Per this pre-registration's kill rule, the ELM line
stops.** `src/elm.py` remains in-repo as an archived, unwired utility
(unit-tested, deterministic); no v3 without a new user decision. One
legitimate untested hypothesis remains — ensemble-*addition* value via
decorrelation (standalone transfer is arguably the wrong criterion for a
diversity member) — which would require its own fresh pre-registration.

## Final user decision
**ELM line killed entirely; soft-computing track closed** (user). The
ensemble-addition hypothesis noted above was explicitly declined.
`src/elm.py` archived unwired for reproducibility. Main track (B1 → B2)
resumes as the sole programme.
