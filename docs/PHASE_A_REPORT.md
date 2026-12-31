# Phase A Synthetic Results — Feature Arena + Model Evaluation Harness

Date: 2026-12-31. Scope: **synthetic data only** (seed 7), per Checkpoint B
(`docs/NEXT_CYCLE_PLAN.md`, approved). Nothing here changes pipeline defaults.
Real-data runs are Phase B, gated on the user's B1 diagnostics.

Deliverables: `src/feature_arena.py`, `scripts/benchmark_feature_arena.py`,
`scripts/evaluate_models.py`, Optuna added as a **training-only** dependency
(`requirements-training.txt`, `environment.yml`; never in submission
requirements). Per-method JSONs: `reports/feature_arena/*.json`,
`reports/model_evaluation_synthetic_seed7.json`.

## 1. Feature-selection arena (synthetic gate)

Protocol: identical unique-fit budget (450 cache-counted proxy fits), identical
INNER-A partitions (3 of 4 StratifiedGroupKFold folds over KMeans=8
pseudo-regimes), untouched INNER-B single confirmation, downstream
mini-ensemble grouped-OOF + regime-transfer scores. Incumbent GA mask size cap
learned from ga0 (87 features). Objectives: (−mean INNER-A score, mask size,
across-partition std).

Executed scope reductions vs the plan (disclosed, fairness preserved):
scalar-penalty arms {(0.02,0), (0,0.5)} ran for the memetic GA only; DE/PSO/SA
ran the combined penalised arm (a=0.02, b=0.5). A common lightweight proxy
(80-tree LightGBM, 4000/2000 row caps) was used for **all** methods after the
full-strength proxy proved too slow (≈1453 s for one 600-fit arm; discarded).
Deterministic selectors are charged seconds, not fits.

| method | size | INNER-A | INNER-B | downstream grp | transfer |
|---|---|---|---|---|---|
| ga0 (incumbent-style) | 87 | 0.7912 | 0.8781 | 0.9283 | 0.5045 |
| ga_size | 85 | 0.7937 | 0.8842 | 0.9283 | 0.5028 |
| ga_var | 87 | 0.7912 | 0.8833 | 0.9299 | 0.5024 |
| nsga2 | 85 | 0.7923 | 0.8863 | 0.9297 | 0.5021 |
| binary DE | 82 | 0.7899 | 0.8853 | 0.9297 | 0.4959 |
| binary PSO | 77 | 0.7821 | 0.8852 | 0.9261 | 0.5124 |
| simulated annealing | 86 | 0.7792 | 0.8767 | 0.9227 | 0.4838 |
| SFFS | 2 | 0.5192 | 0.5349 | 0.5838 | 0.4670 |
| mRMR | 45 | 0.7739 | 0.8821 | 0.9169 | 0.4644 |
| Boruta (simplified) | 63 | 0.7844 | 0.8838 | 0.9313 | 0.5006 |
| Elastic-Net embedded | 86 | 0.7837 | 0.8863 | 0.9312 | 0.5050 |
| stability selection | 59 | 0.7946 | 0.8872 | 0.9322 | 0.5006 |

Readings (synthetic gate only):
- **Stability selection** is best on INNER-A, INNER-B, and downstream grouped
  score, with a smaller mask (59 vs 87). Boruta and Elastic-Net also clear the
  plan's +0.002 replacement bar against the GA incumbent on this synthetic
  gate (INNER-B and downstream).
- Multi-objective NSGA-II produces the largest Pareto set (64 masks) at
  incumbent-level scores — useful as a candidate pool for Phase C, not a
  demonstrated replacement.
- SFFS collapses under a 450-fit budget at d≈374 (one forward step ≈ 374 fits;
  2-feature mask). This is the predicted budget behaviour, not a bug.
- No method dominates on transfer; differences there are small and synthetic.

## 2. Model evaluation harness (synthetic gate)

Protocol: Optuna TPE, **equal 30 trials per family**, tuned once on a grouped
inner split; frozen configs then scored with grouped-3 and random-3 OOF.
Full metric table per family (per-class/recall/F1, logloss, Brier, MCC,
worst-group, train–val gap, prediction correlation/agreement, runtime,
memory, payload MB). Distilled TabPFN/TabICL students recorded as
"teacher unavailable in this env" (no teacher packages in the sandbox) —
not silently skipped. Class-weight sub-experiment at default configs ×
{balanced, none, sqrt}, judged on score/logloss/Brier/predicted prevalence.

| family | grouped OOF | random OOF | logloss | Brier | MCC | worst-group | train–val gap | ms/row | payload MB |
|---|---|---|---|---|---|---|---|---|---|
| logreg | 0.9354 | 0.9347 | 0.2011 | 0.111 | 0.890 | 0.7345 | +0.0052 | ~0.00 | 0.00 |
| fm | 0.9271 | 0.9303 | 0.2885 | 0.146 | 0.876 | 0.7546 | +0.0270 | 0.01 | 0.02 |
| catboost | 0.9213 | 0.9283 | 0.2262 | 0.129 | 0.866 | 0.7456 | +0.0760 | ~0.00 | 2.05 |
| lgbm_a | 0.9203 | 0.9247 | 0.2593 | 0.136 | 0.865 | 0.7288 | +0.0791 | 0.06 | 2.12 |
| xgboost | 0.9160 | 0.9219 | 0.2490 | 0.140 | 0.857 | 0.7238 | +0.0838 | 0.03 | 3.56 |
| ebm | 0.9093 | 0.9195 | 0.2632 | 0.148 | 0.846 | 0.7252 | +0.0524 | 0.01 | 0.09 |
| extratrees | 0.8492 | 0.8996 | 0.8026 | 0.461 | 0.743 | 0.6687 | +0.1178 | 0.06 | 6.72 |

Readings (synthetic, pooled regimes — not transfer, not real data):
- Tuned logreg/FM lead grouped OOF with far smaller train–val gaps than the
  deep GBDTs (+0.005/+0.027 vs +0.076…+0.084); ExtraTrees shows the classic
  memorisation signature (grouped ≪ random, worst logloss by far).
- Class weighting at default configs is near-neutral on this synthetic gate
  (score spreads ≤0.007 within family; sqrt marginally ahead for the GBDTs,
  none marginally ahead on logloss/Brier for logreg). Predicted prevalence
  barely moves (synthetic classes are near-balanced). **This does not settle
  the question for real data** — rerun on real data in Phase B.
- Outer OOF is mildly optimistic for tuned configs (tuned once on a pool
  inner split; disclosed in the harness output). Prediction-correlation
  coverage: computed over families evaluated in-process after the resume fix
  (see below); first-pass families lack stored codes.

Implementation note (honesty): the first full harness run crashed on an
ExtraTrees config bug (`max_depth=-1` from the search space is invalid in
sklearn). Fixed (`-1 → None`), per-trial/per-family failure isolation added,
and the run resumed from the incremental JSON — the equal 30-trial budget per
family was preserved for every family.

## 3. What Phase A does NOT establish

- Nothing about real-data performance, the leaderboard gap, or temporal
  transfer. Synthetic pooled-regime scores (~0.92) are not comparable to the
  real grouped yardstick.
- No default changes. Phase B (real arena + tuning) starts only after the
  user's B1 diagnostics; Phase C integration only via the pre-registered
  criteria in `docs/NEXT_CYCLE_PLAN.md` plus explicit approval.
- Soft-computing track remains closed (user decision, re-confirmed).

## 4. Verification

- `tests/test_smoke.py`: ALL SELECTED TESTS PASSED (incl. E2E package,
  holdout 0.7145 synthetic, parity).
- Arena: 12/12 method JSONs written; model harness: 7/7 families + 12/12
  weight-experiment cells in JSON.
