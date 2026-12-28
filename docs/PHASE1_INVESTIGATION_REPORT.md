# Phase 1 — Deep Repository Investigation and Research Audit

**Scope:** read-only audit at HEAD `9e11426` (`arena/bdb1fd8d-meta-iv`).
**No code was changed for this report.** Evidence labels used throughout:
`[VERIFIED]` = read in source this turn · `[MEASURED-S]` = measured on synthetic
data in a prior turn (never real data) · `[MEASURED-R]` = measured on the real
dataset (none exist yet — see §9) · `[USER]` = user-reported ·
`[HYPOTHESIS]` = plausible, unproven · `[UNKNOWN]` = not determinable here.

Prior partial audits exist (`docs/ARCHITECTURE.md`, `docs/DIAGNOSIS_AND_ROADMAP.md`,
`docs/EXPERIMENT_PROTOCOL_B2.md`); this report supersedes them as the Phase-1
record and adds the per-algorithm audit (§3) and ranked opportunities (§7).

---

## 1. Complete repository architecture map

### 1.1 Entry points `[VERIFIED]`

| Entry point | Role |
|---|---|
| `scripts/step2_build_features.py` → `src/pipeline.py:stage_features` | Load data, fit feature builder on first 80%, cache candidates |
| `scripts/step3_feature_selection.py` → `stage_select` | GA feature-mask selection |
| `scripts/step4_oof_disagreement.py` → `stage_oof` | Member OOF probabilities + disagreement report |
| `scripts/step5_ensemble_weights.py` → `stage_weights` | Temperatures, combiner meta-CV selection, fit, offset tuning |
| `scripts/step6_final_package.py` → `stage_final` | Holdout eval, final refit, packaging, ≤50 MB enforcement, ledger |
| `src/train.py:main` (line 523) | Monolithic equivalent of steps 2–6 (kept in parity) |
| `ea_sdk/replay.py` + `main.py` | Evaluator-side harness: one-row windows into `submission/model.py:Model.update` |
| `submission/model.py:Model` (line 89) | Packaged inference (the only code the hidden test runs) |
| `scripts/check_package.py` | Local replay diagnostic of a built package (counts member exceptions) |
| `scripts/analyze_shift.py`, `benchmark_baselines.py`, `benchmark_distribution_shift.py`, `benchmark_feature_selection.py`, `benchmark_grouped_validation.py` | Diagnostics / controlled benchmarks |

### 1.2 Module map

| File | Contents | Role in data flow |
|---|---|---|
| `src/train.py` | `load_data` (91), `fit_member` (145), `convert_member` (233), `build_bundle` (287), `write_bundle_within_size` (375) | Shared loading/fitting/packaging primitives used by both pipeline and monolith |
| `src/pipeline.py` | `stage_features` (273), `stage_select` (361), `stage_oof` (493), `stage_weights` (554), `stage_final` (666) | Resumable staged training with fingerprinted checkpoints in `work/` |
| `src/features.py` | `transform_array` (39), `RowFeatureBuilder` (114), `_screen_pairs` (194) | Row-wise feature engineering |
| `src/ga.py` | `_run_ga` (37), `optimize_feature_mask` (110), `optimize_ensemble_weights` (246) | Both genetic algorithms |
| `src/models.py` | 13 default factories (85–401+), `CentroidKnnClassifier`, `SeedAveragedClassifier` (153) | Member zoo |
| `src/dl.py` / `src/fm.py` / `src/ebm.py` | `NumpyMLPClassifier` (25) / `FactorizationMachineClassifier` (48) / `EBMClassifier` (45) | Pure-numpy learners (train + package forward) |
| `src/calibration.py` | `fit_temperature` (39), `temper_member_probs` (68) | Per-member temperature scaling |
| `src/combiner.py` | `fit_combiner` (127), `_greedy_weights` (240), `tune_offsets` (285), `regime_groups` (355), `evaluate_combiners` (419), `choose_combiner` (400) | Ensemble combination + pseudo-regime definition |
| `src/shift.py` | `regime_balance_weights` (36), `jtt_weights` (51), `compute_shift_weights` (75) | Opt-in shift sample weighting |
| `src/validation.py` | `grouped_kfold_splits`, `shrink_weights`, `shrink_offsets`, `grouped_holdout_scores` (52), `worst_group_summary` (34) | Phase-3 grouped-validation utilities |
| `src/scoring_fast.py` | `score_from_cm` (30), `fast_score` (71), `combine_probs` (75), `predict_codes_from_probs` (85) | Fast exact replica of the official metric |
| `src/config.py` | `TrainConfig` | Single configuration source (presets `server`/`workstation`) |
| `src/outliers.py` | `fit_robust_z` (17), `extreme_row_mask` (32), `isolation_row_mask` (40) | Optional row filtering (off by default) |
| `src/disagreement.py` | `disagreement_report` (33) | Oracle/best-member/pairwise disagreement diagnostics |
| `src/experiment.py` | `append_experiment` | Append-only run ledger (`reports/experiments.jsonl`) |
| `src/naming.py` | `append_run_registry` (73) | Versioned submission ZIP names + `submissions/INDEX.md`/`runs.jsonl` |
| `ea_sdk/metrics.py`, `ea_sdk/replay.py`, `ea_sdk/api.py` | Official metric + evaluator contract | Ground truth for scoring |
| `submission/model.py` | `transform_array` mirror, manual member forwards, combiner application, never-raise `update` (356–384) | Hidden-test inference |

### 1.3 Data flow, raw input → prediction `[VERIFIED]`

```
data/data_snappy.parquet ─load_data (train.py:91)─▶ float32 X (117 cols), int y∈{-1,0,1}
  └─ stage_features: split positionally val_start=int(0.8n) (pipeline.py:283)
       builder.fit(X[:val_start]) ─▶ clip quantiles/median/skew/pairs (supervised screen!)
       X_cand = transform(train80)                 [holdout rows untouched]
  └─ stage_select: GA mask, fitness = fast-LGBM score on internal split of train80
       (50k train / 20k eval rows, cfg.ga_eval_*; pipeline.py:386-445)
       └─ selected_idx ─▶ X_sel (user-reported real result: 266/374 kept [USER])
  └─ stage_oof: 3 folds (random stratified default; grouped_kfold if --oof-grouped)
       per fold: fit_member × members ─▶ tempered later; probs → work/oof_probs.npz
  └─ stage_weights: temperatures on OOF ─▶ regime-grouped meta-CV picks combiner kind
       (epsilon-preference choose_combiner) ─▶ fit chosen on ALL OOF ─▶ tune_offsets
       on ALL OOF ─▶ optional shrink ─▶ work/ensemble_weights.json + combiner.joblib
  └─ stage_final: fit80 ensemble ─▶ SDK evaluate on last-20% ─▶ holdout_eval.json
       final refit on 100% (builder structure frozen, clip/median refit via
       refit_values_only) ─▶ convert_member per member ─▶ prune <0.005-weight members
       (ga_voting only) ─▶ write_bundle_within_size (50 MB hard cap, member dropping
       by importance/MB, stacking refit) ─▶ versioned ZIP + registry + ledger line
  ┄ hidden test ┄
submission/model.py: update(window[1 row]) ─▶ transform_array mirror ─▶ per-member
  forward (raw booster / manual forest / numpy forwards / pickles) ─▶ temper ─▶
  combiner apply ─▶ argmax(+offsets) ─▶ int label; ANY exception ─▶ majority label
```

---

## 2. End-to-end pipeline explanation

**Stage 2 (features).** `load_data` coerces all non-label columns to float32,
drops NaN labels, asserts labels ⊆ {-1,0,1} (`train.py:91-114`). Because the
file is pre-shuffled, the positional 80/20 split at `pipeline.py:283` is
effectively a random split. `RowFeatureBuilder.fit` (`features.py:147-192`)
learns per-column clip quantiles (0.001/0.999), medians, skewed columns
(|moment skew|>1), missing-indicator columns, and 24 interaction pairs screened
by label separation (§3.2). Optional outlier-row dropping (`src/outliers.py`)
is **off by default** (`TrainConfig.drop_extreme_rows=False`, `isolation_filter=False`).

**Stage 3 (selection).** Memetic GA v3 over ~374 candidate columns (§3.3),
proxy fitness from a *fast* LightGBM on a fixed internal split of train80;
outputs `selected_idx`. Downstream checkpoints are invalidated on mask change.

**Stage 4 (OOF).** For each fold, every member is refit via `fit_member`
(`train.py:145-179`: subsample-capped members get stratified subsamples capped
at `rf_max_rows`; XGBoost gets balanced weights; shift weights/groups multiply
in when enabled). Default folds: `StratifiedKFold(3, shuffle, seed)`
(`pipeline.py:~522`); `--oof-grouped` swaps in `StratifiedGroupKFold` over
KMeans pseudo-regimes. Disagreement/oracle report written alongside.

**Stage 5 (combination).** Temperatures fitted per member on OOF
(`calibration.py`); all candidate combiners scored by 5-fold **regime-grouped**
meta-CV (`combiner.py:419-457`, grouping via `regime_groups` with a silent
fallback to plain stratified folds on any exception, lines 439–443);
`choose_combiner` prefers robust kinds within ε=0.002 of the best.
Chosen combiner refit on **all** OOF rows, then class offsets tuned on **all**
OOF rows (`with_tuned_offsets`, `combiner.py:326-347`), then optional
shrinkage (Phase-3 flags, defaults: none).

**Stage 6 (final).** Members refit on train80 → `sdk_evaluate` on the last-20%
holdout (full per-class dict cached). Then final members refit on 100% of data
with the builder's structure frozen but clip/median statistics refit on all rows
(`refit_values_only`, `features.py:239-262`). Members converted to package
payloads (`convert_member`, `train.py:233`); near-zero-weight members pruned
for `ga_voting` only; bundle written under the 50 MB cap
(`write_bundle_within_size`, `train.py:375`) which can drop members by
importance-per-MB (with stacking refit) and falls back to LZMA; versioned ZIP
registered (`naming.py:73`); one ledger line appended
(`pipeline.py:951-980` — inside a bare `try/except: pass`, so a failed append
is silent).

**Inference.** `submission/model.py` mirrors `transform_array` verbatim
(parity-tested), applies per-member forwards by payload kind (`booster`,
`boosters`, `xgbooster`, `forest`, `adaboost`, `numpy_mlp`, `fm`, `ebm`,
`centroid_knn`, `tabpfn_distilled`, pickle-backed kinds; lines 255–354),
temperature, combiner, offsets, argmax. `update()` catches **all** exceptions
and returns the bundle majority label (lines 356–384) — user decision (Checkpoint B):
**keep**, diagnosed externally via `scripts/check_package.py`.

---

## 3. Algorithmic implementation audit

### 3.1 Official metric and fast scorer

- **Implementation:** `ea_sdk/metrics.py:28-45`; replica `src/scoring_fast.py:30-64`
  (`score_from_cm`), verified equal to SDK in tests. `[VERIFIED]`
- **Objective/method:** hard predictions → one-hot OvR AUC per class =
  ½(TPR+TNR) on binary hard labels (since `roc_auc_score` on 0/1 scores equals
  balanced accuracy of that binary problem), averaged over 3 classes; class
  absent from truth (or degenerate denominator) → 0.5. Macro-F1 = mean per-class
  F1. Score = 0.5·AUC + 0.5·MacroF1; MCC reported as tie-break. Confusion-matrix
  formula in `scoring_fast.py:36-58` matches exactly.
- **Faithfulness:** exact. **Consequence:** this is *not* probability AUC.
  `[MEASURED-S]` random hard predictions: AUC≈0.49–0.50 while balanced
  accuracy≈0.33 — the two must never be conflated in model selection.
  Constant predictor ⇒ AUC exactly 0.5 (constant-0 score 0.3262 at prevalence
  [.5,.3,.2] synthetic). All internal fitness functions (GA masks, weights GA,
  greedy, offsets, meta-CV) correctly optimise this hard-label score — a genuine
  strength of the codebase.

### 3.2 Feature builder (`RowFeatureBuilder`, `transform_array`)

- **Transform:** clip to fitted [q0.001, q0.999] → median-impute → blocks:
  base, missing indicators (only columns ever missing in train), |x| all cols,
  sign·log1p|x| for skewed cols, optional x² (off), 9 row aggregates
  (mean/std/min/max/q25/median/q75/frac>0/mean|x|), and for each screened pair:
  product x_i·x_j and ratio x_i/(sign(x_j)·max(|x_j|,1e-3)), both clipped to
  ±100 (`PAIR_CLIP`), EPS_DENOM=1e-3 (`features.py:28-29,39-100`). Output ≈374
  candidates from 117 raw `[USER]`/code-consistent.
- **Pair screening `eta²`:** for each pair (i,j), z=x_i·x_j; score =
  between-class SS / total SS of z, computed for **all** pairs at once via class
  Gram matrices B_cᵀB_c (`features.py:194-237`). Algebra is exact (verified in
  prior parity tests); top-24 pairs kept. Supervised: uses train80 labels only —
  no leakage across the holdout boundary, but screening reuses the same rows
  later used for GA fitness (ordinary selection bias, §4).
- **Strengths:** purely row-wise (batch≡row, test-guarded); every fitted
  statistic is train-only; clipping instead of deletion preserves extreme-row
  signal (`outliers.py` docstring rationale); exact package mirror.
- **Weaknesses:** ratio features are drift-fragile by construction — a
  denominator distribution shift produces mass at the ±100 clip, and
  near-zero denominators amplify noise `[HYPOTHESIS H5]`; row aggregates mix
  all columns regardless of relevance (GA must clean up); no rank/quantile
  (rank-Gauss) variant exists — deferred earlier because trees are invariant to
  per-feature monotone transforms, but linear/dl/fm members are not, so the
  deferral rationale only covers the GBDT bloc.

### 3.3 Feature-selection GA (`src/ga.py`, `FEATURE_GA_VERSION="v3-diversity-restart-cache-polish"`)

- **Implementation:** generic float-gene GA core `_run_ga` (37–107): tournament
  selection (size **2** for features), uniform crossover (`np.where(mask,p1,p2)`),
  bit-flip mutation p=0.01, 2 elites, stagnation-triggered immigrant injection
  after 4 non-improving generations (incumbent perturbations at flip rates
  0.02–0.35 + fresh masks). Binary masks decoded at genes>0.5 with repair to
  `min_features=20`; fitness cached by packed mask bytes; generation-0 seeded
  with the all-features mask and a density cycle (1.0, .9, .8, .65, .5, .35, .25,
  .75). After the GA: memetic polish = greedy single-flip hill-climb, ≤150 unique
  fits, strict improvements only (lines 196–223). Defaults pop=14, gens=14
  (`config.py:38-39`; workstation 20/20).
- **Objective:** `fitness(mask) = fast-LGBM official score on fixed internal
  split (50k fit / 20k eval rows, seeded subsample of train80) − 2e-5·|mask|`
  (`pipeline.py:427-445`; `config.py:40-44`). Opt-in `--ga-regime-grouped`
  variant: `base − 0.5·std(per-cluster scores) − parsimony·|mask|`.
- **Inputs/outputs:** X_cand (train80), y; outputs binary mask → `selected_idx`.
- **Faithfulness:** faithful generic GA + memetic local search; the v3 safeguards
  directly address the observed v1 failure (premature convergence to a dense
  mask; user-reported new GA moved 318→266 features at ≈equal proxy fitness `[USER]`).
- **Weaknesses (important):** (i) **winner's curse / adaptive overfitting** —
  thousands of mask evaluations (cache-unique fits) all scored on the *same*
  fixed 20k-row eval split, and the polish hill-climbs that same split; the
  reported GA fitness is therefore an optimistic estimate of mask quality, with
  no untouched confirmation split inside stage 3. (ii) Proxy = one fast GBDT;
  masks optimal for LGBM-fast need not suit linear/dl/fm members or the final
  ensemble. (iii) Parsimony 2e-5/feature is tiny vs score scale (~0.67): removing
  100 features gains only 0.002 — sparsity pressure is weak by design.
  (iv) Single-objective: no worst-regime or stability term by default
  (the grouped variant exists but is opt-in and unproven on real data).

### 3.4 Members (`src/models.py`; defaults = 13 at lines 75–76)

All expose `predict_proba` aligned to codes for [-1,0,1] via
`predict_proba_aligned`; class balancing (`class_weight="balanced"` or manual
weights) is applied nearly everywhere — a deliberate prevalence commitment
revisited in §4. Summary of defaults (full level; fast level in code):

| Member | Implementation / key hyperparams | Objective | Notes |
|---|---|---|---|
| `lgbm_a` (85) | LGBM multiclass softmax, 650 trees, lr .05, leaves 63, min_child 40, subsample .85/colsample .8, λ=1, balanced | Cross-entropy (softmax CE) | Workhorse; deep/full-size |
| `lgbm_b` (105) | multiclass**ova**, 500, lr .06, leaves 31, colsample .65, α=.1, **class_weight=None** | OvR CE, renormalised | Deliberate prevalence/diversity contrast |
| `lgbm_bagged` (126) | Bagging ×5 of 220-tree LGBM on 70% bootstrap | CE averaged | Variance reduction, higher bias |
| `lgbm_ms` (194) | `SeedAveragedClassifier` (153): 3 full `lgbm_a` seeds averaged (`predict_proba` 182–192) | CE averaged | SWAD-analogue variance reduction for trees |
| `xgboost` (273) | `_EncodedXGBClassifier` (245; label-encoding wrapper required by XGBoost≥3), hist, depth 7, 500, lr .05, subsample .85/colsample .7, λ=2 | `multi:softprob` CE; balanced weights injected in `fit_member` (`train.py:~168`) | Depth-wise vs LightGBM leaf-wise diversity |
| `histgb` (293) | sklearn HistGB, 350 iter, lr .06, leaves 31, l2=1, balanced, no early stop | Log-loss CE | Dependency-light GBDT |
| `random_forest` (215) / `extratrees` (203) | 120 trees, depth 15, min_leaf 10, sqrt features; ET 140 trees; subsample-capped at `rf_max_rows` in `fit_member` | Gini impurity, class-balanced | Manual package traversal (`forest` kind) |
| `logreg` (227) | Median-impute + RobustScaler + LR C=0.1, balanced | Multinomial logistic CE | Linear bloc anchor |
| `lda` (237) | Same scaling + LDA lsqr, shrinkage=auto | Gaussian generative (shared cov) | Linear bloc diversity |
| `dlp` (375→`dl.py:25`) | Pure-numpy MLP (256,128), AdamW, cosine decay, dropout 0.3, label smoothing, internal early-stop split; robust-scaled inputs | CE (+optional SCARF InfoNCE pretrain, ρ=0.3 τ=0.5, `dl.py:41-44`; +optional GroupDRO η, `dl.py:326-352`) | Gradient-checked vs finite differences; ships as float arrays |
| `fm` (387→`fm.py:48`) | Rendle FM, k=16 factors, per-class W,V,b; pairwise term via identity ½Σ_f[(Σv x)²−Σv²x²] | CE + label smoothing, Adam | O(dk) interactions; exact package parabola-free forward |
| `centroid_knn` | Robust-scaled prototype store (stratified subsample), Laplace-smoothed kNN class fractions | Nonparametric local vote | Fold-safe scaling (fitted per fold) |

Opt-ins audited: `ebm` (`ebm.py:45`; cyclic binned Newton boosting, ≤32 bins,
12×12 pair surfaces screened by residual gain, 75% bagging, internal early stop —
documented faithful-structure reimplementation, *not* an interpretML wrapper),
`dlp_scarf` (same payload kind `numpy_mlp`), `lgbm_goss`/`lgbm_dart`,
`adaboost` (SAMME depth-3, exact manual package forward), sklearn `mlp`, `gnb`,
`catboost` (lazy import; requirement pinned dynamically at packaging,
`naming.py:91`), `tabpfn`/`tabicl` (**teacher→student distillation only**; direct
shipping was explicitly rejected for size/latency/licensing — student payload
kind `tabpfn_distilled`).

**Faithfulness/power notes:** GBDT members are heavily parameterised deep
boosters (500–650 trees, 63 leaves) with no per-member early stopping on a
validation split — capacity is fixed a priori, which under period shift risks
regime-specialised splits `[HYPOTHESIS H1]`; synthetic transfer evidence
(`[MEASURED-S]`, prior turn: lgbm_a transfer 0.4779 vs logreg 0.5307 on
spurious-reversal data) is consistent with deep GBDTs being the *least*
transfer-robust family while linear members transfer best — synthetic only,
not a real-data conclusion. Forests/linears/dlp/fm/ebm/knn provide genuine
inductive-bias diversity; disagreement tooling exists (`disagreement.py:33`).

### 3.5 Calibration (`src/calibration.py`)

Temperature scaling per Guo et al.: `p_T = softmax(log p / T)` (`temper_probs`,
26–31), T fitted by golden-section search on log T ∈ [log .2, log 5] minimising
OOF NLL (`fit_temperature`, 39–60), with a guard never to accept T worse than 1 in
OOF NLL. Argmax per member is invariant — only combination geometry changes.
**Faithfulness:** faithful. **Weakness:** temperatures are fitted on the *same*
OOF table later used for meta-CV combiner evaluation (temperatures not refit
inside meta-folds) and at training-period prevalence — mild optimism +
prevalence commitment (§4, W5).

### 3.6 Ensemble combination (`src/combiner.py`)

Candidate kinds (`COMBINER_KINDS`, line 63): `ga_voting`, `greedy_voting`,
`grouped_voting`, `stacking_lr`, `stacking_lgbm` (+`equal_voting` baseline).

- **`ga_voting` (weights GA):** genes∈[0,1]^M decoded to simplex weights
  (clip≥0, sum-normalise; `_decode_weight_genes`, 226–230) plus 2 offset genes
  `(g−.5)·3 ∈ [−1.5,1.5]` for codes 1,2, code-0 offset fixed at 0 for
  identifiability (233–236). Objective = exact official score of combined OOF
  probs; followed by deterministic pattern-search refinement
  (`optimize_ensemble_weights`, `ga.py:246+`; `_pattern_refine` 286+).
  Pop defaults 18×30 (stage-5 uses min(18,12)×min(30,15) during meta-CV).
  Faithful black-box optimiser for a non-smooth objective. Weakness: optimises
  the same OOF table used for selection → optimism; non-negative weights only
  (cannot subtract a systematically anti-correlated member — acceptable given
  all members are positively-oriented by construction).
- **`greedy_voting`:** Caruana forward selection with replacement
  (`_greedy_weights`, 240–282): repeatedly add the member maximising official
  score of the running average; stop when gain ≤1e-5; counts→weights; ≤30 adds;
  rows subsampled to 150k. Faithful, deterministic, strong variance properties —
  and the kind selected in the last synthetic E2E.
- **`grouped_voting`:** members averaged within family
  (`family_groups`, 70–83: `ebm` in `additive`, `dlp_scarf` in `dl`, …), GA over
  family weights. Reduces effective parameters; robust-by-construction bias.
- **`stacking_lr`:** meta-features = log-probs (or probs for lgbm), RobustScaler,
  `LogisticRegression(C=1, balanced)`; ships coef/intercept/scaler and manual
  softmax in package (337–346) — exact parity tested. **`stacking_lgbm`:**
  250-tree LGBM meta-learner on probs. Both are the most shift-fragile kinds
  (they can learn regime-specific corrections); mitigated only by grouped
  meta-CV + ε-preference in selection.
- **Selection `choose_combiner` (400–416):** highest meta-CV score wins, but any
  kind within ε=0.002 of best is resolved by preference order
  grouped > ga > greedy > stacking_lr > stacking_lgbm > equal. Sensible prior,
  unvalidated ε magnitude.
- **Meta-CV `evaluate_combiners` (419–457):** refits each candidate per fold on
  OOF rows; folds are `StratifiedGroupKFold(5)` over `regime_groups` when groups
  are valid, else **silently falls back** to stratified folds (439–443) and the
  returned evals do not record which was used `[VERIFIED weakness W6]`.

### 3.7 Class offsets (`tune_offsets`, `combiner.py:285-323`)

Additive log-prob offsets per class code; coordinate search: coarse grid
Δ∈linspace(−0.4,0.4,17) then fine Δ∈linspace(−0.06,0.06,13), ≤6 passes,
zero-delta always available ⇒ never worsens *on the tuning table*.
`with_tuned_offsets` (326–347) attaches to any spec (including stacking).
**Faithfulness:** correct direct optimisation of the hard-label metric over a
3-parameter (2 effective) family. **Weakness:** tuned on the same full OOF table
after all other fitting, at training prevalence — the canonical H2 exposure;
Phase-3 `--offset-shrink` now allows scaling toward 0 but is default-off and
unproven on real data. Synthetic prior: offsets gave +0.0036 OOF in one synthetic
round — small; real-data value unknown.

### 3.8 Pseudo-regimes (`regime_groups`, `combiner.py:355-397`)

Robust-scale (median/IQR, clip ±8) selected features on ≤20k fit rows, KMeans
(k=16 default, n_init=4, seed-fixed), nearest-centroid assignment for all rows.
Used for: grouped meta-CV folds, `--oof-grouped` folds, balance/DRO weights,
grouped-GA fitness. **Strengths:** unsupervised (no label leakage), deterministic,
cheap. **Weaknesses:** (i) clusters are fit on the *same rows* they partition —
including rows later used as grouped-validation folds (transductive definition;
labels unused, so this is mild, but fold independence is approximate);
(ii) KMeans-on-features regimes need not coincide with temporal regimes — cluster
quality on real data is entirely unmeasured (`[UNKNOWN]`, pending B1
`analyze_shift.py`); (iii) 16 clusters in 20k rows ⇒ small clusters, noisy
per-group scores.

### 3.9 Distribution-shift weighting (`src/shift.py`, opt-in; default `none`)

- **Balance:** per-group weight ∝ (1/freq)^power, mean-normalised, clipped to
  [1/4, 4], renormalised (36–48). Simple inverse-frequency — the "upsampling
  baseline" control from the WILDS/JTT literature; faithful as such.
- **JTT:** deliberately underfit HistGB identifier (20 iters, depth 2, 7 leaves)
  trained on the *same* X it scores; error set upweighted ×8 (configurable),
  with degenerate-rate guards (error rate <1% or >70% ⇒ uniform) (51–72).
  Matches the two-stage Just-Train-Twice recipe's first stage in-sample (the
  original JTT also identifies errors in-sample with an early-stopped model;
  here underfitting substitutes for early stopping). Fair simplification,
  disclosed in docstring.
- **GroupDRO (dlp/fm only):** exponentiated-gradient group weights
  (`dro_q_`, `dl.py:326-352`; η=`cfg.shift_dro_eta=0.01`), groups from
  `compute_shift_groups`; other members receive balance weights under mode
  `dro` (75–108). Simplified vs Sagawa et al. (no adjustment term); synthetic
  tests showed expected worst-group gains at majority-group cost `[MEASURED-S]`.
- All modes are **training-only sample weights** — package inference identical;
  fingerprints include the mode so caches invalidate. Defaults remain `none`.

### 3.10 Outliers, disagreement, packaging, registry

- **Outliers:** default defence is clipping in the builder; optional robust-z
  (median/IQR, z>10 any column) or IsolationForest row dropping, both off
  (`outliers.py`, `config.py`). Correct conservative default for trading-like
  data where extremes may *be* the ±1 outcomes.
- **Disagreement:** per-member scores, pairwise disagreement, oracle-any score
  (`disagreement.py:33+`) — diagnostic only, not used for selection (a missed
  opportunity: oracle headroom is computed but never optimised against).
- **Packaging:** `convert_member` maps each fitted member to a raw payload kind;
  `write_bundle_within_size` enforces ≤50 MB by construction (exact byte
  accounting, importance-per-MB member dropping with stacking refit, LZMA
  fallback, ZIP-level guard + post-write assertion in tests). Versioned names
  embed timestamp/seed/member-count/combiner/hash; registry in
  `submissions/runs.jsonl` + `INDEX.md` (`naming.py:73`).
- **Inference parity:** transform mirror, manual forwards (boosters, forests,
  SAMME AdaBoost, FM Rendle identity, EBM lookups, centroid-kNN) are
  unit-tested to machine precision (`test_smoke.py`, 28 tests). Pickle-backed
  kinds for some sklearn members remain a version-fragility surface, pinned via
  `submission/requirements.txt` (numpy 2.5.4 / sklearn 1.9.1 / lightgbm 4.6.0 /
  xgboost 3.0.5) `[VERIFIED pins exist; server-side compliance UNKNOWN]`.

---

## 4. Validation and leakage audit

### 4.1 What is done correctly `[VERIFIED]`

1. Builder (clip/median/skew/pairs) fitted on train80 only (`pipeline.py:298`);
   holdout rows never enter builder fitting in stages 2–5.
2. Pair screening uses train80 labels only (`features.py:194+`).
3. GA feature selection runs strictly inside train80 with its own internal split.
4. OOF members refit per fold via `fit_member`; fold-local statistics (pipeline
   scalers/imputers, FM/DLP standardisation, kNN scaling) are inside `fit`.
5. Temperatures fit on OOF only; holdout ensemble scored with train80-fitted
   members (`pipeline.py:739-772`); final 100% refit happens *after* holdout eval.
6. Builder `refit_values_only` on 100% affects only the final bundle, post-eval.
7. Meta-CV refits combiners per fold (no combiner sees its own validation fold's
   meta-rows during evaluation).

### 4.2 Findings (severity for hidden-test validity)

| # | Finding | Evidence | Severity |
|---|---|---|---|
| F1 | **Same-mixture validation everywhere by default.** GA fitness split, OOF folds, temperatures, and the last-20% holdout are all random splits of the shuffled training period; only combiner *selection* uses grouped meta-CV by default | `pipeline.py:283,386-445,~522,~586`; `combiner.py:419+` | **High** — random-split scores cannot estimate future-period performance |
| F2 | **Adaptive GA overfitting.** Thousands of cached mask evaluations + greedy polish all optimise one fixed 20k eval split; no confirmation split | `ga.py:157-223`; `pipeline.py:427-445` | **High** (irreducible without nested eval; magnitude unknown on real data) |
| F3 | **Sequential same-OOF compounding.** Temperatures → combiner fit → offsets all consume the identical OOF table; each stage's "improvement" is measured on its own tuning data | `pipeline.py:586-649`; `combiner.py:326-347` | Medium-high: optimism stacks; offsets/weights are the most exposed |
| F4 | Temperatures not refit inside meta-CV folds (meta-CV sees probs tempered with full-OOF temperatures) | `stage_weights` order, `pipeline.py:586-610` | Medium (small: 1 param/member, but systematic) |
| F5 | Meta-CV grouped folds **silently fall back** to stratified folds on any exception; evals don't record which scheme ran | `combiner.py:439-443` | Medium (auditability; could mask a grouping bug as "grouped" results) |
| F6 | Pseudo-regime clusters fit transductively on rows they later partition (labels unused) | `combiner.py:355-397` call sites | Low-medium (definition leakage, not label leakage) |
| F7 | Final bundle builder clip/median statistics include holdout X (post-eval, final model only) | `pipeline.py:780-785`; `features.py:239-262` | Low (disclosed, intentional; holdout numbers unaffected) |
| F8 | Ledger append failure is swallowed (`except: pass`); a run could leave no record | `pipeline.py:~981` | Low (reproducibility; mitigated by protocol checks) |
| F9 | JTT identifier scores its own training rows (by JTT design) | `shift.py:51-72` | Low (faithful to method; guards present) |
| F10 | **Prevalence commitment stack:** nearly all members `class_weight=balanced`, then offsets tuned at train prevalence, then evaluated on a hidden period of unknown prevalence | `models.py` factories; `combiner.py:285+` | Medium-high under label shift (H2) |

**No direct label leakage into the holdout was found.** The methodological problem
is not textbook leakage; it is *validation–deployment mismatch*: every default
number the pipeline prints describes same-mixture interpolation, while the hidden
test is a different temporal period `[USER]`/README-consistent.

### 4.3 Does current validation represent the competition environment?

No — by default. The evaluator period is disjoint in time; rows are shuffled so
no positional split recovers time. The honest available proxies are
pseudo-regime-grouped evaluations (Phase-3 opt-ins + grouped meta-CV), subject to
W6/F6 caveats. `[MEASURED-S]` on synthetic spurious-reversal data: random-OOF
ranking vs true-transfer ranking Spearman ρ=+0.314, pseudo-grouped ρ=+0.714,
oracle-group ρ=+0.829; both optimistic by ≈+0.41/+0.43 absolute. Grouped
validation is a better *ranking* instrument, not a score estimator.

---

## 5. Distribution-shift analysis

**Shift taxonomy vs evidence:**

- **Temporal/concept shift (primary suspected):** hidden test = separate period
  (README + user). Training rows shuffled ⇒ period identity destroyed, cannot be
  recovered except via unsupervised regime proxies. `[HYPOTHESIS H1: Supported]`
  in `docs/DIAGNOSIS_AND_ROADMAP.md` ranking — overcomplex same-mixture-tuned
  pipeline degrades disproportionately.
- **Label (prevalence) shift:** plausible and unmeasured on real data. Pathway:
  balanced members + OOF-tuned offsets assume train prevalence. `[H2: Plausible]`
- **Feature/covariate shift:** unmeasured on real data. Synthetic diagnostics
  (`analyze_shift.py` machinery) work; real `reports_shift/` pending B1.
  Ratio-feature fragility is the concrete mechanism candidate `[H5: Speculative]`.
- **Subpopulation shift:** pseudo-regime prevalence imbalance measurable only via B1.

**Prior evidence base (all synthetic, seed 7 unless noted):**
- Shift benchmark (`benchmark_distribution_shift.py`): tuned ERM GBDT transfer
  0.467; balance 0.471; oracle-balance 0.473; JTT×8 0.494; regularised 0.478;
  seed-avg 0.476 — i.e. robust methods give small transfer gains at ~zero
  same-distribution cost *on that synthetic construction*. `[MEASURED-S]`
- Baseline protocols (`benchmark_baselines.py`, real-data version pending):
  random/grouped/transfer collapse pattern (e.g. logreg .936/.851/.531;
  lgbm_a .922/.843/.478) — linear transfers best, deep GBDT worst, on synthetic
  spurious-reversal. `[MEASURED-S]`
- EBM prototype: transfer 0.488–0.490 vs fast-LGBM 0.470 with ~77% agreement —
  additive saturating models are a plausible robustness diversifier. `[MEASURED-S]`
- Grouped-validation benchmark: §4.3. `[MEASURED-S]`
- Literature already verified in-repo (`docs/DISTRIBUTION_SHIFT.md`): DomainBed
  (ERM ≈ all DG methods under tuned protocols), TableShift (no method reliably
  beats tuned GBDTs on tabular OOD; ID accuracy + label shift explain ~99%),
  WILDS/JTT (worst-group collapse of ERM; JTT closes much of the gap at avg cost),
  Wild-Time/SWAD/TENT/C-Mixup assessed for applicability. Conclusion carried
  forward: **expect small robust-method gains, prioritise validation honesty and
  variance reduction over exotic DG.**

**Leaderboard anchor `[USER]`:** 0.4268 (MCC 0.0222), rank ~18–19/19, leader
0.4923. MCC≠0 rules out *total* fallback; partial serving failure `[H4]` and
stale-ZIP `[H6]` remain open until B1 `check_package.py` runs on the scored ZIP.

---

## 6. Existing implementation weaknesses (consolidated register)

| ID | Weakness | Status at `9e11426` |
|---|---|---|
| W1 | Silent majority fallback masks serving failures | Kept by user decision; externally diagnosable; revisit iff B1 implicates it |
| W2 | Pickle-backed sklearn kinds: version fragility on scoring server | Pins exist; server compliance `[UNKNOWN]` (Q7) |
| W3 | Same-mixture default validation (F1) | Opt-in mitigations exist (`--oof-grouped`, `--ga-regime-grouped`, shrinkage); **unproven on real data** |
| W4 | GA winner's curse on fixed eval split (F2) | Open; needs nested/confirmation-split design (Phase 2 proposal) |
| W5 | Same-OOF compounding temps→combiner→offsets (F3/F4) | Open; nested offset validation proposed (§7 #1) |
| W6 | Silent meta-CV fallback to stratified folds (F5) | Open (small fix, needs approval as code change) |
| W7 | Pseudo-regime quality unvalidated; transductive definition (F6) | Open pending B1; sensitivity re-clustering in protocol |
| W8 | Holdout-row X in final builder stats (F7) | Accepted/disclosed |
| W9 | Last-20% "holdout" is same-mixture — misleading if read as test estimate | Documented; protocol forbids decisive use |
| W10 | Ratio features drift-fragile (clip-mass under shift) | `[HYPOTHESIS]`; testable via B1 + feature-family ablation |
| W11 | Ledger append can fail silently (F8) | Open (small fix candidate) |
| W12 | Prevalence stack: balanced members + train-prevalence offsets (F10) | Mitigations available (shrinkage arms); unproven on real data |
| W13 | Ordinal label semantics (−1 stop-loss / 0 neither / +1 target) unused by any member or loss | Opportunity (§7 #4), not a defect per se |
| W14 | Subsample caps (`rf_max_rows=100k`) silently bound forests/MLP/kNN on larger data | Disclosed in config; workstation preset raises to 300k |
| W15 | TabPFN/TabICL distilled members unverified at real scale (teachers never run here) | Opt-in only; sandbox lacks data/deps to verify |
| W16 | Disagreement/oracle diagnostics computed but never used for selection | Opportunity (§7) |
| W17 | No per-member early stopping for deep GBDTs (fixed 500–650 trees) | Accepted hyperparameter risk; preset-dependent |

---

## 7. Research opportunities, ranked

Ranking criterion: expected value *for this competition* (one-row frozen
inference, ≤50 MB, numpy/sklearn serving, shuffled single-period training,
unknown future-period prevalence) ÷ implementation difficulty. Paper-exact
citations must be verified in a Phase-2 proposal before any implementation
(contract §4); methods below are named from the already-verified in-repo
literature base or as generic techniques, with applicability judged per method.

| # | Direction | Problem addressed | Expected value | Difficulty | Test / keep-criterion |
|---|---|---|---|---|---|
| 1 | **Nested/honest offset+weight selection**: tune offsets/weights on inner OOF, judge on grouped outer folds; select shrinkage factor by grouped CV | F3/F10, H2 — the most exposed tuning stage | **High** | Low (flags exist) | Pre-registered B2 Arms 1–2 criteria (`EXPERIMENT_PROTOCOL_B2.md` §3.5) |
| 2 | **Multi-objective mask GA**: fitness = grouped-mean − λ·(worst-group penalty) − parsimony; keep Pareto front (score vs sparsity vs worst-group) instead of scalarising blindly | F2 bias toward brittle dense masks; H1/H3 | High | Medium (`--ga-regime-grouped` is the scalarised seed) | Arm 3 contingent; confirmation split required (else it inherits F2) |
| 3 | **Stability selection for masks**: run GA on bootstrapped/subsampled train80; keep features by selection frequency | F2 variance; drift-fragile features (W10) | High | Low–medium | Frequency-thresholded mask vs Arm 0 mask on grouped yardstick |
| 4 | **Ordinal/barrier-aware members**: cumulative-link logistic, ordinal dlp head exploiting −1<0<+1 semantics (stop-loss/neither/target) | W13 unused structure; data efficiency | Medium-high | Medium (paper/formulation verification first) | Same-protocol A/B vs `logreg`/`dlp` on grouped yardstick |
| 5 | **Regime-definition quality**: correlation-regime clustering, richer robust scaling, cluster-count sensitivity as standard reporting | W7 — every grouped method inherits regime quality | Medium-high | Low–medium | B1 `analyze_shift` + sensitivity repeats in B2 |
| 6 | **DRO family tuning**: GroupDRO η, CVaR-style tail weighting for dlp/fm; judged by worst-group, not mean | Worst-group collapse (WILDS pattern) | Medium | Medium | Synthetic first, then real grouped A/B; majority-cost budget pre-set |
| 7 | **Variance-reduction expansion**: more seeds for `lgbm_ms` (SWAD-analogue for trees), snapshot probability averaging | Seed variance under shift | Medium | Low | Seed-replicate spread in B2 protocol |
| 8 | **SCARF at real scale** (`dlp_scarf` A/B) | Representation robustness; tiny synthetic gain (+0.012) unproven at scale | Medium-low | Low (exists) | Grouped A/B vs `dlp`, equal epochs |
| 9 | **Rank-Gauss builder variant** for linear/dl/fm bloc | Heavy-tail sensitivity of non-tree members | Medium-low | Low–medium (mirror in 2 places + parity tests) | Bloc-only A/B; trees unaffected by construction |
| 10 | **Drift-feature pruning**: drop/penalise high-PSI/high-correlation-drift features (needs B1 real diagnostics) | H5/W10 | Medium (conditional on B1) | Low | Feature-family ablation on grouped yardstick |
| 11 | **Domain-adversarial / IRM / REx for GBDTs** | DG in principle | **Low** (TableShift: no reliable tabular gain; needs environment labels we lack) | High | Deprioritised — revisit only with evidence |
| 12 | **Test-time adaptation (TENT-style)** | — | **Infeasible**: frozen one-row package, no batch/labels/stream | — | Excluded by evaluator contract (`replay.py:59-60`) |
| 13 | **C-Mixup-style interpolation for dlp/fm** | Smoothness under shift | Low–medium (regression-origin; hard-label adaptation dubious) | Medium | Synthetic gate first |

Explicitly **not** recommended now: direct TabPFN/TabICL shipping (rejected,
§3.4), target encoding / pseudo-labelling / adversarial validation (rejected in
prior rounds — leakage-adjacent under one-row contract), AutoML frameworks
(unshippable artifacts).

---

## 8. Proposed experimental roadmap (for Phase-2 authorisation)

- **Phase 2 — Proposal & paper verification (no implementation):** verify
  formulations/citations for opportunities #1–#6; design the nested-confirmation
  GA protocol (fixes F2 properly); present per-method problem/method/limits/test/
  keep-criterion for approval.
- **Phase 3 — B1 diagnostics (user, local):** `check_package.py` on scored ZIP,
  real `analyze_shift.py`, real `benchmark_baselines.py`; resolve H4/H6 and
  regime-quality questions (W7, Q1–Q3).
- **Phase 4 — Pre-registered B2 arms (user, local, frozen protocol):** Arm 0 →
  Arm 1 (`--oof-grouped`) → contingent Arms 2–3, judged per
  `EXPERIMENT_PROTOCOL_B2.md` §3.4–3.5. Adopt defaults only on criteria + approval.
- **Phase 5 — Targeted method experiments:** one-variable A/Bs for the approved
  Phase-2 items (expected first: stability masks, ordinal member), synthetic
  gate → real grouped yardstick, ledgered.
- **Phase 6 — Final submission:** champion configuration only; `check_package.py`
  on the exact ZIP; ≤50 MB verified; versioned name; registry + ledger complete.

Sequencing guardrail: Phases 3–4 evidence may reorder Phase-5 priorities
(e.g. if B1 shows serving failure, modelling work stops until W1/W2 resolved).

---

## 9. Required computational resources and missing data

**Missing / unavailable in this sandbox (explicit):**
- Real dataset: `data/data_snappy.parquet` is a 134-byte LFS pointer here
  (real 248,093,781 bytes). **No `[MEASURED-R]` result exists anywhere in this
  project yet.** User must `git lfs pull` locally.
- The exact scored submission ZIP (0.4268) for `check_package.py` — identity/date
  unconfirmed (Q1).
- TabPFN/TabICL teachers at real scale (deps/compute absent here).
- Scoring-server environment confirmation (Q7).

**Compute facts:** sandbox = 2-core class machine; synthetic quick E2E
(13 members, fast level) ≈468 s, holdout 0.7145, parity 1.000, latency
10.6 ms/row ⇒ ≈562 s per 52,908 rows `[MEASURED-S]` — inside the ~20 min server
budget; full-level real-data training time is `[UNKNOWN]` until Arm 0 runs on
the user's hardware (protocol requires logging per-stage timings).
Server preset targets 2 CPU/4 GB; workstation preset (i9/32 GB) raises caps —
**one preset must be frozen across all B2 arms.**

---

## 10. Critical questions to resolve before implementation

**Blocking:**
- Q1. Which exact ZIP (filename/date/hash) produced 0.4268? Was it built before
  the regime-grouped combiner (`624c49b`)? `[H6]`
- Q2. Does `check_package.py` on that ZIP show member exceptions or
  fallback-dominated predictions? `[H4/W1/W2]`
- Q3. Real-data regime structure: pseudo-regime prevalence spread, top-PSI
  features, cluster sizes (B1 `analyze_shift`)? `[W7]` — determines whether
  grouped judging has authority at all.

**Decision-required:**
- Q4. Preset (server vs workstation) and wall-clock budget for B2 arms?
- Q5. Is the ~20 min / 52,908-row server latency budget binding for the final
  package, or is it advisory?
- Q6. Confirm scoring server installs `submission/requirements.txt` pins
  (sklearn 1.9.1 etc.) — governs pickle-backed kinds. `[W2]`
- Q7. Any organiser-stated facts beyond period-shift (expected prevalence range,
  row count 52,908) that constrain prevalence-robust design?

**Non-blocking (Phase-2 design inputs):**
- Q8. May ordinal losses be explored (labels are semantically ordered barriers)?
- Q9. Tolerance for worst-group vs mean trade-offs (sets DRO/shrinkage budgets)?
- Q10. Is the positional last-20% holdout still the intended local sanity check,
  given it is same-mixture (W9)?

---

*End of Phase 1 report. No implementation performed. Awaiting user review and
Phase-2 authorisation.*
