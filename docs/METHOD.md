# Method — metaheuristic feature engineering + ensemble for Benchmark 2

## 0. Contract first: Benchmark 1 (PDF) vs Benchmark 2 (this repo)

The uploaded student guide (`EA_Phase1_Student_Guide.pdf`) describes
**Benchmark 1**: time-ordered rows, a multi-row causal window (warm-up
rows unscored), `benchmark_id: "benchmark_1"`.

This repository implements **Benchmark 2**, and its README + JSON schema
are the operative contract for our submission:

| Aspect | Benchmark 2 (this repo) |
|---|---|
| Rows | Shuffled; every row is a standalone prediction |
| Window | Exactly 1 row (`lookback=1`), no warm-up, all test rows scored |
| Inputs | 117 anonymized numeric features, no `time`/`row_id`/OHLCV |
| Hidden test | 52,908 rows from a *separate time period*, shuffled after splitting |
| Manifest | `benchmark_id` must be `"benchmark_2"` (`schemas/manifest.schema.json`) |
| Score | `0.5 * OvR-AUC(hard labels) + 0.5 * Macro-F1`, MCC tie-break |

Consequences that shape the whole design:

1. **No rolling/shifted/lag features across rows.** They would be
   leakage in training and impossible at inference (the harness hands
   us one shuffled row). All feature engineering is *row-wise*: each
   feature is a function of a single row plus statistics fitted on
   training data only.
2. **"Time series" is handled through validation honesty, not features.**
   Overlapping label horizons make shuffled rows statistically dependent,
   so local validation is optimistic. We therefore (a) do all selection
   inside the first 80% of the file, (b) touch the last-20% holdout
   exactly once, (c) prefer simple/regularized choices under shift, and
   (d) refit on 100% only with structure frozen.
3. The packaged `Model.update` reads the **last row** of whatever window
   it is handed, so it is also well-defined if ever called with a
   multi-row window.

> Before submitting, confirm with the TAs that this repo's Benchmark 2
> schema is the one the leaderboard expects (the PDF example shows
> `benchmark_1`). The manifest in `submission/` follows the repo schema.

## 1. Data

- `data/train_benchmark_2.csv` (CSV, the default now; ~700 MB text): ~316k rows × (117
  features + `label` ∈ {-1, 0, 1}); the README's 63,228-row validation
  slice is 20% of 316,140 rows. On a fresh clone run `git lfs pull`.
- Class 0 is a real class ("neither barrier hit"), not missing data.
- Some values are missing; a few may be ±inf (treated as missing).
- Imbalance is handled with class weights / balanced subsampling and
  explicit per-class offsets (below), never by resampling the holdout.

EDA: `python scripts/eda.py` (reads data/train_benchmark_2.csv by default)
(writes `reports/eda.json/.md`).

## 2. Outliers & missing values (Cookbook ch. 01 + ch. 05)

Always-on (fitted on the training section only, saved in the bundle):

- ±inf → NaN; **median imputation** with fitted medians.
- **Winsorization**: clip every column to its fitted [0.1%, 99.9%]
  quantiles. Gross outliers therefore cannot dominate linear members
  or distort fold statistics, at inference or in training.
- **Missingness indicators** for every column that had any missing
  value in training (missingness itself is often informative).

Optional training-row removal (off by default, flags
`--drop-extreme-rows`, `--isolation-filter` in `src/outliers.py`):
drop training rows with any |robust z| > 10 (median/IQR) or flagged by
an IsolationForest. Default is *clip, don't drop*: in barrier-hit data
the extreme rows are disproportionately the ±1 outcomes, so deleting
them can delete the signal we are asked to predict. If you enable a
filter, compare the untouched-holdout score with and without it — the
pipeline reports dropped rows by class so the effect is visible.

## 3. Row-wise feature engineering (Cookbook ch. 03/07/08, adapted)

Candidate columns produced by `src/features.py` from the 117 inputs
(≈350 candidates before selection):

| Block | Cookbook recipe | Idea |
|---|---|---|
| base | ch. 05 capping/winsorize + ch. 01 median impute | clipped, imputed values |
| `miss::` | ch. 01 Recipe 6 (mark imputed) | missingness pattern |
| `abs::` | ch. 08 combine-with-functions | magnitude regardless of sign (volatility-like) |
| `slog::` | ch. 03 log/power transforms | signed log1p for columns with \|skew\| > 1 only |
| `sq::` (off by default) | ch. 08 polynomial | squares of clipped values |
| `agg::` (9) | ch. 08 combine features | row mean/std/min/max/median/q25/q75, fraction positive, mean \|x\| across the row's (already normalized) features — a per-row "overall state" summary |
| `prod::` / `ratio::` | ch. 08 Recipe 1/3 | products and guarded ratios xᵢ/xⱼ for the top-24 pairs screened by class separation (η² of the product across classes, computed on ≤60k training rows) |

Datetime (ch. 06), discretization (ch. 04), target encoding (ch. 02),
tsfresh/featuretools-over-time (ch. 09/10) are *not* applicable: no
timestamps, no categoricals, and a one-row window. Scaling (ch. 07) is
inside the linear members (RobustScaler).

Every transform is a pure per-row function of fitted training
statistics, so transforming a batch row-by-row gives identical results
(unit-tested).

## 4. Metaheuristic search (Evolutionary Algorithms core of the project)

Two GAs (`src/ga.py`, seeded, numpy-only), both maximizing the official
hard-label score `0.5·AUC + 0.5·Macro-F1` (fast confusion-matrix
equivalent, verified to match `ea_sdk.metrics.evaluate` to 1e-9):

1. **Feature-selection GA (v2)** — binary mask over candidate columns.
   Fitness: fast LightGBM (180 trees) trained on a ≤50k-row subsample
   of an internal split of the training 80%, scored on its internal
   validation part, minus a parsimony penalty
   (`ga_parsimony`, default 2e-5/feature). The all-features mask is
   seeded in generation 0, so the GA never ends worse than "keep
   everything" on its own fitness. To avoid premature convergence on
   a few hundred binary genes (a flat best curve with ~85% of features
   kept was observed with the v1 settings), v2 seeds masks at several
   densities, uses tournament size 2 and 1% mutation, caches fitness
   by mask, logs the unique-mask count per generation, and injects
   restart immigrants (incumbent perturbations + fresh sparse/dense
   masks) after 4 non-improving generations. A memetic polish (greedy
   single-flip hill climbing under the same cached fitness, budget
   `ga_polish_evals` unique-mask fits, default 150) then refines the
   incumbent — adopted after equal-budget benchmarking of
   metaheuristic-FS variants (docs/FEATURE_SELECTION_METAHEURISTICS.md). The workstation preset
   raises the budget to pop=20/gens=20; `--ga-feature-pop`,
   `--ga-feature-gens`, `--ga-parsimony` and `--ga-polish-evals` override it. The GA
   fingerprint includes the algorithm version, so old v1 checkpoints
   are recomputed automatically on the next step-3 run.
2. **Ensemble-weight + class-offset GA** — genes decode to simplex
   ensemble weights and log-offsets for classes {0, 1} (class −1 fixed
   at 0; only relative offsets matter). Fitness: score of the combined
   **out-of-fold** probabilities, followed by deterministic pattern
   search. Offsets matter because both AUC and Macro-F1 are computed
   from the *hard* labels: shifting the decision threshold per class
   trades per-class recall directly in the ranked metric.

Anti-overfitting discipline (per the guide's advice): GA fitness is
averaged over internal folds/splits rather than a single split, the
last-20% holdout is never seen by either GA, and the final refit
freezes mask/weights/offsets. Seeds are fixed and recorded in
`reports/train_summary.json`.

## 5. Ensemble members (`src/models.py`)

Boosting and bagging are combined deliberately — boosting (GBDTs) for
bias reduction, bagging (bootstrap aggregating / randomized trees) for
variance reduction; bagging a booster as well. Defaults are curated for
the training-time and per-row-latency budgets; opt-in members are added
with `--members` (e.g. `--members lgbm_a,xgboost,adaboost,mlp`):

| Member | Technique | Default? | Configuration |
|---|---|---|---|
| `lgbm_a` | boosting | ✔ | LightGBM multiclass, 650 trees, lr .05, 63 leaves, balanced, colsample .8 |
| `lgbm_b` | boosting | ✔ | LightGBM **multiclassova**, 500 trees, lr .06, 31 leaves, natural priors, colsample .65, α=.1 |
| `lgbm_bagged` | **bagged boosting** | ✔ | 5 LightGBMs (220 trees) on 70% bootstrap samples, averaged |
| `lgbm_ms` | **multi-seed boosting** | ✔ | 3 full-size `lgbm_a` seeds (all rows) with probabilities averaged — seed averaging, the standard variance-reduction step in winning tabular solutions |
| `xgboost` | boosting | ✔ | XGBoost hist, 500 trees, depth 7, lr .05, λ=2 α=.05, balanced sample weights (labels internally encoded 0..K-1) |
| `histgb` | boosting | ✔ | sklearn HistGradientBoosting, 350 iters, lr .06, 31 leaves, L2=1, balanced — no extra dependency |
| `dlp` | deep learning | ✔ | Deep MLP (256→128) trained in pure numpy (`src/dl.py`): dropout, AdamW, cosine LR, label smoothing, internal early stopping. Exported to the package as numpy weights — server needs no DL framework (torch-sized installs avoided) |
| `fm` | factorization machine | ✔ | Pairwise interactions via low-rank embeddings (Rendle/DeepFM), pure-numpy Adam training (`src/fm.py`); ships as small float arrays with a closed-form numpy forward — smooth interaction bias decorrelated from the GBDT bloc |
| `ebm` | additive (GA²M) | opt-in | Cyclic binned boosting (`src/ebm.py`): per-feature shape tables + screened pairwise surfaces, bagged Newton updates with early stopping; ships as lookup tables, row-wise numpy forward. Decorrelated additive bias; opt-in via `--members ...,ebm` (slower cyclic training) |
| `dlp_scarf` | deep learning | opt-in | `dlp` architecture with SCARF contrastive pretraining (InfoNCE on feature-corrupted views, then fine-tune; `src/dl.py`); same `numpy_mlp` package kind. Opt-in via `--members ...,dlp_scarf` |
| `lgbm_goss` | boosting (GOSS) | opt-in | LightGBM GOSS one-side sampling, 650 trees |
| `lgbm_dart` | boosting (DART) | opt-in | LightGBM DART dropout boosting, 350 trees (slower to train) |
| `random_forest` | bagging | ✔ | RF 120 trees, depth ≤15, min_leaf 10, balanced subsample, ≤100k rows |
| `extratrees` | bagging | ✔ | ExtraTrees 140 trees, depth ≤15, random split thresholds, ≤100k rows |
| `adaboost` | boosting (classic) | opt-in | AdaBoost SAMME, depth-3 trees ×150 on a row subsample. Off by default: its reweighting chases label noise, which barrier-hit labels have plenty of — A/B it via `--members` |
| `logreg` | linear | ✔ | Multinomial logistic regression (C=.1, balanced) on RobustScaler pipeline |
| `lda` | linear | ✔ | LDA with shrinkage on RobustScaler pipeline |
| `gnb` | generative | opt-in | Gaussian naive Bayes (near-zero cost) |
| `mlp` | neural net | opt-in | MLP (128,) on RobustScaler pipeline, row subsample |
| `centroid_knn` | neighbourhood | ✔ | Robust-scaled prototype kNN (≤4000 prototypes, k=25, Laplace-smoothed class fractions) — Kaggle-style neighbourhood signal fitted inside each fold; prototypes stored in the package |
| `tabpfn` | distilled foundation | opt-in | TabPFN teacher (in-context, training-machine only) distilled into a deployable multi-output HistGB student trained on teacher probs for non-context rows; only the student ships (`src/tabpfn_teacher.py`) — the teacher/torch runtime never enter the package (install: `tabpfn==10.5.0` pinned in `environment.yml`/`requirements-training.txt`, training-only) |
| `tabicl` | distilled foundation (2nd teacher) | opt-in | TabICL teacher (in-context, training-machine only) distilled into the same deployable HistGB student; diverse second foundation-model signal next to TabPFN (`src/tabicl_teacher.py`) |

CatBoost was considered and omitted: it mainly shines on categorical
features (we have none) and adds a heavy install for the 30-minute
server budget; XGBoost/HistGB/LightGBM already give three independent
GBDT implementations.

Probabilities are aligned to LABEL_ORDER [-1, 0, 1] per member, then
**temperature-calibrated**: a per-member temperature T (minimizing OOF
negative log-likelihood, `src/calibration.py`) rescales each member's
confidence before averaging, so differently-scaled families (GBDT vs
LDA vs DL) combine fairly. Temperatures are stored in the bundle and
applied in `update()`. Near-zero-weight members are pruned from the
package (renormalized) so they cost neither latency nor size.

### 5b. Ensemble taxonomy

"Our member set already mixes three of the four classical ensemble
families; the combiner question is how to merge their outputs:

| Family | Examples here | Parallel/sequential |
|---|---|---|
| Homogeneous parallel (bagging) | RandomForest, ExtraTrees, bagged LightGBM | parallel, same learner on bootstrap samples |
| Sequential (boosting) | LightGBM/XGBoost/HistGB/AdaBoost/CatBoost members | sequential error correction |
| Heterogeneous parallel (soft voting) | averaging GBDT + forest + linear + DL probs | parallel, different learners |
| Grouped/hierarchical voting | average within family, then weight families | two-level parallel |
| Stacking | meta-learner (LR or small GBDT) on OOF probs | parallel bases + learned merger |

Which is best *for this problem* is decided empirically per run:
`evaluate_combiners` refits every candidate (flat GA voting, grouped
voting, greedy ensemble selection, stacking-LR, stacking-GBDT) on 4/5
of the OOF rows and scores
it on the held-out fifth (5-fold meta-CV), and `--combiner auto`
(default) picks the winner; the winner is then refit on all OOF rows.
Because the training rows are shuffled while the hidden test is a
separate period, plain shuffled meta-CV overstates whichever combiner
best fits the *training* regime; so the folds are **regime-grouped**
(`regime_groups`: KMeans clusters over robust-scaled selected
features, `StratifiedGroupKFold`), scoring combination rules on
unseen regions of the feature space, and `choose_combiner` prefers
the robust grouped/GA voting when a stacker leads by less than 0.002.
Whatever wins, its final fit then gets **class offsets tuned directly
on the official metric** over the OOF rows (coordinate search over
additive log-prob shifts, `with_tuned_offsets`) — the log-bias
correction step top Kaggle solutions apply after stacking; at 2
effective parameters on ~250k rows its optimism is negligible, and
the package applies offsets for every combiner kind.
Stacking usually has the edge when members are diverse and OOF data
is plentiful (ours is ~250k rows for a 30-feature meta-problem), but
it can also learn combination rules that shift with the test period;
the same concern applies to member *training*,addressed optionally by
`--shift-weighting {none,balance,jtt}` (src/shift.py): pseudo-regime
inverse-frequency weights or Just-Train-Twice error-set upweighting,
applied as sample weights in step-4 OOF and step-6 final fits
(docs/DISTRIBUTION_SHIFT.md). Default `none` (plain ERM) — the
DomainBed/TableShift evidence is that tuned ERM GBDTs are the tabular
frontier under shift, so this is a validated opt-in A/B, judged by
regime-grouped meta-CV, not a new default. Mode `dro` additionally
runs true exponentiated-gradient GroupDRO inside the gradient-trained
members (`dlp`/`fm`, `--shift-dro-eta`) over the pseudo-regime groups,
while other members receive the balance weights;
grouped voting is the robust middle ground (a correlated GBDT bloc
cannot outvote the DL/linear families by sheer headcount). Having
"multiple ensembles" helps exactly when member errors are
decorrelated — the disagreement report (§6: pairwise disagreement,
error correlation, oracle headroom) measures that before we combine.

## 6. Model disagreement (`src/disagreement.py`)

Computed on the 3-fold OOF probabilities of the training 80% and saved
to `reports/disagreement.json/.md`:

- per-member OOF score/AUC/Macro-F1/MCC/accuracy;
- pairwise disagreement rate, Cohen's κ, error correlation;
- oracle score (correct if *any* member is correct) — headroom from
  perfect member selection;
- ensemble vs best-single gain, and scores restricted to unanimous vs
  contested rows.

Use it as a sanity gate: if the GA-weighted ensemble does not beat the
best single member OOF, or disagreement ≈ 0, the ensemble is not buying
anything — simplify (e.g. `--members lgbm_a,lgbm_b`) rather than ship
complexity. High oracle-minus-ensemble gaps suggest member diversity
is real but weight tuning is the bottleneck to improve.

## 7. Validation protocol

```
file (shuffled order as given)
├── first 80% ── builder fit → GA features (internal split) → OOF×3 →
│     disagreement → GA weights/offsets → members fit
│        └── last 20% : evaluated ONCE (official SDK metrics)
└── final package    : builder values + members refit on 100%
                       (mask/weights/offsets/structure frozen)
                       [--final-fit train80 keeps the verified members]
```

Local numbers are **not** leaderboard numbers: shuffled rows with
overlapping horizons leak regime information across the split, and the
hidden test is a different time period. Treat the holdout as a
relative comparison and a smoke check, and prefer robust choices
(clipping, bounded offsets, moderate trees) over holdout squeezing.

## 8. Package & inference budget

`submission/` contains `manifest.json` (benchmark_2), `model.py`,
`requirements.txt` (server-preinstalled pins from the guide +
`lightgbm==4.6.0` + `xgboost==3.0.5`), and
`artifacts/bundle.joblib` (written by training). XGBoost adds one
wheel download at install time (well within the 30-minute budget);
if that ever became a concern, drop `xgboost` via `--members` and
retrain (step 6) without it.

Server limits (guide): 2 CPU cores, 4 GB RAM, ZIP ≤ 200 MB, all 52,908
test rows within 20 minutes, one row per `update()` call. Our own
submission requirement is stricter: **the final ZIP must be ≤ 50 MB**
(`--max-submission-mb`, default 50). Packaging enforces this
automatically: forest payloads are stored compactly (int32 indices,
zeroed internal-node values — exact for traversal), the bundle falls
back to LZMA compression if needed, and only then are lowest
value-per-MB members dropped (stacking combiners are refit on OOF;
see `write_bundle_within_size` in `src/train.py`). The ZIP writer
re-checks the cap and refuses to register an oversize file. Actions
taken are recorded in the training summary (`size_enforcement`).

Fast paths in the packaged model (all verified bit-exact vs sklearn):

- LightGBM: raw `Booster.predict` (≈0.3–0.6 ms/row) instead of the
  sklearn wrapper (also avoids per-row feature-name warnings).
- RandomForest: manual tree traversal over stored arrays
  (≈0.8 ms/row) instead of `predict_proba` (≈24 ms/row at n_jobs=2 —
  joblib dispatch per call would alone risk the 20-minute budget).
- LR/LDA pipelines kept as sklearn objects (≈0.4 ms each).

Measured end-to-end on synthetic data (quick config): 2.3 ms/row
including the harness-style per-row DataFrame slicing ⇒ ≈2 minutes for
52,908 rows. `update()` never raises: any failure returns the stored
majority-class fallback (an exception, even in warm-up, rejects a
submission). Check `bundle_size_mb` / `submission_zip_size_mb` in the
training summary; packaging already guarantees the 50 MB cap above
(dropping members only as a last resort, with each drop logged).

Pickle-version hygiene: train with `requirements-training.txt`
(Python 3.12, same sklearn/lightgbm versions as the package pins) so
artifacts load on the server without version warnings.

## 9. How to run (step by step, with checkpoints)

Some steps are long (feature-selection GA, OOF fits). The pipeline is
therefore split into stages, each storing its result under `work/`;
later stages load those checkpoints instead of recomputing, and a
stage re-runs only if its inputs changed (fingerprinted). Conda env:

```bash
git lfs pull                                    # fetch the 248 MB parquet
conda env create -f environment.yml
conda activate meta-iv
# If meta-iv already existed before xgboost/catboost were pinned, update it:
#   conda env update -n meta-iv -f environment.yml
#   python -c "import xgboost, catboost; print(xgboost.__version__, catboost.__version__)"
# (Root requirements.txt is ea_sdk-only; training pins live in
#  requirements-training.txt / environment.yml.)

python scripts/eda.py                           # step 1: EDA -> reports/
python scripts/step2_build_features.py          # step 2: builder + candidate cache -> work/
python scripts/step3_feature_selection.py       # step 3: GA selection -> work/feature_selection.json (run once!)
python scripts/step4_oof_disagreement.py        # step 4: OOF probs -> work/oof_probs.npz
python scripts/step5_ensemble_weights.py        # step 5: GA weights/offsets (fast, on cached OOF)
python scripts/step6_final_package.py           # step 6: holdout check (once) + final fits + package

# …or everything in one go, reusing checkpoints where valid:
python -m src.pipeline all          # reads data/train_benchmark_2.csv
# …or the original monolithic runner (no checkpoints):
python -m src.train                 # reads data/train_benchmark_2.csv

# local replay check (needs CSV; see scripts/parquet_to_csv.py):
python ea_sdk/replay.py --package submission --data data/train_benchmark_2.csv

cd submission && zip -r ../my_submission.zip manifest.json model.py artifacts requirements.txt
```

Notes:

- `--force` recomputes a single stage; changing `--members`, `--quick`,
  `--seed` or GA sizes changes fingerprints and recomputes what depends
  on them. Deleting a file under `work/` also forces its stage.
- The holdout evaluation in step 6 is cached in
  `work/holdout_eval.json`, so re-running step 6 (e.g. after tweaking
  only packaging) does not re-evaluate the holdout.
- Cost on a 2-core/4 GB box is dominated by step 3 (GA), step 4 (OOF)
  and step 6 (final fits) — budget roughly 1–2 hours total, but each
  step can be run/inspected separately; use `--n-jobs 4`+ on a bigger
  machine, `--quick` for smoke runs, and `--members` to trim the
  ensemble. Every run writes reports under `reports/` and checkpoints
  under `work/` so the exact configuration is auditable.

## 10. File map

| Path | What |
|---|---|
| `src/features.py` | Row-wise builder + numpy transform (mirrored in package) |
| `src/outliers.py` | Optional extreme-row / IsolationForest training filters |
| `src/scoring_fast.py` | Confusion-matrix fast score == SDK score |
| `src/ga.py` | Feature-mask GA + weights/offsets GA + pattern search |
| `src/models.py` | Member factories + probability alignment |
| `src/disagreement.py` | OOF disagreement report |
| `src/config.py` | `TrainConfig` dataclass (all knobs) |
| `src/train.py` | Monolithic end-to-end CLI pipeline + package writer |
| `src/pipeline.py` | Step-by-step resumable pipeline (stages + `work/` checkpoints) |
| `environment.yml` | Conda env (Python 3.12 + pinned pip requirements) |
| `submission/` | Model package (manifest/model/requirements/artifacts) |
| `scripts/` | Step 1 EDA, steps 2–6 stepwise CLIs, parquet→CSV for replay |
| `tests/test_smoke.py` | Unit + synthetic end-to-end tests (incl. stepwise pipeline + replay inference) |
