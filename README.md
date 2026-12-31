# Benchmark 2 — Three-Class Classification

Train a model on the provided data and submit it as a model package through the course Leaderboard web app.
The organizers run your package on a hidden test set and rank submissions by **score** (a combination of AUC and Macro-F1). Only that server result is official.

## What is in this folder

| Path                           | Contents                                                              |
| ------------------------------ | --------------------------------------------------------------------- |
| `data/train_benchmark_2.csv`   | Training data. `label` is the target; every other column is an input. |
| `docs/LABELS.md`               | What each label value means, and how to avoid leakage.                |
| `docs/MODEL_PACKAGE.md`        | How to package and submit your model.                                 |
| `ea_sdk/`                      | Helper code: model interface, metrics, and the local replay tool.     |
| `examples/constant/`           | A minimal example package that always predicts `0`.                   |
| `schemas/manifest.schema.json` | JSON schema for `manifest.json`.                                      |
| `requirements.txt`             | Python packages needed by `ea_sdk`.                                   |

## Task

Each row has a label describing the outcome of a hypothetical long entry at that row.

| Label | Meaning                                                |
| ----: | ------------------------------------------------------ |
|    -1 | The stop level is reached first.                       |
|     0 | Neither level is reached within the evaluation window. |
|     1 | The target level is reached first.                     |

This is a classification task. For every prediction request, return exactly one class: `-1`, `0`, or `1`.
You may use any ML, DL, or RL approach, but the final output must be one of these three classes.

## Training data

- `label` is the target column. The other 117 columns are anonymized numerical features, with identical names and order in training and hidden test.
- Observations originate from 5-minute bars, but rows and feature columns have been shuffled. There is no `time`, `row_id`, or raw OHLCV input. Do not interpret neighboring rows as chronological history or try to reconstruct it.
- Some feature values are missing. Handle them the same way in training and inference.
- Rows without a valid label have already been removed. `0` is a valid class, not a missing value.
- Never use `label` as a model input.

## Quick start

```bash
pip install -r requirements.txt
```

```python
import pandas as pd

df = pd.read_csv("data/train_benchmark_2.csv")  # ~700 MB text; ~30-60 s to parse
assert df["label"].isin([-1, 0, 1]).all()

# Use the supplied shuffled order for the same split as ea_sdk/replay.py.
n = len(df)
val_frac = 0.2
val_start = int(n * (1 - val_frac))
train_part = df.iloc[:val_start]
val_part = df.iloc[val_start:]

X_train, y_train = train_part.drop(columns=["label"]), train_part["label"].astype(int)
X_val, y_val = val_part.drop(columns=["label"]), val_part["label"].astype(int)
```

Fit and save your model and all learned preprocessing on `X_train`/`y_train` only when testing this split. For example, an imputer can be fitted on `X_train` and used to transform both sections. Save the fitted objects and feature order in `artifacts/`.

Test a packaged model locally before you submit (this is only your own check):

```bash
python ea_sdk/replay.py --package examples/constant --data data/train_benchmark_2.csv
```

The tool takes the last 20% of the supplied shuffled training file as the validation section (63,228 rows). It uses lookback = 1, no warm-up and no purge by default. Each call receives only one feature row; all validation rows are scored. It prints the combined score, AUC, Macro-F1, balanced accuracy, MCC and confusion matrix. It runs your code directly; it is not a sandbox, it does not use the hidden test set, and these numbers are not official Leaderboard scores. For a meaningful local score, the package must not have been fitted on the validation rows.

## Validation

- For the SDK-compatible local split, use the first 80% of the supplied shuffled file for training and the last 20% for validation. A chronological split or temporal purge cannot be constructed from the anonymized file.
- Fit all learned preprocessing (imputers, scalers, feature selection, dimensionality reduction) on the training section only.
- Treat each row as a standalone prediction. Do not use rolling or shifted features across shuffled rows, row positions as features, or information from other evaluation rows.
- Real-time observations and overlapping label horizons may be statistically dependent even after shuffling. Local validation is therefore not a time-independent holdout and can overestimate generalization. The official hidden test is a separate time period, split before shuffling.

## Good practice

- Do not build features from `label`, including shifted, rolling, or aggregated versions of past labels.
- Do not compute rolling features, centered windows, shifts, or any statistic over the evaluation dataset. Each prediction uses only its current feature row and fitted training assets.
- Fit scalers, imputers, encoders, and feature selection on the training section only.
- Do not tune hyperparameters on the validation section repeatedly without a separate final check; overfitting to validation inflates your score.
- Handle class imbalance deliberately, for example with class weights, resampling on training data only, or threshold tuning.
- Report per-class precision, recall, and F1, not just one number.
- Compare your model against simple baselines, such as always predicting one class.
- Keep the same preprocessing at inference that you used in training, and save it in `artifacts/`.
- Make results reproducible: fix random seeds and pin package versions.
- Test your package locally with `ea_sdk/replay.py` before submitting. Treat those numbers as a local check only.

## Evaluation

The organizers run your package on a hidden test set, on the Leaderboard server. Only that result is official.

The official run is self-contained on the shuffled hidden test file. All 52,908 test rows are scored, including the first row. The window contains exactly one row. No training rows are prepended, and there is no warm-up.

| Metric                                 | Role                                            |
| -------------------------------------- | ----------------------------------------------- |
| `score` (combines AUC and Macro-F1)    | **Primary ranking key**                         |
| Multiclass AUC (one-vs-rest, macro)    | Component of `score`; 0.5 = chance              |
| Macro-F1 over `[-1, 0, 1]`             | Component of `score` (undefined F1 counts as 0) |
| Matthews correlation coefficient (MCC) | Used to break ties after `score`                |
| Balanced accuracy                      | Reported                                        |
| Confusion matrix, ordered `[-1, 0, 1]` | Reported                                        |

The **score** is a single number: `score = 0.5 * AUC + 0.5 * Macro-F1`.
Both components always matter, so a high AUC cannot fully compensate for a model
that collapses on one class. MCC is only consulted when two submissions have the
same `score`. If `score` and MCC are both equal, those submissions share a rank
(competition ranking: 1, 2, 2, 4).

AUC is computed from your hard `-1 / 0 / 1` predictions: each class is scored
one-vs-rest against the true labels and the three AUCs are averaged. A class that
never appears in the truth contributes 0.5. A constant predictor has AUC = 0.5
and a low Macro-F1; a perfect classifier has score = 1.0.

The classes are imbalanced, so accuracy alone is misleading.
Always predicting one class gives a low score.

## Submission

The official submission path is the course Leaderboard web app. The TAs will give you the URL and a personal token. Upload a model-package ZIP there (files at the ZIP root; see [Model package specification](docs/MODEL_PACKAGE.md)). Do not submit a prediction file. The organizers generate predictions by running your package on the hidden test set.

Local `ea_sdk/replay.py` is only for your own check: it scores a split of the public training file, is not a sandbox, and its numbers never go on the Leaderboard.

- [Label definitions](docs/LABELS.md)
- [Model package specification](docs/MODEL_PACKAGE.md)

---

## Our pipeline (team addition)

Metaheuristic feature engineering + a boosting/bagging/linear ensemble
(LightGBM A/B/bagged/GOSS/DART, XGBoost, HistGradientBoosting,
RandomForest, ExtraTrees, AdaBoost, a numpy-trained deep MLP,
logistic regression, LDA, and
opt-in GaussianNB/MLP — defaults curated, extras via `--members`),
built for the
Benchmark-2 contract above: **row-wise features only** (rows are
shuffled, `lookback=1`), winsorization/median imputation fitted on
training data, a GA over feature masks, a GA over ensemble weights +
per-class offsets scored on out-of-fold predictions, and a
model-disagreement report. Full method, validation protocol and
inference-budget notes: [`docs/METHOD.md`](docs/METHOD.md).

```bash
git lfs pull
conda env create -f environment.yml && conda activate meta-iv

# If the meta-iv env already existed before XGBoost/CatBoost were added,
# update it (plain `conda env create` will not install the new pins):
conda env update -n meta-iv -f environment.yml
conda activate meta-iv
python -c "import xgboost, catboost, lightgbm; print(xgboost.__version__, catboost.__version__, lightgbm.__version__)"
# Note: the root requirements.txt is ea_sdk-only and does NOT install
# lightgbm/xgboost/catboost. For training use environment.yml /
# requirements-training.txt as above.

# Step by step (each step checkpoints into work/ and is reused on reruns;
# step 3, the GA feature selection, only needs to run once):
python scripts/eda.py                                             # step 1: EDA -> reports/
python scripts/step2_build_features.py                            # step 2: candidates cache
python scripts/step3_feature_selection.py                         # step 3: GA selection -> work/feature_selection.json
python scripts/step4_oof_disagreement.py                          # step 4: OOF + disagreement
python scripts/step5_ensemble_weights.py                          # step 5: combiner (auto-selected) + temperatures
python scripts/step6_final_package.py                             # step 6: holdout check + package

# …or all at once:  python -m src.pipeline all
# …or the monolithic runner:  python -m src.train [--quick]
# (both read data/train_benchmark_2.csv by default; pass --data to override)
python tests/test_smoke.py                                        # unit + e2e tests
```

**Data file / shift work:** the CLI defaults now read
`data/train_benchmark_2.csv` (CSV-first; a real parquet is still
accepted, an LFS pointer is rejected). Verify with
`python scripts/verify_data.py`. The end-to-end investigation
runbook for the scored submission + distribution-shift validation is
`docs/RUNBOOK_SHIFT.md` (check_submission -> simple_vs_complex ->
offset_shrinkage_lab -> run_b2_arms).

**Per-step logs:** every step above (and the monolith runner) tees *all*
console output to a timestamped file `reports/logs/step_<stage>_<timestamp>.log`
(stages: `eda`, `features`, `select`, `oof`, `weights`, `final`,
`train_monolith`). Each log starts with a header (time, argv, Python/platform,
git commit) and ends with a footer (`status=OK|FAILED...`, duration), so a run
can be validated afterwards by reading/grepping its logs, e.g.
`Select-String -Path reports\logs\*.log -Pattern "HOLDOUT|Parity|ERROR|Traceback"`
(PowerShell) or `grep -E "HOLDOUT|Parity|ERROR|Traceback" reports/logs/*.log`.

The trainable package lives in `submission/` (`manifest.json`,
`model.py`, `requirements.txt`, `artifacts/bundle.joblib` written by
training). Each run also writes a uniquely named ZIP to
`submissions/` (e.g. `metaiv_b2_20261225-143022_seed42_full_10members_stacking_lr_a1b2c3.zip`,
registered in `submissions/INDEX.md`) — upload that file. The final
ZIP is capped at **50 MB** by default (`--max-submission-mb` to change):
packaging compacts/compresses first and only drops lowest-value members
as a last resort. On a workstation (many cores / lots of RAM), add
`--preset workstation` to use all cores and larger training caps.
