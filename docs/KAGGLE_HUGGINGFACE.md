# Kaggle & Hugging Face: what they offer, and what fits this project

Evaluation date: 2026-12-25. Every technique below was checked against the
Benchmark-2 contract:

- 117 anonymized **numeric** features; no text, no categoricals, no timestamps.
- Rows are shuffled; each prediction uses only its current row + fitted
  training assets (no cross-row/rolling/groupby-at-inference features).
- Server package: 2 CPU / 4 GB, 52,908 one-row `update()` calls, final
  ZIP ≤ 50 MB (our cap), Python 3.12 with pinned requirements.

## Kaggle

### `kagglehub` (datasets / models / competitions download)

Kaggle's Python library downloads Kaggle datasets, models, competition
data and notebook outputs, including adapters that load a dataset file
straight into pandas (or a Hugging Face Dataset / Polars frame).
Modeling value for us: **none directly** — it is data plumbing, not a
model. No public Kaggle dataset aligns with our anonymized feature space
or label definition, and pretrained Kaggle Models do not accept our 117
inputs. **Not adopted** (would add auth/cache dependencies for no gain).

### Competition techniques (notebooks / writeups)

| Technique | Verdict for this project |
|---|---|
| Multi-model OOF stacking/blending, seed averaging, hill-climbing weights | **Already adopted independently**: combiner meta-CV (flat GA / grouped / stacking-LR / stacking-GBDT) + per-member temperature calibration |
| Ratio & interaction features | **Already adopted**: screened product/ratio pairs + GA mask selection |
| Target/frequency encoding of categorical (combination) columns, groupby aggregations | **Rejected for now**: we have no categorical columns; the numeric analogue (binned target means) must be encoded fold-wise inside OOF to avoid leakage, and groupby-at-inference would violate the row-wise contract |
| Pseudo-labeling rows/columns | **Rejected**: the hidden test set is unavailable during training (the organizers run our package on it), our training labels are complete, and pseudo-labeling the local holdout would leak the evaluation |
| Adversarial validation (train vs test drift classifier) | Diagnostic only; hidden test is unavailable, and the local split is shuffled from the same file — no score gain |
| AutoGluon-generated OOF diversity | **Rejected for the package**: AutoGluon predictors + runtime are heavy and are not in the server requirements; our member set already covers the same GBDT/linear/NN families in a ≤50 MB package |
| RAPIDS cuDF/cuML GPU feature engineering | **Rejected**: we train on a CPU workstation and serve on CPU; row-wise feature generation is already vectorized numpy |

### Adopted from Kaggle practice: neighbourhood signal

The one Kaggle idea that transfers cleanly is **neighbourhood/kNN
information** (winners' "pseudo-labels as columns" via kNN). It is
implemented as the default `centroid_knn` member: robust-scaled training
rows are subsampled into stratified prototypes *inside each training
fold* (no cross-fold leakage), and probabilities are smoothed kNN class
fractions. The combiner meta-CV decides whether it earns weight, and the
50 MB cap drops low value-per-MB members first.

## Hugging Face

### Hub / Datasets / Transformers

Hosting and download infrastructure for datasets and pretrained models
(mostly text/image/audio pipelines). For anonymized tabular numerics
there is no aligned pretrained model or external dataset to transfer
from. **Not adopted** as a runtime dependency.

### AutoTrain (tabular AutoML)

AutoTrain's tabular trainers are the familiar sklearn-family models
(XGBoost, RandomForest, Ridge, LogisticRegression, SVM, ExtraTrees,
GradientBoosting, AdaBoost, DecisionTree, kNN) with automatic parameter
tuning, trained on Hugging Face infrastructure. **Not adopted**: we
already ensemble those families ourselves, inside our own row-wise
feature builder and package format; uploading the training data to a
hosted trainer and re-importing a generic sklearn model would lose the
builder/combiner contract for no modelling gain.

### TabPFN (tabular foundation model)

Prior Labs' TabPFN models (hosted on the HF Hub) are in-context
transformer learners: they read a labelled context table and predict new
rows in a forward pass. Published limits scale by generation (v2:
≤10,000 samples / ≤500 features; v2.5: ≤50,000 samples / ≤2,000
features; v3: up to ~1M samples / ≤2,000 features), and newer weights
carry non-commercial license restrictions. **Adopted as an offline
teacher only — never shipped in the package**:

- Direct inference is in-context: every one-row `update()` would attend
  over the stored context table — incompatible with 52,908 sequential
  one-row calls on 2 CPUs within ~20 minutes, and weights + a
  deep-learning runtime do not fit the ≤50 MB ZIP / pinned requirements.
- Proper use is distillation (`src/tabpfn_teacher.py`, opt-in member
  `tabpfn`): on the training machine the teacher is fitted on a
  stratified context subsample inside each fold, generates soft
  probabilities for *non-context* training rows, and a deployable
  multi-output HistGB student is trained to reproduce them from the
  features alone. Only the student ships; OOF/holdout scoring uses the
  teacher, final-package parity is measured against the student.
  Requires the training-only `pip install tabpfn` (pulls torch); CPU
  inference can be slow, so CPU-only runs should use the fast level or a
  smaller context.

### Time-series foundation models

Models such as Chronos-style forecasters require an ordered history at
inference. Our contract is one shuffled, anonymized row at a time, so
they are inapplicable regardless of model quality.

## Bottom line

- **Adopted**: Kaggle-style neighbourhood member (`centroid_knn`, default);
  TabPFN as an offline teacher distilled into a shippable student
  (opt-in `tabpfn`); everything else transferable (GBDT diversity, OOF
  stacking, calibration, disagreement analysis) was already in the pipeline.
- **Rejected**: external datasets/pretrained models (no alignment with the
  anonymized features), AutoTrain/AutoGluon runtimes (package format),
  TabPFN *in* the package (latency/size/license), target encoding and
  pseudo-labeling (contract/leakage).

## References

- KaggleHub: https://github.com/Kaggle/kagglehub and https://pypi.org/project/kagglehub/
- Hugging Face AutoTrain tabular docs: https://huggingface.co/docs/autotrain/tabular
- TabPFN on the HF Hub: https://huggingface.co/Prior-Labs/tabpfn_2_5 and https://huggingface.co/Prior-Labs/tabpfn_3
- Kaggle winners' techniques (target encoding, pseudo-labeling, AutoGluon OOF):
  https://www.kaggle.com/competitions/playground-series-s6e8/writeups/233rd-place-solution ,
  https://www.kaggle.com/c/playground-series-s5e6/discussion/587393 ,
  https://www.kaggle.com/c/playground-series-s5e8/writeups/4th-place-solution
- RAPIDS cuDF feature engineering: https://developer.nvidia.com/blog/grandmaster-pro-tip-winning-first-place-in-kaggle-competition-with-feature-engineering-using-nvidia-cudf-pandas/

## Addendum (2026-12-26): the proven tabular recipe, adapted

The standard winning-tabular playbook — seed-averaged GBDTs, greedy
forward-selection blending, and post-hoc log-bias tuning on the
metric — mapped onto this project's constraints (details in
METHOD.md §5b and the member table):

- **Seed averaging** — new default member `lgbm_ms`: 3 full-size
  `lgbm_a`s (seeds differ via row/col subsampling) on all rows,
  probabilities averaged; ships as the averaged raw boosters the
  package already supported for `lgbm_bagged`.
- **Greedy ensemble selection** — new combiner candidate
  `greedy_voting` (Caruana et al.): forward selection with
  replacement on OOF rows against the official score; counts become
  sparse integer weights, evaluated under the same regime-grouped
  meta-CV as every other combiner.
- **Log-bias (offset) tuning** — `with_tuned_offsets`: after the
  final combiner fit of *any* kind (stacking included), additive
  log-prob class offsets are coordinate-searched on OOF against
  the official metric and shipped in the spec.

Still rejected, for the reasons above: pseudo-labeling and
adversarial validation (no test features exist at training time),
target-encoding lattices (no categorical columns; leakage-prone
variants unvalidated here), and shipping any foundation-model
runtime (TabPFN stays an offline teacher only).

Recipe sources (winning-solution write-ups): 20-seed averaging and
forward-selection final blending in
https://www.kaggle.com/competitions/30-days-of-ml/writeups/kaggle-swags-1st-place-solution
and
https://www.kaggle.com/competitions/playground-series-s6e2/writeups/1st-place-solution-diversity-selection-and-t
; log-bias correction as the largest single post-stack gain in
https://www.kaggle.com/competitions/playground-series-s6e4/writeups/12th-place-solution-stacked-ensemble-with-ordered
; Caruana-style greedy ensembling described in
https://gdmarmerola.github.io/my-first-kaggle-competition/ .

## Feature-engineering libraries & a second teacher (2026-12-26)

Follow-up sweep focused on feature engineering (FE) and model
creation offerings, judged against this project's hard constraints:
single flat all-numeric table, one-row-at-a-time server calls (every
feature must be row-wise computable), 50 MB package, regime shift.

- **TabICL — adopted (opt-in `tabicl` member).** Open tabular
  foundation model (column-then-row attention + in-context learning),
  clean sklearn API, permissive licence, strong TabArena results.
  Same shipping problem as TabPFN, same solution: offline teacher
  distilled into a deployable HistGB student (`src/tabicl_teacher.py`,
  pinned `tabicl==2.2.1` in the training envs only). Its different
  architecture/pretraining decorrelates its errors from TabPFN's --
  exactly the diversity the combiner exploits.
- **skrub `TableVectorizer` — evaluated, not adopted.** Built for
  heterogeneous/dirty tables (categoricals, dates, text, string
  encoders). On an all-numeric table it reduces to passthrough +
  imputation/scaling, which `RowFeatureBuilder` already does with
  clipping, missing indicators, signed-log and screened
  interactions tailored to the serving contract. Nothing to gain.
- **featuretools (Deep Feature Synthesis) — rejected.** Its power is
  relational aggregations over related rows (customer -> loans ->
  payments). Those features are not row-wise computable: at serving
  time the package receives one isolated row, so every aggregation
  feature is undefined. Single-table transforms overlap our
  screened interactions.
- **tsfresh — rejected.** Extracts per-*series* features (rolling
  windows, spectra) from ordered sequences. Our rows are shuffled
  single observations; there is no series to summarise.
- **autofeat — rejected/deferred.** Symbolic expansion (+, -, *,
  ratios, transforms) with L1 selection, aimed at linear models; on
  117 columns the candidate space explodes and its operators largely
  overlap our eta-squared-screened interactions. Classical
  row-wise FE (row aggregates/ranks) remains the cheaper lever if
  an A/B ever justifies it.
- **TPOT / auto-sklearn / AutoML generally — rejected** for the same
  reason as AutoGluon earlier: searched pipelines cannot be shipped
  inside the fixed package format/latency budget, and our ensemble
  + grouped meta-CV already covers the selection role.

Sources: TabICL docs/repo https://tabicl.readthedocs.io/en/latest/ ,
https://pypi.org/project/tabicl/ ; skrub embedding study
https://arxiv.org/html/2511.14276v1 ; featuretools/DFS and autofeat
characterisations in https://link.springer.com/chapter/10.1007/978-3-030-43823-4_10
and https://dev.to/salmank/enhancing-machine-learning-models-a-deep-dive-into-feature-engineering-2dh7 .
