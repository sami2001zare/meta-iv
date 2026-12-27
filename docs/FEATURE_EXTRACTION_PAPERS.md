# Feature-extraction / classification papers: findings for this project

Literature sweep targeted at our constraints: single flat numeric
table (117 raw -> ~374 candidates), rows shuffled, hidden test from a
shifted period, one-row-at-a-time serving (every feature/model must
be row-wise computable in numpy/sklearn-free package code), 50 MB.

## Adopted: Factorization Machines (new default member `fm`)

Rendle (2010) / DeepFM (Guo et al., 2017): pairwise interactions via
low-rank latent embeddings, parameter count O(dk), linear-time
scoring through the Rendle identity
`0.5 * sum_f [(sum_i v_if x_i)^2 - sum_i v_if^2 x_i^2]`.
Inference is a handful of matmuls -- pure numpy, no framework -- and
the payload is a few hundred KB even at 491 features. This gives the
ensemble a smooth pairwise-interaction bias that axis-aligned GBDT
splits can only approximate, decorrelating its errors from the
boosting bloc. Implemented in `src/fm.py` (Adam, class-balanced CE,
label smoothing, internal early stopping, robust scaling stored for
the package). Sanity check at adoption: on interaction-driven
synthetic data FM scored 0.694 vs logistic regression 0.567 vs
constant 0.336 in 1.7 s; package parity < 1e-6 (tests).

## Validated backdrop: GBDTs remain the backbone under shift

TableShift (NeurIPS'23 benchmark, 15 shifted tabular tasks):
no domain-generalization / DRO / DANN / IRM method consistently
beats XGBoost/LightGBM/CatBoost out-of-distribution, and robustness
methods shrink the ID-OOD gap mainly by sacrificing ID performance.
Label-distribution change correlates strongly with the shift gap.
Implication: keep the GBDT-centric ensemble; invest in validation
(regime-grouped CV), calibration and threshold setting -- which this
project already does (member temperatures, OOF-tuned class offsets)
-- rather than in adversarial/DRO machinery. (A GroupDRO mode for
the DL/FM members was later implemented as an opt-in and A/B-tested
against grouped CV; see below.)

## Implemented since: EBM, SCARF-dlp, GroupDRO (all opt-in)

- **EBM / GA^2M** (`ebm`, src/ebm.py): cyclic binned boosting in pure
  numpy (per-feature Newton histogram updates, smoothed/shrunk/bagged,
  early stopping; pairwise 12x12 surfaces screened by residual gain
  among top main-effect features), chosen over wrapping `interpret`
  (heavy training-only dependency + fragile extraction; the package
  ships lookup tables either way). Synthetic checks: interaction data
  0.696 (vs fast-LGBM 0.757 alone) but shifted-tabular transfer 0.488
  vs LGBM 0.470 with ~77% prediction agreement -- value is ensemble
  decorrelation + graceful saturation under shift, hence opt-in.
- **SCARF pretraining for dlp** (`dlp_scarf`, src/dl.py): InfoNCE
  between two feature-corrupted views (30% of entries replaced by
  marginal samples), encoder-only Adam phase then supervised
  fine-tune; gradients finite-difference verified. Tiny-data check:
  +0.012 over plain dlp (real-scale pretraining runs ~50x more steps).
  VIME (mask estimation + reconstruction) skipped -- SCARF is the
  stronger/simpler of the two for classification here.
- **GroupDRO over pseudo-regimes** (`--shift-weighting dro`):
  exponentiated-gradient worst-group weighting inside dlp/fm training
  (per-batch group losses drive q); other members get balance
  weights. Synthetic harder-group test: worst-group accuracy
  dlp 0.412->0.464, fm 0.487->0.530. Still opt-in -- TableShift's
  prior is weak, grouped meta-CV decides on real data.

## Still deferred

- **Rank/quantile (rank-Gauss) builder features**: trees are already
  per-feature monotone-invariant; only linear/DL/FM members could
  benefit, and a builder-level change invalidates step-2/step-3
  checkpoints and must be mirrored in both feature builders plus the
  package. Revisit only if grouped CV shows the linear/DL bloc
  failing per-regime (member-level quantile scaling would then be
  the cheaper route).
- **safe-DRFS** (distributionally robust safe screening): elegant
  theory for sparse linear models under covariate shift; our wrapper
  GA + stability considerations already occupy this niche. Reference
  only.

## Sources

- FM: Rendle 2010; DeepFM https://arxiv.org/abs/1703.04247
- TableShift: https://arxiv.org/abs/2312.07577
- EBM/GA2M: https://interpret.ml/docs/ebm.html
- SCARF: https://arxiv.org/abs/2106.15147 ; VIME: Yoon et al. 2020
- Robust covariate shift / DRO surveys: https://arxiv.org/abs/1712.10043
