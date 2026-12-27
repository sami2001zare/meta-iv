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
-- rather than in adversarial/DRO machinery. Group-DRO over our
regime clusters remains a possible future experiment for the DL
member, with weak prior evidence.

## Deferred (real methods, wrong cost/risk for now)

- **EBM / GA^2M** (Nori et al.; InterpretML): cyclic per-feature
  boosting with FAST-selected pairwise terms. Conceptually close to
  our eta-squared interaction screening + GBDTs. Reimplementing
  cyclic boosting (or converting `interpret` EBMs to lookup tables
  for the package) is a large effort for an uncertain delta over
  FM + GBDTs. Revisit if FM shows interaction signal the trees miss.
- **SCARF / VIME self-supervised tabular pretraining**
  (Bahri et al. 2022; Yoon et al. 2020): corruption-based contrastive/
  reconstruction pretraining of the encoder, then fine-tune. Package
  compatible (same MLP weights ship), and strong on OpenML benchmarks
  -- but it rewrites `dlp` training, needs its own tuning/validation
  under shift, and the gain over the current dlp is unproven here.
  Best next DL experiment if time allows.
- **Rank/quantile (rank-Gauss) row features**: shift-robust in
  principle, but trees are already per-feature monotone-invariant;
  only the linear/DL/FM members would benefit, and the change would
  invalidate the step-2/step-3 checkpoints. Revisit together with
  other builder changes.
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
