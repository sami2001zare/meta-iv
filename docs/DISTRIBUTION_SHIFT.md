# Distribution-shift papers (awesome-distribution-shift): audit for this project

Audit of https://github.com/weitianxin/awesome-distribution-shift
against our contract: single flat numeric table (117 raw -> ~374
candidates, 266 selected), rows **shuffled** (no timestamps, no
ordering at serving), hidden test from a **separate shifted period**,
**no target-domain data** available during training (the package
receives rows one at a time at scoring), one-row-at-a-time serving,
50 MB cap, GBDT-centric ensemble.

Headline: the repo is overwhelmingly image/video/text deep domain
generalization. Its own "Tabular Data" section contains exactly two
papers, both regression-specific. The transferable content is mostly
*negative* evidence plus two cheap sample-weighting methods, which we
now implement as an opt-in (`--shift-weighting`, below).

## Benchmarks in the repo — lessons adopted

- **DomainBed / "In Search of Lost Domain Generalization"** (ICLR'21):
  under fair evaluation (equal tuning budgets, sensible model
  selection), **no specialized DG algorithm beats well-tuned ERM by
  more than ~1 point**; model-selection protocol matters more than
  the algorithm. Corollary for us: invest in validation design
  (already done: regime-grouped meta-CV, `choose_combiner` simplicity
  preference), not in DG machinery.
- **WILDS** (ICML'21): subpopulation shift (test = seen subpopulations,
  different proportions) is the setting where **reweighting** helps —
  Group DRO improved worst-group accuracy on CivilComments-WILDS
  (56->70%), and in the JTT paper simple upsampling matched Group DRO
  there. This is the one repo setting that maps directly onto our
  shuffled-rows/separate-period setup -> `balance`/`jtt` below.
- **Wild-Time** (NeurIPS'22): temporal shift; 13 methods benchmarked,
  **none consistently beats ERM**. Also not directly usable: it needs
  timestamps/windows as domains; our rows are shuffled, so
  pseudo-regimes (KMeans clusters) are the substitute — already used
  for combiner CV.
- **TableShift** (NeurIPS'23, tabular; see docs/FEATURE_EXTRACTION_PAPERS.md):
  on 15 shifted tabular tasks, no DRO/DANN/IRM/Mixup/CORAL method
  consistently beats XGBoost/LightGBM/CatBoost; label-distribution
  change drives much of the gap. -> GBDT backbone stays; class
  offsets/calibration (already implemented) are the right levers.

## Family-by-family verdicts

| Repo family | Representatives | Verdict for us |
|---|---|---|
| OOD robustness (neural) | IRM, REx, Fishr, DWA, CnC, LfF | **Reject.** Deep nets + true domain labels assumed; DomainBed/TableShift/Wild-Time all find no consistent gain over tuned ERM. DWA's *spirit* (weight averaging) is already our seed-averaged/bagged members. |
| Group DRO / CVaR DRO | Sagawa et al. | **Partial -> implemented (opt-in).** Needs group labels; we only have pseudo-regimes. One-step worst-group reweighting (arm E) gave ≈ balance, but true exponentiated-gradient GroupDRO is now implemented inside dlp/fm for `--shift-weighting dro` (synthetic worst-group: dlp 0.412->0.464, fm 0.487->0.530); other members get the `balance` weights. |
| JTT (no group labels) | Just Train Twice (ICML'21) | **Adopt (opt-in).** Underfit identifier -> upweight its training errors -> retrain. Best transfer arm in our synthetic benchmark (below). Implemented as `--shift-weighting jtt`. |
| Domain generalization (vision) | episodic training, jigsaw, MixStyle, SWAD, prompt methods... | **Reject** (modality). SWAD's flat-minima idea survives only as seed/bag averaging, already present. |
| Domain adaptation | DANN, DeepCORAL, MMD, contrastive DA... | **Reject.** All need unlabeled *target* data at training time; hidden-test features are unavailable then (by design). |
| Test-time adaptation | Tent, TTT++, source-free DA | **Reject.** Batch-statistics/gradient updates at test time; we serve one row at a time, GBDTs are non-differentiable, and online updates risk drift + break per-row reproducibility/parity. |
| Time series | temporal DA/DG papers | **Reject.** No series/timestamps survive shuffling; nothing to align windows over. |
| Graph / text / video / speech / RecSys / federated / fairness | — | **Reject** (modality/task mismatch). |
| Detection (OOD/anomaly) | energy scores, memory banks... | **Defer.** Per-row OOD gating (downweight the GBDT bloc far from training regimes) is package-feasible (centroid distances already computed by `centroid_knn`), but unvalidated; revisit only if regime-grouped CV shows per-regime failures. |
| Tabular (repo's own section) | C-Mixup (regression), Distribution-Informed NN (regression) | **Defer/reject.** C-Mixup is formulated for regression; its classification cousin (same-class mixup for `dlp`/`fm`) is the next DL experiment, not a shift fix. |
| Learning strategy | meta-learning (MLDG, OOD-MAML), dynamic sparsity | **Reject.** Episodic meta-training needs many labeled tasks/domains; we have one task with pseudo-regimes. |

## Synthetic benchmark (scripts/benchmark_distribution_shift.py, seed 7)

Spurious feature block strongly label-correlated in training regimes
0-1, weakening/reversing in unseen regime 2; fast LGBM; official score:

| Arm | same-regime | subpop (regime-1 only) | transfer (unseen regime 2) |
|---|---|---|---|
| A ERM | 0.9196 | 0.8875 | 0.4668 |
| B pseudo-regime balance | 0.9224 | 0.8946 | 0.4712 |
| C oracle-regime balance | 0.9240 | 0.8943 | 0.4730 |
| D JTT x8 | 0.9237 | **0.8977** | **0.4943** |
| E worst-group (GroupDRO-lite) | 0.9219 | 0.8898 | 0.4731 |
| F regularized ERM | 0.9259 | 0.8988 | 0.4781 |
| G seed-averaged ERM | 0.9289 | 0.8953 | 0.4764 |
| H core-only features (diagnostic) | 0.7496 | 0.7440 | 0.7607 |

Readings: (1) pseudo-regime balance ≈ oracle balance — unsupervised
regimes are good enough; (2) JTT is the best deployable arm on both
shifted tests at no same-regime cost; (3) seed averaging/regularization
give small uniform gains (already in the roster); (4) dropping
spurious features (H) wins transfer only by sacrificing ~0.17
same-regime — a bet on catastrophic shift that blind deployment
should not take (and the feature GA already prunes with a shuffled
proxy; a regime-grouped GA fitness remains a possible future arm).

## Implemented: `--shift-weighting {none,balance,jtt}`

`src/shift.py` + `TrainConfig.shift_weighting` (default `none`;
`dro` runs exponentiated-gradient GroupDRO inside dlp/fm over the
pseudo-regime groups, `--shift-dro-eta`):
per-fold sample weights in step 4 (OOF), step-6 train80/full fits, and
the monolith `src/train.py` path; XGBoost balancing is multiplied,
pipelines use `clf__sample_weight` routing, `dlp`/`fm`/seed-averaged
members receive weights natively, members without weight support
(teacher students, LDA, `centroid_knn`) fall back to plain fits.
Fingerprints include the mode, so A/B runs recompute cleanly (note:
`work/` checkpoints are overwritten per mode — record each run's
step-5 grouped meta-CV + step-6 holdout before switching; versioned
submission ZIPs in `submissions/` are unaffected).

**How to A/B on real data** (step 3 selection is unaffected):

```
python scripts/step4_oof_disagreement.py --preset workstation --shift-weighting balance
python scripts/step5_ensemble_weights.py --preset workstation
python scripts/step6_final_package.py --preset workstation --max-submission-mb 50
# then repeat with --shift-weighting jtt
```

Decision rule: adopt a mode only if the **regime-grouped** step-5
meta-CV improves (the shuffled holdout is shift-blind); synthetic
prior is a small gain (+0.01-0.03 transfer), so expect noise-level
differences locally and prefer the mode that wins grouped CV.

## Why are we last (19/19, 0.4268, MCC 0.0222)? Ranked diagnosis

Facts: local grouped-CV/holdout ~0.67-0.70; hidden score 0.4268 with
MCC 0.0222 (predictions vary but barely correlate with hidden labels);
leader only 0.4923/MCC 0.11 -- the whole field collapses on the hidden
period, which is intrinsically much harder/shifted. Week 1 we were
1st, then fell as leaders changed -- consistent with week-1 scoring
on a same-period slice and the final hidden test being a later period.

1. **Temporal/concept shift beyond pseudo-regime CV (most likely).**
   KMeans pseudo-regimes measure *interpolation* across the shuffled
   training mixture; a future period is *extrapolation*. Every
   train-period optimization we stacked in -- GA feature selection on
   a shuffled proxy (266/374 features kept), deep GBDTs, OOF-tuned
   ensemble weights and class offsets -- trades robustness for local
   fit, and each can go negative under shift.
2. **Label-prevalence shift interacting with tuned offsets.** Offsets
   maximize Macro-F1 at *training* prevalence; TableShift identifies
   label-distribution change as the main driver of the gap. A cheap
   probe: `--no-ga-weights` (equal voting, zero offsets).
3. **Serving-path failure (must rule out).** `update()` never raises:
   any per-member exception silently falls back to the majority label
   for that row. Total fallback would give MCC exactly 0, so a *total*
   break (e.g. sklearn pickle version mismatch on the server for the
   `sklearn`-kind members) is inconsistent with MCC 0.0222 -- but
   partial failures are possible. Test definitively with
   `scripts/check_package.py` on the exact submitted ZIP in the
   packaging environment: healthy score + zero exceptions on
   training-file rows => not a serving bug.
4. **Stale submission.** Score 0.4268 was recorded for a pre-regime-
   grouped-combiner package; the polish selection, grouped meta-CV,
   FM/EBM/SCARF members and shift weighting may never have been
   submitted. Submit the current pipeline before deeper surgery.

Cheap probes, in order: (a) run check_package.py; (b) submit current
steps 4-6 (`--preset workstation --shift-weighting jtt`, members incl.
ebm/dlp_scarf); (c) submit a robust-simple diagnostic
(`--members logreg,lda,centroid_knn,extratrees --no-ga-weights`):
if (c) beats the full ensemble on the leaderboard, brittleness is
confirmed and the fix is a simpler/shallower, offset-free ensemble
plus stronger GA parsimony -- not more capacity.

## Sources

- Awesome list: https://github.com/weitianxin/awesome-distribution-shift
- DomainBed: https://arxiv.org/abs/2007.01434 (no DG method > ERM +1pt)
- WILDS: https://arxiv.org/abs/2012.07421 ; JTT: https://arxiv.org/abs/2107.09044
- Wild-Time: https://arxiv.org/abs/2211.14238 (13 methods, none beats ERM consistently)
- TableShift: https://arxiv.org/abs/2312.07577 (tabular: GBDT ERM frontier)
- SWAD: https://arxiv.org/abs/2102.08604 ; Tent: https://arxiv.org/abs/2006.10726
- C-Mixup: https://arxiv.org/abs/2210.05775 (regression)
