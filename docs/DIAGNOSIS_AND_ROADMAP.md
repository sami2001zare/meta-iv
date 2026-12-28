# Diagnosis & roadmap (Phase 2, for approval before Phase 3)

Companion to docs/ARCHITECTURE.md (audit) and docs/DISTRIBUTION_SHIFT.md
(shift literature). Evidence tiers: **Proven** (in repo/README or
measured), **Supported** (multiple independent benchmarks + our
synthetic experiments), **Plausible** (consistent, untested on real
data), **Speculative**.

## What we know

**Proven**
- Hidden test = separate time period, split before shuffling; local
  validation (last 20% of shuffled train) is same-period and
  overestimates generalization (README states both explicitly).
- Metric uses hard predictions: `score = 0.5*mean_k(TPR_k+TNR_k)/2 +
  0.5*MacroF1` (verified vs SDK; ≠ balanced accuracy). Constant
  predictors score 0.5·AUC(=0.5) + 0.5·(majority-F1/3) ≈ 0.30–0.36
  depending on prevalence, MCC = 0.
- Our hidden result 0.4268 / MCC 0.0222 ⇒ predictions vary but carry
  ~zero correlation with hidden labels. Leader 0.4923 / MCC 0.1102 ⇒
  the field-wide ceiling on this period is far below local CV ~0.67.
- No pipeline stage except step-5 combiner *selection* uses
  regime-grouped validation (ARCHITECTURE B3).
- Real data unavailable in sandbox (LFS pointer) — all real-data
  claims below are hypotheses to test with the new scripts.

**Supported (external benchmarks + our synthetic experiments)**
- Tuned ERM GBDTs are the tabular frontier under shift; IRM/DANN/
  GroupDRO-on-nets/DA/TTA do not consistently beat them (DomainBed,
  TableShift, Wild-Time — details in DISTRIBUTION_SHIFT.md).
- Label-prevalence change is a first-order driver of the ID→OOD gap
  (TableShift); our offsets are tuned at training prevalence.
- On synthetic spurious-reversal shift (seed 7, this repo):
  random-protocol scores 0.86–0.94 collapse to transfer 0.45–0.53;
  logreg transferred best (0.531), GBDTs worst (~0.47); JTT/balance
  gave small consistent transfer gains; dropping spurious features
  won transfer but lost −0.17 same-regime (benchmark_baselines.py /
  benchmark_distribution_shift.py outputs).

## Root-cause hypotheses for 19/19 (ranked)

| # | Hypothesis | Tier | Falsification test |
|---|---|---|---|
| H1 | Future-period concept/covariate shift dominates; train-period-tuned complexity (266-feature GA mask, deep GBDTs, OOF weights) is net-negative there | Supported | Robust-simple probe submission (logreg/lda/centroid/extratrees, equal votes, no offsets) beats 0.4268 ⇒ confirmed direction |
| H2 | Label-prevalence shift + prevalence-tuned offsets distort predicted class distribution, crushing Macro-F1/MCC | Plausible | `--no-ga-weights` probe (zero offsets) improves LB; check_package pred-distribution vs plausible hidden prevalence |
| H3 | GA selection overfits its single val split + pair-screening rows (B4), admitting period-specific features | Plausible | Stability selection across regime folds: features chosen in <2/3 folds that are also PSI-unstable (analyze_shift) are suspects; parsimony++ rerun comparison |
| H4 | Partial serving failures (B1/B2) on some rows/members | Plausible, *total* failure ruled out by MCC≠0 | `check_package.py` on exact submitted ZIP: exceptions>0 or local score ≪ step-6 holdout ⇒ confirmed |
| H5 | Drift-fragile engineered features (ratios B11, row aggregates) | Speculative | analyze_shift PSI ranking vs GA-selected set overlap; raw-only simple model probe |
| H6 | Scored submission predates current pipeline (grouped combiner, polish selection, new members) | Unknown — user to confirm from registry dates | Compare submission ZIP date/config in `submissions/INDEX.md` vs commits; resubmit current pipeline |

## Validation redesign (Phase 3 proposal — needs approval)

Replace same-mixture estimates with unseen-regime estimates at
every selection point, keeping the current pipeline otherwise:

1. **Stage 4 grouped OOF**: folds = StratifiedGroupKFold over
   pseudo-regimes (computed inside train80 on selected features).
   Member OOF probs then estimate unseen-regime performance.
2. **Stage 3 grouped fitness**: GA proxy trains on subset of regime
   clusters, validates on held-out clusters; fitness = mean −
   λ·std across cluster folds (or worst-quartile), λ~0.5.
3. **Stage 5 decision shrinkage**: offsets scaled by factor ∈[0,1]
   chosen by grouped meta-CV (0 = argmax); weights shrunk toward
   equal/family-equal; temperatures refit inside meta-CV folds.
4. **Reporting**: every stage logs per-regime scores
   (`src/validation.py::worst_group_summary`) and appends to the
   experiment ledger (`src/experiment.py`).
Success criterion: grouped-CV score becomes the headline number;
a change ships only if it improves grouped (not random) estimates
across ≥2 seeds.

## Roadmap

### Phase 1 — Reproduction & verification *(done this round, except real-data runs)*
- Objectives: audit vs code, metric verified, parity via replay path.
- Remaining (user, local): `check_package.py` on submitted ZIP;
  `analyze_shift.py` on real data; `benchmark_baselines.py --data real
  --models logreg,lda,gnb,centroid_knn,extratrees,lgbm_a,ebm,fm`.
- Success: serving-bug vs shift verdict from check_package output.

### Phase 2 — Root-cause analysis *(tooling done; real-data evidence pending)*
- PSI/KS/drift/prevalence/correlation-stability tables (analyze_shift);
  per-regime member scores from stored OOF (validation.py);
  GA mask stability re-run across regime folds (uses existing GA).
- Success: H1–H6 each confirmed/refuted with a named test above.

### Phase 3 — Methodological improvements *(approval gate)*
- Grouped OOF (stage 4), grouped GA fitness (stage 3), decision
  shrinkage (stage 5), ledger wiring. One variable at a time,
  A/B on grouped CV with 2 seeds.
- Risk: grouped estimates have higher variance (fewer effective
  regimes); mitigate with repeated grouped splits.

### Phase 4 — Optimization *(only after Phase 3 evidence)*
- Robust-simple ensemble as the default candidate; re-add capacity
  member-by-member only if grouped CV supports it; offset/weight
  shrinkage factors; stronger parsimony arm (`--ga-parsimony 0.00015`).
- Metaheuristic alternatives (DE/PSO/CMA-ES) only where GA is shown
  to be the bottleneck — current evidence says validation design,
  not the optimizer, is the bottleneck.

### Phase 5 — Final submission
- Best grouped-CV configuration retrained on 100%, verified with
  check_package + replay, registry + ledger entries attached.

## Literature anchors (verified earlier; see DISTRIBUTION_SHIFT.md)

DomainBed (Gulrajani & Lopez-Paz, ICLR'21, arXiv:2007.01434);
WILDS (Koh et al., ICML'21, arXiv:2012.07421); TableShift (Gardner
et al., NeurIPS'23, arXiv:2312.07577); Wild-Time (Yao et al.,
NeurIPS'22, arXiv:2211.14238); JTT (Liu et al., ICML'21,
arXiv:2107.09044); GroupDRO (Sagawa et al., ICLR'20); SWAD (Cha et
al., NeurIPS'21). Full verdicts per family in DISTRIBUTION_SHIFT.md.

## Immediate next actions (your call)

1. Run the three local diagnostics (Phase 1 remaining) and share
   outputs + confirm which ZIP scored 0.4268 (H6).
2. Approve/reject the Phase 3 validation redesign above.
3. Until then: no default-methodology changes; new tooling is
   additive and tested (ledger, validation utils, 3 scripts).
