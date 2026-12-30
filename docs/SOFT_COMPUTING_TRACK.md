# Soft-Computing Research Track (separate from the main roadmap)

**Status:** DESIGN ONLY — no method implemented under this track yet.
**User decision:** five methods selected (Fuzzy C-Means, Neighborhood Rough
Sets, Neuro-Fuzzy, Extreme Learning Machines, Artificial Immune Systems);
run as a **separate track** compared fairly against the main roadmap
(`EXPERIMENT_PROTOCOL_B2.md` remains the primary track; B1 diagnostics and
B2 arms are unaffected and stay first).
**Governing rule (user):** the competition score is the objective, not the
number of soft-computing techniques. *If CatBoost alone outperforms a
complicated neuro-fuzzy ensemble, we ship CatBoost.* Operationally: every
method below must pass the same pre-registered keep-criteria as the main
track (grouped yardstick ≥ +0.002, worst-group guard ≤ 0.005 degradation,
seed-7 replication; random-holdout wins never count), and ties go to the
simpler model. A single strong GBDT (`catboost` opt-in member exists,
`src/models.py:make_catboost`) is an explicit arm in this track's final
comparison.

**Citation discipline:** foundational attributions below are from the
well-established literature (Bezdek — fuzzy c-means; Jang — ANFIS
neuro-fuzzy; Huang et al. — extreme learning machines; Hu et al. —
neighborhood rough sets; Forrest/de Castro — artificial immune systems).
Exact titles/venues/DOIs and journal-ranking verification are a **required
proposal-phase task before any implementation** (contract §4); nothing here
is cited as implementation justification yet.

**Problem constraints every method must respect:** 117 raw → ~374 engineered
dense numeric features; shuffled single training period; hidden test is a
different period; one-row independent inference; ≤50 MB package; numpy/
sklearn-class serving (pure-numpy forwards preferred); exact official
hard-label metric as objective judge.

---

## 1. Extreme Learning Machines (ELM) — EV: high · Difficulty: low

- **Problem addressed:** cheap, decorrelated smooth-function member;
  variance-reduced diversity for the ensemble (cf. `dlp` but with zero
  iterative training).
- **Method:** single hidden layer; input weights/biases random and frozen;
  hidden activation (tanh/ReLU/sigmoid); output layer solved in closed form
  by ridge regression: `W_out = (HᵀH + λI)⁻¹HᵀY` on robust-scaled inputs
  (existing scaler machinery), class-balanced weights supported directly.
  Seed-averaged over 3–5 ELMs (each fit is seconds–minutes).
- **Relevance here:** inference is two matmuls per row (pure numpy, tiny
  payload: W_in d×H + W_out H×3). Decorrelated from trees; smooth
  extrapolation behaviour differs from GBDT step functions.
- **Limitations:** no representation learning — likely weaker than `dlp` on
  complex structure; needs enough hidden units (H≈512–2048 at d≈374) and
  careful scaling/λ; seed variance must be averaged out.
- **Controlled test:** standalone member A/B vs `dlp`/`logreg` (same grouped
  protocol), then ensemble-addition test via grouped meta-CV/greedy counts.
- **Keep-criterion:** ensemble grouped yardstick improves ≥ +0.002 when ELM
  joins (or ELM alone ≥ champion member on grouped yardstick). Future
  integration point: new `src/elm.py`, package kind `elm`.

## 2. Fuzzy C-Means (FCM) — EV: high · Difficulty: low–medium

- **Problem addressed:** regimes are currently *hard* KMeans assignments
  (`regime_groups`, `src/combiner.py:355-397`) although period membership is
  inherently fuzzy in shuffled data. Soft memberships upgrade every consumer:
  grouped validation weighting, balance weights, GroupDRO groups, and
  memberships/distances as row-wise features.
- **Method:** minimise `Σᵢⱼ uᵢⱼ^m ‖xᵢ−cⱼ‖²` (fuzzifier m≈2) → soft membership
  matrix U and centers C on robust-scaled (subsampled, PCA-reduced if needed)
  selected features; deterministic seeding.
- **Relevance here:** exact drop-in upgrade path for existing regime
  machinery; per-row membership computation at inference is 16 center
  distances — cheap and leakage-safe (centers fitted on train only).
- **Limitations:** unsupervised — clusters may track class-correlated
  features rather than temporal regimes (observed with KMeans synthetically);
  distance concentration at high d; fuzzifier/cluster-count sensitivity must
  be sensitivity-tested, not assumed.
- **Controlled test:** (i) diagnostic — FCM vs KMeans regimes on real B1 data
  (prevalence spread, PSI/Wasserstein); (ii) membership features as extra
  member inputs; (iii) soft-balance weights vs hard-balance in shift A/B.
- **Keep-criterion:** grouped yardstick improvement under same criteria;
  diagnostic-only adoption (better regime definition) justified if it changes
  B2 conclusions under sensitivity analysis. Future integration:
  `src/fuzzy_regimes.py` beside `regime_groups`.

## 3. Neuro-Fuzzy Classification — EV: medium-low · Difficulty: high

- **Problem addressed:** hypothesis that bounded membership functions
  *saturate* outside the training range (like the EBM lookup tables) and may
  degrade more gracefully under period shift than axis-aligned trees.
- **Method (constrained form):** cluster-induced Takagi–Sugeno rules
  (subtractive/FCM clustering on a *small* feature subset, ≤ ~20 GA-stable
  features) with gradient/hybrid learning of membership + consequent
  parameters (ANFIS-style; Jang). Full grid partitioning at d≈117–374 is
  infeasible and is explicitly excluded.
- **Limitations:** fragile training, large hyperparameter surface, weak
  tabular track record vs GBDTs generally; interpretability benefit is
  minimal on anonymized features. This is the method most likely to lose to
  the CatBoost-alone arm — which is precisely why that arm exists.
- **Controlled test:** standalone member on low-dim subset vs `dlp`/`fm`/
  `ebm` on grouped yardstick (synthetic gate first).
- **Keep-criterion:** must *add* ensemble grouped-yardstick value beyond
  `ebm` (its closest functional relative). Future integration:
  `src/neuro_fuzzy.py`, pure-numpy forward.

## 4. Neighborhood Rough Sets (NRS) — EV: medium-low · Difficulty: medium-high

- **Problem addressed:** feature reduction that preserves class
  discernibility via neighborhood granules (δ-balls) instead of chasing a
  single validation split — a stability-flavoured alternative/complement to
  the GA mask (audit F2), plus boundary-region identification (rough-set
  boundary ≈ hard examples, cf. JTT error set).
- **Method:** neighborhood lower/upper approximations per class; greedy
  attribute reduction preserving positive-region/dependency degree.
- **Limitations (decisive):** neighborhood relations are O(n²) naively —
  at ~316k rows this forces heavy subsampling/anchor approximations, which
  may destroy the method's guarantees; distance metric + δ in 374-dim are
  sensitive choices; deterministic-reducer advantage unproven at this scale.
- **Controlled test:** subsampled NRS reduction (≤50k rows, reduced space)
  vs GA mask: compare mask stability across pseudo-regimes (Jaccard) and
  grouped yardstick of downstream ensemble. Synthetic/real gate both.
- **Keep-criterion:** NRS mask must transfer across regimes *better* than GA
  mask (stability + grouped score), not merely differ. No package member
  implied (reduction only).

## 5. Artificial Immune Systems (AIS) — EV: low · Difficulty: medium

- **Problem addressed:** none identified that existing members don't already
  cover better. Negative selection targets one-class anomaly detection;
  clonal selection is a searcher (affinity maturation) — and per the Phase-2
  analysis, *searcher swaps don't fix fitness honesty* (F2). Prototype-based
  AIS classification ≈ our `centroid_knn` member.
- **Method (if ever run):** time-boxed prototype AIS vs `centroid_knn`
  head-to-head only.
- **Limitations:** detector-coverage collapse in high dimensions (classic
  negative-selection failure); large parameter zoo; weakest/most dated
  citation base of the five.
- **Controlled test / keep-criterion:** must beat `centroid_knn` on grouped
  yardstick by the standard margin — expected to fail; included for
  completeness of the user's selection, **recommended deferral** behind the
  other four. No integration planned unless it passes.

---

## Sequencing (separate track, gated)

1. **Main track first:** B1 diagnostics (user, "soon") → B2 arms. No
   soft-computing result overrides B2 keep-criteria.
2. **Proposal phase (next, approval-gated):** verify citations/formulations
   for ELM + FCM; write pilot designs (synthetic gate → grouped A/B).
3. **Pilots:** ELM member and FCM regimes (low difficulty, existing hooks).
   Neuro-fuzzy low-dim pilot and NRS reduction only if proposal review
   supports them; AIS deferred.
4. **Final comparison:** champion (by grouped yardstick + worst-group guard +
   replication) vs single strong GBDT (`catboost`/`lgbm_ms`) vs soft-computing
   ensembles. Simplest wins ties. Package ≤50 MB + `check_package.py` clean
   required for any winner.

*Design only. No implementation authorised by this document.*

## Status update — ELM + FCM proposals (user-approved scope)

User approved: ELM + Fuzzy C-Means proposals first; AIS deferred.
Verified bibliography + formulations + pilot designs (synthetic gates
E-P1/E-P2, F-P1/F-P2 with pre-set pass bars; chunked-Gram ELM solve;
FCM soft-balance weights) are in `docs/ELM_FCM_PROPOSALS.md`.
Correction recorded: journal ELM paper authors are Huang, Zhu & Siew
(Neurocomputing 2006), multiclass extension Huang et al. 2012 — earlier
"Widrow" attribution belonged to the conference lineage. No implementation
yet; synthetic-gate implementation requires fresh approval.

## CLOSED (user decision) — final disposition

The soft-computing track is **closed**. No further pilots will be run.

| Method | Disposition | Evidence |
|---|---|---|
| Fuzzy C-Means | **Killed** | Memberships collapse to trivial partition (PC=1/k) in full-dim, PCA-16, m∈{1.2,1.5,2} on synthetic regimes; soft weights ≡ uniform. Implementation correct on separated data (unit test PC 0.974) — method/data-geometry mismatch. Revisit only if real B1 diagnostics ever show well-separated regime clusters |
| Extreme Learning Machines | **Killed after two gate failures** | v1 (H=1024): transfer diff −0.0073 vs pre-set bar −0.005. v2 fresh pre-registration (H=2048, λ≤1e4, grouped inner-λ): diff −0.0103 despite best grouped OOF. Standalone-transfer hypothesis falsified on synthetic suite; ensemble-addition variant declined by user |
| Neuro-Fuzzy | Never piloted | Deferred at proposal ranking (high difficulty, low EV); track closed before its gate |
| Neighborhood Rough Sets | Never piloted | Deferred (scalability risk O(n²) at 316k rows) |
| Artificial Immune Systems | Deferred, then track closed | Redundant with `centroid_knn`; searcher-swap does not fix fitness honesty |

`src/elm.py` and `src/fuzzy.py` remain in the repository as archived,
unit-tested, **unwired** utilities (not in `OPTIONAL_MEMBERS`, no package
wiring) solely so the gate experiments stay reproducible. The track's
final-comparison rule was never triggered because no soft method passed
its gate; the CatBoost-alone comparator itself remains available in the
main track as the existing opt-in `catboost` member.

Lesson carried into the main track: on this problem, *validation honesty
and simplicity under shift* dominate model-class novelty — consistent
with the verified TableShift/DomainBed literature already in
`docs/DISTRIBUTION_SHIFT.md`.
