# Root-Cause Analysis — Poor Hidden-Test / Leaderboard Performance

**Position in programme:** Phase 2 (root-cause analysis) per the senior brief §9.
**Evidence labels:** `[VERIFIED]` source-read · `[MEASURED-S]` synthetic-data
measurement (never real data) · `[MEASURED-R]` real-data measurement (none exist
yet) · `[USER]` user-reported · `[HYPOTHESIS]` unproven · `[UNKNOWN]`.
Companion docs: `PHASE1_INVESTIGATION_REPORT.md` (audit F1–F10, W1–W17),
`DIAGNOSIS_AND_ROADMAP.md` (H1–H6 ranking), `EXPERIMENT_PROTOCOL_B2.md`
(pre-registered B1/B2), `DISTRIBUTION_SHIFT.md` (verified literature).

**Executed fresh for this report:** synthetic shift diagnostics re-run
(`benchmark_distribution_shift.make_data(seed=7)` → `analyze_shift.py
--n-clusters 8`), reproducing prior medians exactly (deterministic seeds):
pooled prevalence {-1: 0.3694, 0: 0.3541, 1: 0.2764}; median max-PSI 0.0884;
median max-KS 0.1431; top-PSI features f10 (1.58), f85 (1.48), f3 (1.15)…
**Synthetic only — the real-data equivalents are B1-pending.**

---

## A. Distribution shift

### A.1 What can and cannot be measured here

The hidden test X is never available locally, rows are shuffled (no timestamps),
and no period/regime labels exist. Therefore **train→hidden shift cannot be
measured directly by anyone** — only within-training heterogeneity across
*unsupervised pseudo-regimes* (`regime_groups`: KMeans on robust-scaled selected
features, `src/combiner.py:355-397`) can be measured, as a proxy. Any claim of
the form "the hidden shift is covariate/label/concept, magnitude X" is currently
`[HYPOTHESIS]`, not measurement.

### A.2 Shift-test appropriateness for this data

| Test | Implemented? | Appropriate here? | Limitations |
|---|---|---|---|
| Prevalence per pseudo-regime | Yes (`analyze_shift.py:71+`) | Yes — direct label-shift proxy | Pseudo-regimes ≠ periods; KMeans can manufacture prevalence spread (synthetic: class −1 prevalence 0.097–0.882 across clusters — clusters align with class-correlated features) |
| PSI (decile-binned) | Yes (`psi_score`, line 47) | Yes, univariate screen | Binning-sensitive; no universal threshold; max-over-regimes inflates with #clusters |
| KS 2-sample | Yes (line ~104) | Yes, univariate, distribution-free | Subsampled (8k); ignores joint structure |
| Standardised mean drift | Yes | Yes, cheap screen | Location only |
| Correlation RMS drift | Yes (subsample ≤20k) | Yes — detects correlation-structure change, the one joint statistic present | Pooled-vs-regime only; noisy in high-dim |
| Wasserstein distance | **No** | Would be appropriate (univariate, binning-free, metric on distribution geometry) | Candidate addition (diagnostic-only) |
| Jensen–Shannon divergence | No | Weak choice: needs density/binning, saturates, less interpretable than PSI here | Not recommended |
| MMD (kernel) | No | Multivariate in principle, but kernel/bandwidth-sensitive and costly at ~374 dims; subsample estimates unstable | Low priority |
| Domain classifier (regime AUC) | No | Possible *within* training (pseudo-regime vs rest AUC) as a multivariate shift strength"]); impossible train-vs-hidden without hidden X | Interpretation entangled with cluster definition |

**No test currently implemented compares feature-target relationships across
regimes directly** (that requires per-regime supervised scores — partially
covered by `benchmark_baselines.py` grouped/transfer protocols and per-group
OOF scores, `[MEASURED-S]` only).

### A.3 Shift hypotheses, evidence status

- **Temporal/concept shift (different period):** `[USER]`/README fact that the
  hidden test is a separate period. **H1 (pipeline tuned to training period
  degrades disproportionately): plausible, supported indirectly** by synthetic
  transfer collapses (random→transfer: logreg .936→.531, lgbm_a .922→.478
  `[MEASURED-S]`) and by the leaderboard anchor 0.4268 vs same-mixture local
  scores ~0.67–0.71 `[USER]`+`[MEASURED-S]`. Real-data confirmation = B1.
- **Label shift:** `[HYPOTHESIS H2]` — pathway verified in code (balanced
  members + train-prevalence offsets, `models.py` factories +
  `combiner.py:285+`), prevalence change itself unmeasured.
- **Covariate/correlation shift:** machinery exists; real magnitudes `[UNKNOWN]`
  pending B1 `analyze_shift.py` on the real parquet.
- **Different data-generating process:** cannot be distinguished from severe
  temporal shift with available data; operationally identical response
  (honest grouped validation + robust/simple models first).

## B. Validation strategy

**Finding (F1):** default validation (GA split, random OOF, last-20% holdout)
is same-mixture; only combiner *selection* is regime-grouped by default
(`pipeline.py:283,386-445,~522,~586`; `evaluate_combiners` grouped folds).
It does **not** simulate the hidden environment.

**Evidence `[MEASURED-S]`** (grouped-validation benchmark, seed 7): per-model
ranking vs true unseen-regime transfer — random OOF ρ=+0.314, pseudo-grouped
OOF ρ=+0.714, oracle-group LORO ρ=+0.829; mean optimism +0.43/+0.41/+0.35.
**Conclusion:** grouped validation is a better *selection* instrument; neither
estimates the hidden score. Time-aware/purged CV is impossible (no timestamps/
ordering — verified shuffled). Leave-one-regime-out with true regimes is
unavailable (oracle only in synthetic).

**Adopted strategy (pre-registered, not yet default-changed):** judge arms by
identical grouped yardstick from stored OOF probs
(`grouped_holdout_scores`/`worst_group_summary`, `src/validation.py:34-64`) +
re-clustering sensitivity; random holdout demoted to non-decisive sanity
(`EXPERIMENT_PROTOCOL_B2.md` §3.4–3.5). Repeated-seed replication required for
adoption. Remaining validation defects: F5 silent meta-CV fallback
(`combiner.py:439-443`), F3 same-OOF compounding, F4 temperatures outside
meta-folds — see roadmap in §F below.

## C. GA overfitting

**Finding (F2):** the feature GA evaluates thousands of unique masks (cache)
+ greedy polish, all on **one fixed** 20k-row internal eval split
(`ga.py:157-223`; `pipeline.py:427-445`; cfg 50k/20k). Maximising over that
many candidates on fixed data guarantees winner's-curse optimism in the GA's
own fitness number; the *size* of the generalisation gap on real data is
`[UNKNOWN]`. Same structure (milder: continuous, pop18×30 + pattern refine)
applies to the weights GA on the full OOF table, and coordinate offsets after it.

**GA vs alternatives — honest assessment:** DE/PSO/CMA-ES/random search/
Bayesian optimisation change the *searcher*, not the *fitness honesty*. Run on
the same fixed split they inherit the same adaptive overfitting (arguably
worse: stronger optimisers exploit a fixed finite eval set harder). The
correct first fix is fitness design — confirmation/nested split, grouped
fitness (`--ga-regime-grouped` exists), stability across subsamples — only then
is optimiser comparison meaningful. Synthetic prior evidence
(`benchmark_feature_selection.py`, seed 7 `[MEASURED-S]`): GA+polish and a
stability-selection arm were the strongest arms; MI-gating was worse — supports
"polish/stability help", does not license real-data claims.
User-reported real step-3: GA mask 266/374 at proxy fitness 0.6689 ≈ prior
318-mask 0.6758 raw proxy `[USER]` — i.e. sparser at ≈equal proxy; whether it
generalises better is exactly what B2 Arm 3 tests. **Keep-criterion:** any
mask optimiser is kept only if its mask wins on the *grouped* yardstick with a
confirmation split untouched during search.

## D. Ensemble problems

Verified structure: 13 heterogeneous defaults; combiners include equal voting
(baseline in meta-CV), Caruana greedy, GA-weighted (family-grouped variant
included), LR/LGBM stacking; ε=0.002 preference for robust kinds
(`combiner.py:400-416`); near-zero-weight pruning at packaging (ga_voting only).
`[MEASURED-S]` prior rounds: greedy was selected in the synthetic E2E;
stacking_lr won grouped meta-CV in the regime round; offsets +0.0036 OOF
(synthetic). **Open question (real):** whether a *smaller* ensemble (e.g.
linear + seed-averaged GBDT + FM/EBM diversity) beats the 13-member complex
under shift — answerable only by B2's grouped yardstick with member-family
ablations; synthetic transfer ranking (linear > GBDT) motivates testing it,
not adopting it. Regularised weights = Phase-3 `--weight-shrink` (exists,
default 0, unproven on real data). Hard voting is not implemented (soft prob
averaging throughout — appropriate for prob-input combiners; note the metric
consumes hard labels only at the very end).

## E. Submission and inference

`[VERIFIED]` transform mirror parity (builder ≡ package, unit-tested);
manual forwards for booster/forest/AdaBoost/FM/EBM/kNN kinds machine-precision
parity in tests; exact-int one-row contract honoured (`replay.py:59-60`);
≤50 MB enforced by construction with tests; versioned ZIPs + registry.
`[MEASURED-S]` synthetic package: check_package zero member exceptions,
10.6 ms/row. **Gaps:** real scored ZIP never replayed locally `[UNKNOWN H4/H6]`;
pickle-backed kinds depend on server honouring pinned sklearn 1.9.1 `[UNKNOWN Q6]`;
never-raise fallback (kept by user decision) can mask partial failures —
detectable only via `check_package.py` member-exception counts. B1 step 1
closes H4/H6; nothing in E requires redesign unless B1 implicates it.

## F. Mission-status map (brief §2–§8, §12) and next actions

| Brief item | Artifact | Status |
|---|---|---|
| Architecture + methodology (§2) | `PHASE1_INVESTIGATION_REPORT.md`, `ARCHITECTURE.md` | **Done** |
| Root-cause analysis (§3) | this file | **Done (synthetic-bounded)**; real confirmation = B1 |
| Baselines (§4) | `benchmark_baselines.py` | Synthetic done `[MEASURED-S]`; real pending user B1 |
| FE/FS experiments (§5) | `benchmark_feature_selection.py`, GA v3 | Synthetic done; stability/confirmation-split design = Phase 3 proposal |
| Robust learning (§6) | `shift.py`, `benchmark_distribution_shift.py` | Opt-ins implemented + synthetic-tested; real A/B pending B2 |
| Metric optimisation (§7) | hard-score optimisers throughout; shrinkage flags | Implemented opt-in; nested offset validation = Phase 3 proposal |
| Experiment framework (§8) | `experiment.py` ledger wired into pipeline+monolith | **Done**; `best_by_validation` leaderboard helper exists |
| Roadmap (§9) | `EXPERIMENT_PROTOCOL_B2.md`, Phase-1 report §8 | **Done** (Phases: B1 → B2 arms → targeted methods → final) |

**Proposed next actions (approval-gated, in order):**
1. **User runs B1** (real data): `git lfs pull`; `check_package.py` on scored
   ZIP; `analyze_shift.py` real; `benchmark_baselines.py --data real`; report
   scored-ZIP identity. *Unlocks H1/H2/H4/H5/H6 discrimination.*
2. **User runs pre-registered B2 arms** (Arm 0 → Arm 1 → contingent 2/3;
   frozen keep-criteria in protocol §3.5).
3. **Small honesty fixes (need approval to code):** (a) record which fold scheme
   meta-CV actually used instead of silent fallback (F5/W6); (b) fail-loud
   ledger append in training context (F8/W11 — training only, package
   fallback untouched); (c) add Wasserstein to `analyze_shift.py`
   (diagnostic-only).
4. **Phase-3 method proposals** (paper verification first, per contract):
   nested-confirmation GA fitness; stability-selected masks; ordinal member.

*No methodology code changed for this analysis. Synthetic results are labelled
and must not be read as real-data evidence.*

## Post-approval honesty fixes (implemented, defaults unchanged)

User-approved diagnostics-only increment (no methodology/default changes;
package never-raise fallback untouched):

- **W6 fixed:** `evaluate_combiners` (`src/combiner.py`) now records
  `fold_scheme` ∈ {`grouped`, `stratified`,
  `stratified_fallback_grouped_failed`, `stratified_fallback_invalid_groups`}
  in every candidate's result dict and prints it. Fallback behaviour itself
  is unchanged — it is no longer silent.
- **W11 fixed:** ledger append failures now raise `RuntimeError` in both
  training paths (`src/pipeline.py` stage_final, `src/train.py` monolith)
  with the ledger path in the message. Package/ZIP are already written at
  that point by design; the run is explicitly marked NOT recorded.
- **Wasserstein added** to `scripts/analyze_shift.py`: `_wasserstein`
  helper + `wasserstein_max_over_regimes_top` /
  `wasserstein_median_all_features` in JSON and MD outputs (synthetic smoke:
  median 0.369, top f85 1.246 — synthetic only).

Verified: new `test_wasserstein_and_fold_scheme_recording` PASS;
`test_regime_grouped_combiner_selection`, `test_combiner_framework_and_package_parity`,
`test_experiment_ledger_and_validation_utils` PASS;
`test_stepwise_pipeline_checkpoint_reuse` PASS (195 s) and
`test_end_to_end_quick_package` PASS (461 s) through the fail-loud ledger path.
Next: user B1 local diagnostics (reported "soon"), then pre-registered B2 arms.
