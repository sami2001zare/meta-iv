# Pre-registration: B1 diagnostics + B2 grouped-validation experiment

**Status:** PRE-REGISTERED before any real-data result was seen.
**Approved by user:** B1 (local diagnostics) + B2 design pre-registration;
package fallback policy = keep never-raise (see §5).
**Code base:** `ee7c0fd` on `arena/bdb1fd8d-meta-iv`. Defaults unchanged by
this document. **No methodology code changes are authorised by this
protocol** — any default flip afterwards requires the keep-criteria in §3.5
**and** a fresh user approval (contract §10).

Verified facts this protocol rests on (re-checked in source at `ee7c0fd`):
official metric = 0.5·hard-one-hot-OvR-AUC + 0.5·MacroF1
(`ea_sdk/metrics.py:28-45`, absent truth class → AUC 0.5); evaluator feeds
independent one-row windows (`ea_sdk/replay.py:59-60`); stage-5 combiner
selection already uses regime-grouped meta-CV and saves per-kind
`combiner_evaluation` cv_scores (`src/pipeline.py:599-649`); stage-6
`holdout_eval.json → ensemble` is the full SDK `evaluate()` dict including
per-class precision/recall/F1, per-class AUC, MCC, confusion matrix
(`src/pipeline.py:761-769`); every completed stage-6 run appends one line
to `reports/experiments.jsonl` (`src/pipeline.py:951-980`, git commit
auto-detected; append failure is silently swallowed — verify growth).

Synthetic prior evidence (seed 7, `scripts/benchmark_grouped_validation.py`):
pseudo-regime grouped OOF ranks true unseen-regime transfer better than
random OOF (Spearman ρ 0.714 vs 0.314, oracle-group ceiling 0.829) but both
are optimistic in absolute terms (+0.41/+0.43 mean gap). Grouped numbers are
therefore a *selection* signal, never an expected test score.

---

## 1. B1 — real-data diagnostic pack (user, local machine)

Run in order; paste back the listed outputs. Real file check first:
`data/train_benchmark_2.csv` must be the real organizer CSV (~700 MB of
text, ~316k rows x 117 features), **not** the 134-byte parquet LFS
pointer (the 248,093,781-byte figure is the parquet object's size).
`python scripts/verify_data.py` checks this.

```bash
git lfs pull
python scripts/check_package.py --package <PATH-TO-SCORED-ZIP> \
    --data data/train_benchmark_2.csv --rows tail --n-rows 5000
python scripts/analyze_shift.py --data data/train_benchmark_2.csv \
    --out-dir reports_shift            # defaults: seed 42, 16 clusters
python scripts/benchmark_baselines.py --data real --seed 7
```

Return: (a) check_package JSON — `member_exceptions`, prediction counts,
score, per-regime verdict; (b) `reports_shift/shift_analysis.json`
(prevalence per pseudo-regime, top-PSI features); (c) baselines table
(random / grouped_clusters / transfer columns); (d) **identity of the
scored ZIP** (filename/date — the one that produced 0.4268).

| B1 outcome | Interpretation |
|---|---|
| `member_exceptions` non-empty or fallback-dominated predictions | **H4 supported** (partial serving failure). Priority becomes serving/env fix, *not* modelling. Package code changes need fresh approval |
| Exceptions empty, sane predictions on training tail | Serving OK on real data → H4 weakened; shift hypotheses (H1/H2/H3/H5) remain |
| Scored ZIP predates the regime-grouped combiner (`624c49b`) or differs from current default recipe | **H6 supported** (stale submission). B2 still valid, but "collapse" baseline must be reinterpreted |
| Large prevalence spread + top-PSI features concentrated | H1/H5 plausible; offset/vintage sensitivity (H2) becomes the priority arm |
| Pseudo-regimes near-homogeneous (low PSI, flat prevalence) | Judge in §3.4 is weak → B2 decision authority downgraded; re-cluster sensitivity (§3.4) becomes mandatory, not optional |

## 2. B2 — hypotheses

- **H-B2a:** Selecting/training under pseudo-regime-grouped OOF produces a
  combined predictor that scores better on *held-out pseudo-regimes* than
  the current random-OOF protocol, at equal everything else.
- **H-B2b (contingent):** Shrinking tuned offsets (factor 0.5) and/or
  ensemble weights toward neutral improves held-out-regime score
  (offsets/weights are tuned at training prevalence — H2).
- **H-B2c (contingent):** Regime-grouped GA feature fitness selects masks
  that generalise to held-out regimes better than single-random-split
  fitness (H3).

## 3. B2 — design (one variable per arm, sequential)

Fixed across all arms: preset (**choose once**: `server` or `workstation`;
must be identical for every arm), seed 42 primary, members = 13 defaults,
`combiner=auto`, `shift_weighting=none`, `final_fit=full`, full member
level (never `--quick` for decision runs). Stages 2–3 checkpoints are
reused; only stages from the changed variable onward recompute
(fingerprints enforce this; add `--force` to a stage only if its
checkpoint is stale-wrong, and note it).

```bash
# Arm 0 — baseline (current defaults)
python scripts/step4_oof_disagreement.py <PRESET> --seed 42
python scripts/step5_ensemble_weights.py <PRESET> --seed 42
python scripts/step6_final_package.py  <PRESET> --seed 42

# Arm 1 — ONLY --oof-grouped changes (starts at stage 4)
python scripts/step4_oof_disagreement.py <PRESET> --seed 42 --oof-grouped
python scripts/step5_ensemble_weights.py <PRESET> --seed 42 --oof-grouped
python scripts/step6_final_package.py  <PRESET> --seed 42 --oof-grouped

# Arm 2 (only if §2 H-B2b activated after Arm 1) — ONLY --offset-shrink 0.5
# Arm 3 (only if activated) — ONLY --ga-regime-grouped (starts at stage 3,
#         then stages 4-6 with Arm-1/Arm-2 settings frozen per decision)
```

After **each** arm: (1) confirm `reports/experiments.jsonl` grew by one
line; (2) copy `reports/final_summary.json`, `reports/disagreement.json`,
`work/holdout_eval.json`, `work/ensemble_weights.json` and
`reports/experiments.jsonl` into `runs/arm<N>_<flags>/` — `reports/` and
`work/` are overwritten by the next arm, and un-copied evidence is lost.

### 3.4 Judging (common yardstick, computed identically for every arm)

Primary (decisive): from each arm's **stored OOF probabilities** +
fitted weights/offsets, compute per-group official score with
`src.validation.grouped_holdout_scores` / `worst_group_summary` over the
same pseudo-regime labels, and a sensitivity repeat with a different
clustering seed / cluster count (guards the circularity of judging a
grouping by itself). Report mean-group and worst-group score + worst-group
MCC. **Secondary (reported, never decisive):** random last-20% holdout
from `holdout_eval.json` (score, AUC, MacroF1, MCC, per-class P/R/F1) —
same-mixture, known misleading under shift (risk B9). Also report:
chosen combiner kind + its meta-CV cv_score (note: cv_scores across
random-OOF vs grouped-OOF arms are *not* strictly comparable — different
OOF distributions; treat as diagnostics, not the yardstick), offsets,
weights, package size (MB), ZIP name, wall-clock per stage.

### 3.5 Pre-registered keep-criteria (fixed before results)

- **Adopt `--oof-grouped` as default** iff Arm 1 beats Arm 0 on the
  primary yardstick by **≥ +0.002** mean-group official score **and**
  worst-group score does not degrade by **> 0.005**, on seed 42, **and**
  the direction replicates on seed 7 (same commands, `--seed 7`).
- Arm 2 / Arm 3 adoption: same thresholds against the then-current
  champion, one variable at a time.
- |Δ| < 0.002 → **inconclusive**: run the seed-7 replicate; if still
  < 0.002, keep current defaults (no default flip on noise).
- A win visible only in the secondary (random-holdout) metrics does
  **not** count. Any criterion failure = keep defaults, record in ledger.

### 3.6 Risks / limitations declared in advance

Pseudo-regimes (KMeans clusters) are a proxy for the true future period —
grouped gains may not transfer to the hidden period; grouped OOF remains
optimistic in absolute terms (synthetic +0.41); judging with the same
clusters used for training-grouping is partially circular (mitigated by
the sensitivity re-clustering); real-data compute time is unknown until
Arm 0 runs (record per-stage timings from logs/ledger).

## 4. What happens on receipt of B1+B2 evidence

I will (a) analyse B1 against the §1 decision table, (b) score B2 arms
against §3.5 exactly as written, (c) report both with measured numbers,
per-class metrics and limitations (Checkpoint E), and (d) implement a
default change **only** if a keep-criterion is met **and** the user
approves that specific change. Synthetic results are never presented as
real-data evidence.

## 5. Fallback decision (recorded)

User decision: **keep** the never-raise majority fallback in
`submission/model.py:383-384`. Rationale accepted: the evaluator gives no
retry channel, so a raised exception risks a zero/garbled submission,
while failures remain externally observable via `check_package.py`.
Revisit only if B1 shows fallback-dominated predictions on the scored ZIP.
