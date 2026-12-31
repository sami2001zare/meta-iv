# Runbook: data verification → submission investigation → shift-robust validation

Status: 2026-12-31. Branch `arena/b8f5951a-meta-iv`.
Data file: **`data/train_benchmark_2.csv`** (CSV is now the default everywhere;
parquet is still accepted if it is a real object — an LFS pointer is rejected
with an explicit error by `src/data.py`).

Nothing here adds metaheuristics, GA generations, ensemble members, or tunes on
the random holdout. The pre-registered keep-criteria in
`docs/EXPERIMENT_PROTOCOL_B2.md` remain the adoption gate.

## 0. Drop the CSV in place and verify (30 s)

```bash
cp /path/to/your/train_benchmark_2.csv data/train_benchmark_2.csv
python scripts/verify_data.py
```

`verify_data.py` prints the resolved path, row/feature counts, label
fractions and a content hash, and writes `reports/data_verification.json`.
Every other command reads the same resolver, so this is exactly what they
will see. Expected: ~316k rows × 117 features, `label` in {-1, 0, 1}.

## 1. Investigate the exact scored submission (H1: serving bug vs shift) — DO FIRST

This is the decisive test and answers "is the 0.4268 a serving failure or a
distribution-shift failure".

```bash
# a) the exact ZIP that produced the leaderboard score (put it in submissions/)
python scripts/check_submission.py --package submissions/<SCORED>.zip --rows tail --n-rows 5000

# b) the current local bundle (submission/ dir) for comparison
python scripts/check_submission.py --package submission --rows tail --n-rows 5000
```

`check_submission.py` records the package identity (sha256, manifest
fingerprint, registry rows) and then runs the full `check_package.py` replay
(one-row windows, per-member exception counts, official metric, per-regime
breakdown). Verdict logic:

| observation | conclusion | next |
|---|---|---|
| any member exception > 0 | **serving bug** — rows silently fell back to majority | fix the failing member/transform before anything else |
| score ≥ ~0.55 on training-file rows, no exceptions | package works; **the hidden gap is distribution shift** | go to §2–§4 |
| score poor even on training rows, no exceptions | **bundle/transform mismatch** | compare per-member predictions vs in-memory estimators |

## 2. Compare simple vs complex models under held-out pseudo-regimes

Answers "does the complexity pay for itself when regimes are unseen".

```bash
python scripts/simple_vs_complex.py --quick    # ~1 min smoke
python scripts/simple_vs_complex.py            # full: 120k rows, 11 families
```

Read `reports/simple_vs_complex.md`. Interpretation:
- best linear within ~0.005 of `lgbm_a` on `mean_group` → complexity buys
  little; a simpler/regularised stack is defensible;
- `lgbm_a` much better → the signal is genuinely nonlinear;
- a wide `random`-vs-`unseen` gap for any model is the optimism to stop
  trusting.

## 3. Class-offset shrinkage lab (the `--offset-shrink` question)

```bash
python scripts/offset_shrinkage_lab.py --quick     # fast smoke
python scripts/offset_shrinkage_lab.py \
    --data data/train_benchmark_2.csv --members lgbm_a,lgbm_b,histgb,logreg,lda,centroid_knn
```

Read `reports/offset_shrinkage_lab.md`. The current default is
`--offset-shrink 1.0` (offsets tuned on full random OOF, no inner CV);
the grid is `offset_shrink ∈ {0, 0.25, 0.5, 0.75, 1.0}` ×
`weight_shrink ∈ {0, 0.5, 1}` under three protocols (unseen-regime clusters,
random holdout for contrast, prior-shifted unseen rows). The decision uses the
unseen-regime columns, never the holdout.

## 4. Pre-registered B1/B2 arms (one variable per arm)

Commands are generated and pre-registered in `scripts/run_b2_arms.py`:

```bash
python scripts/run_b2_arms.py plan     # print the exact commands (runs nothing)
python scripts/run_b2_arms.py run --tag b1_a0.5
python scripts/run_b2_arms.py run --tag b2_grouped_s42
python scripts/run_b2_arms.py criteria # arm table after the runs
```

- **B1** (offset shrink): `b1_a1.0, b1_a0.5, b1_a0.25, b1_a0.0` — all pinned
  to `--oof-grouped`, seed 42, one variable (offset scale).
- **B2** (grouped validation): `b2_base_s42` vs `b2_grouped_s42`, and the
  same pair at seed 7.

Adoption gate (`docs/EXPERIMENT_PROTOCOL_B2.md`): adopt `--oof-grouped` iff
mean-group official score improves ≥ **+0.002** **and** worst-group does not
degrade > **0.005**, on seed 42 and replicated on seed 7. |Δ| < 0.002 is
inconclusive → keep defaults. The random holdout is never decisive.

## 5. Only after 1–4

Produce the submission with the arm that passed the gate (`python -m
src.pipeline all`, no `--no-zip`), then re-run §1(b) on the new ZIP before
uploading. Keep the never-raise majority fallback in `submission/model.py`.
