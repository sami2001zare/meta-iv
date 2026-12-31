# Architecture & verification audit (Phase 1)

Verified against the code at `a5c2228` (not just the docs). Statements
marked **Verified** were checked in the cited file; **Discrepancy**
means docs and code disagree.

## Contract (verified)

- Task: 3-class, labels `-1` stop-first / `0` neither barrier within
  the window / `1` target-first, from a hypothetical long entry
  (`README.md`). Rows originate from 5-minute bars but are shuffled;
  no `time`/`row_id`/OHLCV; `lookback=1`; hidden test is a **separate
  time period, split before shuffling** (README, Validation section).
- Evaluator (`ea_sdk/replay.py`): loads package via manifest
  entrypoint `model:Model`, calls `reset(seed)`, then per row
  `update(one-row DataFrame, positional_index)`, validates int in
  {-1,0,1}. 52,908 hidden rows, no warm-up.
- Metric (`ea_sdk/metrics.py`): `score = 0.5*OvR-macro-AUC + 0.5*Macro-F1`,
  AUC computed from **hard** predictions (one-hot), MCC tie-break.
  Verified numerically: hard-AUC ≠ balanced accuracy (0.494 vs 0.326
  on random predictions); per class it is (TPR+TNR)/2 averaged.
  `src/scoring_fast.py` reproduces it exactly (tested vs SDK).

## Architecture

```mermaid
flowchart TD
    A[train_benchmark_2.csv<br/>117 features + label, shuffled] --> B[Step 2: RowFeatureBuilder<br/>fit on first 80%]
    B --> C[~374 candidate features<br/>clip/impute/abs/log/aggs/pairs]
    C --> D[Step 3: feature-mask GA v3<br/>fast-LGBM proxy, polish]
    D --> E[Step 4: member OOF<br/>StratifiedKFold, 13 default members]
    E --> F[Step 5: temperatures + combiner<br/>regime-grouped meta-CV, offsets]
    F --> G[Step 6: holdout check + final fit<br/>100% refit, 50MB-guard bundle]
    G --> H[submissions/*.zip<br/>submission/model.py + bundle.joblib]
    H --> I[Evaluator: reset + update per row]
```

```mermaid
flowchart LR
    subgraph pkg [Submission package]
        M[model.py Model] --> T[_row_features<br/>builder mirror]
        T --> S[selected_idx slice]
        S --> MB[members<br/>boosters/forest/sklearn/numpy_mlp/fm/ebm]
        MB --> CB[combiner<br/>voting/grouped/stacking + offsets]
        CB --> P[int label]
    end
```

## Module map

| Path | Role |
|---|---|
| `ea_sdk/{api,metrics,replay}.py` | Official contract: interface, metric, local replay harness |
| `src/features.py` | `RowFeatureBuilder` + `transform_array`: clip (0.1%/99.9%), median impute, missing flags, abs, signed-log, row aggregates, eta²-screened interaction products/ratios. Row-wise only |
| `src/ga.py` | Generic GA; feature-mask GA v3 (multi-density init, all-features seed, tournament 2, mutation 0.01, cache, stagnation immigrants, memetic polish); ensemble weight/offset GA |
| `src/models.py` | Member factories: 13 defaults (`lgbm_a/b/bagged/ms`, `xgboost`, `histgb`, `dlp`, `fm`, RF, ExtraTrees, `logreg`, `lda`, `centroid_knn`); opt-ins incl. `ebm`, `dlp_scarf`, `catboost`, distilled teachers |
| `src/dl.py` / `src/fm.py` / `src/ebm.py` | Pure-numpy MLP (AdamW, dropout, SCARF option, GroupDRO option) / Factorization Machine / cyclic binned EBM |
| `src/shift.py` | Opt-in shift weights: `balance`, `jtt`, `dro` (see DISTRIBUTION_SHIFT.md) |
| `src/combiner.py` | Combiner specs (ga/greedy/grouped voting, stacking LR/LGBM), `regime_groups()` KMeans pseudo-regimes, grouped meta-CV evaluation, `choose_combiner()` simplicity preference, offset tuning |
| `src/calibration.py` | Per-member temperature scaling on OOF NLL |
| `src/pipeline.py` | Resumable staged pipeline (steps 2–6), fingerprinted `work/` checkpoints (`_hash_obj` per stage) |
| `src/train.py` | Monolithic runner (equivalent flow) + `fit_member`, `convert_member`, `build_bundle`, 50 MB size-guarded writer |
| `src/naming.py` | Versioned run names, `submissions/runs.jsonl` + `INDEX.md` registry, ZIP level-9 + size guard |
| `src/scoring_fast.py` | O(n) confusion-matrix scorer, verified == SDK metric |
| `src/experiment.py`, `src/validation.py` | **New:** experiment ledger (JSONL, required-field validation); per-regime grouped scoring utilities |
| `scripts/check_package.py` | **New:** replay a submission on real rows, count swallowed per-member exceptions, per-regime scores, verdict |
| `scripts/analyze_shift.py` | **New:** within-train PSI/KS/drift/prevalence/correlation diagnostics per pseudo-regime |
| `scripts/benchmark_baselines.py` | **New:** all member families under random / grouped-cluster / transfer protocols |
| `submission/model.py` | Standalone inference: builder mirror, raw booster/forest/FM/EBM/MLP forwards, combiners + offsets, never-raises fallback |
| `tests/test_smoke.py` | 27 tests: parity (builder/package/members/combiners), GA v3+polish, stepwise checkpoint reuse, E2E quick package via evaluator replay, 50 MB cap, ledger/validation utils |

## Method as implemented

1. **Builder** fitted on first 80% of the shuffled file only; holdout (last 20%) never enters fitting (verified: `stage_features` fits on `X_raw[:val_start]`). Candidate count ~374 from 117 raw.
2. **Step 3 GA** proxy: fast `lgbm_a` trained on GA-train rows, scored on GA-val rows (both inside train80, stratified random split), fitness = official score − 2e-5×mask size; workstation pop20/gen20 + 150-eval polish; seed 42. User's run: 266/374 kept, fitness 0.6689.
3. **Step 4 OOF**: StratifiedKFold (5 workstation), each member refit per fold on selected features; optional shift weights per fold. Disagreement/oracle report.
4. **Step 5**: temperatures on OOF → tempered OOF probs → combiner candidates evaluated by **regime-grouped meta-CV** (KMeans pseudo-regimes, StratifiedGroupKFold); `choose_combiner` prefers grouped/GA/greedy within 0.002 of best; winner refit on all OOF; class offsets coordinate-tuned on the same OOF.
5. **Step 6**: members refit on train80 → scored once on last-20% holdout (same shuffled distribution — a sanity check, per README not a time holdout); final members refit on 100% (builder values refit, structure/mask/weights frozen); bundle written under 50 MB guard (compact → LZMA → value-per-MB pruning with stacking refit); ZIP registered.
6. **Inference**: reindex row by stored column names → builder mirror → `selected_idx` → per-member probs (raw boosters, manual forest traversal, numpy forwards; sklearn pickles for histgb/logreg/lda/gnb/mlp) → temperatures → combiner → log-prob + offsets → argmax. Any exception → majority-label fallback.

## Strengths (verified)

- Leakage discipline at the builder/holdout boundary; row-wise-only features enforced by construction and by the one-row contract.
- Package parity is tested through the *evaluator's own replay path* (`run_self_contained_section` with DataFrame windows), not just array calls; label parity vs in-memory ensemble asserted in E2E.
- Resumable, fingerprinted stages with explicit invalidation when config/data change; deterministic seeds throughout.
- Grouped meta-CV + simplicity preference for combiner choice; calibration; disagreement reporting; official metric reproduced exactly in O(n).
- Hard 50 MB enforcement before registration; versioned ZIP registry.

## Weaknesses & bug/risk register

Severity = impact if triggered on hidden test. "Evidence" = code-verified (V), measured synthetic (S), or hypothesis (H).

| # | Issue | Sev | Ev |
|---|---|---|---|
| B1 | `update()` swallows **all** exceptions → majority fallback, no observability at serving time. `scripts/check_package.py` detects offline only | High | V |
| B2 | `sklearn`-kind members (histgb/logreg/lda/gnb/mlp pipelines, stacking spec scalers) ship as **pickles**; version mismatch vs server env breaks them (then B1 fires). Pinned in `submission/requirements.txt` (sklearn 1.9.1 etc.) — server install behaviour unverifiable from repo | High | V/H |
| B3 | No validation estimates future-period performance except step-5 combiner grouped CV (interpolation across clusters). Member OOF, temperatures, offsets, GA fitness all use random splits of the same shuffled mixture | High | V |
| B4 | Feature-GA evaluates ~550 masks (workstation: 400 GA + 150 polish) against **one** 30k-row val split → selection overfitting to that split; builder pair-screening also used those rows' labels (fit on all train80) | Med | V |
| B5 | Temperatures fitted on all OOF rows, then meta-CV scores combiners on tempered probs → temperature leakage inflates meta-CV estimates (mild) | Low | V |
| B6 | Regime groups: KMeans fitted on all OOF rows (incl. meta-CV validation rows) over GA-selected (label-informed) features — unsupervised but transductive | Low | V |
| B7 | Ensemble weights + offsets tuned on the same OOF used to compare combiners; no nested estimate of weight/offset generalization (offsets: 2 params/250k rows = low risk; weights: moderate) | Med | V |
| B8 | Final refit recomputes builder clip/median values on 100% while mask/weights frozen from 80% context (structure frozen; intentional, small shift) | Low | V |
| B9 | Step-6 "holdout" is last 20% of shuffled file = same period; easy to misread as generalization evidence (README warns; pipeline logs it prominently) | Med | V |
| B10 | No experiment ledger linking commit/config/protocol/scores (ZIP registry exists; `work/` checkpoints overwritten). **Mitigated:** `src/experiment.py` added this round, not yet wired into pipeline | Med | V |
| B11 | Ratio interaction features (xi/xj, clipped ±100) are drift-fragile: near-zero denominators in a new period saturate them | Med | H |
| B12 | dlp/fm/ebm internal early-stopping splits are random same-period → epoch/hyper choices optimize interpolation | Low | V |
| D1 | README references missing `docs/LABELS.md`, `docs/MODEL_PACKAGE.md`, `data/train_benchmark_2.csv` (actual: parquet) — upstream template drift | Low | V |
| D2 | README "Our pipeline" paragraph predates fm/ebm/dlp_scarf/centroid_knn defaults and grouped combiner; step commands omit `--preset workstation` | Low | V |
| D3 | Root `main.py` is a leftover load-timing snippet, not pipeline entry — confusion risk only | Low | V |

## What could not be verified here

The real parquet (248 MB) is a Git LFS pointer in this sandbox;
real-data baselines, shift diagnostics, and package checks must run
in the user's environment (`git lfs pull` + conda env). Scripts for
all three exist (`benchmark_baselines.py --data real`,
`analyze_shift.py`, `check_package.py`) and are sandbox-tested on
synthetic data only. No real-data numbers are claimed in this audit.
