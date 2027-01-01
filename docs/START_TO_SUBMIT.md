# Start → Submit: the full checklist (Windows PowerShell + Linux/macOS)

One page, in order. Nothing here adds metaheuristics, ensemble members,
deeper nets, or tunes on the random holdout — those are on your STOP list.
The adoption gate for `--oof-grouped` stays the pre-registered keep-criteria
in `docs/EXPERIMENT_PROTOCOL_B2.md`.

**Where to run:** your own machine (the training box). The sandbox has no
real data file, and pickled members are version-sensitive, so the final
package must be built in the pinned env (`environment.yml`).

---

## Step 0 — Environment (once)

```powershell
# Option A: conda (recommended; includes xgboost + catboost pins)
conda env create -f environment.yml
conda activate meta-iv
conda env update -n meta-iv -f environment.yml     # only if env already existed
python -c "import xgboost, catboost, lightgbm, sklearn; print('ok')"
```

```bash
# Option B: plain venv, Python 3.12 (matched by the package pins)
python -m venv .venv
.venv/bin/pip install -r requirements-training.txt
```

Check: `python -c "import numpy, pandas, sklearn, lightgbm, xgboost; print('env ok')"`

If `python` is not on PATH: use `python3` (Linux/macOS) or `py` (Windows).

---

## Step 1 — Put the CSV in place and verify it (30 s)

The pipeline reads **`data/train_benchmark_2.csv`** by default now
(parquet is still accepted if it is a real object; the 134-byte Git-LFS
pointer is rejected with an explicit error).

```bash
cp /path/to/your/train_benchmark_2.csv data/train_benchmark_2.csv
python scripts/verify_data.py
```

Expect: ~316,000 rows × 117 features, `label` fractions near
-1 ≈ 37%, 0 ≈ 35%, 1 ≈ 28%. If `verify_data.py` errors, do **not** continue
— fix the file path/name first (the error names the resolved path it tried).

Writes `reports/data_verification.json`.

---

## Step 2 — Investigate the scored submission FIRST (the decisive test)

This answers "is 0.4268 a serving bug or distribution shift?" — and it is
the one thing that must run before any modelling decision.

```bash
# the exact ZIP that produced the leaderboard score (copy it into submissions/)
python scripts/check_submission.py --package submissions/<SCORED>.zip --rows tail --n-rows 5000

# the local bundle for comparison (only if you have a built submission/)
python scripts/check_submission.py --package submission --rows tail --n-rows 5000
```

Read the VERDICT line:

| Verdict | Meaning | Next |
|---|---|---|
| `SERVING BUG SUSPECT` (exceptions > 0) | rows silently fell back to majority | fix the failing member/transform first; nothing else matters until this is clean |
| score ≥ ~0.55 on training rows, no exceptions | package works; hidden gap is **distribution shift** | continue to Steps 3–5 |
| poor score, no exceptions | bundle/transform mismatch | compare per-member predictions to in-memory estimators |

Saved to `reports/submission_check_<name>.json` (package sha256, manifest
fingerprint, registry context).

Also run the shift diagnostics (B1 pack):

```bash
python scripts/analyze_shift.py --out-dir reports_shift
python scripts/simple_vs_complex.py --quick
python scripts/offset_shrinkage_lab.py --quick
```

These read the CSV by default. Results: `reports_shift/shift_analysis.json`,
`reports/simple_vs_complex.{json,md}`, `reports/offset_shrinkage_lab.{json,md}`.

---

## Step 3 — One quick end-to-end smoke run (10–20 min, proves the wiring)

Uses the synthetic `--quick` path on your real file with tiny budgets; it
writes to separate dirs so it never touches your real checkpoints.

```bash
python -m src.pipeline all --quick --work-dir work_smoke --reports reports_smoke --no-zip
```

Check `reports_smoke/logs/step_*.log` end with `status=OK` and
`reports_smoke/final_summary.json` exists. Delete `work_smoke/` after.

---

## Step 4 — Pre-registered B1/B2 arms (one variable per arm)

Pick **one preset** (`--preset server` = 2-core budget, or `--preset
workstation` = all cores + larger caps) and use it for every arm. Defaults:
seed 42, 13 members, `--combiner auto`, `--shift-weighting none`,
`--final-fit full`, full member level (never `--quick` for decision runs).

```bash
# set --preset/--n-jobs ONCE; they are appended to every arm identically
python scripts/run_b2_arms.py plan --preset server    # prints exact commands, runs nothing
python scripts/run_b2_arms.py list

# Arm 0 baseline (random OOF folds), then Arm 1 (--oof-grouped only)
python scripts/run_b2_arms.py run --tag b2_base_s42    --preset server
python scripts/run_b2_arms.py run --tag b2_grouped_s42 --preset server
python scripts/run_b2_arms.py run --tag b2_base_s7     --preset server
python scripts/run_b2_arms.py run --tag b2_grouped_s7  --preset server

# B1 offset-shrink arms (one variable: the offset scale)
python scripts/run_b2_arms.py run --tag b1_a0.5        --preset server
python scripts/run_b2_arms.py run --tag b1_a0.25       --preset server
python scripts/run_b2_arms.py run --tag b1_a0.0        --preset server

python scripts/run_b2_arms.py criteria       # table of what each arm produced
```

On a multicore box use `--preset workstation --n-jobs 8` on every arm
(e.g. `python scripts/run_b2_arms.py run --tag b2_base_s42 --preset workstation --n-jobs 8`).
The preset/cores are appended after each arm's fixed flags, so they can
never replace a variable under test.

Each arm writes to its own `work/arms/<tag>/` and `reports/b2_arms/<tag>/`,
so nothing overwrites anything between arms.

### What the arms mean for the decision

- **B2 keep-criteria (pre-registered, unchanged):** adopt `--oof-grouped`
  iff mean-group official score improves ≥ **+0.002** **and** worst-group
  does not degrade > **0.005**, on seed 42, replicated at seed 7.
  |Δ| < 0.002 → inconclusive → keep defaults. The random holdout never
  decides.
- **B1 offset-shrink:** adopt a smaller `--offset-shrink` only if the
  unseen-regime columns in `reports/offset_shrinkage_lab.md` show the same
  direction and it passes the same thresholds.

**You already have `--offset-shrink` and `--oof-grouped` implemented —
this step only decides whether either becomes the default.** A default
change requires the keep-criteria **and** your explicit approval (per the
protocol; the assistant will not flip a default on its own).

---

## Step 5 — Build the submission (only after Steps 2–4)

With the chosen settings (examples — use the arm that passed the gate):

```bash
# current defaults (if no arm passed the gate)
python -m src.pipeline all --preset server

# or, if --oof-grouped passed the gate and you approved it
python -m src.pipeline all --preset server --oof-grouped
```

This runs stages 1–6, reusing `work/` checkpoints; `--force` on the stage
you want rebuilt. It writes:

- `submission/` — `manifest.json`, `model.py`, `requirements.txt`,
  `artifacts/bundle.joblib` (the package directory)
- `submissions/metaiv_b2_<ts>_seed42_full_<N>members_<combiner>_<fp>.zip`
  and `submissions/INDEX.md` / `runs.jsonl` (versioned ZIP + registry)

### Already ran the pipeline but need the ZIP (built with `--no-zip`, or renamed)?

The ZIP is just the four package files at the root of an archive — build it
from the existing `submission/` dir without retraining:

```bash
python scripts/make_zip.py                       # submissions/metaiv_b2_<ts>_...zip
python scripts/make_zip.py --name Jang.zip       # submissions/Jang.zip
python scripts/make_zip.py --out "C:/Users/You/Desktop/Jang.zip"
```

`make_zip.py` refuses if `submission/artifacts/bundle.joblib` is missing
(build the package first) and re-checks the 50 MB cap. (Manual equivalent:

```bash
cd submission && zip -r ../my_submission.zip manifest.json model.py requirements.txt artifacts
```
on Windows PowerShell: `Compress-Archive -Path manifest.json,model.py,requirements.txt,artifacts -DestinationPath ..\my_submission.zip`
— keep the four entries at the archive root, not inside a folder.)

Sanity checks on the output:

```bash
# 1. packaged model works on your own data rows (same script as Step 2)
python scripts/check_submission.py --package submissions/<new>.zip --rows tail --n-rows 5000

# 2. the official-style local replay (last 20% of the shuffled file)
python ea_sdk/replay.py --package submission --data data/train_benchmark_2.csv
```

Both are local checks only; they never predict the hidden score.

---

## Step 6 — Upload

Upload the versioned ZIP from `submissions/` (files at ZIP root) to the
course Leaderboard web app with your personal token. Record the ZIP name
next to the leaderboard score so the next investigation has the identity
(it is also in `submissions/INDEX.md`).

---

## If something goes wrong

| Symptom | Fix |
|---|---|
| `No training data found ... data/train_benchmark_2.csv` | CSV not in `data/` yet, or wrong filename — `ls data/`; the error names the path it tried |
| `... is a Git-LFS pointer, not the parquet object` | `git lfs pull`, or use the CSV (default) |
| `ModuleNotFoundError: xgboost / catboost / lightgbm` | wrong env: `conda activate meta-iv` (or install `requirements-training.txt`) |
| `No checkpoint meta in work` | run the earlier stage, or just `python -m src.pipeline all` |
| `Data file content differs from step-2 checkpoint` | CSV changed since stage 2 — rerun from step 2 (`--force`) |
| Pipeline stage is slow | step 3 (GA) / step 4 (OOF) / step 6 (final fits): use `--preset workstation`, or `--quick` for a smoke-only run |
| Package check says exceptions | read the first `[first <kind> exception]` line; that member is failing on real rows |

---

## Order at a glance

```
env → CSV in data/ + verify_data.py
    → check_submission.py on the SCORED zip   (decisive: serving bug or shift?)
    → smoke run --quick
    → B1/B2 arms (one variable each) + criteria
    → pipeline all with the winning settings
    → check_submission.py on the new zip + ea_sdk/replay.py
    → upload zip to the leaderboard
```

Rule of thumb: **never decide anything from the random holdout alone**;
use the unseen-regime columns and the pre-registered thresholds.
