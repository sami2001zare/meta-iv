# Next-cycle plan (Checkpoint B proposal — approval required before implementation)

Scope set by user: (1) multi-objective feature selection under **equal
validation protocols and equal compute budgets**; (2) a serious per-model
evaluation + tuning system (no new model names); (3) nested validation
architecture. ANFIS / Type-2 fuzzy / AIS: **skipped** (agreed). Soft-track
item (FCM/TSK/ELM restart) conflicts with just-closed track evidence —
decision requested in §4. B1 real-data diagnostics remain the gate for all
real-data runs; synthetic phases can proceed now.

Terminology correction on "feature-selection leakage": audit found **no
holdout leakage** (GA runs inside train80). The defects are adaptive
overfitting of one fixed fitness split (F2), same-mixture fitness (F1),
and same-OOF compounding (F3) — `PHASE1_INVESTIGATION_REPORT.md` §4.
This plan fixes those; it does not fix a leakage that isn't there.

---

## 1. Feature-selection arena (equal protocol, equal budget)

**Harness:** `scripts/benchmark_feature_arena.py` (to implement), extending
the evaluator pattern of `benchmark_feature_selection.py`. All iterative
selectors share: identical INNER-A grouped fitness partitions (≥3
pseudo-regime-grouped partitions of train80), identical proxy evaluator
(fast LightGBM, official hard-label score, fixed rows 50k/20k pattern),
identical **unique-mask fit budget B** (default 2,000; counted via cache —
the same accounting as the GA's fitness cache), identical seeds ×3.
Deterministic filters/embeddeds consume no proxy fits; they are charged
wall-clock seconds, reported alongside fits, and swept over mask sizes.

**Objectives per mask** (computed on INNER-A partitions):
maximize official score · minimize |mask| · minimize variation across
partitions (report std **and** worst-partition score). Multi-objective
methods keep Pareto archives; scalar methods optimise the pre-registered
penalised form `score − a·(|mask|/d) − b·std` with (a,b) ∈ {(0,0),
(0.02,0), (0,0.5)} reported as separate arms — no per-method tuning after
seeing results.

| Method | Implementation sketch | Budget note |
|---|---|---|
| Memetic GA (incumbent v3) | existing `optimize_feature_mask` + polish, scalarised arms | fits counted by cache |
| NSGA-II (binary mask) | nondominated sort + crowding distance, tournament, uniform crossover + bitflip; pop 24, gens from budget | archive = Pareto front |
| Binary DE | continuous DE (rand/1/bin) decoded at 0.5 — disclosed threshold variant | fits counted |
| Binary PSO | velocity → sigmoid flip probability (Kennedy–Eberhart) | fits counted |
| Simulated annealing | single mask, geometric cooling, proposal = random k-flips (k adapted) | fits counted |
| SFFS | forward–backward floating with proxy fits; starts empty | **fit-hungry**: at B=2000 only ~5 forward steps at d≈374 fit — included capped, incompleteness reported honestly (expected weak) |
| mRMR | mutual-information relevance − redundancy (greedy), deterministic | size sweep k∈{50,100,200,incumbent} |
| Boruta | simplified: ExtraTrees importance vs permuted shadow features, iterative confirmed/rejected (disclosed simplification of Boruta et al.; no new dep) | charged in seconds + RF fits |
| L1 / Elastic-Net embedded | logistic EN path on scaled candidates; masks at inner-CV λ | deterministic given λ grid |
| Stability selection | subsample (50%) × 100 reps of L1 (and/or GA-frequency variant); keep freq ≥ {0.6, 0.8} | reps counted separately |

**Finalist rule (pre-registered):** per method, from its Pareto archive pick
the mask with best INNER-A grouped score subject to |mask| ≤ incumbent GA
mask size. **One** confirmation evaluation on untouched INNER-B (grouped
split never used by any selector) + downstream grouped-OOF ensemble score
(full members, stage-4/5 machinery) is the ultimate judge. A challenger
replaces the GA mask only if it beats it by ≥ +0.002 on *both* confirmation
and downstream grouped yardstick (seed-7 replication). Reported per method:
Pareto front, hypervolume (3-objective, normalised), mask Jaccard stability
across seeds/partitions, fits + seconds.

**Sequence:** synthetic gate (existing suites) → implement → real arena
after B1. Expected cost driver: B × proxy-fit seconds; measure proxy-fit
time on first run and scale B to a wall-clock cap (pre-registered cap per
method, identical seconds as secondary fairness axis).

## 2. Model evaluation & tuning system

**Harness:** `scripts/evaluate_models.py` (to implement). Outer protocol:
grouped 3-fold OOF on train80 (primary) + random 3-fold (secondary,
non-decisive). Tuning strictly inner: Optuna TPE, **equal 30-trial budget
per family**, inner objective = official score on a grouped inner split of
the training part. (Optuna is a new training-only dependency — pin in
`requirements-training.txt` + `environment.yml`, never in
`submission/requirements.txt`; approval requested.)

**Families & spaces (stage 1):** LightGBM (leaves, depth, min_child, lr,
estimators via lr-rounds tradeoff, feature/bagging fractions, λ1/λ2,
class_weight), XGBoost (analogous), CatBoost (depth, lr, iterations, l2,
class weights), ExtraTrees (depth, min_leaf, max_features, class_weight),
LogReg (C, penalty l1/l2/elasticnet, class_weight), FM (factors, lr,
epochs w/ internal early stop, wd), EBM (bins, cycles, lr, pairs), distilled
TabPFN/TabICL students (evaluate as-is; teachers unavailable in sandbox —
flagged limitation, no tuning until user runs teachers locally).

**Metrics per model (the user's table, operationalised):** official score,
macro-F1, hard-label AUC (per-class too), MCC, per-class precision/recall
(+F1), confusion matrix, log-loss, multiclass Brier `mean Σ_c (p_c−y_c)²`,
train–validation gap (inner-train fit scored on its own train vs inner
val), worst-group + mean-group scores (`validation.worst_group_summary`),
prediction correlation (pairwise agreement + Pearson of hard codes across
models' OOF), runtime (fit/predict s), memory (tracemalloc peak — Python
allocations only; native GBDT RSS not captured, disclosed) + payload bytes
via existing `convert_member` where wired. Output:
`reports/model_evaluation.{json,md}` + one ledger row per model×config.

**Class-weighting sub-experiment (designed, equal protocol):** for the four
flagship GBDT/linear families × {balanced, none, sqrt-balanced} at default
and tuned params: grouped OOF official score, log-loss/Brier, predicted
prevalence vs true prevalence per class, minority false-positive share.
Question pre-registered: *is balanced weighting hurting calibration /
over-predicting minorities for this metric?* Keep per-family weighting =
whichever wins grouped OOF log-loss+score jointly (score primary).

## 3. Nested architecture (user diagram → concrete mapping)

| Level | Implementation | Status |
|---|---|---|
| Inner folds (train80) | FS arena INNER-A fitness + INNER-B confirmation; Optuna inner grouped split | GA fitness currently single random split → arena replaces |
| OOF (train80) | member comparison, ensemble/meta-CV, calibration | exists (stage 4/5); **offsets must become nested**: tune on inner-OOF folds, judge on outer grouped OOF (fixes F3) — protocol change proposed, code after approval |
| Untouched final holdout (last 20%) | **one** evaluation after freeze | currently evaluated every stage-6 run; becomes freeze-gated by protocol (read once per frozen candidate; refit-100% package unchanged) |
| Leaderboard | future-period truth | unchanged |

Pseudo-regimes remain proxies, never periods — every grouped claim carries
that caveat (sensitivity re-clustering stays mandatory).

## 4. Soft-track contradiction — decision required

Just-closed evidence: FCM collapsed (PC=1/k, all m/dim variants); ELM
failed two pre-registered transfer gates. Restarting FCM/ELM contradicts
those kills. TSK neuro-fuzzy was never piloted (low-dim cluster-induced
rules only feasible form). Options in the approval ask: keep track closed
(recommended); TSK-only pilot under fresh pre-registration; revive all
three (not recommended — would need to explain away two falsified gates).
Agreed skips (ANFIS/Type-2/AIS) stay skipped regardless.

## 5. Sequencing & approval requested

- **Phase A (now, synthetic):** implement arena + evaluation harnesses;
  synthetic gates with equal budgets; no pipeline/default changes.
- **Phase B (after your B1 local runs):** real arena + real tuning
  (Optuna 30×8 inner fits — cost measured on first family, then capped).
- **Phase C:** integration decisions (mask replacement, tuned defaults,
  nested offsets) — each only via criteria + your approval.

Approvals requested: (i) Phase A scope; (ii) Optuna training-only
dependency; (iii) soft-track disposition per §4.
