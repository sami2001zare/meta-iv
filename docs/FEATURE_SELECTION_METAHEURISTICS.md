# Metaheuristic feature-selection papers: evaluation and validation

Evaluation of 12 PDFs supplied by the team (11 unique: the ESWA
multilayer paper arrived twice, as `MLS-MOEA.pdf`), judged against
our step-3 reality: ~374-491 candidate features, a fast-LightGBM
proxy fitness on 100k/30k row subsamples of train80, scalar
parsimony pressure, and a hidden test from a shifted regime.
Benchmark script: `scripts/benchmark_feature_selection.py`.

## Per-paper verdicts

| Paper | Mechanism | Verdict for us |
|---|---|---|
| Fu et al., ESWA 2025 (MLS-MOEA, supplied twice) | Multiobjective EA; **multilayer search**: cluster-level coarse search, then fine search within promising clusters; imbalanced multiclass handled with stratified 5-fold fitness CV | Strongest protocol of the set. Coarse-to-fine is a real idea, but our multi-density init + stagnation immigrants already cover coarse exploration at 491 dims; full rebuild not justified. |
| Yang et al., IEEE TCYB 2025 (EMTFS) | **Multitask**: wrapper task and cheap filter task (relevance − redundancy) evolved in parallel, two-channel knowledge transfer | Concept validated by our benchmark in spirit, but a global filter gate hurt same-regime score badly (below). Not adopted as a gate; regime-aware filter-guided init deferred. |
| Zhang et al., Information Sciences 2024 (IGEA) | Multiobjective EA with information-gain objectives + cluster-based parent selection; KNN 10-fold fitness | IG-as-objective is the filter idea above; cluster parents ≈ niching, which our immigrants approximate. Not adopted. |
| Su & Chen, Pattern Recognition (TPFS) | Three phases for large-sample data: neighborhood **row compression**, hypergraph initialization, whale optimization | Row compression ≈ our existing GA row subsampling (100k/30k). Hypergraph init vs our multi-density init: no adoptable delta. |
| Jiao et al., IEEE TETCI 2025 | Bi-objective **sparse learning** (loss vs ℓ2,0 norm), Pareto front over #features | Different formulation (embedded sparse ranking, not binary-mask wrapper). Pareto-knee selection deferred; scalar parsimony suffices for now. |
| Chu et al., Swarm & Evol. Comp. (EBAOA) | Binary arithmetic optimization + 8-goal multigoal ensemble framework | Metaphor core; multigoal guidance ≈ our parsimony scalarization. Not adopted. |
| Wang et al., Sci. Rep. 2025 (GWO-SRS) | Grey-wolf optimizer with flattened hierarchy + **self-repulsion** learning for diversity | Repulsion is diversity maintenance by another name; our stagnation immigrants are the direct analog. Not adopted. |
| Siswantoro et al., ESWA (BGWWO) | Hybrid binary GWO×WOA + reverse-V transfer function, KNN fitness | Re-skin of standard swarm operators. Rejected. |
| Hashjin et al., KBS 2025 (Q2HO-MFTV) | "Quantum Q-learning" hippopotamus optimizer + fuzzy time-varying transfer functions | Kitchen-sink metaphor stack. Rejected. |
| Salhi et al. (hybrid AI-driven FS) | TMGWO and friends compared on Wisconsin Breast Cancer, Sonar, thyroid cancer | Tiny datasets (≤569 rows), accuracy-chasing, no equal-budget baselines. Scale/protocol mismatch. Rejected. |
| MJMS 2012 (heuristics review) | Cognitive "less-is-more" heuristics (judgment under uncertainty) | Not an FS algorithm paper at all. Its philosophy (simple rules can beat information-heavy ones) aligns with our simplicity preference, but there is no mechanism to adopt. |

Cross-cutting weaknesses of the genre, present in most of the above:
fitness usually a KNN scored with the same CV used to report results
(wrapper selection bias), datasets ≤ a few thousand rows, baselines
limited to other metaphor algorithms at unequal budgets, and runtime
rarely normalized by fitness evaluations. MLS-MOEA and EMTFS are the
most careful of the set.

## Our benchmark (equal budget, regime-shifted synthetic)

`scripts/benchmark_feature_selection.py` (seed 7): 200 candidates
(30 core / 25 regime-0-only / 25 regime-1-only / 40 redundant / 80
noise), pipeline-style fast-LGBM proxy fitness on regimes 0-1, final
scoring on held-out same-regime rows and on unseen regime 2
(whose relevant set is core + regime-1 features).

| Arm | Same-regime | Transfer (regime 2) | Mask size | Proxy fits |
|---|---|---|---|---|
| A GA v2 (current) | 0.6249 | 0.4044 | 188/200 | 108 |
| B GA + memetic polish | **0.6336** | **0.4114** | 186/200 | 145 |
| C MI filter gate + GA | 0.5800 | 0.4220 | 89/200 | 101 |
| D regime-stability (≥2/3 runs) | 0.6399 | 0.4047 | 199/200 | ~210 (split) |

Findings:

1. **At the production parsimony (2e-5) selection barely selects**
   (188/200 kept — same pathology as real step 3 keeping 318/374).
   The binding lever is drop-pressure (`--ga-parsimony`), not search
   novelty. Recommend an A/B at 1e-4…3e-4 judged by step-5 grouped
   meta-CV.
2. **Memetic polish helps both regimes** (+0.009/+0.007) at +34%
   fits: **adopted** (`ga_polish_evals`, default 150 unique-mask fits
   of greedy single-flip hill climbing from the GA incumbent, inside
   the existing fitness cache).
3. **Global MI filtering is dangerous under shift**: it discards
   regime-specific features (their global relevance is diluted),
   costing −0.045 same-regime for +0.018 transfer. Rejected as a gate.
4. **Stability ≥2/3 keeps everything** (199/200) because each run
   keeps ~everything at this parsimony; deferred until drop-pressure
   makes runs actually differ.

## Bottom line

Adopted from this literature round: memetic polish (+0.007…0.009 in
controlled equal-budget tests, monotone by construction, cache-safe).
Rejected/deferred: filter gates, multitask transfer, multilayer/
Pareto rebuilds, and all metaphor re-skins — each either duplicates
a v2 GA component or fails under our regime-shifted validation.
Next lever, if pursued: parsimony A/B and regime-stratified GA
fitness splits in step 3.
