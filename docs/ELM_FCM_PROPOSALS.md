# Proposals: Extreme Learning Machine member + Fuzzy C-Means regimes

**Status: PROPOSAL (Checkpoint B) — awaiting approval to implement pilots.**
Approved scope: ELM + FCM proposals first; AIS deferred (user decision).
No code implements either method yet. Main track (B1 diagnostics → B2 arms)
is unaffected and sequenced first; these pilots are opt-in only and cannot
change defaults without meeting the keep-criteria in
`EXPERIMENT_PROTOCOL_B2.md` §3.5 under the grouped yardstick.

## Verified bibliography (checked this turn; quartiles NOT asserted — verify at review)

**ELM**
1. Huang, G.-B., Zhu, Q.-Y., Siew, C.-K. "Extreme learning machine: Theory
   and applications." *Neurocomputing* 70(1–3), 489–501, 2006.
   DOI 10.1016/j.neucom.2005.12.126.
2. Huang, G.-B., Zhou, H., Ding, X., Zhang, R. "Extreme learning machine
   for regression and multiclass classification." *IEEE Transactions on
   Systems, Man, and Cybernetics, Part B* 42(2), 513–529, 2012.
   DOI 10.1109/TSMCB.2011.2168604. (Multiclass treatment used here.)

**Fuzzy C-Means**
3. Dunn, J. C. "A fuzzy relative of the ISODATA process and its use in
   detecting compact well-separated clusters." *Journal of Cybernetics*
   3(3), 32–57, 1973. DOI 10.1080/01969727308546046.
4. Bezdek, J. C. *Pattern Recognition with Fuzzy Objective Function
   Algorithms.* Plenum Press, 1981 (Springer reissue DOI
   10.1007/978-1-4757-0450-1). General m>1 formulation + alternating
   optimisation + convergence theory.
5. Bezdek, J. C., Ehrlich, R., Full, W. "FCM: The fuzzy C-means clustering
   algorithm." *Computers & Geosciences* 10(2–3), 191–203, 1984.
   DOI 10.1016/0098-3004(84)90020-7.

---

## Proposal 1 — ELM as an opt-in ensemble member (`elm`)

### Formulation (faithful core, disclosed adaptations)
SLFN with H hidden nodes: hidden outputs `h(x)=g(Wx+b)` with **W, b random
and frozen** (seeded); output weights solved analytically. Original theorem
assumes infinitely differentiable g (sigmoid family) — **pilot v1 therefore
uses tanh**; ReLU is a later variant arm, disclosed as beyond the original
assumptions. Multiclass: one-hot targets T (per Huang et al. 2012), softmax
over outputs at inference. Our disclosed adaptation: **ridge-regularised,
sample-weighted** solve `β = (HᵀWH + λI)⁻¹HᵀWY` instead of the bare
generalised inverse — necessary for class weighting and conditioning at
H≈10³; λ selected on an *inner* split of the given training fold only.

### Why here
Zero iterative training → many seeds affordable; pure-numpy row-wise
inference (2 matmuls); payload ≈ W_in (374×1024×4 B ≈ 1.5 MB) + β — ×3 seeds
≈ 4.6 MB, inside the 50 MB cap with room to spare. Smooth random-feature
function class decorrelates from GBDT steps and from trained-MLP (`dlp`).

### Limitations declared
No representation learning (expected weaker than `dlp` standalone on complex
structure); random-projection quality depends on robust scaling (we reuse
median/IQR scaling as in `dl.py`/`fm.py`); seed variance — mitigated by
seed-averaging, spread must be reported.

### Compute design (important)
Naive H for n≈250k × H=1024 float64 ≈ 2 GB — **not** materialised: Gram
accumulation `HᵀWH`, `HᵀWY` in row chunks (memory O(H²) ≈ 8 MB). Fit cost
≈ one pass over data; expected seconds–low minutes.

### Pilot experiments (synthetic gate first)
- **E-P1 (gate):** on existing synthetic suites (`plain`, spurious-reversal
  `shift`), ELM (H∈{512,1024,2048}, λ∈{1e-4…1e1} inner grid, 3-seed avg)
  vs `logreg`, `dlp`, `centroid_knn`, fast LGBM under random/grouped/
  transfer protocols. **Gate to continue:** transfer score ≥ dlp − 0.005
  (pre-set bar; failing stops the ELM line here).
- **E-P2:** ensemble-addition value (greedy counts / meta-CV) on synthetic;
  runtime + payload bytes reported.
- **E-R1 (real, only after B1):** opt-in member A/B on grouped yardstick.
- **Keep:** standard criteria (+0.002 grouped, worst-group guard, seed-7
  replication). **Kill:** gate failure, or no ensemble-addition value.

### Future integration (only if approved)
`src/elm.py` (`NumpyELMClassifier`, API-mirroring `src/dl.py` incl.
`package_payload()`), `make_elm` + `OPTIONAL_MEMBERS` in `src/models.py`,
`convert_member` kind `"elm"` in `src/train.py`, forward in
`submission/model.py`, parity test (≤1e-10) in `tests/test_smoke.py`.

## Proposal 2 — Fuzzy C-Means soft pseudo-regimes

### Formulation
Minimise `J_m(U,V) = ΣᵢΣₖ uᵢₖ^m ‖xₖ − vᵢ‖²`, uᵢₖ∈[0,1], Σᵢuᵢₖ=1, m>1, by
alternating updates `uᵢₖ = 1 / Σⱼ (‖xₖ−vᵢ‖/‖xₖ−vⱼ‖)^(2/(m−1))` and
`vᵢ = Σₖ uᵢₖ^m xₖ / Σₖ uᵢₖ^m` until ‖ΔU‖ small (Bezdek: convergence to a
local minimum/saddle). Pilot: m=2 primary, sensitivity m∈{1.5, 2.5};
init from existing KMeans centers (deterministic given seed); fit on the
same ≤20k robust-scaled subsample pattern as `regime_groups`; assign all
rows in chunks.

### Why here
Every consumer of hard regimes (`regime_groups` grouped meta-CV folds,
`--oof-grouped` folds, `regime_balance_weights`, GroupDRO groups) currently
pretends shuffled pre-period rows belong to exactly one regime. Soft
memberships are the honest representation and a drop-in comparison: same
scaling/subsampling/determinism contract, memberships instead of labels.

### Limitations declared
Unsupervised — clusters may track class-correlated features, not time
periods (already observed for KMeans synthetically); distance concentration
in ~374 dims (mitigation: fit on selected features; PCA-reduced variant as
sensitivity, not default); local minima (multi-init, lowest J_m, fixed
seeds); m and k sensitivity must be reported, not hidden.

### Pilot experiments
- **F-P1 (diagnostic):** FCM vs KMeans regimes on synthetic, then real B1
  data: prevalence spread per regime, PSI/Wasserstein stability rankings,
  partition coefficient `PC = (1/n)ΣΣu²` as fuzziness report.
- **F-P2 (soft balance):** soft cluster masses `Nⱼ=Σᵢuᵢⱼ`; row weight
  `wᵢ = Σⱼ uᵢⱼ (N/Nⱼ)^power`, capped/mean-normalised exactly like
  `regime_balance_weights`. Synthetic gate vs hard balance + ERM.
- **F-P3 (membership features):** append k memberships (+ entropy) as extra
  inputs to `logreg`/`dlp` only; grouped A/B.
- **Keep:** F-P2/F-P3 under standard grouped criteria; F-P1 diagnostic
  adoption if regime definition changes B2 conclusions under sensitivity
  re-clustering. **Kill:** no grouped-yardstick gain and no diagnostic
  difference vs KMeans.

### Future integration (only if approved)
`src/fuzzy_regimes.py` (`fuzzy_regime_memberships(X, seed, n_clusters, m)`
mirroring `regime_groups` contract), optional future `--regime-kind` flag.
Membership features at inference: k center distances per row (cheap,
train-fitted centers only).

## Sequencing & approval requested
1. Implement **synthetic gates only** (E-P1/E-P2, F-P1/F-P2 on synthetic
   suites) behind scripts, no pipeline/default changes. Report gate results.
2. Only gate-passers proceed to opt-in member/regime integration + parity
   tests (Checkpoint C), then real-data grouped A/B after B1 (Checkpoint D),
   judged by pre-registered criteria (Checkpoint E).
3. AIS remains deferred; neuro-fuzzy/NRS untouched this cycle.

## Gate results (executed, synthetic seed 7 — `scripts/benchmark_soft_pilots.py`)

**ELM_GATE: FAIL (pre-registered bar).** Gated config (H=1024, tanh,
3-seed average, λ by inner random split): transfer 0.4896 vs dlp 0.4969,
diff −0.0073 (bar −0.005). Context: ELM *beat* dlp on random OOF
(0.9338 vs 0.9232) and grouped OOF (0.9256 vs 0.9157); logreg remained best
on transfer (0.5307). Design flaws found: inner split chose λ=100, the
grid **edge** (also on unit-test synthetic) — grid too narrow and/or
random-split λ selection is same-mixture-biased. Exploratory post-hoc
probe (NOT a gate pass): H=2048 → transfer 0.4956 (diff −0.0013). Any ELM
continuation needs a *fresh* pre-registration (extended λ grid and/or
grouped inner split, H=2048) — bars are not moved retroactively.

**SOFT_BALANCE: FAIL.** Soft weights came out exactly uniform
(w∈[1.000,1.000], soft ≡ ERM to 4 decimals in every arm) because FCM
memberships collapsed to the trivial partition (PC = 1/k = 0.125) in
full-dim, PCA-16, and m∈{1.2, 1.5, 2.0}. Root cause (verified numerically):
regimes overlap heavily in feature space → distances concentrate →
u∝d^(−2/(m−1)) ≈ uniform → centres merge to the global mean (fixed
point). Membership features were likewise inert (logreg+U ≡ logreg).
Unit tests confirm the FCM implementation is correct where clusters are
separated (two-blob synthetic: PC 0.974, acc 1.000) — the failure is a
method/data-geometry mismatch on this competition's regime structure
(synthetic). **FCM line: killed on synthetic evidence**; revisit only if
real B1 diagnostics show well-separated regime clusters.

Deliverables this checkpoint: `src/elm.py`, `src/fuzzy.py`,
`scripts/benchmark_soft_pilots.py`, tests
`test_elm_learning_parity_and_determinism`,
`test_fuzzy_memberships_separated_blobs_and_soft_weights` (both PASS,
with fast-score/FM regressions). No pipeline/default/package changes.
ELM/FCM remain classified `NumpyELMClassifier`/standalone utilities —
not wired into `src/models.py` pending a fresh user decision.
