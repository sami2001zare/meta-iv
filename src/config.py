"""Training configuration (single source of truth for a run)."""
from __future__ import annotations

from dataclasses import dataclass, field

from .models import MEMBER_NAMES


@dataclass
class TrainConfig:
    seed: int = 42
    n_jobs: int = 2
    val_frac: float = 0.2          # README split: last 20% of shuffled file
    members: tuple = field(default_factory=lambda: tuple(MEMBER_NAMES))

    # Feature builder
    clip_lo_q: float = 0.001
    clip_hi_q: float = 0.999
    skew_threshold: float = 1.0
    use_missing_indicators: bool = True
    use_abs: bool = True
    use_signed_log: bool = True
    use_squares: bool = False
    use_row_aggs: bool = True
    use_interactions: bool = True
    n_interaction_pairs: int = 24
    pair_screen_rows: int = 60_000

    # Optional training-row outlier removal (default: clip only)
    drop_extreme_rows: bool = False
    extreme_z: float = 10.0
    isolation_filter: bool = False
    isolation_contamination: float = 0.005

    # GA feature selection
    skip_ga_features: bool = False
    ga_feature_pop: int = 14
    ga_feature_gens: int = 14
    ga_parsimony: float = 2e-5  # subtract per selected feature in proxy fitness
    ga_polish_evals: int = 150  # memetic polish budget (unique-mask fits) after the feature GA
    ga_eval_train_rows: int = 50_000
    ga_eval_val_rows: int = 20_000
    ga_min_features: int = 20

    # OOF + members
    oof_splits: int = 3
    rf_max_rows: int = 100_000  # row cap for subsample-trained members

    # GA ensemble weights/offsets
    skip_ga_weights: bool = False
    ga_weight_pop: int = 18
    ga_weight_gens: int = 30

    # Combiner: how member probabilities are combined (src/combiner.py).
    # "auto" evaluates ga_voting / grouped_voting / stacking_lr /
    # stacking_lgbm by meta-CV on OOF rows and picks the winner.
    combiner: str = "auto"

    # Distribution-shift sample weighting (src/shift.py, opt-in):
    # "none" = plain ERM (default); "balance" = pseudo-regime
    # inverse-frequency weights; "jtt" = Just-Train-Twice error-set
    # upweighting.  Training-only; package inference unchanged.
    shift_weighting: str = "none"
    shift_upweight: float = 8.0
    shift_dro_eta: float = 0.01  # GroupDRO exponentiated-gradient step (dlp/fm)

    # Phase-3 validation redesign (opt-in; defaults = current behaviour):
    # grouped OOF folds by pseudo-regime, regime-grouped GA fitness,
    # and shrinkage of ensemble weights/offsets toward equal/zero.
    oof_grouped: bool = False
    ga_regime_grouped: bool = False
    offset_shrink: float = 1.0   # 1.0 = full OOF-tuned offsets; 0.0 = argmax
    weight_shrink: float = 0.0   # 0.0 = fitted weights; 1.0 = equal weights
    preset: str = "server"  # "server" (2-core budget) | "workstation" (i9/32GB)
    max_submission_mb: float = 50.0  # hard cap for the final submission ZIP

    final_fit: str = "full"        # "full" (100% data) | "train80"
    quick: bool = False

    def apply_preset(self, preset=None):
        preset = preset or self.preset
        self.preset = preset
        if preset == "workstation":
            # Exploits a big multicore workstation (e.g. i9, 32 GB):
            # all cores everywhere, no row subsampling caps, larger
            # GA evaluation sets, 5-fold OOF.  Artifacts are identical
            # in format -- only training cost/quality knobs change.
            self.n_jobs = -1
            self.rf_max_rows = 300_000
            self.ga_eval_train_rows = 100_000
            self.ga_eval_val_rows = 30_000
            self.ga_feature_pop = 20      # larger mask population: less premature convergence
            self.ga_feature_gens = 20
            self.ga_parsimony = 2e-5
            self.oof_splits = 5
        return self

    def apply_quick(self):
        self.quick = True
        self.ga_feature_pop = 8
        self.ga_feature_gens = 5
        self.ga_parsimony = 2e-5
        self.ga_eval_train_rows = 20_000
        self.ga_eval_val_rows = 8_000
        self.oof_splits = 2
        self.rf_max_rows = 30_000
        self.ga_weight_pop = 10
        self.ga_weight_gens = 10
        self.n_interaction_pairs = 8
        self.pair_screen_rows = 20_000
        return self

    @property
    def member_level(self):
        return "fast" if self.quick else "full"
