"""ELM pilot v2 gate (synthetic only) — see docs/ELM_PILOT_V2_PREREGISTRATION.md.

Identical dataset/protocols/bar to the v1 gate: spurious-reversal synthetic
suite (seed 7), random/grouped OOF + unseen-regime transfer.
PASS iff elm_v2 transfer >= dlp transfer - 0.005 (dlp recomputed here).
v2 config: H=2048, tanh, 3-seed average, lambda to 1e4 by grouped inner CV.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.combiner import regime_groups  # noqa: E402
from src.elm import NumpyELMClassifier  # noqa: E402
from src.models import SeedAveragedClassifier, make_member, predict_proba_aligned  # noqa: E402
from src.scoring_fast import fast_score  # noqa: E402
from src.validation import grouped_kfold_splits  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

LABELS = np.array([-1, 0, 1])


def oof_score(make, X, y, splits):
    probs = np.zeros((len(y), 3))
    for tr, va in splits:
        est = make()
        est.fit(X[tr], y[tr])
        probs[va] = predict_proba_aligned(est, X[va])
    return fast_score(y, LABELS[np.argmax(probs, axis=1)])["score"]


def transfer_score(make, X, y, Xt, yt):
    est = make()
    est.fit(X, y)
    p = predict_proba_aligned(est, Xt)
    return fast_score(yt, LABELS[np.argmax(p, axis=1)])["score"], est


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=ROOT / "reports/elm_v2.json")
    args = ap.parse_args()
    seed = args.seed

    spec = importlib.util.spec_from_file_location(
        "bench_shift", ROOT / "scripts/benchmark_distribution_shift.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    X_all, y_all, regime = mod.make_data(seed=seed)
    pool = np.where(regime < 2)[0]
    trans = np.where(regime == 2)[0]
    X, y = X_all[pool], y_all[pool]
    Xt, yt = X_all[trans], y_all[trans]

    pseudo = regime_groups(X, seed=seed, n_clusters=8)
    skf = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(X, y))
    gkf = grouped_kfold_splits(3, y, pseudo, seed=seed)

    def make_elm_v2():
        return SeedAveragedClassifier(
            lambda s, **_kw: NumpyELMClassifier(n_hidden=2048, seed=s),
            seeds=[seed, seed + 101, seed + 202])

    def mk(name):
        return lambda: make_member(name, seed=seed, n_jobs=2, level="fast")

    results = {}
    for name, make in [("elm_v2", make_elm_v2), ("dlp", mk("dlp")), ("logreg", mk("logreg"))]:
        t0 = time.time()
        tr_sc, est = transfer_score(make, X, y, Xt, yt)
        r = {"transfer": tr_sc,
             "oof_random": oof_score(make, X, y, skf),
             "oof_grouped": oof_score(make, X, y, gkf)}
        if name == "elm_v2":
            r["lam_per_seed_transfer"] = [float(e.lam_) for e in est.estimators_]
        results[name] = r
        print(f"{name:10s} transfer={r['transfer']:.4f} random={r['oof_random']:.4f} "
              f"grouped={r['oof_grouped']:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if name == "elm_v2":
            print(f"  lam per seed (transfer fit): {r['lam_per_seed_transfer']}", flush=True)

    diff = results["elm_v2"]["transfer"] - results["dlp"]["transfer"]
    passed = diff >= -0.005
    print(f"ELM_V2_GATE {'PASS' if passed else 'FAIL'}: elm_v2={results['elm_v2']['transfer']:.4f} "
          f"dlp={results['dlp']['transfer']:.4f} diff={diff:+.4f} (bar -0.005)", flush=True)
    results["_verdict"] = "PASS" if passed else "FAIL"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(
        {"seed": seed, "dataset": "synthetic spurious-reversal (make_data)",
         "config": "ELM H=2048 tanh 3-seed avg, lam grid to 1e4, grouped inner CV",
         "results": results}, indent=2))
    print(f"Wrote {args.out}")
    print("Synthetic only — real-data verdict requires B1 + grouped A/B on the real file.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
