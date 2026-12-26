"""Versioned submission naming + ZIP writing + run registry.

Every training run that reaches the packaging step produces a uniquely
named ZIP in submissions/:

    metaiv_b2_<YYYYMMDD-HHMMSS>_seed<seed>_<fit>_<N>members_<combiner>_<fp6>.zip

e.g. metaiv_b2_20261225-143022_seed42_full_10members_auto_a1b2c3.zip

The canonical `submission/` directory always holds the *latest* package;
submissions/ accumulates every run's ZIP plus runs.jsonl / INDEX.md so
each leaderboard upload can be traced to its exact configuration,
holdout score and latency.  ZIPs contain exactly the spec'd files at
the root (manifest.json, model.py, requirements.txt, artifacts/...).
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import datetime
from pathlib import Path

CATBOOST_PIN = "catboost==1.2.8"
DEFAULT_MAX_SUBMISSION_MB = 50.0


def fingerprint_of(obj) -> str:
    blob = json.dumps(obj, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def submission_run_name(*, seed, final_fit, n_members, combiner_kind,
                        fingerprint, when=None) -> str:
    ts = (when or datetime.now()).strftime("%Y%m%d-%H%M%S")
    return (f"metaiv_b2_{ts}_seed{seed}_{final_fit}_{n_members}members_"
            f"{combiner_kind}_{fingerprint[:6]}")


def submission_zip_size_mb(zip_path: Path) -> float:
    return Path(zip_path).stat().st_size / 1e6


def write_submission_zip(package_dir: Path, zip_path: Path,
                         max_mb: float = DEFAULT_MAX_SUBMISSION_MB) -> Path:
    """Write the submission ZIP and enforce the maximum final size.

    The bundle is written by training code to fit under the cap (with a
    margin); this is the last-line guard so an oversize ZIP is never
    silently produced/registered.
    """
    package_dir = Path(package_dir)
    zip_path = Path(zip_path)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    files = [package_dir / "manifest.json", package_dir / "model.py",
             package_dir / "requirements.txt",
             package_dir / "artifacts" / "bundle.joblib"]
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=9) as z:
        for f in files:
            arc = str(f.relative_to(package_dir))
            z.write(f, arcname=arc)
    if max_mb is not None and float(max_mb) > 0:
        size_mb = submission_zip_size_mb(zip_path)
        if size_mb > float(max_mb):
            raise ValueError(
                f"Submission ZIP {zip_path} is {size_mb:.1f} MB, above the "
                f"{float(max_mb):.1f} MB limit. Reduce members/estimators "
                f"(or raise --max-submission-mb) and rerun packaging.")
    return zip_path


def append_run_registry(zip_dir: Path, record: dict) -> None:
    zip_dir = Path(zip_dir)
    zip_dir.mkdir(parents=True, exist_ok=True)
    log_path = zip_dir / "runs.jsonl"
    with log_path.open("a") as fh:
        fh.write(json.dumps(record, default=str) + "\n")
    rows = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
    lines = ["# Submission runs", "",
             "| run | time | combiner | members | holdout score | bundle MB | latency ms/row | zip |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r.get('run_name')} | {r.get('timestamp')} | {r.get('combiner')} | "
            f"{r.get('n_members')} | {r.get('holdout_score')} | {r.get('bundle_size_mb')} | "
            f"{r.get('mean_latency_ms_per_row')} | {r.get('zip_name')} |")
    (zip_dir / "INDEX.md").write_text("\n".join(lines) + "\n")


def ensure_catboost_requirement(package_dir: Path, member_names) -> bool:
    """Append the CatBoost pin to the package requirements if needed.

    CatBoost is opt-in, so the template requirements omit it; when a
    packaged ensemble actually contains a CatBoost member, the server
    needs the pin present.
    """
    if "catboost" not in member_names:
        return False
    req = Path(package_dir) / "requirements.txt"
    text = req.read_text()
    if "catboost" in text:
        return False
    req.write_text(text.rstrip("\n") + f"\n{CATBOOST_PIN}\n")
    return True
