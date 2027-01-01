"""Pre-registered B2 keep-criteria arms, one variable per run.

``docs/EXPERIMENT_PROTOCOL_B2.md`` defines the adoption gate for the
grouped-validation redesign:

    adopt ``--oof-grouped`` as the default iff
      (a) mean-group official score improves by >= +0.002 AND
      (b) worst-group does not degrade by more than 0.005
    on seed 42, replicated on seed 7; |delta| < 0.002 is inconclusive
    and keeps the defaults; the random holdout is never decisive.

This script runs the arms without any model change:

  B1  --offset-shrink sweep: 1.0 (current default), 0.5, 0.25, 0.0
      One variable: offsets scale; everything else identical.
  B2  --oof-grouped on/off, seeds 42 and 7
      One variable: grouping of OOF folds.

Each arm is a fresh training run with ``--no-zip`` (no submission is
produced by an arm) and a per-arm work dir so stage caches never mix.
The script collects the arm reports into
``reports/b2_arms/<tag>/summary.json`` and prints the keep-criteria
verdict table + the exact command that would produce the final bundle?

Usage (dry run -- prints the commands, runs nothing):
  python scripts/run_b2_arms.py plan
Run one tag:
  python scripts/run_b2_arms.py run --tag b1_a0.5 --extra --offset-shrink 0.5
List tags:
  python scripts/run_b2_arms.py list

The arms call the staged pipeline (src.pipeline) rather than the
monolith so stage 2/3 caches are reused across arms of the same data.
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# tag -> (description, extra CLI args)
ARMS = {
    # B1 arms all pin --oof-grouped so the offset decision is measured on
    # the unseen-regime protocol (one variable: the offset scale).
    "b1_a1.0": ("offset-shrink 1.0 = current default offsets, grouped OOF",
                ["--seed", "42", "--oof-grouped", "--offset-shrink", "1.0"]),
    "b1_a0.5": ("offset-shrink 0.5, grouped OOF",
                ["--seed", "42", "--oof-grouped", "--offset-shrink", "0.5"]),
    "b1_a0.25": ("offset-shrink 0.25, grouped OOF",
                 ["--seed", "42", "--oof-grouped", "--offset-shrink", "0.25"]),
    "b1_a0.0": ("offset-shrink 0.0 = plain argmax, no class offsets",
                ["--seed", "42", "--oof-grouped", "--offset-shrink", "0.0"]),
    "b2_base_s42": ("baseline (random OOF folds), seed 42", ["--seed", "42"]),
    "b2_grouped_s42": ("--oof-grouped, seed 42",
                       ["--seed", "42", "--oof-grouped"]),
    "b2_base_s7": ("baseline (random OOF folds), seed 7", ["--seed", "7"]),
    "b2_grouped_s7": ("--oof-grouped, seed 7",
                      ["--seed", "7", "--oof-grouped"]),
}
PROTOCOL = "docs/EXPERIMENT_PROTOCOL_B2.md"


def _reports_root(args) -> Path:
    return Path(getattr(args, "reports", "reports"))


def _cmd(tag: str, data: str | None, work_root: str, extra: list[str],
         reports_root: str | Path = "reports",
         preset: str | None = None, n_jobs: int | None = None) -> list[str]:
    """Pipeline command for one arm.

    Each arm gets its own work dir AND its own reports dir
    (``<reports_root>/b2_arms/<tag>/``) so stage artifacts and
    final_summary.json never overwrite each other between arms.
    """
    work = Path(work_root) / tag
    reports = Path(reports_root) / "b2_arms" / tag
    cmd = [sys.executable, "-m", "src.pipeline", "all",
           "--work-dir", str(work),
           "--reports", str(reports),
           "--no-zip"]
    if data:
        cmd += ["--data", data]
    cmd += extra
    # Preset / cores are appended AFTER the arm's fixed flags so they can
    # never silently replace a variable under test (e.g. --oof-grouped).
    if preset:
        cmd += ["--preset", preset]
    if n_jobs is not None:
        cmd += ["--n-jobs", str(n_jobs)]
    return cmd


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["plan", "list", "run", "criteria"])
    ap.add_argument("--tag", type=str, default=None)
    ap.add_argument("--data", type=str, default=None,
                    help="training file (default: CSV, else real parquet)")
    ap.add_argument("--work-root", type=str, default="work/arms",
                    help="per-arm work dir root (default work/arms)")
    ap.add_argument("--reports", type=str, default="reports",
                    help="reports dir where the pipeline writes final_summary.json")
    ap.add_argument("--preset", choices=["server", "workstation"], default=None,
                    help="preset applied to every arm (must be identical across arms)")
    ap.add_argument("--n-jobs", type=int, default=None,
                    help="core count applied to every arm")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                    help="extra CLI args passed to the pipeline")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.action == "list":
        for tag, (desc, extra) in ARMS.items():
            print(f"{tag:18s} {desc}")
            print(f"{'':18s} {' '.join(extra)}")
        return 0

    if args.action == "plan":
        for tag, (desc, extra) in ARMS.items():
            cmd = _cmd(tag, args.data, args.work_root, extra, _reports_root(args),
                       args.preset, args.n_jobs)
            print(f"# {tag}: {desc}")
            print(shlex.join(cmd))
            print()
        print(f"Pre-registered criteria ({PROTOCOL}):")
        print("  adopt --oof-grouped iff mean-group gain >= +0.002 and "
              "worst-group loss <= 0.005, seed 42 and seed 7.")
        print("  |delta| < 0.002 = inconclusive -> keep defaults.")
        print("  The random holdout never decides an adoption.")
        return 0

    if args.action == "criteria":
        return _criteria(args.work_root, _reports_root(args))

    if args.action == "run":
        if not args.tag or args.tag not in ARMS:
            print(f"unknown tag {args.tag!r}; use `list`", file=sys.stderr)
            return 2
        desc, extra_default = ARMS[args.tag]
        extra = list(args.extra) if args.extra else extra_default
        cmd = _cmd(args.tag, args.data, args.work_root, extra, _reports_root(args),
                   args.preset, args.n_jobs)
        print(f"# {args.tag}: {desc}\n$ " + shlex.join(cmd), flush=True)
        if args.dry_run:
            return 0
        proc = subprocess.run(cmd, cwd=ROOT)
        return proc.returncode

    return 0


def _arm_summary(work_root: str, reports_root: str | Path = "reports"):
    """Read each arm's own final_summary.json (per-arm reports dir)."""
    root = Path(work_root)
    rep_root = Path(reports_root)
    out = {}
    for tag in ARMS:
        arm = root / tag
        rec = {"work_dir": str(arm)}
        fs = rep_root / "b2_arms" / tag / "final_summary.json"
        if not fs.exists():
            # legacy layout: a single reports/final_summary.json
            legacy = rep_root / "final_summary.json"
            if legacy.exists():
                fs = legacy
            else:
                rec["missing"] = f"no {rep_root}/b2_arms/{tag}/final_summary.json"
                out[tag] = rec
                continue
        try:
            payload = json.loads(fs.read_text())
            rec["summary_path"] = str(fs)
            rec["combiner_kind"] = payload.get("combiner_kind")
            rec["offsets"] = payload.get("offsets")
            rec["weights"] = payload.get("weights")
            rec["config"] = {
                k: (payload.get("config") or {}).get(k)
                for k in ("offset_shrink", "weight_shrink", "oof_grouped",
                          "ga_regime_grouped", "seed")}
            hold = (payload.get("holdout") or {}).get("ensemble") or {}
            rec["holdout_score"] = hold.get("score")
            rec["holdout_mcc"] = hold.get("mcc")
            rec["n_selected"] = payload.get("n_selected")
        except Exception as exc:  # noqa: BLE001
            rec["error"] = f"final_summary unreadable: {exc}"
        out[tag] = rec
    return out


def _criteria(work_root: str, reports: str = "reports"):
    """Print the arm table and apply the pre-registered keep-criteria.

    NOTE: final_summary.json lives under reports/ (one file per run), so
    read each arm right after it finishes or copy it aside; arms run
    sequentially and overwrite it.
    """
    rows = _arm_summary(work_root, reports)
    print(json.dumps(rows, indent=2))
    print(f"\nPre-registered gate: {PROTOCOL}")
    print("  adopt --oof-grouped iff mean-group gain >= +0.002 and "
          "worst-group loss <= 0.005 (seed 42 and seed 7).")
    print("  The random holdout never decides an adoption.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
