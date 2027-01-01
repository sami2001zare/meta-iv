"""Package the built `submission/` directory into a leaderboard ZIP.

`python -m src.pipeline all` normally writes a versioned ZIP into
`submissions/` at the end of stage 6.  Use this script when you only want
to (re)zip an already-built `submission/` directory -- e.g. it was built
with `--no-zip`, or you renamed/moved files, or you want a clearly named
copy to upload.

The ZIP always has the four spec'd entries at the root:

    manifest.json
    model.py
    requirements.txt
    artifacts/bundle.joblib

so it matches what `ea_sdk/replay.py` and the leaderboard expect (files at
the ZIP root, not inside a folder).

Usage:
  python scripts/make_zip.py                       # -> submissions/metaiv_b2_<ts>_...zip
  python scripts/make_zip.py --name Jang.zip       # -> submissions/Jang.zip
  python scripts/make_zip.py --out C:/tmp/upload.zip
  python scripts/make_zip.py --package-dir submission --out-dir submissions

Exit codes: 0 ok, 2 input package incomplete, 3 size cap exceeded.
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


REQUIRED = ("manifest.json", "model.py", "requirements.txt",
            "artifacts/bundle.joblib")


def _check_package(pkg: Path) -> list[str]:
    missing = [f for f in REQUIRED if not (pkg / f).is_file()]
    return missing


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--package-dir", type=Path, default=ROOT / "submission",
                    help="built package directory (default: submission/)")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "submissions",
                    help="where to write the ZIP (default: submissions/)")
    ap.add_argument("--out", type=Path, default=None,
                    help="explicit output ZIP path (overrides --out-dir/--name)")
    ap.add_argument("--name", type=str, default=None,
                    help="ZIP filename (default: timestamped versioned name)")
    ap.add_argument("--max-submission-mb", type=float, default=50.0,
                    help="hard size cap in MB (default 50; leaderboard allows 200)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--final-fit", choices=["full", "train80"], default="full")
    args = ap.parse_args()

    pkg = args.package_dir if args.package_dir.is_absolute() else (ROOT / args.package_dir)
    if not pkg.is_dir():
        print(f"ERROR: package directory not found: {pkg}", file=sys.stderr)
        print("  Build it first with:  python -m src.pipeline all --preset server",
              file=sys.stderr)
        return 2
    missing = _check_package(pkg)
    if missing:
        print(f"ERROR: {pkg} is missing required package file(s): {missing}",
              file=sys.stderr)
        print("  Build the package first:  python -m src.pipeline all --preset server",
              file=sys.stderr)
        print("  (stage 6 writes submission/ and, without --no-zip, the ZIP "
              "in submissions/)", file=sys.stderr)
        return 2

    if args.out is not None:
        zip_path = args.out if args.out.is_absolute() else (Path.cwd() / args.out)
    else:
        out_dir = args.out_dir if args.out_dir.is_absolute() else (ROOT / args.out_dir)
        if args.name:
            zip_path = out_dir / args.name
        else:
            ts = datetime.now().strftime("%Y%m%d-%H%M%S")
            zip_path = out_dir / (
                f"metaiv_b2_{ts}_seed{args.seed}_{args.final_fit}_"
                f"manual_{zip_path_fp(pkg)}.zip")

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    files = [pkg / f for f in REQUIRED]
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=9) as z:
        for f in files:
            z.write(f, arcname=str(f.relative_to(pkg)))

    size_mb = zip_path.stat().st_size / 1e6
    if args.max_submission_mb and size_mb > args.max_submission_mb:
        print(f"ERROR: {zip_path} is {size_mb:.1f} MB, above the "
              f"{args.max_submission_mb:.1f} MB cap.", file=sys.stderr)
        print("  Reprocess the bundle with fewer members or rerun "
              "'python -m src.pipeline all' (the packaging step enforces "
              "the cap by pruning members).", file=sys.stderr)
        return 3

    with zipfile.ZipFile(zip_path) as z:
        entries = z.namelist()
    print(f"Wrote {zip_path} ({size_mb:.2f} MB)")
    print("Entries at ZIP root: " + ", ".join(entries))
    print("\nNext checks:")
    print(f'  python scripts/check_package.py --package "{zip_path}" '
          f"--rows tail --n-rows 5000")
    print(f'  python ea_sdk/replay.py --package submission '
          f"--data data/train_benchmark_2.csv")
    print("\nThen upload this ZIP to the leaderboard web app.")
    return 0


def zip_path_fp(pkg: Path) -> str:
    """Short content fingerprint (sha256-6 of the bundle) for the filename."""
    import hashlib
    h = hashlib.sha256()
    with open(pkg / "artifacts" / "bundle.joblib", "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:6]


if __name__ == "__main__":
    raise SystemExit(main())
