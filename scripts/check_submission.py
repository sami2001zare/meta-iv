"""Investigate the exact scored submission (H1: serving bug vs shift).

``scripts/check_package.py`` already replays a package over the training
file and separates three hypotheses.  This wrapper adds the identity
context the user asked for: WHICH package is being checked (contents,
sizes, manifest, registry row), over WHICH rows, and it saves the result
under ``reports/submission_check_<name>.json`` so the scored ZIP and the
local bundle can be compared side by side.

Usage:
  python scripts/check_submission.py --package submissions/<scored>.zip
  python scripts/check_submission.py --package submission           # local bundle
  python scripts/check_submission.py --package submissions/x.zip --rows tail --n-rows 5000

Exit code 0 for a completed check (read the VERDICT line), 2 if the
package could not be loaded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _identity(package: Path) -> dict:
    """Describe what is inside the package without importing it."""
    info = {"path": str(package), "exists": package.exists()}
    if not package.exists():
        return info
    info["size_bytes"] = int(package.stat().st_size)
    if package.is_file() and package.suffix == ".zip":
        info["sha256"] = hashlib.sha256(package.read_bytes()).hexdigest()
        with zipfile.ZipFile(package) as z:
            names = z.namelist()
        info["n_entries"] = len(names)
        info["entries_sample"] = names[:20]
        manifest = None
        with zipfile.ZipFile(package) as z:
            for nm in names:
                if nm.endswith("manifest.json"):
                    manifest = json.loads(z.read(nm))
                    break
        info["manifest"] = manifest
    else:
        info["n_entries"] = sum(1 for _ in package.rglob("*") if _.is_file())
        mf = package / "manifest.json"
        if mf.exists():
            info["manifest"] = json.loads(mf.read_text())
    mf = info.get("manifest") or {}
    info["fingerprint"] = {
        k: mf.get(k) for k in
        ("created_utc", "git_commit", "data_version", "seed", "validation",
         "combiner", "members", "n_selected_features")
        if k in mf
    } if mf else None
    return info


def _registry_rows() -> list[dict]:
    """Read submissions/INDEX.md + any run registry if present."""
    out = []
    idx = ROOT / "submissions" / "INDEX.md"
    if idx.exists():
        out.append({"INDEX.md": idx.read_text()[:4000]})
    for cand in (ROOT / "submissions" / "registry.jsonl",
                 ROOT / "reports" / "run_registry.jsonl"):
        if cand.exists():
            rows = [json.loads(l) for l in cand.read_text().splitlines() if l.strip()]
            out.append({cand.name: rows[-20:]})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--package", type=Path, required=True,
                    help="submission directory or ZIP to investigate")
    ap.add_argument("--data", type=Path, default=None,
                    help="training file (default: CSV, else real parquet)")
    ap.add_argument("--rows", choices=["tail", "head", "random"], default="tail")
    ap.add_argument("--n-rows", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "reports")
    args = ap.parse_args()

    pkg = args.package if args.package.is_absolute() else (ROOT / args.package)
    # Also check the path as typed relative to the CURRENT working dir: a
    # relative path is usually meant from wherever the user ran the command.
    if not pkg.exists() and not args.package.is_absolute():
        cwd_rel = Path.cwd() / args.package
        if cwd_rel.exists():
            pkg = cwd_rel
    ident = _identity(pkg)
    print(json.dumps({"package_identity": ident}, indent=2, default=str))
    if not pkg.exists():
        print(f"ERROR: package path does not exist: {pkg}", file=sys.stderr)
        print(f"  (tried: {pkg}", file=sys.stderr)
        if not args.package.is_absolute():
            print(f"   and relative-to-cwd: {Path.cwd() / args.package})", file=sys.stderr)
        # Show what IS around so the user can spot the real filename.
        near = []
        for base in (pkg.parent, Path("submissions"), Path("submission"),
                     Path.cwd() / "submissions", Path.cwd()):
            if base.is_dir():
                hits = sorted(x.name for x in base.iterdir()
                              if x.suffix in (".zip", ".joblib") or x.is_dir())
                if hits:
                    near.append((str(base), hits[:15]))
        for base, hits in dict(near).items():
            print(f"  contents of {base}: {hits}", file=sys.stderr)
        import glob as _glob
        zips = sorted(_glob.glob("**/*.zip", recursive=True))[:20]
        if zips:
            print("  ZIP files found under the repo: "
                  + ", ".join(zips), file=sys.stderr)
        print("  Pass the full path to the ZIP, e.g. "
              "python scripts/check_submission.py --package "
              "\"C:\\path\\to\\Jang.zip\"", file=sys.stderr)
        return 2
    if ident.get("manifest") is None:
        print("ERROR: no manifest.json in package", file=sys.stderr)
        return 2

    cmd = [sys.executable, str(ROOT / "scripts" / "check_package.py"),
           "--package", str(pkg), "--rows", args.rows,
           "--n-rows", str(args.n_rows), "--seed", str(args.seed)]
    if args.data is not None:
        cmd += ["--data", str(args.data)]
    print("\n$ " + " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    print(proc.stdout)
    if proc.returncode != 0:
        print(proc.stderr, file=sys.stderr)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    name = pkg.name if pkg.is_file() else pkg.name
    out = args.out_dir / f"submission_check_{name}.json"
    payload = {
        "package_identity": ident,
        "command": cmd,
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "registry": _registry_rows(),
    }
    out.write_text(json.dumps(payload, indent=2, default=str))
    print(f"\nWrote {out}")
    print("\nIdentity context to record next to the leaderboard label:")
    fp = ident.get("fingerprint") or {}
    for k, v in fp.items():
        print(f"  {k}: {v}")
    return 0 if proc.returncode == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
