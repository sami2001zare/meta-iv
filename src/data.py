"""Training-data loading (CSV-first, parquet still accepted).

The Benchmark-2 file is supplied as ``data/train_benchmark_2.csv`` (the
organizers' CSV; ~700 MB of text).  The repository also carries a
Git-LFS pointer at ``data/data_snappy.parquet``; when the LFS object is
absent that pointer is a 134-byte text stub, which must never be parsed
as data.  This module is the single place that decides which file to
read and validates it, so every CLI and script agrees on the contract:

  * features are numeric and coerced to float32 (missing stays NaN),
  * ``label`` is an integer in {-1, 0, 1}; rows without a valid label
    are dropped (the organizers already removed them, but a manually
    replaced CSV can contain stray rows),
  * the row order is preserved exactly -- the README split (first 80%
    train / last 20% holdout) and ea_sdk/replay.py both depend on it.

``resolve_data_path`` prefers the CSV when both exist (the user-supplied
file is authoritative), and raises an actionable error instead of
silently reading an LFS pointer.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = ROOT / "data" / "train_benchmark_2.csv"
DEFAULT_PARQUET = ROOT / "data" / "data_snappy.parquet"
LABELS = (-1, 0, 1)

_LFS_MARKERS = (b"version https://git-lfs", b"oid sha256:", b"size ")


def looks_like_lfs_pointer(path: Path) -> bool:
    """True when *path* is a Git-LFS text pointer, not the real object."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(256)
    except OSError:
        return False
    return head.startswith(b"version https://git-lfs") or (
        b"git-lfs" in head and b"oid sha256" in head)


def resolve_data_path(path: Path | str | None = None) -> Path:
    """Pick the training file: explicit path > CSV > parquet.

    Raises a descriptive error when nothing usable is present, so a
    missing/LFS-pointer file is never mistaken for an empty dataset.
    """
    if path is not None:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Data file not found: {p}")
        if p.suffix.lower() == ".parquet" and looks_like_lfs_pointer(p):
            raise RuntimeError(
                f"{p} is a Git-LFS pointer, not the parquet object. "
                "Run `git lfs pull`, or place the CSV at "
                f"{DEFAULT_CSV} (the default) and re-run.")
        return p
    if DEFAULT_CSV.exists():
        return DEFAULT_CSV
    if DEFAULT_PARQUET.exists() and not looks_like_lfs_pointer(DEFAULT_PARQUET):
        return DEFAULT_PARQUET
    raise FileNotFoundError(
        f"No training data found. Expected {DEFAULT_CSV} (CSV, the "
        f"organizers' file) or a real {DEFAULT_PARQUET}. The parquet in "
        "this checkout is a Git-LFS pointer; either `git lfs pull` or "
        "copy the CSV to data/train_benchmark_2.csv.")


def read_table(path: Path) -> pd.DataFrame:
    """Read a CSV or parquet training file (LFS pointers rejected)."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        if looks_like_lfs_pointer(path):
            raise RuntimeError(
                f"{path} is a Git-LFS pointer, not the parquet object. "
                "Run `git lfs pull`, or use the CSV at "
                f"{DEFAULT_CSV}.")
        try:
            import pyarrow  # noqa: F401
        except ImportError as exc:  # pragma: no cover - env-dependent
            raise RuntimeError(
                "Reading parquet requires pyarrow; the CSV default does "
                "not. Install requirements-training.txt or use the CSV.") from exc
        df = pd.read_parquet(path)
        # pyarrow-backed frames -> plain numpy dtypes (float32 features).
        out = {}
        for c in df.columns:
            if c == "label":
                out[c] = df[c].to_numpy()
            else:
                out[c] = pd.to_numeric(df[c].to_numpy(), errors="coerce").astype(np.float32)
        return pd.DataFrame(out)
    if suffix in (".csv", ".txt", ".tsv"):
        header = pd.read_csv(path, nrows=0).columns.tolist()
        dtypes = {c: np.float32 for c in header if c != "label"}
        sep = "\t" if suffix == ".tsv" else ","
        df = pd.read_csv(path, dtype=dtypes, sep=sep, low_memory=False)
        # Coerce defensively: a manually exported CSV can hold stray
        # strings/empties; they become NaN and are imputed downstream.
        for c in df.columns:
            if c == "label":
                continue
            if df[c].dtype != np.float32:
                df[c] = pd.to_numeric(df[c], errors="coerce").astype(np.float32)
        return df
    raise ValueError(
        f"Unsupported data suffix {suffix!r} for {path} (expected .csv or .parquet)")


def load_data(path: Path | str | None = None) -> pd.DataFrame:
    """Load and validate the training table.

    Returns a DataFrame with float32 feature columns and an int ``label``
    column, row order preserved, invalid-label rows removed.
    """
    p = resolve_data_path(path)
    df = read_table(p)
    if "label" not in df.columns:
        raise ValueError(f"{p} has no 'label' column")
    df = df[df["label"].notna()].copy()
    df["label"] = df["label"].astype(int)
    bad = sorted(set(np.unique(df["label"])) - set(LABELS))
    if bad:
        raise ValueError(f"{p}: labels must be subset of {LABELS}, got {bad}")
    return df


def data_fingerprint(df: pd.DataFrame) -> dict:
    """Cheap identity summary used to confirm the file is the right one."""
    n = len(df)
    step = max(1, n // 2000)
    sample = np.ascontiguousarray(
        df.drop(columns=["label"]).to_numpy(dtype=np.float32)[::step])
    vc = df["label"].value_counts()
    return {
        "n_rows": int(n),
        "n_features": int(df.shape[1] - 1),
        "label_counts": {str(int(k)): int(v) for k, v in vc.items()},
        "label_fractions": {str(int(k)): float(v / n) for k, v in vc.items()},
        "sample_sha256": hashlib.sha256(sample.tobytes()).hexdigest()[:16],
    }


def verify_data(path: Path | str | None = None) -> dict:
    """Load the file and return a verification summary (CLI: verify_data.py)."""
    p = resolve_data_path(path)
    df = load_data(p)
    out = {"path": str(p), "exists": True,
           "size_bytes": int(p.stat().st_size)}
    out.update(data_fingerprint(df))
    return out
