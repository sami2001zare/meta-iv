"""Per-step run logs: tee stdout/stderr to a timestamped log file.

Each pipeline step (features/select/oof/weights/final, the `all` runner,
the monolith trainer, and the EDA script) wraps its execution in
:func:`step_log`. Everything printed during the step — progress lines,
fingerprints, metrics, warnings, tracebacks — is written both to the
console (unchanged behaviour) and to
``<reports>/logs/step_<stage>_<timestamp>.log``. The file starts with a
header (stage, start time, argv, Python/platform, cwd, git commit) and
ends with a footer (status OK/FAILED/exit code, duration, log path), so a
run can be validated afterwards by simply reading/grepping its log files,
e.g. on Windows PowerShell:

    Select-String -Path reports\\logs\\*.log -Pattern "HOLDOUT|Parity|ERROR|Traceback"

Logging only: no computation, defaults, or package behaviour changes.
The submission package itself never logs (frozen inference contract).
"""
from __future__ import annotations

import contextlib
import datetime
import platform
import subprocess
import sys
import time
from pathlib import Path

__all__ = ["step_log"]


class _Tee:
    """Write to two streams at once; delegate attributes to the primary."""

    def __init__(self, primary, secondary):
        self._primary = primary
        self._secondary = secondary

    def write(self, data):
        for stream in (self._primary, self._secondary):
            try:
                stream.write(data)
                stream.flush()
            except Exception:
                pass
        return len(data)

    def writelines(self, lines):
        for line in lines:
            self.write(line)

    def flush(self):
        for stream in (self._primary, self._secondary):
            try:
                stream.flush()
            except Exception:
                pass

    def __getattr__(self, name):
        return getattr(self._primary, name)


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(Path(__file__).resolve().parents[1]),
            capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


@contextlib.contextmanager
def step_log(stage: str, log_dir, header: dict | None = None):
    """Tee stdout/stderr to ``<log_dir>/step_<stage>_<timestamp>.log``.

    Yields the log path. Restores the original streams on exit (including
    exceptions and SystemExit) and appends a status/duration footer to
    both the file and the console.
    """
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = log_dir / f"step_{stage}_{stamp}.log"
    n_suffix = 2
    while path.exists():
        path = log_dir / f"step_{stage}_{stamp}-{n_suffix}.log"
        n_suffix += 1
    fh = open(path, "a", encoding="utf-8", errors="replace", buffering=1)
    old_out, old_err = sys.stdout, sys.stderr
    t0 = time.time()
    status = "OK"
    try:
        sys.stdout = _Tee(old_out, fh)
        sys.stderr = _Tee(old_err, fh)
        print("=" * 78)
        print(f"[step-log] stage={stage} "
              f"started={datetime.datetime.now().isoformat(timespec='seconds')} "
              f"log_file={path}")
        print(f"[step-log] argv: {' '.join(sys.argv)}")
        print(f"[step-log] python={sys.version.split()[0]} "
              f"platform={platform.platform()} cwd={Path.cwd()} "
              f"git={_git_commit()}")
        if header:
            for key, value in header.items():
                print(f"[step-log] {key}={value}")
        print("=" * 78, flush=True)
        yield path
    except SystemExit as exc:
        status = f"SystemExit({exc.code})"
        raise
    except BaseException as exc:  # record traceback in log, propagate unchanged
        import traceback
        traceback.print_exc()
        status = f"FAILED {type(exc).__name__}: {exc}"
        raise
    finally:
        sys.stdout, sys.stderr = old_out, old_err
        footer = (f"[step-log] stage={stage} status={status} "
                  f"duration={time.time() - t0:.1f}s log_file={path}\n")
        try:
            fh.write(footer)
            fh.flush()
            fh.close()
        except Exception:
            pass
        try:
            old_out.write(footer)
            old_out.flush()
        except Exception:
            pass
